#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One experiment at a time, cluster-wide: a Kubernetes Lease held by the running driver.

Two ladders sharing the sandbox nodes contend for containerd, pod slots and the store, and
both numbers are then wrong without saying so. The dashboard used to refuse a second start
only against its own Jobs; a ``helm install`` from a shell was invisible to it, and vice
versa. The driver itself now takes ``coordination.k8s.io/v1`` Lease
:data:`LEASE_NAME` when ``agentsysperf run`` or ``run-streams`` starts, renews it while it
runs, and releases it on exit. Whoever starts second is refused with the holder's name.

If the driver dies without releasing (OOM-killed, node lost), the lease expires after
:data:`LEASE_SECONDS` and the next start takes it over. Outside a cluster — no API, no
grant — the lease is skipped and the run says so; a host run never had this protection
and does not acquire it by accident.

**Several processes, one experiment.** The shards of a fan-out Job (the chart's
``run.parallelism>1``) are one experiment, and the chart says so: it sets
:data:`HOLDER_ENV` in every shard to the Job's name, which then holds the lease in place of
each shard's own run id. A process whose holder is the lease's joins it rather than being
refused, and records itself under :data:`MEMBERS_ANNOTATION` with the time it last renewed;
it leaves by removing its entry, and the lease is deleted when the last member leaves. A
member that stopped renewing for longer than :data:`LEASE_SECONDS` (a killed shard) no
longer counts, and if nobody renews at all the lease expires as before. Every write names
the ``resourceVersion`` it read, so two shards updating the membership at once cannot lose
each other's entry: the loser of a conflict reads again and retries.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import os
import random
import socket
import threading
import time
from typing import Any, Dict, Iterator, Optional

logger = logging.getLogger(__name__)

LEASE_NAME = "asp-experiment"
#: A dead holder's lease outlives it by this long. Renewed every third of it.
LEASE_SECONDS = 120
#: The experiment this process belongs to, when it is not its own: the chart sets it to the
#: Job's name in every shard of a fan-out Job. Unset, the holder is the caller's run id.
HOLDER_ENV = "AGENTSYSPERF_EXPERIMENT_HOLDER"
#: ``{member: last renewal (ISO 8601)}`` for the processes holding the lease together.
MEMBERS_ANNOTATION = "agentsysperf.intel.com/members"
#: Reads and conditional writes before a write that keeps conflicting is given up. Each
#: conflict means another member's write landed, so a fan-out of N needs at most N.
_ATTEMPTS = 16


class Busy(RuntimeError):
    """Another experiment holds the lease."""

    def __init__(self, holder: str, since: Optional[dt.datetime]) -> None:
        self.holder, self.since = holder, since
        when = f" since {since:%H:%M:%S} UTC" if since else ""
        super().__init__(f"another experiment is running: {holder}{when} — one at a time, "
                         f"cluster-wide. Wait for it, or cancel it from the dashboard.")


class Contended(RuntimeError):
    """The lease kept changing under every conditional write: neither taken nor refused."""


def namespace() -> str:
    return os.environ.get("AGENTSYSPERF_LAUNCH_NAMESPACE") or os.environ.get(
        "POD_NAMESPACE") or "agent-sandbox-system"


def _api() -> Any:
    """CoordinationV1Api from the pod's ServiceAccount, else a kubeconfig; None if neither."""
    try:
        from kubernetes import client, config
    except ImportError:
        return None
    try:
        config.load_incluster_config()
    except Exception:  # noqa: BLE001
        try:
            config.load_kube_config()
        except Exception:  # noqa: BLE001
            return None
    return client.CoordinationV1Api()


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def current(api: Any = None) -> Optional[Dict[str, Any]]:
    """``{"holder", "since", "renewed", "expired"}`` for the live lease, or None if free.

    A lease whose ``renewTime`` is older than its duration is reported with
    ``expired=True`` — still informative (who died holding it) but not blocking.
    """
    api = api or _api()
    if api is None:
        return None
    from kubernetes.client.exceptions import ApiException

    try:
        lease = api.read_namespaced_lease(LEASE_NAME, namespace())
    except ApiException as e:
        if e.status == 404:
            return None
        raise
    spec = lease.spec
    if not spec or not spec.holder_identity:
        return None
    return {"holder": spec.holder_identity, "since": spec.acquire_time,
            "renewed": spec.renew_time or spec.acquire_time, "expired": _expired(spec, _now())}


def holder_identity(fallback: str) -> str:
    """Who holds the lease for this process: :data:`HOLDER_ENV` when the chart set it (every
    shard of one fan-out Job, under the Job's name), else *fallback*, the run's own id."""
    return os.environ.get(HOLDER_ENV, "").strip() or fallback


def member_identity() -> str:
    """This process's entry in the lease's membership: ``shard<N>`` in an Indexed Job's pod,
    so a retried shard replaces its own entry; else host and pid."""
    index = os.environ.get("JOB_COMPLETION_INDEX", "").strip()
    return f"shard{index}" if index else f"{socket.gethostname()}:{os.getpid()}"


def _members(lease: Any) -> Dict[str, str]:
    """The lease's membership as recorded; ``{}`` for a lease without one (an older driver)."""
    meta = lease.metadata
    raw = ((meta.annotations if meta else None) or {}).get(MEMBERS_ANNOTATION)
    try:
        members = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return members if isinstance(members, dict) else {}


def _renewing(members: Dict[str, str], now: dt.datetime) -> Dict[str, str]:
    """The members that renewed within the lease's duration. One that has not (a shard that
    was killed and so never left) holds nothing any more."""
    out = {}
    for name, stamp in members.items():
        try:
            age = (now - dt.datetime.fromisoformat(stamp)).total_seconds()
        except (TypeError, ValueError):
            continue
        if age <= LEASE_SECONDS:
            out[name] = stamp
    return out


def _set_members(lease: Any, members: Dict[str, str]) -> None:
    annotations = dict(lease.metadata.annotations or {})
    annotations[MEMBERS_ANNOTATION] = json.dumps(members, sort_keys=True)
    lease.metadata.annotations = annotations


def _expired(spec: Any, now: dt.datetime) -> bool:
    renewed = spec.renew_time or spec.acquire_time
    return bool(renewed) and (now - renewed).total_seconds() > (
        spec.lease_duration_seconds or LEASE_SECONDS)


def _body(holder: str, acquire_time: dt.datetime, transitions: int, members: Dict[str, str],
          resource_version: Optional[str] = None) -> Any:
    from kubernetes import client

    return client.V1Lease(
        metadata=client.V1ObjectMeta(name=LEASE_NAME, namespace=namespace(),
                                     labels={"app.kubernetes.io/part-of": "agentsysperf"},
                                     annotations={MEMBERS_ANNOTATION: json.dumps(
                                         members, sort_keys=True)},
                                     resource_version=resource_version),
        spec=client.V1LeaseSpec(holder_identity=holder, lease_duration_seconds=LEASE_SECONDS,
                                acquire_time=acquire_time, renew_time=_now(),
                                lease_transitions=transitions))


def _backoff() -> None:
    """A short random pause after a conflict, so the shards that collided do not collide
    again on the next read."""
    time.sleep(random.uniform(0.01, 0.1))  # nosec B311


def acquire(holder: str, api: Any = None, *, member: Optional[str] = None) -> bool:
    """Take the lease for *holder*, or join it when *holder* already holds it. True if held;
    raises :class:`Busy` if another live holder has it. Returns False when there is no API to
    talk to (a host run)."""
    api = api or _api()
    if api is None:
        return False
    from kubernetes.client.exceptions import ApiException

    me = member or member_identity()
    for _ in range(_ATTEMPTS):
        now = _now()
        try:
            lease = api.read_namespaced_lease(LEASE_NAME, namespace())
        except ApiException as e:
            if e.status != 404:
                raise
            try:
                api.create_namespaced_lease(namespace(), _body(holder, now, 0, {me: now.isoformat()}))
                return True
            except ApiException as e2:
                if e2.status != 409:
                    raise
                _backoff()      # created by someone else first: read whose it is
                continue
        spec = lease.spec
        held_by = spec.holder_identity if spec else None
        live = bool(held_by) and not _expired(spec, now)
        if live and held_by != holder:
            raise Busy(held_by, spec.acquire_time)
        if live:                # the same experiment: join it
            members = _renewing(_members(lease), now)
            members[me] = now.isoformat()
            body = _body(holder, spec.acquire_time, spec.lease_transitions or 0, members,
                         lease.metadata.resource_version)
        else:                   # free, or its holder died: take it over
            transitions = ((spec.lease_transitions or 0) if spec else 0) + (1 if held_by else 0)
            body = _body(holder, now, transitions, {me: now.isoformat()},
                         lease.metadata.resource_version)
        try:
            api.replace_namespaced_lease(LEASE_NAME, namespace(), body)
            return True
        except ApiException as e:
            if e.status != 409:
                raise
            _backoff()
    raise Contended(f"lease {namespace()}/{LEASE_NAME} changed under {_ATTEMPTS} writes in a row")


def renew(holder: str, api: Any = None, *, member: Optional[str] = None) -> None:
    """Mark *member* of *holder* alive. Raises :class:`Busy` if the lease is another's."""
    api = api or _api()
    from kubernetes.client.exceptions import ApiException

    me = member or member_identity()
    for _ in range(_ATTEMPTS):
        lease = api.read_namespaced_lease(LEASE_NAME, namespace())
        if lease.spec.holder_identity != holder:
            raise Busy(lease.spec.holder_identity, lease.spec.acquire_time)
        now = _now()
        members = _renewing(_members(lease), now)
        members[me] = now.isoformat()
        _set_members(lease, members)
        lease.spec.renew_time = now
        try:
            api.replace_namespaced_lease(LEASE_NAME, namespace(), lease)
            return
        except ApiException as e:
            if e.status != 409:
                raise
            _backoff()
    raise Contended(f"lease {namespace()}/{LEASE_NAME} changed under {_ATTEMPTS} renewals in a row")


def release(holder: str, api: Any = None, *, member: Optional[str] = None) -> None:
    """Leave the lease *holder* holds: delete it if *member* was its last renewing member,
    else remove only *member*. Nothing if *holder* no longer holds it. Never raises: release
    runs on the way out, and a failure here must not replace the run's own outcome."""
    api = api or _api()
    if api is None:
        return
    me = member or member_identity()
    try:
        from kubernetes import client
        from kubernetes.client.exceptions import ApiException

        for _ in range(_ATTEMPTS):
            try:
                lease = api.read_namespaced_lease(LEASE_NAME, namespace())
            except ApiException as e:
                if e.status == 404:
                    return
                raise
            if not (lease.spec and lease.spec.holder_identity == holder):
                return
            members = _renewing(_members(lease), _now())
            members.pop(me, None)
            rv = lease.metadata.resource_version
            try:
                if members:     # a sibling still runs: it holds the lease for both
                    _set_members(lease, members)
                    api.replace_namespaced_lease(LEASE_NAME, namespace(), lease)
                else:
                    api.delete_namespaced_lease(LEASE_NAME, namespace(), body=client.V1DeleteOptions(
                        preconditions=client.V1Preconditions(resource_version=rv)))
                return
            except ApiException as e:
                if e.status != 409:
                    raise
                _backoff()      # a sibling joined or renewed meanwhile: read it again
        logger.warning("experiment lease: %s did not leave %s after %d conflicts; it expires "
                       "%d s after its last renewal", me, LEASE_NAME, _ATTEMPTS, LEASE_SECONDS)
    except Exception:  # noqa: BLE001
        logger.debug("lease release for %s failed", holder, exc_info=True)


#: The holder this process already holds the lease for, if any. A ladder holds it once
#: for every rung, and each rung's own `held()` must not try to take it again.
_held_by: Optional[str] = None


#: The engine whose runs share the cluster's sandbox nodes, and so the lease.
CLUSTER_ENGINE = "k8s-sandbox"


def wanted(engine: Optional[str]) -> Optional[str]:
    """Why the lease is skipped for *engine*, or None when it should be taken.

    The lease serialises experiments that share the cluster's sandbox nodes. A host or
    docker run shares nothing with them, so it has no business opening the Kubernetes
    API: with a ``~/.kube/config`` pointing at an unreachable cluster, a plain
    single-node run used to spend its first seconds retrying that API server before
    giving up. ``AGENTSYSPERF_EXPERIMENT_LEASE=on`` forces the lease for any engine
    (a host run that must not overlap a cluster ladder); ``off`` skips it for any.
    ``engine=None`` (a caller that does not know its engine) keeps the old behaviour
    and tries.
    """
    mode = os.environ.get("AGENTSYSPERF_EXPERIMENT_LEASE", "").strip().lower()
    if mode in ("off", "0", "no"):
        return "disabled by AGENTSYSPERF_EXPERIMENT_LEASE"
    if mode in ("on", "1", "yes") or engine is None or engine == CLUSTER_ENGINE:
        return None
    return (f"engine {engine} runs on this host, not on the cluster's sandbox nodes "
            f"(AGENTSYSPERF_EXPERIMENT_LEASE=on forces it)")


@contextlib.contextmanager
def held(holder: str, *, engine: Optional[str] = None) -> Iterator[bool]:
    """Hold the lease for the block: acquire, renew in a thread, release.

    *holder* is the run's own id unless :data:`HOLDER_ENV` names the experiment this
    process is one member of (a fan-out shard); then that name holds it, shared with the
    other members, and the last one out releases it.

    Re-entrant within a process: a nested ``held()`` while this process holds the lease
    (a ladder's rung inside the ladder) yields without acquiring or releasing, so the
    lease spans the whole ladder and names it, not its rungs.

    Only taken for the cluster engine (*engine* is the bound engine's name; see
    :func:`wanted`). ``AGENTSYSPERF_EXPERIMENT_LEASE=off`` skips it (a deliberate,
    recorded choice for a cluster where two experiments are meant to overlap) and
    ``on`` forces it. Yields whether it was taken.
    """
    global _held_by
    if _held_by is not None:
        yield True
        return
    holder = holder_identity(holder)
    skip = wanted(engine)
    if skip is not None:
        logger.info("experiment lease: not taken: %s", skip)
        yield False
        return
    api = _api()
    me = member_identity()
    try:
        taken = acquire(holder, api, member=me)
    except (Busy, Contended):
        raise
    except Exception as exc:  # noqa: BLE001 — no grant, no cluster: say so, run anyway
        logger.warning("experiment lease: not taken (%s: %s); this run is not serialised "
                       "against others", type(exc).__name__, exc)
        yield False
        return
    if not taken:
        logger.info("experiment lease: no cluster API; a host run is not serialised")
        yield False
        return
    logger.info("experiment lease %s/%s held by %s (member %s)", namespace(), LEASE_NAME,
                holder, me)
    stop = threading.Event()

    def _renewer() -> None:
        while not stop.wait(LEASE_SECONDS / 3):
            try:
                renew(holder, api, member=me)
            except Exception:  # noqa: BLE001
                logger.warning("experiment lease renew failed", exc_info=True)

    t = threading.Thread(target=_renewer, name="asp-lease-renew", daemon=True)
    t.start()
    _held_by = holder
    try:
        yield True
    finally:
        _held_by = None
        stop.set()
        # A renewal in flight would write after the release, lose on the resourceVersion,
        # read again and put this member back; and a process that exits while it retries
        # can abort. renew() is bounded (_ATTEMPTS writes, at most 0.1 s apart), so wait.
        t.join()
        release(holder, api, member=me)


__all__ = ["Busy", "CLUSTER_ENGINE", "Contended", "HOLDER_ENV", "LEASE_NAME", "LEASE_SECONDS",
           "MEMBERS_ANNOTATION", "acquire", "current", "held", "holder_identity",
           "member_identity", "release", "renew", "wanted"]
