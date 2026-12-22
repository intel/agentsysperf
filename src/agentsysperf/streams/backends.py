#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What differs between execution backends, for one shared concurrency path.

**Why this exists (one admission and cleanup path for both backends).** ``run-streams``
implements a process model of one OS process per slot, so an L1 CPU reading is one
task's by construction — and on a pod cluster it could not run at all, because
four of its steps shell out to ``docker``: capacity from ``docker info``,
a bridge-network create/delete probe, ``docker system df``, and scoped container
cleanup. A pod cluster has no ``docker`` binary.

Both backends must route through the same admission and cleanup code, so the fix
is not a second orchestrator. It is to name the handful of operations that
genuinely differ, keep every generic gate in one place, and let the backend answer
for its own resources.

**A backend that cannot answer a gate returns ``None`` and the gate is skipped —
it never invents a number.** That is the same rule the measurement layers follow:
a fabricated capacity would fail closed on a limit that does not exist, or worse,
pass a run that should have been refused. Which gates apply is a property of the
backend, stated by the backend.

Instances cross a process boundary: ``run_task_sized_streams`` spawns workers with
``mp.get_context("spawn")`` and passes the backend inside ``_WorkerArgs``, so these
must stay **picklable** — plain attributes only, no clients, sockets or open files.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterable, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class StreamBackend(Protocol):
    """The operations that differ between a container host and a pod cluster."""

    #: Recorded into the run's ``stream_scheduling`` metadata, so a stored row says
    #: which backend produced it instead of leaving a reader to infer it.
    name: str

    #: Whether ``os.sched_setaffinity`` on the worker process means anything.
    #: **False for any backend whose work runs somewhere else.** Pinning the
    #: driver process when the task executes in a pod on another node does not
    #: constrain the task at all; it constrains the thing that waits for it, and
    #: then reports a cpuset in the run metadata as though the workload had been
    #: confined. That is a fabricated fact, so it is refused rather than ignored.
    supports_cpu_pinning: bool

    def capacity(self) -> Dict[str, Optional[int]]:
        """``{"cpus": N | None, "memory_mb": M | None}`` for admission.

        ``None`` means *this backend cannot say*, and the corresponding gate is
        then skipped with that recorded in the admission evidence.
        """
        ...

    def preflight(self, slot_count: int) -> None:
        """Fail closed if *slot_count* live workers cannot be supported.

        Raises. This is the backend's own resource probe — the one thing that
        cannot be expressed as a number in :meth:`capacity`.
        """
        ...

    def ensure_images(self, tasks: Iterable[Any]) -> None:
        """Make every task's image present before timing starts."""
        ...

    def cleanup(self, run_id: str) -> Dict[str, Any]:
        """Remove this run's own resources and verify a zero state.

        Used as a barrier between slots, so it must *verify* rather than fire and
        forget. The backend owns the prefix convention because the naming rules
        differ (compose project names vs DNS-1123 labels).
        """
        ...

    def storage_stats(self) -> Dict[str, Any]:
        """Storage usage evidence, or ``{}`` where the backend has none."""
        ...

    def metadata(self) -> Dict[str, Any]:
        """Backend-specific provenance for the run's ``stream_scheduling`` row.

        In the Protocol rather than an optional extra, because the admission
        evidence records it for every backend: a stored row that says ``288 CPUs``
        without saying *what was counted* cannot be compared to anything later.
        Called after :meth:`capacity`, so a backend may report what that resolved.
        """
        ...


class DockerStreamBackend:
    """The original behaviour, unchanged and now named.

    Every method delegates to the function that already implemented it, so
    adopting the seam is not a rewrite of the path that works today. Imported
    lazily inside the methods because this module is imported on hosts with no
    ``docker`` at all, and ``orchestrator`` pulls in Harbor.
    """

    name = "docker"
    supports_cpu_pinning = True

    def capacity(self) -> Dict[str, Optional[int]]:
        from agentsysperf.streams.orchestrator import _docker_capacity

        got = _docker_capacity()
        return {"cpus": got["cpus"], "memory_mb": got["memory_mb"]}

    def preflight(self, slot_count: int) -> None:
        from agentsysperf.streams.orchestrator import (
            _preflight_docker_network_capacity,
        )

        _preflight_docker_network_capacity(slot_count)

    def ensure_images(self, tasks: Iterable[Any]) -> None:
        from agentsysperf.streams.orchestrator import _ensure_task_images

        _ensure_task_images(tasks)

    def cleanup(self, run_id: str) -> Dict[str, Any]:
        from agentsysperf.benchmarks.environments.harbor import (
            sanitize_compose_project_name,
        )
        from agentsysperf.streams.orchestrator import _cleanup_point_containers

        return _cleanup_point_containers(sanitize_compose_project_name(run_id))

    def storage_stats(self) -> Dict[str, Any]:
        from agentsysperf.streams.orchestrator import _docker_storage_stats

        return _docker_storage_stats()

    def metadata(self) -> Dict[str, Any]:
        """``docker info``'s ``NCPU``, named. Logical CPUs, as Docker reports them.

        Stated because the sandbox backend's number is in the same unit but reached
        a completely different way, and only the recorded basis distinguishes them.
        """
        return {"backend": self.name, "capacity_basis": {
            "basis": "docker_info_ncpu", "unit": "logical_cpus"}}


class SandboxStreamBackend:
    """Agent Sandbox pods: the multinode half of the contract.

    Every cluster read goes through
    :mod:`agentsysperf.benchmarks.environments.pool`, which talks to the Kubernetes
    API. It used to shell out to the ``kubectl`` binary instead — so this backend,
    whose whole purpose is to let ``run-streams`` run on the pod cluster, could not
    run in the containerized driver that has no ``kubectl``. The client changed how
    the facts are read, not what they mean; see ``pool.py`` for why the capacity *basis* nonetheless had to change, and
    :meth:`capacity` for what that changes about the gate.
    """

    name = "sandbox"
    #: The task runs in a pod on a worker node; this process only drives it. See
    #: the note on :attr:`StreamBackend.supports_cpu_pinning`.
    supports_cpu_pinning = False

    def __init__(self, pool: str = "", provision: str = "") -> None:
        """*pool* is the warm pool to claim from; empty means resolve it.

        Parameterised because the hardcoded default went stale and failed closed:
        this backend asked for ``python-pool``, which on one cluster had been
        **drained to 0 replicas** while the live capacity sat in per-node pools
        (``python-pool-<node>``). The symptom was ``no 'python-pool' pod cpuset
        readable (0 pods in that pool, 237 in agent-sandbox-system)`` — an honest
        refusal, but pointing at the wrong pool.
        """
        self._pool = pool or os.environ.get("AGENTSYSPERF_STREAM_POOL", "").strip()
        #: Passed by the k8s-sandbox engine with the value its factory was built from,
        #: so preflight and the tasks cannot read two different answers.
        self._provision = (provision or os.environ.get(
            "AGENTSYSPERF_STREAM_PROVISION", "")).strip().lower()
        self._resolved: Optional[str] = None
        #: Set by :meth:`capacity` and reported by :meth:`metadata`. A plain dict, so
        #: the instance stays picklable across the ``spawn`` boundary.
        self._capacity_basis: Dict[str, Any] = {}
        self._pod_headroom: Dict[str, Any] = {}

    def pool(self) -> str:
        """The pool this backend will claim from, resolved once and recorded.

        Resolution order: constructor argument, ``$AGENTSYSPERF_STREAM_POOL``, then
        discovery of pools that actually have ready replicas.

        **Discovery refuses when the answer is ambiguous rather than picking one.**
        With two per-node pools ready, choosing silently would decide *which
        machine the benchmark measured* — and placement moves every number this
        suite produces. A refusal that names the candidates costs one flag; a wrong
        default costs a run whose provenance nobody can reconstruct. Same reason
        ``default_backend`` uses an env var instead of autodetecting.
        """
        if self._resolved is not None:
            return self._resolved
        if self._pool:
            self._resolved = self._pool
            return self._resolved

        from agentsysperf.benchmarks.environments import pool as pool_api

        ready = []
        for candidate in pool_api.list_warm_pools():
            try:
                if pool_api.pool_ready(candidate) > 0 and pool_api.pool_pod_names(
                    candidate
                ):
                    ready.append(candidate)
            except Exception:  # noqa: BLE001 — a pool we cannot read is not a candidate  # nosec B112
                continue
        if not ready:
            raise RuntimeError(
                "no warm pool has ready pods; scale a SandboxWarmPool or pass "
                "$AGENTSYSPERF_STREAM_POOL"
            )
        if len(ready) > 1:
            raise RuntimeError(
                f"{len(ready)} warm pools have ready pods ({', '.join(sorted(ready))}); "
                f"refusing to choose, because the choice decides which machine this "
                f"run measured. Set $AGENTSYSPERF_STREAM_POOL to one of them."
            )
        self._resolved = ready[0]
        logger.info("sandbox backend: resolved warm pool %s", self._resolved)
        return self._resolved

    def metadata(self) -> Dict[str, Any]:
        """Recorded into the run's ``stream_scheduling`` metadata.

        The pool name is provenance, not decoration: it determines which nodes were
        under test, and therefore both the capacity basis and every number the run
        produces. ``capacity_basis`` is empty until :meth:`capacity` has run.
        """
        return {
            "backend": self.name,
            "warm_pool": self._resolved or self._pool or "",
            "capacity_basis": dict(self._capacity_basis),
            "pod_headroom": dict(self._pod_headroom),
        }

    def capacity(self) -> Dict[str, Optional[int]]:
        """CPU capacity is the sandbox balloon's declared width, per node. Memory: unknown.

        ``cpus`` is the CPUs the sandbox pods are confined to by the NRI balloon (288
        per node here), multiplied by the number of nodes the pool's pods are actually
        on — not a node's full 384. So the gate still measures the substrate the tasks
        run in, not the machine it sits inside.

        **The unit changed from physical cores to logical CPUs, which widens this gate
        by the HT factor (2× on this part).** The old implementation exec'd into a pod,
        read ``Cpus_allowed_list`` and collapsed HT siblings; the exec grant is
        deliberately absent from the driver's Role, and no Kubernetes API field carries
        threads-per-core, so a client-only path cannot reproduce the physical figure —
        ``pool.balloon_capacity_cpus`` documents why inventing it was refused. Two
        consequences worth stating rather than discovering:

        * A slot count admitted here is **no longer interchangeable with a density
          figure**. Density's agents-per-core is physical-core-based; 288 here is 144
          there. The unit rides along in ``capacity_basis`` so a stored row can be
          read correctly, but nothing converts it for you.
        * Logical is however the unit the *Docker* backend has always used
          (``docker info``'s ``NCPU``), so the two backends' admission numbers are now
          in the same unit for the first time — which is what "comparable across
          backends" actually requires.

        ``memory_mb`` is ``None`` on purpose. The generic gate compares it against
        each Terminal-Bench task's declared ``memory_mb``, but nothing here can
        honour such a declaration: the warm pool's template fixes the pods'
        limits before any task is chosen, so the number would be checked against
        a budget this backend does not control. Skipping the gate and saying so
        beats passing a plausible figure.

        Placement-dependent, and read rather than assumed: with all of a pool's pods
        on one node this returns 288, with them spread over two, 576. Nothing here
        chooses placement (``--sandbox-node`` is a no-op on the pool path), so the
        admitted slot count moves with it and the nodes are recorded.

        Deliberate oversubscription is not this gate's job: it admits only what fits.

        Where the toolkit owns the node CPU policies there is no sandbox balloon: the
        gate skips, and the basis says ``toolkit_reserved_pool``
        (``pool.sandbox_cpu_basis``).
        """
        from agentsysperf.benchmarks.environments import pool as pool_api

        pool = self.pool()
        nodes = pool_api.pool_nodes(pool)
        per_node, basis = pool_api.sandbox_cpu_basis(nodes)
        basis = {**basis, "warm_pool": pool, "nodes": nodes}

        if per_node is None or not nodes:
            # Fail the gate open, not closed, and say which half was missing. A
            # fabricated capacity would either refuse a run against a limit that does
            # not exist or admit one past a limit that does; `None` makes the generic
            # gate skip and records that it skipped.
            if per_node is not None and not nodes:
                basis["reason"] = f"no pods readable for warm pool {pool!r}"
            basis["gate"] = "skipped"
            self._capacity_basis = basis
            logger.warning(
                "sandbox capacity unavailable (%s); the CPU admission gate will be "
                "skipped for this run", basis.get("reason", "unknown"),
            )
            return {"cpus": None, "memory_mb": None}

        total = per_node * len(nodes)
        basis["node_count"] = len(nodes)
        basis["cpus"] = total
        basis["gate"] = "applied"
        self._capacity_basis = basis
        return {"cpus": total, "memory_mb": None}

    def preflight(self, slot_count: int) -> None:
        """Refuse unless the warm pool already has a pod per slot.

        The pod-cluster analogue of the bridge-network probe, and fail-closed for
        the same reason: a claim that blocks until the pool replenishes turns a
        capacity shortfall into a run that looks slow instead of one that says it
        could not start. Checked, never assumed — ``--sandbox-node`` is a no-op on
        the pool path and nothing here chooses placement.

        Image provisioning claims nothing from the pool — each task gets its own
        ``Sandbox`` from its own image — so there a pod per slot is not needed and
        one ready pod is: :meth:`capacity` still reads the pool's nodes. Requiring
        one per slot capped image runs at the pool's size, and the pool's pods then
        held the very pod slots on the node that the task pods needed.
        """
        from agentsysperf.benchmarks.environments import pool as pool_api

        pool = self.pool()
        ready = pool_api.pool_ready(pool)
        if self._provision == "image":
            if ready < 1:
                raise RuntimeError(
                    f"warm pool {pool!r} has no ready pod; image provisioning claims "
                    f"none, but the capacity gate reads the pool's nodes"
                )
            self._check_pod_headroom(slot_count)
            return
        if ready < slot_count:
            raise RuntimeError(
                f"warm pool {pool!r} has {ready} ready pod(s) for {slot_count} requested "
                f"stream slots; scale the SandboxWarmPool or lower the slot count"
            )

    def _check_pod_headroom(self, slot_count: int) -> None:
        """Refuse a rung a placement node cannot hold.

        Image-mode pods carry ``spec.nodeName``, so the scheduler never sees them and
        the kubelet rejects every pod past ``maxPods`` as OutOfpods: those tasks error
        instead of queueing, and the rung reads as a platform failure. Spread runs put
        ``ceil(slots / nodes)`` pods on each node (``_node_for_run``'s round-robin).
        Unpinned pods are scheduled, which queues them, so there is nothing to check.
        """
        import math

        from agentsysperf.benchmarks.environments import pool as pool_api
        from agentsysperf.benchmarks.terminal_bench.sandbox_factory import _placement_nodes

        pinned = os.environ.get("AGENTSYSPERF_STREAM_NODE", "").strip()
        nodes = _placement_nodes() or ([pinned] if pinned else [])
        if not nodes:
            self._pod_headroom = {"gate": "skipped", "reason": "unpinned: pods are scheduled"}
            return
        share = math.ceil(slot_count / len(nodes))
        readings: Dict[str, Any] = {}
        short = []
        for node in nodes:
            reading = pool_api.node_pod_headroom(node)
            readings[node] = reading and {**reading, "share": share}
            if reading and reading["used"] + share + pool_api.POD_HEADROOM_MARGIN > reading["allocatable"]:
                short.append(f"{node}: {reading['used']} pods running + {share} for this "
                             f"rung > maxPods {reading['allocatable']} - "
                             f"{pool_api.POD_HEADROOM_MARGIN} margin")
        unread = [n for n, r in readings.items() if r is None]
        self._pod_headroom = {"gate": "partial" if unread else "applied",
                              "margin": pool_api.POD_HEADROOM_MARGIN, "nodes": readings}
        if unread:
            logger.warning("pod headroom unreadable on %s (needs get nodes, list pods); "
                           "the maxPods gate is skipped there", ", ".join(unread))
        if short:
            raise RuntimeError(
                "not enough pod slots for this rung — "
                + "; ".join(short)
                + ". Raise the kubelet's maxPods, spread over more nodes, or lower the slot count."
            )

    def ensure_images(self, tasks: Iterable[Any]) -> None:
        """Nothing to do: pool pods are already running their image.

        Deliberately not a build step. In pool mode the image is fixed by the
        warm-pool template long before a task is selected, so there is nothing to
        prepare and nothing to warm — and pre-pulling a *task* image here would
        prepare the wrong thing.
        """
        return None

    def cleanup(self, run_id: str) -> Dict[str, Any]:
        """Delete any Sandbox or SandboxClaim left from this run, then verify none remain.

        A barrier like the Docker one, and it has to be: a leaked claim holds a
        pool pod out of circulation, so the next slot's ``preflight`` fails for a
        reason that has nothing to do with the next slot.

        A task released normally leaves nothing behind, so the usual outcome is a
        verified zero on the first pass. That is the point — the barrier proves it
        rather than presuming it.
        """
        from agentsysperf.benchmarks.environments import pool as pool_api
        from agentsysperf.benchmarks.environments.sandbox import (
            RUN_GROUP_LABEL,
            RUN_ID_LABEL,
            _dns_label,
        )

        # Label-selected cleanup. Two changes, and the first one is what makes the
        # second honest.
        #
        # 1. Select at the APISERVER, not in Python. The old form listed every
        #    Sandbox in the namespace and filtered client-side: measured 211
        #    objects / 925,517 bytes / ~32 ms per call, twice per task, inside a
        #    global lock. That cost scales with whatever *else* is in the
        #    namespace, which is the one superlinear term on this path.
        # 2. Match on a LABEL, not the name. Sandbox names are
        #    ``asp-<task>-<uuid8>`` and contain no run id, so the old
        #    ``startswith(_dns_prefix(run_id))`` matched nothing and
        #    ``verified_zero`` was True **by construction** — a barrier that
        #    verified nothing while costing 925 KB to do it.
        #
        # run_id is a per-task id under run-streams; run_group is the ladder
        # point's base id. Both are tried, because a caller may pass either.
        #
        # Two kinds, because the two modes leak different objects: image mode
        # creates a Sandbox, while pool mode *claims* one the SandboxWarmPool owns,
        # so what a pool run leaks is its SandboxClaim. Listing only Sandboxes made
        # a leaked claim read as a verified zero. Both are stamped with the same
        # labels at creation.
        #
        # No name-prefix fallback any more. Sandbox names are
        # ``asp-<task>-<uuid8>`` and no run id reduces to that prefix, so the scan
        # matched nothing: it read the whole namespace on every clean run, and its
        # empty result was the vacuous half of ``verified_zero``.
        prefix = _dns_prefix(run_id)
        selectors = [
            f"{RUN_ID_LABEL}={_dns_label(run_id, limit=63)}",
            f"{RUN_GROUP_LABEL}={_dns_label(run_id, limit=63)}",
        ]
        kinds = {
            "sandbox": (lambda sel: pool_api.list_sandboxes("", label_selector=sel),
                        pool_api.delete_sandbox),
            "claim": (pool_api.list_claims, pool_api.delete_claim),
        }

        def _sweep(kind: str) -> Dict[str, Any]:
            lookup, delete = kinds[kind]
            found: list[str] = []
            matched_by = selectors[0]
            for selector in selectors:
                found = lookup(selector)
                if found:
                    matched_by = selector
                    break
            deleted = [name for name in found if delete(name)]
            # Verify with the SAME selector that found them, never by re-walking
            # the chain.
            remaining = lookup(matched_by) if found else []
            return {"found": found, "deleted": deleted, "remaining": remaining,
                    "matched_by": matched_by}

        sandboxes = _sweep("sandbox")
        claims = _sweep("claim")
        report: Dict[str, Any] = {
            "backend": self.name,
            "prefix": prefix,
            "found": sandboxes["found"],
            "deleted": sandboxes["deleted"],
            "remaining": sandboxes["remaining"],
            "verified_zero": not sandboxes["remaining"] and not claims["remaining"],
            # Provenance for the barrier itself: which selector matched. Additive.
            "matched_by": sandboxes["matched_by"],
            "claims_found": claims["found"],
            "claims_deleted": claims["deleted"],
            "claims_remaining": claims["remaining"],
        }
        if sandboxes["remaining"] or claims["remaining"]:
            # Raised by the Docker path too — a cleanup that cannot reach zero is
            # a failure, because the next slot inherits the mess.
            from agentsysperf.streams.orchestrator import CleanupError

            raise CleanupError(
                f"sandbox cleanup left {len(sandboxes['remaining'])} Sandbox(es) and "
                f"{len(claims['remaining'])} SandboxClaim(s) for {run_id!r}: "
                f"{sandboxes['remaining'] + claims['remaining']}"
            )
        return report

    def storage_stats(self) -> Dict[str, Any]:
        """``{}``: image storage lives on the nodes, not here.

        The Docker figure is this host's own layer cache, which is a real thing to
        watch when the harness and the workload share a disk. On the pod path they
        do not, and reporting the *driver's* disk under the same key would be a
        number about the wrong machine.
        """
        return {}


def _dns_prefix(run_id: str) -> str:
    """Reduce a run id to the DNS-1123 fragment the sandbox names are built from.

    Must match how :class:`SandboxPodEnvironment` builds its names, or cleanup
    looks for something that was never created.
    """
    import re

    cleaned = re.sub(r"[^a-z0-9-]+", "-", run_id.lower()).strip("-")
    return cleaned or "asp"


def default_backend() -> StreamBackend:
    """The env-selected engine's stream backend, WITHOUT its environment factory.

    Kept for callers of the private orchestrator helpers (``_admit_stream_capacity``,
    ``_WorkerArgs`` with no backend); the real path binds both halves through
    :func:`agentsysperf.engines.bind`. Names resolve through the engines' one resolver
    (``AGENTSYSPERF_ENGINE``, legacy ``AGENTSYSPERF_STREAM_BACKEND``), so there is a
    single vocabulary. Docker stays the default, chosen by env var rather than by
    detecting a docker binary: which machine a benchmark ran on is not something to
    infer. Any other engine is refused here: a backend without its factory is exactly
    the pairing bug the engine object exists to stop.
    """
    from agentsysperf.engines import EngineError, resolve_engine

    name = resolve_engine("run-streams").name
    if name == "docker":
        return DockerStreamBackend()
    if name == "k8s-sandbox":
        return SandboxStreamBackend()
    raise EngineError(f"default_backend() builds only the docker and k8s-sandbox stream backends, "
                      f"not {name!r}; bind the engine with agentsysperf.engines.bind() so its "
                      f"environment factory comes with it")


__all__ = [
    "DockerStreamBackend",
    "SandboxStreamBackend",
    "StreamBackend",
    "default_backend",
]
