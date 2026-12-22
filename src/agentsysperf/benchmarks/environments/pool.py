#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Sandbox warm-pool facts, read through the Kubernetes client.

**Why this module exists.** These reads used to live in a host-pinned capacity
planner that is not part of this distribution, which put ``SandboxStreamBackend``
behind it. They have no host-pinning content — they are plain Kubernetes reads
about the sandbox pool — so they live here, beside the backend that needs them.

**Why it is not a pure move.** The old implementations shelled out to the ``kubectl``
binary, and the containerized driver deliberately does not carry one — so
``run-streams --sandbox`` worked on bare metal and could not work in the image, which
is the opposite of the point. Everything here goes through the Kubernetes client via
:func:`~agentsysperf.benchmarks.environments.sandbox._core_v1`, whose resolution order
(in-cluster ServiceAccount, then kubeconfig) is what lets one code path serve both
deployments.

**What it deliberately does not do.** It does **not** read the *realized* cpuset ids
by exec-ing into a pod: that is what a per-core attribution tool needs, and it
requires a ``pods/exec`` grant the driver's Role does not have. A capacity gate needs the CPU
*count*, not the ids, so :func:`balloon_capacity_cpus` reads the declared width from
the BalloonsPolicy CRD instead. Different question, different method, different
privilege — not a duplicate.

**The unit is logical CPUs, and that is a change.** See
:func:`balloon_capacity_cpus`; nothing in the Kubernetes API exposes threads-per-core,
so a client-only path cannot convert to physical cores and must not pretend to.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: Namespace the sandbox controller, router and warm pools live in.
NAMESPACE = "agent-sandbox-system"

#: Where the NRI balloons policy lives, and the balloon the sandbox pods land in.
#: Another project's API (the NRI resource-policy plugin), versioned on its own.
_KUBE_SYSTEM = "kube-system"
_BALLOONS_GROUP = "config.nri"
_BALLOONS_VERSION = "v1alpha1"
_BALLOONS_PLURAL = "balloonspolicies"
_SANDBOX_BALLOON = "sandbox-balloon"

#: Who owns the per-node NRI policies (``node.<name>``), from the contract key of this
#: name (asp-cluster-env reaches the driver as env). ``agentsysperf``: a cluster profile
#: writes them (deploy/cluster/apply.sh) and the sandbox balloon is the CPU basis.
#: ``toolkit``: the toolkit's ``nri_cpu_balloons`` role does; its policies put every pod
#: without a balloon annotation, AgentSysPerf's included, in one reserved pool, and the
#: basis is recorded as ``toolkit_reserved_pool``. Unset: decided from the policies
#: (:func:`sandbox_cpu_basis`).
NRI_OWNER_ENV = "AGENTSYSPERF_NRI_OWNER"
NRI_OWNERS = ("agentsysperf", "toolkit")
#: The label the toolkit's ``nri_cpu_balloons`` role puts on each ``node.<name>`` it writes.
TOOLKIT_NRI_LABEL = ("app.kubernetes.io/managed-by", "nri_cpu_balloons-role")

#: The warm-pool / template CRDs sit in the extensions layer; only ``sandboxes`` is
#: in the bare ``agents.x-k8s.io`` group.
_EXT_GROUP = "extensions.agents.x-k8s.io"
_CORE_GROUP = "agents.x-k8s.io"
#: Every agent-sandbox CR is asked for at v1beta1. agent-sandbox v0.5.x serves it
#: beside v1alpha1 (and stores v1beta1); v1.0.x serves v1beta1 only, so a v1alpha1
#: call there is a 404. The SDK has asked for v1beta1 since 0.5.0, so this needs no
#: newer controller than a claim already did. Older than v0.5.0 is refused by name
#: (:class:`SandboxApiUnavailable`), not read as an empty pool.
_SANDBOX_VERSION = "v1beta1"


class SandboxApiUnavailable(RuntimeError):
    """The cluster does not serve the agent-sandbox API version this module asks for.

    A 404 on a warm pool reads as "no such pool", and one on a delete as "already
    gone", so without this a cluster that served no v1beta1 failed as "no warm pool
    has ready pods" and its deletes reported success. A ``RuntimeError``, so the
    callers that already refuse on one keep refusing, now with the cause.
    """


def _not_served(custom: Any, group: str, plural: str) -> Optional[str]:
    """Why *group*/v1beta1 *plural* cannot be asked at all, or None when it is served.

    Asked only after a 404, which means either "no such object" or "no such API";
    discovery is what tells the two apart. ``None`` also when discovery itself
    fails: that 404 stays the caller's to interpret, as before.
    """
    try:
        found = custom.get_api_resources(group=group, version=_SANDBOX_VERSION)
    except Exception as exc:  # noqa: BLE001 — discovery denied, transport, a fake
        if getattr(exc, "status", None) == 404:
            served = f"the cluster does not serve {group}/{_SANDBOX_VERSION}"
        else:
            logger.debug("discovery of %s/%s failed", group, _SANDBOX_VERSION, exc_info=True)
            return None
    else:
        if plural in {r.name for r in (getattr(found, "resources", None) or [])}:
            return None
        served = f"the cluster serves {group}/{_SANDBOX_VERSION} but no {plural} there"
    return (f"cannot use agent-sandbox {plural}: {served}. agentsysperf asks for the "
            f"agent-sandbox CRs at {_SANDBOX_VERSION}, which agent-sandbox v0.5.0 and "
            f"later serve; install agent-sandbox, or upgrade it to v0.5.0 or later")


def _raise_if_not_served(custom: Any, group: str, plural: str, exc: Exception) -> None:
    """Re-raise a 404 as :class:`SandboxApiUnavailable` when the API itself is absent."""
    if getattr(exc, "status", None) != 404:
        return
    why = _not_served(custom, group, plural)
    if why:
        raise SandboxApiUnavailable(why) from exc


def _apis() -> Tuple[Any, Any]:
    """``(CoreV1Api, CustomObjectsApi)``, or ``(None, None)`` with no cluster.

    Reuses ``sandbox._core_v1()`` for config resolution so there is one place that
    decides in-cluster-vs-kubeconfig, and one cached client.
    """
    from agentsysperf.benchmarks.environments.sandbox import _core_v1

    core = _core_v1()
    if core is None:
        return (None, None)
    try:
        from kubernetes import client as k8s_client

        return (core, k8s_client.CustomObjectsApi(core.api_client))
    except Exception:  # noqa: BLE001 — client absent or misconfigured
        logger.debug("CustomObjectsApi unavailable", exc_info=True)
        return (core, None)


def _warm_pool(name: str) -> Optional[dict]:
    """The pool's CR, or None when unreadable; raises :class:`SandboxApiUnavailable`
    when the cluster serves no warm pools at all, which a 0 would hide."""
    _, custom = _apis()
    if custom is None:
        return None
    try:
        return custom.get_namespaced_custom_object(
            group=_EXT_GROUP, version=_SANDBOX_VERSION, namespace=NAMESPACE,
            plural="sandboxwarmpools", name=name,
        )
    except Exception as exc:  # noqa: BLE001 — 404, RBAC, transport
        _raise_if_not_served(custom, _EXT_GROUP, "sandboxwarmpools", exc)
        logger.debug("warm pool %s unreadable", name, exc_info=True)
        return None


def list_warm_pools() -> List[str]:
    """Every SandboxWarmPool name in the namespace (``[]`` when unreadable).

    **Raises** :class:`SandboxApiUnavailable` when the cluster serves no v1beta1 warm
    pools: an empty list would surface as "no warm pool has ready pods".

    Used only to discover candidates, and the caller refuses when more than one has
    ready pods — so an empty list degrades to that refusal rather than to a silently
    wrong pool. Asked of the API rather than assuming ``python-pool``, which is the
    assumption that broke: it is drained to 0 while the live capacity sits in
    per-node pools.
    """
    _, custom = _apis()
    if custom is None:
        return []
    try:
        doc = custom.list_namespaced_custom_object(
            group=_EXT_GROUP, version=_SANDBOX_VERSION, namespace=NAMESPACE,
            plural="sandboxwarmpools",
        )
    except Exception as exc:  # noqa: BLE001
        _raise_if_not_served(custom, _EXT_GROUP, "sandboxwarmpools", exc)
        logger.debug("could not list warm pools", exc_info=True)
        return []
    return [i["metadata"]["name"] for i in doc.get("items", [])
            if i.get("metadata", {}).get("name")]


def pool_ready(pool: str) -> int:
    """Ready replicas in *pool* right now, or 0 when unreadable.

    Named rather than defaulted: with more than one pool, reading the shared one's
    readiness while claiming from a pinned one admits a run that has no pods.
    """
    doc = _warm_pool(pool)
    if not doc:
        return 0
    try:
        return int((doc.get("status") or {}).get("readyReplicas") or 0)
    except (TypeError, ValueError):
        return 0


def _pool_pods(pool: str) -> List[Any]:
    """The pod objects belonging to exactly *pool*, via the pool's label selector.

    Asked of the API rather than matched by name. The controller publishes
    ``status.selector`` (unique per pool), so two pools whose names share a prefix
    stay distinguishable — which name matching cannot do: ``python-pool-worker1``
    both contains and starts with ``python-pool``.
    """
    doc = _warm_pool(pool)
    if not doc:
        return []
    selector = (doc.get("status") or {}).get("selector")
    if not selector:
        logger.debug("warm pool %s publishes no status.selector", pool)
        return []
    core, _ = _apis()
    if core is None:
        return []
    try:
        return list(core.list_namespaced_pod(NAMESPACE, label_selector=selector).items)
    except Exception:  # noqa: BLE001
        logger.debug("could not list pods for %s", pool, exc_info=True)
        return []


def pool_pod_names(pool: str) -> List[str]:
    """Names of the pods belonging to exactly *pool* (``[]`` when unreadable)."""
    return [p.metadata.name for p in _pool_pods(pool)
            if p.metadata and p.metadata.name]


def pool_nodes(pool: str) -> List[str]:
    """The distinct nodes *pool*'s pods are actually placed on, sorted.

    Read rather than configured: ``--sandbox-node`` is a no-op on the pool path and
    nothing in this harness chooses pool placement, so the set of nodes under test is
    an observation. It is also the multiplier in :meth:`capacity`, since the balloon
    is declared per node — which is why placement moves the admitted slot count.
    """
    return sorted({p.spec.node_name for p in _pool_pods(pool)
                   if p.spec and p.spec.node_name})


#: Pods a node keeps free beyond a run's share: DaemonSets and the warm pool start
#: pods of their own while a run is under way. The margin ``backend_ladder.sh`` used.
POD_HEADROOM_MARGIN = 4


def node_pod_headroom(node: str) -> Optional[Dict[str, int]]:
    """``{"allocatable": maxPods, "used": non-terminal pods}`` on *node*; None if unreadable.

    Needs ``get nodes`` and cluster-wide ``list pods``: the pods that fill a node
    belong to every namespace, not only this one.
    """
    core, _ = _apis()
    if core is None:
        return None
    try:
        allocatable = int(core.read_node(node).status.allocatable["pods"])
        used = len(core.list_pod_for_all_namespaces(
            field_selector=f"spec.nodeName={node},status.phase!=Succeeded,status.phase!=Failed",
        ).items)
    except Exception:  # noqa: BLE001 — no grant, no node, or no cluster
        logger.debug("could not read pod headroom on %s", node, exc_info=True)
        return None
    return {"allocatable": allocatable, "used": used}


def balloon_capacity_cpus() -> Tuple[Optional[int], Dict[str, Any]]:
    """``(logical CPUs in the sandbox balloon on ONE node, provenance)``.

    ``(None, …)`` when it cannot be read, which the caller turns into a skipped gate
    rather than an invented number.

    **Why declared rather than realized.** The realized cpuset is read by exec'ing
    into a pod and parsing ``Cpus_allowed_list``; that needs a ``pods/exec`` grant
    the driver's Role deliberately does not have, and it yields the cpu *ids* — which
    density needs for per-core attribution and a capacity gate does not. The
    BalloonsPolicy CRD gives the width from a plain ``get``.

    **Why the declared value is trustworthy here, rather than merely convenient.**
    ``kubectl apply`` reports success for a policy no node can implement, which is
    why density has a separate acceptance gate. So this returns the policy's
    ``.status.nodes`` verdicts alongside the number: the sandbox balloon is pinned and
    non-elastic (``minCPUs == maxCPUs``, ``maxBalloons: 1``), and when every node
    reports ``Success`` at the same generation the declared width *is* the realized
    one. Checked, not assumed: on 2026-09-18 the policy declared 288 and a pool pod's
    ``Cpus_allowed_list`` on worker1 held exactly 288 ids. A caller that ignores the
    provenance can still mislabel a run, so the provenance travels with the reading.

    **The number is LOGICAL CPUs, unlike ``density.basis_cores``, which is physical
    cores.** That is not a preference; a client-only path cannot produce the physical
    count. Threads-per-core appears nowhere in the Kubernetes API — ``status.capacity``
    and ``status.allocatable`` are both logical (384 here), ``status.nodeInfo`` carries
    no topology, and these nodes run no node-feature-discovery labels. The physical
    figure needs the cpuset *ids* (density collapses HT siblings modulo a declared
    stride), i.e. the exec grant this module exists to avoid. Reading the *driver's*
    own ``/sys`` topology instead would be the harness-not-target substitution this
    suite has been bitten by repeatedly, so it is refused. Callers therefore get
    ``unit: "logical_cpus"`` in the provenance and must not compare the value against a
    physical-core density basis without accounting for the HT factor (2 on this part:
    288 logical == 144 physical).
    """
    _, custom = _apis()
    if custom is None:
        return (None, {"basis": "unavailable", "reason": "no Kubernetes client"})
    try:
        doc = custom.get_namespaced_custom_object(
            group=_BALLOONS_GROUP, version=_BALLOONS_VERSION, namespace=_KUBE_SYSTEM,
            plural=_BALLOONS_PLURAL, name="default",
        )
    except Exception as exc:  # noqa: BLE001
        return (None, {"basis": "unavailable", "reason": f"{type(exc).__name__}: {exc}"})

    balloon = None
    for entry in ((doc.get("spec") or {}).get("balloonTypes") or []):
        if entry.get("name") == _SANDBOX_BALLOON:
            balloon = entry
            break
    if balloon is None:
        return (None, {"basis": "unavailable",
                       "reason": f"no {_SANDBOX_BALLOON!r} in the BalloonsPolicy"})

    min_cpus, max_cpus = balloon.get("minCPUs"), balloon.get("maxCPUs")
    if not isinstance(min_cpus, int) or not isinstance(max_cpus, int):
        return (None, {"basis": "unavailable",
                       "reason": "balloon declares no integer CPU width"})
    if min_cpus != max_cpus:
        # Elastic: the width at any instant is not the declared one, so a capacity
        # number derived from it would be a guess wearing a fact's clothing.
        return (None, {"basis": "elastic_balloon", "min_cpus": min_cpus,
                       "max_cpus": max_cpus,
                       "reason": "balloon is elastic; declared width is not its size"})

    nodes = ((doc.get("status") or {}).get("nodes") or {})
    accepted = {n: v.get("status") for n, v in nodes.items() if isinstance(v, dict)}
    generations = {v.get("generation") for v in nodes.values() if isinstance(v, dict)}
    provenance = {
        "basis": "declared_balloon_policy",
        "unit": "logical_cpus",
        "balloon": _SANDBOX_BALLOON,
        "logical_cpus_per_node": max_cpus,
        "max_balloons_per_node": balloon.get("maxBalloons"),
        "node_status": accepted,
        "generations": sorted(g for g in generations if g is not None),
        "all_nodes_accepted": bool(accepted) and set(accepted.values()) == {"Success"},
    }
    return (max_cpus, provenance)


def nri_owner() -> str:
    """The contract's ``AGENTSYSPERF_NRI_OWNER``, lower-cased, or ``""`` when unset.

    **Raises** ``ValueError`` on any other value: read as unset, a typo would record a
    basis the operator had said was wrong.
    """
    value = os.environ.get(NRI_OWNER_ENV, "").strip().lower()
    if value and value not in NRI_OWNERS:
        raise ValueError(f"{NRI_OWNER_ENV}={value!r} in the cluster contract: expected "
                         f"{' or '.join(NRI_OWNERS)}, or no value")
    return value


def is_toolkit_nri_policy(doc: Optional[dict]) -> bool:
    """A ``node.<name>`` policy the toolkit wrote, and no cluster profile has reshaped.

    Two tests, because the label alone does not settle it: a profile's policy applied
    over one of the toolkit's can keep the toolkit's label, which was never in the
    profile's manifest. A profile's balloons match containers by name
    (``matchExpressions`` on key ``name``, deploy/cluster/profile.py); the toolkit's
    never do, its pods choose a balloon by annotation.
    """
    if not doc:
        return False
    labels = (doc.get("metadata") or {}).get("labels") or {}
    if labels.get(TOOLKIT_NRI_LABEL[0]) != TOOLKIT_NRI_LABEL[1]:
        return False
    types = (doc.get("spec") or {}).get("balloonTypes") or []
    return not any(e.get("key") == "name"
                   for t in types for e in (t.get("matchExpressions") or []))


def _node_policies(nodes: List[str]) -> Dict[str, Optional[dict]]:
    """``{node: its node.<node> BalloonsPolicy}``; None where absent or unreadable."""
    _, custom = _apis()
    out: Dict[str, Optional[dict]] = {}
    for node in nodes:
        out[node] = None
        if custom is None:
            continue
        try:
            out[node] = custom.get_namespaced_custom_object(
                group=_BALLOONS_GROUP, version=_BALLOONS_VERSION, namespace=_KUBE_SYSTEM,
                plural=_BALLOONS_PLURAL, name=f"node.{node}",
            )
        except Exception:  # noqa: BLE001 — 404, RBAC, transport
            logger.debug("BalloonsPolicy node.%s unreadable", node, exc_info=True)
    return out


def _toolkit_reserved_pool(source: str, policies: Dict[str, Optional[dict]]) -> Dict[str, Any]:
    """The basis of a run whose node policies are the toolkit's: no width, and why.

    The policy's ``reservedResources.cpu`` is the set the reserved balloon may draw on, not
    the pool's width: the NRI agent sizes that balloon to its load, so on one Toolkit
    Manager node the policy named 192 CPUs while the task pods, LiteLLM and the platform's
    other unannotated pods shared 13 to 15 of them, changing during the run. That set is
    recorded as ``policy_reserved_cpus``; the CPUs a task pod could actually use are each
    provision's ``cpus_allowed_list``, read inside the pod (``live_cpus``).
    """
    def facts(doc: Optional[dict]) -> Optional[Dict[str, Any]]:
        spec = (doc or {}).get("spec") or {}
        return {"policy_reserved_cpus": (spec.get("reservedResources") or {}).get("cpu"),
                "reserved_pool_namespaces": spec.get("reservedPoolNamespaces")} if doc else None

    return {
        "basis": "toolkit_reserved_pool",
        "unit": "logical_cpus",
        "nri_owner": "toolkit",
        "nri_owner_source": source,
        "reason": ("the toolkit's nri_cpu_balloons role owns the node policies: the sandbox "
                   "pods have no balloon of their own and share its reserved pool with the "
                   "other pods that have no balloon annotation, so there is no width to "
                   "admit against"),
        "node_policies": {node: facts(doc) for node, doc in policies.items()},
        # Not the policy's set: the reserved balloon is narrower and resized as load changes.
        "live_cpus": "environment_provisions.payload.cpus_allowed_list, per provision",
    }


def sandbox_cpu_basis(nodes: List[str]) -> Tuple[Optional[int], Dict[str, Any]]:
    """``(logical CPUs per node, provenance)`` for the sandbox pods on *nodes*.

    :func:`balloon_capacity_cpus`, unless the toolkit owns the node policies: then
    ``(None, basis toolkit_reserved_pool)``. The toolkit's policies have no sandbox
    balloon, so the gate skips as it did when that read ``unavailable``; what changes is
    that the run records the CPUs it really ran on, a reserved pool shared with the
    platform's pods.

    Owned by the toolkit means the contract says so (:func:`nri_owner`), or, with the
    key unset, every one of *nodes* has a ``node.<name>`` the toolkit wrote
    (:func:`is_toolkit_nri_policy`). That detection runs only where there is no sandbox
    balloon to read, so a cluster that has one reads exactly as before.
    """
    owner = nri_owner()
    if owner == "toolkit":
        return (None, _toolkit_reserved_pool("contract", _node_policies(nodes)))
    per_node, basis = balloon_capacity_cpus()
    if owner or per_node is not None or basis.get("basis") != "unavailable" or not nodes:
        return (per_node, basis)
    policies = _node_policies(nodes)
    if all(is_toolkit_nri_policy(doc) for doc in policies.values()):
        return (None, _toolkit_reserved_pool("detected", policies))
    return (per_node, basis)


def list_sandboxes(prefix: str, label_selector: str = "") -> List[str]:
    """Sandbox names in the namespace starting with *prefix*.

    **Raises** when the query cannot run, rather than returning ``[]``: the caller
    uses this as a cleanup barrier, and an empty list on a failed query would read as
    "nothing to clean".

    *label_selector* pushes the filter to the **apiserver** instead of pulling
    the whole namespace and filtering in Python. Measured on this cluster: the
    unfiltered form fetches **211 objects / 925,517 bytes in ~32 ms** and the caller
    then discards nearly all of it — twice per task, inside a lock. That cost scales
    with everything *else* running in the namespace, which is why it is the one
    superlinear term in the concurrency path. With a selector the apiserver returns
    only this run's objects.

    When *label_selector* is given, *prefix* is still applied to the result. Both
    filters are cheap then, and keeping the prefix check means a selector that is
    somehow too broad cannot widen what a caller deletes.
    """
    _, custom = _apis()
    if custom is None:
        raise RuntimeError(
            "cannot list Sandboxes: no Kubernetes client (neither an in-cluster "
            "ServiceAccount nor a kubeconfig)"
        )
    kwargs = {}
    if label_selector:
        kwargs["label_selector"] = label_selector
    try:
        doc = custom.list_namespaced_custom_object(
            group=_CORE_GROUP, version=_SANDBOX_VERSION, namespace=NAMESPACE,
            plural="sandboxes", **kwargs,
        )
    except Exception as exc:  # noqa: BLE001
        _raise_if_not_served(custom, _CORE_GROUP, "sandboxes", exc)
        raise RuntimeError(f"could not list Sandboxes in {NAMESPACE}: {exc}") from exc
    return [name for i in doc.get("items", [])
            if (name := i.get("metadata", {}).get("name", "")).startswith(prefix)]


def delete_sandbox(name: str) -> bool:
    """Delete one Sandbox; ``True`` if it is gone (a 404 for the object counts as
    gone, one for the API raises :class:`SandboxApiUnavailable`)."""
    _, custom = _apis()
    if custom is None:
        return False
    try:
        custom.delete_namespaced_custom_object(
            group=_CORE_GROUP, version=_SANDBOX_VERSION, namespace=NAMESPACE,
            plural="sandboxes", name=name,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        _raise_if_not_served(custom, _CORE_GROUP, "sandboxes", exc)
        if getattr(exc, "status", None) == 404:
            return True
        logger.debug("delete sandbox %s failed", name, exc_info=True)
        return False


def list_claims(label_selector: str) -> List[str]:
    """SandboxClaim names matching *label_selector*. **Raises** if it cannot ask.

    The pool-mode counterpart of :func:`list_sandboxes`. A pool run never creates a
    Sandbox — it claims one the SandboxWarmPool already owns — so what a pool run
    can leak is its *claim*, and a barrier that lists only Sandboxes reports a
    leaked claim as zero. Selector-only, never a namespace-wide scan: claims are
    stamped with the run's labels when they are created.
    """
    _, custom = _apis()
    if custom is None:
        raise RuntimeError(
            "cannot list SandboxClaims: no Kubernetes client (neither an in-cluster "
            "ServiceAccount nor a kubeconfig)"
        )
    try:
        doc = custom.list_namespaced_custom_object(
            group=_EXT_GROUP, version=_SANDBOX_VERSION, namespace=NAMESPACE,
            plural="sandboxclaims", label_selector=label_selector,
        )
    except Exception as exc:  # noqa: BLE001
        _raise_if_not_served(custom, _EXT_GROUP, "sandboxclaims", exc)
        raise RuntimeError(
            f"could not list SandboxClaims in {NAMESPACE}: {exc}") from exc
    return [name for i in doc.get("items", [])
            if (name := i.get("metadata", {}).get("name", ""))]


def delete_claim(name: str) -> bool:
    """Delete one SandboxClaim, returning its pod to the pool; a 404 for the object
    counts as gone, one for the API raises :class:`SandboxApiUnavailable`."""
    _, custom = _apis()
    if custom is None:
        return False
    try:
        custom.delete_namespaced_custom_object(
            group=_EXT_GROUP, version=_SANDBOX_VERSION, namespace=NAMESPACE,
            plural="sandboxclaims", name=name,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        _raise_if_not_served(custom, _EXT_GROUP, "sandboxclaims", exc)
        if getattr(exc, "status", None) == 404:
            return True
        logger.debug("delete claim %s failed", name, exc_info=True)
        return False
