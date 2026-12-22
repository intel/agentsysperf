#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Load a cluster profile, refuse an inconsistent one, and render what apply.sh applies.

    profile.py env       PROFILE              shell assignments for apply.sh to eval
    profile.py router    PROFILE              the live router Deployment and container, for apply.sh to eval
    profile.py balloons  PROFILE [ROUTER_CONTAINER]  the node.<name> BalloonsPolicy CRs (a v1 List)
    profile.py nri-owner PROFILE [OWNER]      who owns those CRs here: shell assignments
    profile.py warm-pool PROFILE              the pinned SandboxTemplate + SandboxWarmPool
    profile.py contract  PROFILE  LIVE_SEL [LIVE_URL [LIVE_VERSION]]  the contract keys it owns, as a data patch
    profile.py observer  PROFILE  IMAGE       the role observers (a DaemonSet per profile node)

Everything is rendered to stdout; nothing is written next to the profile, so a
generated file can never drift from the profile it came from.

WHY BALLOONS ARE RENDERED FROM THE LIVE ``default`` POLICY
----------------------------------------------------------
A BalloonsPolicy spec carries cluster-wide settings that have nothing to do with role
separation — RDT partitions, instrumentation endpoints, log config, ``pinCPU``,
``turboDomain``. Those belong to whatever the toolkit's ``nri_cpu_balloons`` role put in
the ``default`` CR, and they differ between clusters. So the per-node CRs inherit the
live ``default`` spec and override only ``balloonTypes`` and ``reservedResources``.

The toolkit cannot express this itself: its balloon types are the stdout of
``files/gen-balloon-types.py``, which emits NUMA/thread-pool shapes selected by POD
ANNOTATION, with no notion of a container-name match, of ``minCPUs == maxCPUs``, or of
a node role. It also writes ``node.<name>`` CRs — the same names — and will overwrite
these (deploy/cluster/README.md §3).

WHO OWNS THE ``node.<name>`` CRs
--------------------------------
On some clusters the toolkit's policies are the point: it sizes them for its model
pods, and replacing them would take those balloons away until its next run puts them
back over these. ``nri-owner`` says whether apply.sh may write here: the contract's
``AGENTSYSPERF_NRI_OWNER`` (``agentsysperf`` or ``toolkit``) when it is set; unset, the
profile's, unless a profile node already has a CR the toolkit wrote (its role's label,
no balloon matching a container name), which is then not overwritten until the key
says whose it is.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import re
import shlex
import subprocess
import sys

import yaml

LABEL = "agentsysperf.intel.com/{role}"
ROLES = ("platform", "sandbox", "driver", "router")
# agent-sandbox's router Deployment -> its container, by release: v0.5.x's Python router
# is sandbox-router-deployment/router, v1.x's Go router names both sandbox-router.
ROUTERS = {"sandbox-router-deployment": "router", "sandbox-router": "sandbox-router"}
# The containers each role's balloon may match. These are what the workloads call their
# containers, not names chosen here: deploy/chart/templates/job.yaml ("driver"), the
# agent-sandbox SandboxTemplate ("runtime"), the router Deployment (either of ROUTERS:
# a profile may name either, and the balloon is rendered for the one the cluster runs).
ROLE_CONTAINERS = {"sandbox": ("runtime",), "driver": ("driver",),
                   "router": tuple(ROUTERS.values())}
NAMESPACE_NRI = "kube-system"
NAMESPACE_SANDBOX = "agent-sandbox-system"
SANDBOX_IMAGE = "registry.k8s.io/agent-sandbox/python-runtime-sandbox:v0.5.0"
# The cluster contract version this script writes: src/agentsysperf/cluster_config.py
# CONTRACT_VERSION, which a test holds this to (it cannot be imported: python3 -I, no
# package). `contract` adds it to a contract that has none and leaves a version-1 one
# as it is.
CONTRACT_VERSION = 1
CONTRACT_VERSION_KEY = "AGENTSYSPERF_CONTRACT_VERSION"
# The warm pool's pod labels, the same as image-mode task pods get (TASK_POD_LABELS in
# src/agentsysperf/benchmarks/environments/sandbox.py, which this script cannot import):
# out of an Istio ambient mesh, and selected by the driver chart's sandboxEgress policy.
# Inert on a cluster with neither.
POD_LABELS = {"istio.io/dataplane-mode": "none", "app.kubernetes.io/managed-by": "agentsysperf"}
# Who may write the node.<name> CRs: the contract key, its values, and the label the
# toolkit's nri_cpu_balloons role puts on the CRs it writes. The driver reads the same key
# for the CPU basis it records (src/agentsysperf/benchmarks/environments/pool.py).
NRI_OWNER_KEY = "AGENTSYSPERF_NRI_OWNER"
NRI_OWNERS = ("agentsysperf", "toolkit")
TOOLKIT_NRI_LABEL = ("app.kubernetes.io/managed-by", "nri_cpu_balloons-role")


class ProfileError(ValueError):
    pass


def load(path: str) -> dict:
    """The profile, after the checks that would otherwise surface as a bad measurement."""
    raw = pathlib.Path(path).read_bytes()
    p = yaml.safe_load(raw)
    p["_sha"] = hashlib.sha256(raw).hexdigest()[:16]
    p["_path"] = pathlib.Path(path).resolve()
    nodes = p["nodes"]

    for node, roles in nodes.items():
        unknown = set(roles) - set(ROLES)
        if unknown:
            raise ProfileError(f"{node}: unknown role(s) {sorted(unknown)}; known: {ROLES}")
    by_role = {r: [n for n, rs in nodes.items() if r in rs] for r in ROLES}
    if len(by_role["driver"]) != 1:
        raise ProfileError(f"exactly one driver node is required, found {by_role['driver']}")
    for role in ("sandbox", "router"):
        if not by_role[role]:
            raise ProfileError(f"no node plays {role}")

    # The trap this whole directory exists to close: a role whose container matches no
    # balloon on its node silently lands in `reserved`, sized from its request.
    for role, containers in ROLE_CONTAINERS.items():
        for node in by_role[role]:
            types = p["balloons"].get(node, {}).get("types", [])
            if not any(t["container"] in containers for t in types):
                raise ProfileError(
                    f"{node} plays {role} but has no balloon matching container "
                    f"{' or '.join(map(repr, containers))}; it would land in `reserved` and "
                    f"be sized from its CPU request (4 CPUs, for the driver at the chart default)")

    for node in p.get("max_pods", {}):
        if node not in nodes:
            raise ProfileError(f"max_pods names {node}, which is not a profile node")
    pool = p["sandbox_pool"]
    if pool["node"] not in by_role["sandbox"]:
        raise ProfileError(f"sandbox_pool.node {pool['node']} is not a sandbox node "
                           f"{by_role['sandbox']}; the admission gate would read the "
                           f"capacity of a node the tasks never run on")
    p["_by_role"] = by_role
    return p


def cmd_env(p: dict) -> None:
    by_role = p["_by_role"]
    store = p["store"]
    out = {
        "PROFILE_CLUSTER": p["cluster"],
        "PROFILE_SHA": p["_sha"],
        "NODES": " ".join(p["nodes"]),
        "PLATFORM_NODES": " ".join(by_role["platform"]),
        "SANDBOX_NODES": " ".join(by_role["sandbox"]),
        "DRIVER_NODE": by_role["driver"][0],
        "ROUTER_NODES": " ".join(by_role["router"]),
        "ROUTER_REPLICAS": str(p["router"]["replicas"]),
        "POOL_NAME": p["sandbox_pool"]["name"],
        "POOL_NODE": p["sandbox_pool"]["node"],
        "POOL_REPLICAS": str(p["sandbox_pool"]["replicas"]),
        "STORE_MAX_CONNECTIONS": str(store["max_connections"]),
        "STORE_SHARED_BUFFERS": str(store["shared_buffers"]),
        "STORE_CPU_REQUEST": str(store["cpu"]["request"]),
        "STORE_CPU_LIMIT": str(store["cpu"]["limit"]),
        "STORE_MEM_REQUEST": str(store["memory"]["request"]),
        "STORE_MEM_LIMIT": str(store["memory"]["limit"]),
        "DASHBOARD_BASE_URL_PATH": str(p["dashboard"]["base_url_path"]),
    }
    for node, roles in p["nodes"].items():
        out[f"ROLES_{node.upper().replace('-', '_')}"] = " ".join(roles)
    for node, n in p.get("max_pods", {}).items():
        out[f"MAX_PODS_{node.upper().replace('-', '_')}"] = str(n)
    for k, v in out.items():
        print(f"{k}={shlex.quote(v)}")


def _kubectl_json(*args: str) -> dict:
    out = subprocess.run(["kubectl", *args, "-o", "json"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def live_router() -> tuple[str, str]:
    """``(Deployment, container)`` of the router this cluster runs, read off the cluster.

    Exactly one of ROUTERS must exist. Neither is a router this script cannot place or
    attribute; both is two routers (an upgrade that left the old one), where patching
    either one would measure a topology nobody chose. The container is checked in the
    Deployment rather than assumed from its name.
    """
    try:
        items = _kubectl_json("-n", NAMESPACE_SANDBOX, "get", "deployments")["items"]
    except subprocess.CalledProcessError as exc:
        raise ProfileError(f"cannot list Deployments in {NAMESPACE_SANDBOX}: "
                           f"{(exc.stderr or '').strip() or exc}") from exc
    deploys = {d["metadata"]["name"]: d for d in items}
    found = [name for name in ROUTERS if name in deploys]
    if not found:
        raise ProfileError(f"no sandbox router in {NAMESPACE_SANDBOX}: neither Deployment "
                           f"{' nor '.join(ROUTERS)} exists (agent-sandbox v0.5.x / v1.x)")
    if len(found) > 1:
        raise ProfileError(f"two sandbox routers in {NAMESPACE_SANDBOX}: Deployments "
                           f"{' and '.join(found)} both exist; delete the one "
                           f"sandbox-router-svc does not select, then re-run")
    name, want = found[0], ROUTERS[found[0]]
    have = [c["name"] for c in deploys[name]["spec"]["template"]["spec"]["containers"]]
    if want not in have:
        raise ProfileError(f"Deployment {name} has container(s) {have}, not {want!r}: "
                           f"not an agent-sandbox router this script knows")
    return name, want


def cmd_router(p: dict) -> None:
    """``ROUTER_DEPLOY``, ``ROUTER_CONTAINER`` and ``ROUTER_PROBLEM`` for apply.sh to eval.

    A missing or ambiguous router is printed as ``ROUTER_PROBLEM``, not raised, so that
    ``apply.sh --verify`` can report it as drift and go on to the other steps.
    """
    try:
        deploy, container, problem = *live_router(), ""
    except ProfileError as exc:
        deploy, container, problem = "", "", str(exc)
    for k, v in (("ROUTER_DEPLOY", deploy), ("ROUTER_CONTAINER", container),
                 ("ROUTER_PROBLEM", problem)):
        print(f"{k}={shlex.quote(v)}")


def _balloon_type(t: dict) -> dict:
    """One balloonType matching a container NAME.

    ``minCPUs == maxCPUs`` (when ``max_cpus`` is omitted) fixes the cpuset width, which is
    what makes a measurement comparable between runs. ``one_balloon`` (the default) sets
    ``minBalloons``/``maxBalloons`` to 1: every container of that name shares ONE cpuset,
    pre-created even before one runs. ``one_balloon: false`` leaves balloons on demand,
    one per pod — right for a workload that is not ours to reshape.
    """
    bt = {
        "name": t["name"],
        "allocatorPriority": "high",
        "matchExpressions": [{"key": "name", "operator": "In", "values": [t["container"]]}],
        "minCPUs": t["cpus"],
        "maxCPUs": t.get("max_cpus", t["cpus"]),
        "preferIsolCpus": False,
        "preferNewBalloons": False,
        "preferSpreadOnPhysicalCores": False,
    }
    if t.get("one_balloon", True):
        bt["minBalloons"] = 1
        bt["maxBalloons"] = 1
    return bt


def _cpuset_size(text: str) -> int:
    """CPUs in a cpuset list such as ``96-191,288-383``."""
    n = 0
    for part in str(text).split(","):
        lo, _, hi = part.strip().partition("-")
        n += (int(hi) - int(lo) + 1) if hi else 1
    return n


# The catch-all. Must come LAST: balloon types are matched in order and this one
# matches every namespace.
RESERVED = {"name": "reserved", "allocatorPriority": "high",
            "namespaces": ["*"], "preferIsolCpus": False}


def cmd_balloons(p: dict, router_container: str = "") -> None:
    """The per-node BalloonsPolicies. A router balloon matches *router_container* (the
    router the cluster runs, from ``profile.py router``) whichever router name the
    profile wrote; without it, the profile's own name."""
    if router_container and router_container not in ROLE_CONTAINERS["router"]:
        raise ProfileError(f"router container {router_container!r} is not one of "
                           f"{list(ROLE_CONTAINERS['router'])}")
    base = _kubectl_json("-n", NAMESPACE_NRI, "get", "balloonspolicy", "default")["spec"]
    allocatable = {n["metadata"]["name"]: n["status"]["allocatable"]["cpu"]
                   for n in _kubectl_json("get", "nodes")["items"]}
    items = []
    for node, b in p["balloons"].items():
        types = [_balloon_type({**t, "container": router_container}
                               if router_container and t["container"] in ROLE_CONTAINERS["router"]
                               else t)
                 for t in b["types"]]
        width = sum(t["maxCPUs"] for t in types) + b["reserved"]
        if b.get("reserved_cpuset") and _cpuset_size(b["reserved_cpuset"]) != b["reserved"]:
            raise ProfileError(f"{node}: reserved_cpuset {b['reserved_cpuset']!r} has "
                               f"{_cpuset_size(b['reserved_cpuset'])} CPUs, reserved says "
                               f"{b['reserved']}")
        cpus = allocatable.get(node, "0")
        whole = int(cpus[:-1]) // 1000 if cpus.endswith("m") else int(cpus)
        # Allocatable is a little under the CPU count (383400m on a 384-CPU node); the
        # balloons partition CPUs, so compare against the rounded-up count.
        if width > whole + 1:
            raise ProfileError(f"{node}: balloons + reserved = {width} CPUs, more than "
                               f"its {cpus} allocatable")
        spec = copy.deepcopy(base)
        spec["balloonTypes"] = types + [copy.deepcopy(RESERVED)]
        # Count form by default — the allocator places it with allocatorTopologyBalancing,
        # SMT-paired and NUMA-spread. `reserved_cpuset` pins it instead: the one lever
        # that confines the OTHER balloons, since they get what reserved did not take
        # (e.g. reserved parked on socket 1 so the sandboxes get socket 0).
        if b.get("reserved_cpuset"):
            spec["reservedResources"] = {"cpu": f"cpuset:{b['reserved_cpuset']}"}
        else:
            spec["reservedResources"] = {"cpu": str(b["reserved"])}
        items.append({"apiVersion": "config.nri/v1alpha1", "kind": "BalloonsPolicy",
                      "metadata": {"name": f"node.{node}", "namespace": NAMESPACE_NRI},
                      "spec": spec})
    print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}, indent=2))


def is_toolkit_policy(doc: dict) -> bool:
    """A CR the toolkit wrote and no profile has reshaped since: the toolkit's label, and
    no balloon matching a container by name (every profile balloon does, _balloon_type).
    The label alone is not enough: applying a profile's CR over the toolkit's can keep it."""
    labels = (doc.get("metadata") or {}).get("labels") or {}
    if labels.get(TOOLKIT_NRI_LABEL[0]) != TOOLKIT_NRI_LABEL[1]:
        return False
    types = (doc.get("spec") or {}).get("balloonTypes") or []
    return not any(e.get("key") == "name" for t in types for e in (t.get("matchExpressions") or []))


def nri_owner(p: dict, contract_value: str, live: dict) -> tuple[str, str]:
    """``(owner, why)``: ``agentsysperf`` (write the profile's CRs), ``toolkit`` (leave the
    toolkit's) or ``conflict`` (the key is unset and a profile node has a toolkit CR).

    *live* maps CR name to the CR, as kubectl lists them. A value of the key that is
    neither owner is refused rather than read as unset."""
    value = (contract_value or "").strip().lower()
    if value:
        if value not in NRI_OWNERS:
            raise ProfileError(f"{NRI_OWNER_KEY}={contract_value!r} in asp-cluster-env: "
                               f"expected {' or '.join(NRI_OWNERS)}, or no value")
        return value, f"{NRI_OWNER_KEY}={value}"
    theirs = sorted(name for name in (f"node.{n}" for n in p["balloons"])
                    if name in live and is_toolkit_policy(live[name]))
    if theirs:
        return "conflict", (f"{', '.join(theirs)} {'is' if len(theirs) == 1 else 'are'} the "
                            f"toolkit's ({TOOLKIT_NRI_LABEL[0]}={TOOLKIT_NRI_LABEL[1]}, no "
                            f"balloon matching a container name) and {NRI_OWNER_KEY} is unset")
    return "agentsysperf", f"{NRI_OWNER_KEY} unset, and no profile node has a toolkit policy"


def cmd_nri_owner(p: dict, contract_value: str) -> None:
    try:
        items = _kubectl_json("-n", NAMESPACE_NRI, "get", "balloonspolicies")["items"]
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError):
        items = []  # no NRI to read: `balloons` then fails as it always has
    owner, why = nri_owner(p, contract_value, {i["metadata"]["name"]: i for i in items})
    print(f"NRI_OWNER={shlex.quote(owner)}")
    print(f"NRI_WHY={shlex.quote(why)}")


def cmd_warm_pool(p: dict) -> None:
    """A warm pool pinned to the sandbox node, as the admission gate's basis.

    The toolkit creates one pool, ``python-pool``, with no nodeSelector, so its pods land
    anywhere — including on the node being measured. The container is named ``runtime``
    so its pods are accounted to the sandbox balloon, not to whatever else is on the node.
    Its pods carry the image-mode task pods' labels (``POD_LABELS``).
    """
    pool = p["sandbox_pool"]
    template = f"python-sandbox-template-{pool['node']}"
    docs = [
        {"apiVersion": "extensions.agents.x-k8s.io/v1beta1", "kind": "SandboxTemplate",
         "metadata": {"name": template, "namespace": NAMESPACE_SANDBOX},
         "spec": {
             "envVarsInjectionPolicy": "Disallowed",
             "networkPolicyManagement": "Managed",
             "service": True,
             "volumeClaimTemplatesPolicy": "Disallowed",
             "podTemplate": {"metadata": {"labels": dict(POD_LABELS)}, "spec": {
                 # No API token in a task pod (the runtime never calls the API), as in
                 # the toolkit's own pool.
                 "automountServiceAccountToken": False,
                 "enableServiceLinks": False,
                 "securityContext": {"seccompProfile": {"type": "RuntimeDefault"}},
                 "nodeSelector": {"kubernetes.io/hostname": pool["node"]},
                 "containers": [{
                     "name": "runtime",
                     "image": SANDBOX_IMAGE,
                     "imagePullPolicy": "IfNotPresent",
                     "ports": [{"containerPort": 8888, "name": "api", "protocol": "TCP"}],
                     "resources": {"limits": {"cpu": "1000m", "memory": "1Gi"},
                                   "requests": {"cpu": "250m", "memory": "256Mi"}},
                     "securityContext": {"allowPrivilegeEscalation": False,
                                         "capabilities": {"drop": ["ALL"]},
                                         "runAsNonRoot": True, "runAsUser": 1000},
                 }]}}}},
        {"apiVersion": "extensions.agents.x-k8s.io/v1beta1", "kind": "SandboxWarmPool",
         "metadata": {"name": pool["name"], "namespace": NAMESPACE_SANDBOX},
         "spec": {"replicas": pool["replicas"], "sandboxTemplateRef": {"name": template}}},
    ]
    print(json.dumps({"apiVersion": "v1", "kind": "List", "items": docs}, indent=2))


def cmd_contract(p: dict, live_selector: str, live_dashboard_url: str = "",
                 live_version: str = "") -> None:
    """The contract keys this profile owns, as the ConfigMap's ``data`` patch.

    AGENTSYSPERF_CONTRACT_VERSION: written when the live contract has none (absent reads
    as 1, so this changes nothing a reader does); a 1.x one is kept, and a contract of
    another major is refused rather than patched, since its keys may not mean what these
    are written to mean.

    AGENTSYSPERF_NODE_SELECTOR: the live one (it carries the images label) plus the
    driver pin. AGENTSYSPERF_SANDBOX_NODES / _POOL: where task pods
    go and which pool the gate reads, read by the driver chart at install. All JSON or
    plain strings, because the chart parses them with fromJson / fromJsonArray — a YAML
    mapping renders as `nodeSelector: Error`. AGENTSYSPERF_DASHBOARD_URL: the live host,
    with the profile's path (an empty one serves the dashboard at the host root).
    """
    version = str(live_version or "").strip()
    if version and (not re.fullmatch(r"\d+(\.\d+)?", version)
                    or int(version.split(".", 1)[0]) != CONTRACT_VERSION):
        raise ProfileError(
            f"asp-cluster-env declares contract version {version!r} ({CONTRACT_VERSION_KEY}), "
            f"and apply.sh writes contract version {CONTRACT_VERSION}: it will not patch a "
            f"contract it cannot read. Use the agentsysperf release that writes that version")
    sel = json.loads(live_selector or "{}")
    sel = {k: v for k, v in sel.items() if not k.startswith("asp.intel.com/")}
    sel[LABEL.format(role="driver")] = "true"
    print(json.dumps({
        **({} if version else {CONTRACT_VERSION_KEY: str(CONTRACT_VERSION)}),
        "AGENTSYSPERF_NODE_SELECTOR": json.dumps(sel, sort_keys=True),
        "AGENTSYSPERF_SANDBOX_NODES": json.dumps(p["_by_role"]["sandbox"]),
        "AGENTSYSPERF_SANDBOX_POOL": p["sandbox_pool"]["name"],
        # Which profile the cluster was shaped by: every run records this (run_driver
        # _provenance), so a stored number names the topology it was taken under.
        "AGENTSYSPERF_PROFILE": _profile_identity(p),
        **({"AGENTSYSPERF_DASHBOARD_URL": _with_path(live_dashboard_url, p["dashboard"]["base_url_path"])}
           if live_dashboard_url else {}),
    }))


def _profile_identity(p: dict) -> str:
    """``"<cluster> sha=<content sha> commit=<rev>"``; ``commit=uncommitted`` when the file
    has changes git does not know, ``commit=unknown`` outside a checkout."""
    path = p["_path"]
    try:
        rev = subprocess.run(["git", "-C", str(path.parent), "log", "-1", "--format=%h", "--", path.name],
                             capture_output=True, text=True, check=True).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "-C", str(path.parent), "status", "--porcelain", "--", path.name],
                               capture_output=True, text=True, check=True).stdout.strip()
        commit = "uncommitted" if dirty or rev == "unknown" else rev
    except (subprocess.CalledProcessError, OSError):
        commit = "unknown"
    return f"{p['cluster']} sha={p['_sha']} commit={commit}"


def _with_path(url: str, base_url_path: str) -> str:
    """``url``'s scheme and host, with the dashboard's path (``/`` when empty)."""
    from urllib.parse import urlsplit, urlunsplit
    parts = urlsplit(url)
    path = f"/{base_url_path.strip('/')}/" if base_url_path.strip("/") else "/"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def cmd_observer(p: dict, image: str) -> None:
    """The role observers: one per profile node, reading its pods' cgroups read-only.

    src/agentsysperf/streams/role_load.py is the code; this is where it runs. Measurement
    infrastructure, so it is part of the cluster's profile rather than of any one run.
    The container is named ``observer``, which matches no balloon: it lands in
    ``reserved``, never inside a role it measures. It runs as nobody with a read-only
    root filesystem — the cgroup files it reads are world-readable — and a scratch
    ``/tmp``: importing agentsysperf asks for a writable temp directory, and without one
    the observer exits before it serves. No seccomp profile: the runtime's default denies
    ``perf_event_open`` to a process without CAP_PERFMON, and counting is its job.
    """
    ns, name = "agent-sysperf", "asp-role-observer"
    labels = {"app.kubernetes.io/name": name, "app.kubernetes.io/part-of": "agentsysperf"}
    # The node's own /proc, /sys and /usr, read-only, under /host: the Pre-flight probe
    # (tools on PATH, perf_event_paranoid, governor set, modules) is answered from these
    # by GET /facts. PerfSpect lives outside PATH, so the profile names its binary and
    # its directory is mounted at the same path under /host. Nothing writable, nothing
    # privileged: every file read is world-readable on the node.
    host_mounts = [("proc", "/proc"), ("sys", "/sys"), ("usr", "/usr")]
    perfspect = str((p.get("observer") or {}).get("perfspect") or "")
    if perfspect:
        host_mounts.append(("perfspect", str(pathlib.PurePosixPath(perfspect).parent)))
    env = [{"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}},
           {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
           {"name": "HOST_ROOT", "value": "/host"},
           # Hardware counters per cgroup (agentsysperf/pmu): how many sets one observer may
           # hold open at once. Each is 9 events on every CPU; the cap bounds the kernel's
           # per-context-switch work. 0 turns counting off.
           {"name": "PMU_MAX_SETS", "value": str((p.get("observer") or {}).get("pmu_max_sets", 4))}]
    if perfspect:
        env.append({"name": "PERFSPECT_PATH", "value": perfspect})
    docs = [
        {"apiVersion": "v1", "kind": "ServiceAccount",
         "metadata": {"name": name, "namespace": ns, "labels": labels}},
        # Read-only, and only pods: which pod on this node plays which role.
        {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "ClusterRole",
         "metadata": {"name": name, "labels": labels},
         "rules": [{"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list"]}]},
        {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "ClusterRoleBinding",
         "metadata": {"name": name, "labels": labels},
         "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "ClusterRole", "name": name},
         "subjects": [{"kind": "ServiceAccount", "name": name, "namespace": ns}]},
        # Headless: the driver resolves it to every ready observer and asks each one.
        {"apiVersion": "v1", "kind": "Service",
         "metadata": {"name": name, "namespace": ns, "labels": labels},
         "spec": {"clusterIP": "None", "selector": {"app.kubernetes.io/name": name},
                  "ports": [{"name": "http", "port": 9105, "targetPort": 9105}]}},
        {"apiVersion": "apps/v1", "kind": "DaemonSet",
         "metadata": {"name": name, "namespace": ns, "labels": labels},
         "spec": {"selector": {"matchLabels": {"app.kubernetes.io/name": name}},
                  "template": {"metadata": {"labels": labels}, "spec": {
                      "serviceAccountName": name,
                      "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
                          "nodeSelectorTerms": [{"matchExpressions": [{
                              "key": "kubernetes.io/hostname", "operator": "In",
                              "values": sorted(p["nodes"])}]}]}}},
                      "tolerations": [{"key": "node-role.kubernetes.io/control-plane",
                                       "operator": "Exists", "effect": "NoSchedule"}],
                      "securityContext": {"runAsUser": 65534, "runAsGroup": 65534,
                                          "runAsNonRoot": True},
                      "containers": [{
                          "name": "observer",
                          "image": image,
                          "imagePullPolicy": "IfNotPresent",
                          "command": ["python", "-m", "agentsysperf.streams.role_load"],
                          "env": env,
                          "ports": [{"name": "http", "containerPort": 9105}],
                          "readinessProbe": {"httpGet": {"path": "/healthz", "port": 9105},
                                             "periodSeconds": 10},
                          # No CPU limit: a throttled observer would under-read, silently.
                          "resources": {"requests": {"cpu": "50m", "memory": "64Mi"},
                                        "limits": {"memory": "256Mi"}},
                          "securityContext": {"allowPrivilegeEscalation": False,
                                              "readOnlyRootFilesystem": True,
                                              "capabilities": {"drop": ["ALL"]}},
                          # The pod's own emptyDir, not a host path.
                          "volumeMounts": [{"name": "tmp", "mountPath": "/tmp"},  # nosec B108
                                           {"name": "cgroup", "mountPath": "/host/sys/fs/cgroup",
                                            "readOnly": True}]
                                          + [{"name": n, "mountPath": "/host" + path, "readOnly": True}
                                             for n, path in host_mounts],
                      }],
                      "volumes": [{"name": "tmp", "emptyDir": {"sizeLimit": "16Mi"}},
                                  {"name": "cgroup",
                                   "hostPath": {"path": "/sys/fs/cgroup", "type": "Directory"}}]
                                 + [{"name": n, "hostPath": {"path": path, "type": "Directory"}}
                                    for n, path in host_mounts],
                  }}}},
    ]
    print(json.dumps({"apiVersion": "v1", "kind": "List", "items": docs}, indent=2))


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("env", "router", "balloons", "nri-owner", "warm-pool",
                                         "contract", "observer"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        p = load(argv[2])
        if argv[1] == "env":
            cmd_env(p)
        elif argv[1] == "router":
            cmd_router(p)
        elif argv[1] == "balloons":
            cmd_balloons(p, argv[3] if len(argv) > 3 else "")
        elif argv[1] == "nri-owner":
            cmd_nri_owner(p, argv[3] if len(argv) > 3 else "")
        elif argv[1] == "warm-pool":
            cmd_warm_pool(p)
        elif argv[1] == "observer":
            if len(argv) < 4:
                raise ProfileError("observer needs the driver image (the contract's AGENTSYSPERF_DRIVER_IMAGE)")
            cmd_observer(p, argv[3])
        else:
            cmd_contract(p, argv[3] if len(argv) > 3 else "", argv[4] if len(argv) > 4 else "",
                         argv[5] if len(argv) > 5 else "")
    except ProfileError as exc:
        print(f"profile {argv[2]}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
