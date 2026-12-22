#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Cluster nodes and their facts from the Kubernetes API — for a dashboard in a pod.

The Cluster pages discover nodes with ``kubectl`` and read hardware facts by running
``remote_facts.PROBE_SH`` over ssh. A dashboard running *in* the cluster has neither, so
it saw one node: its own pod. This reads what the cluster itself states about each node
— ``status.capacity``, ``status.nodeInfo``, and the Node Feature Discovery labels the
toolkit installs (``feature.node.kubernetes.io/…``) — under the same fact keys the probe
uses, so the pages render it unchanged. What only a host probe can see (sockets,
physical cores, NUMA nodes, microcode, THP, ``perf_event_paranoid``) is left absent and
shows as "—"; nothing is inferred to fill it.

Needs ``get``/``list`` on ``nodes`` (the dashboard chart's node-reader ClusterRole).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_NFD = "feature.node.kubernetes.io/"
_CP_LABEL = "node-role.kubernetes.io/control-plane"
IMAGES_LABEL = "agentsysperf.intel.com/images"


def _quantity_mb(q: str) -> Optional[int]:
    """A Kubernetes memory quantity (``1584683616Ki``) in MB, or None."""
    units = {"Ki": 1024, "Mi": 1024 ** 2, "Gi": 1024 ** 3, "Ti": 1024 ** 4,
             "K": 1000, "M": 1000 ** 2, "G": 1000 ** 3, "T": 1000 ** 4}
    try:
        for suffix, factor in units.items():
            if q.endswith(suffix):
                return int(int(q[: -len(suffix)]) * factor / 1024 ** 2)
        return int(int(q) / 1024 ** 2)
    except (TypeError, ValueError):
        return None


def facts_from_node(node: Any) -> Dict[str, str]:
    """``remote_facts``-shaped facts from one V1Node. Absent means "not stated here"."""
    labels = node.metadata.labels or {}
    info = node.status.node_info
    cap = node.status.capacity or {}
    facts: Dict[str, str] = {
        "kernel": info.kernel_version,
        "os": info.os_image,
        "arch": info.architecture,
        "logical_cpus": str(cap.get("cpu", "")),
    }
    mem = _quantity_mb(cap.get("memory", ""))
    if mem is not None:
        facts["mem_total_mb"] = str(mem)
    vendor, family, model = (labels.get(_NFD + f"cpu-model.{k}") for k in ("vendor_id", "family", "id"))
    if vendor and family and model:
        # Numbers, not a marketing name: the cluster states family/model, and mapping
        # model ids to product names here would be an assumption on the page.
        facts["cpu_model"] = f"{vendor} family {family}, model {model}"
    governor = labels.get(_NFD + "cpu-pstate.scaling_governor")
    if governor:
        facts["governor"] = governor
    turbo = labels.get(_NFD + "cpu-pstate.turbo")
    if turbo:
        facts["turbo"] = "on" if turbo == "true" else "off"
    smt = labels.get(_NFD + "cpu-hardware_multithreading")
    if smt:
        facts["smt"] = "on" if smt == "true" else "off"
    return {k: v for k, v in facts.items() if v}


def _core_v1():
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    return client.CoreV1Api()


def list_nodes(core=None) -> List[Dict[str, Any]]:
    """Every node, as the Cluster pages' node dicts plus ``facts`` and placement fields.
    Empty if the API cannot be read (no ServiceAccount grant, no cluster)."""
    try:
        core = core or _core_v1()
        items = core.list_node().items
    except Exception:  # noqa: BLE001 — discovery must not break the page
        logger.debug("node list unavailable from the Kubernetes API", exc_info=True)
        return []
    out = []
    for n in sorted(items, key=lambda n: n.metadata.name):
        labels = n.metadata.labels or {}
        ip = next((a.address for a in (n.status.addresses or []) if a.type == "InternalIP"), "")
        out.append({
            "name": n.metadata.name,
            "ip": ip,
            # The label's presence is the role (its value is "" on kubeadm clusters).
            "role": "control-plane" if _CP_LABEL in labels else "worker",
            "kubelet": n.status.node_info.kubelet_version,
            "runtime": n.status.node_info.container_runtime_version,
            "facts": facts_from_node(n),
            "allocatable_pods": (n.status.allocatable or {}).get("pods", ""),
            "images": labels.get(IMAGES_LABEL, ""),
            "taints": [t.key for t in (n.spec.taints or [])],
        })
    return out


def task_container_cpus(store) -> Dict[str, Tuple[Any, str, str]]:
    """``{node: (cpus_allowed, cpus_allowed_list, run_id)}``: the CPU affinity the newest
    task container on each node had, as its provision recorded it — measured, per node,
    which neither the pod spec nor the node object shows (master1's containerd pins every
    container to 16 of 512 CPUs; NRI pools on the workers)."""
    latest = store.latest_provision_per_node("cpus_allowed")
    return {node: (row["payload"].get("cpus_allowed"), row["payload"].get("cpus_allowed_list", ""),
                   row["run_id"])
            for node, row in latest.items() if row["payload"].get("cpus_allowed")}


__all__ = ["IMAGES_LABEL", "facts_from_node", "list_nodes", "task_container_cpus"]
