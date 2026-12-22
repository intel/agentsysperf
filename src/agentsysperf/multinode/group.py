#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Sweep-group persistence + cross-node aggregation.

A ``sweep_group`` is one multi-node experiment: N per-node sweeps that share a
``SweepSpec``. This module writes/reads that grouping (migration 0010) and runs
:class:`ScalingAnalyzer` once per node so their knees can be compared.

Why the group attaches to ``sweeps`` and not ``runs``: ``sweeps`` already owns a
node's density ladder (vcpu_basis, numa_policy, replay_fixture). Grouping at the
run level would restate that relationship one layer too low.

    sweep_groups 1─N sweeps 1─N sweep_points 1─1 runs
    (experiment)     (node)      (density cell)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from agentsysperf.multinode.node_identity import NodeIdentity, compare_nodes

logger = logging.getLogger(__name__)

SCENARIOS = ("s1_density", "s2_oversubscription", "s3_pipeline")


@dataclass
class SweepGroup:
    """One multi-node experiment."""

    group_id: str
    label: str = ""
    scenario: str = "s1_density"
    created_at: int = 0
    spec: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = int(time.time())
        if self.scenario not in SCENARIOS:
            # Loud, not fatal — an unknown scenario is a typo worth surfacing but
            # must not lose a completed sweep's data.
            logger.warning(
                "Unknown scenario %r (expected one of %s)", self.scenario, SCENARIOS
            )


def register_group(store: Any, group: SweepGroup) -> None:
    """Upsert the group row. Idempotent — safe to call from every node."""
    store.store_sweep_group(
        group_id=group.group_id,
        label=group.label,
        scenario=group.scenario,
        created_at=group.created_at,
        spec=group.spec,
    )


def register_node(
    store: Any,
    *,
    group_id: str,
    identity: NodeIdentity,
    sweep_id: Optional[str] = None,
) -> None:
    """Record one node's provenance in the group, and link its sweep.

    Fail-loud: provenance is the thing that makes the cross-node comparison
    defensible, so a write failure aborts rather than leaving a group whose
    nodes are unattributed.
    """
    store.store_sweep_group_node(
        group_id=group_id, row=identity.to_row(), sweep_id=sweep_id
    )


def query_group_nodes(store: Any, group_id: str) -> List[Dict[str, Any]]:
    """All node rows for a group, ordered by hostname."""
    return store.query_sweep_group_nodes(group_id)


def query_group_sweeps(store: Any, group_id: str) -> List[Dict[str, Any]]:
    """All sweeps belonging to a group, with their host attribution."""
    return store.query_sweep_groups(group_id)


def aggregate_group(store: Any, group_id: str) -> Dict[str, Any]:
    """Run ScalingAnalyzer per node and assemble the cross-node comparison.

    Returns the payload behind Deliverable 1 (cross-node knee table): one entry
    per node with its knee density, bottleneck verdict, and the series needed for
    an overlaid throughput curve, plus a comparability report.

    Each node is analyzed with **its own** ``logical_cpus`` — the
    oversubscription ratio is per-node, so using a single global value would
    misclassify every node but one.
    """
    from agentsysperf.analyzers.scaling import ScalingAnalyzer

    nodes = query_group_nodes(store, group_id)
    sweeps = query_group_sweeps(store, group_id)
    analyzer = ScalingAnalyzer()

    by_host = {n["host_id"]: n for n in nodes}
    per_node: List[Dict[str, Any]] = []

    for sw in sweeps:
        host = sw.get("host_id") or "unknown"
        node = by_host.get(host, {})
        logical = int(node.get("logical_cpus") or 0)
        points = store.query_sweep_points(sw["sweep_id"])
        if not points:
            per_node.append({
                "host_id": host,
                "sweep_id": sw["sweep_id"],
                "error": "no sweep_points recorded",
            })
            continue

        result = analyzer.analyze_sweep(points, logical_cpus=logical)
        evidence = (result.evidence or {}) if result else {}
        knee = evidence.get("knee") or {}
        verdict = result.verdict if result else None
        per_node.append({
            "host_id": host,
            "sweep_id": sw["sweep_id"],
            "cpu_model": node.get("cpu_model"),
            "physical_cores": node.get("physical_cores"),
            "logical_cpus": logical,
            "numa_nodes": node.get("numa_nodes"),
            "vcpu_basis": sw.get("vcpu_basis"),
            "vcpu_basis_kind": sw.get("vcpu_basis_kind"),
            "numa_policy": sw.get("numa_policy"),
            "verdict": verdict,
            "confidence": result.confidence if result else None,
            # The verdict string encodes the bottleneck after the final ':'
            # (e.g. "saturation_knee@density=1.5:cpu_bound").
            "bottleneck": (verdict.rsplit(":", 1)[-1] if verdict and ":" in verdict else None),
            "knee_density": knee.get("density"),
            "knee_concurrency": knee.get("concurrency"),
            "throughput_at_knee": knee.get("throughput_at_knee"),
            # Throughput per vCPU — the efficiency metric that makes
            # different-core-count SKUs comparable (Deliverable 1's last column).
            "efficiency_at_knee": knee.get("efficiency_at_knee"),
            "p95_corroborated": knee.get("p95_corroborated"),
            "curve": evidence.get("curve", []),
            "n_points": len(points),
        })

    # Comparability: rebuild NodeIdentity-shaped objects from stored rows.
    identities = [
        NodeIdentity(
            host_id=n["host_id"],
            captured_at=n.get("captured_at") or 0,
            cpu_model=n.get("cpu_model"),
            physical_cores=n.get("physical_cores") or 0,
            logical_cpus=n.get("logical_cpus") or 0,
            numa_nodes=n.get("numa_nodes") or 0,
            mem_total_mb=n.get("mem_total_mb"),
            kernel=n.get("kernel"),
            microcode=n.get("microcode"),
            governor=n.get("governor"),
            thp=n.get("thp"),
        )
        for n in nodes
    ]
    comparability = compare_nodes(identities)

    knees = [p["knee_density"] for p in per_node if p.get("knee_density") is not None]
    spread: Dict[str, Any] = {"n_nodes_with_knee": len(knees)}
    if len(knees) >= 2:
        lo, hi = min(knees), max(knees)
        spread.update({
            "knee_density_min": lo,
            "knee_density_max": hi,
            "knee_density_spread": hi - lo,
            # The Primary Question 1 test: does density normalization hold?
            "density_normalization_holds": (hi - lo) <= 0.5 * max(hi, 1e-9),
        })

    return {
        "group_id": group_id,
        "n_nodes": len(nodes),
        "n_sweeps": len(sweeps),
        "per_node": per_node,
        "comparability": comparability,
        "knee_spread": spread,
    }


def compare_figure_payload(agg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Reshape :func:`aggregate_group` output for the compare figures.

    ``throughput_compare_figure`` / ``efficiency_compare_figure``
    (``dashboard/scaling_views.py``) each take ``[{"label", "points", ...}]`` and
    draw one line + knee marker per entry, so per-node overlay needs no new
    plotting code — but the shapes do NOT line up naively, and both mismatches
    fail SILENTLY (the figure renders with zero traces, which reads as "no data"
    rather than as a bug):

    1. ``analyze_sweep``'s ``evidence["curve"]`` names the throughput field
       ``throughput``, while ``_avg_by_density`` reads ``throughput_per_min``.
       Every point gets skipped. So remap the key here.
    2. ``efficiency_compare_figure`` divides by a per-entry ``vcpu_basis``;
       without it the basis falls back to 1 and the "per core" axis is wrong by
       a factor of the core count.
    """
    out: List[Dict[str, Any]] = []
    for p in agg.get("per_node", []):
        if p.get("error"):
            continue
        points = [
            # Preserve the original cell fields, then supply the key name the
            # figure helper expects.
            {**c, "throughput_per_min": c.get("throughput")}
            for c in p.get("curve", [])
        ]
        out.append({
            "label": p.get("host_id", "?"),
            "points": points,
            # Per-node basis: these SKUs have different core counts, which is
            # the entire reason the efficiency curve exists.
            "vcpu_basis": p.get("vcpu_basis") or p.get("physical_cores") or 1,
            "knee": ({"density": p["knee_density"]}
                     if p.get("knee_density") is not None else None),
        })
    return out


__all__ = [
    "SweepGroup",
    "SCENARIOS",
    "register_group",
    "register_node",
    "query_group_nodes",
    "query_group_sweeps",
    "aggregate_group",
    "compare_figure_payload",
]
