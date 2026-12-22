#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Multinode ladders: one curve from several per-node run-streams ladders.

A multinode Kubernetes ladder comes in two shapes, and both reduce to rows keyed by
TOTAL slots N:

* **spread** -- one driver, pods round-robin over several nodes
  (``AGENTSYSPERF_STREAM_NODES``). Already one ladder; only the per-node split of
  the provisioning stages is new.
* **lockstep** -- one driver per node, stepped through the ladder together
  (``scripts/run-streams/multinode_lockstep.sh``, prefixes ``<base>_<node>``). Each
  driver's rung is its own ladder rung; the multinode point is their union: tasks
  summed, wall clock from the earliest start to the latest end of any task in the
  rung, total N = sum of per-node N.

Everything is derived from stored rows through the store API (``list_runs``,
``query_provisions`` and :func:`agentsysperf.streams.summary.ladder_rows`), so the
dashboard and the CLI read the same numbers.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from agentsysperf.streams.summary import ladder_rows

_RUNG_RE = re.compile(r"_n(\d+)_s\d+_")


def _runs_by_rung(store: Any, prefix: str) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in store.list_runs(limit=100_000):
        rid = str(r.get("run_id") or "")
        if not rid.startswith(prefix + "_n"):
            continue
        m = _RUNG_RE.search(rid[len(prefix):])
        if m:
            out[int(m.group(1))].append(r)
    return out


def _stage_by_node(store: Any, runs: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Mean image_ready / runtime_ready (+ runtime_ready lower bound) per node."""
    from agentsysperf.benchmarks.environments.sandbox import runtime_ready_lower_bound_s

    acc: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for p in store.query_provisions(r["run_id"]) or []:
            if p.get("outcome") != "ok" or not p.get("node"):
                continue
            node = str(p["node"])
            acc[node]["pods"].append(1.0)
            for s in p.get("stages") or []:
                if s.get("outcome") != "ok" or s.get("duration_us") is None:
                    continue
                d = s["duration_us"] / 1e6
                if s["name"] in ("image_ready", "runtime_ready"):
                    acc[node][s["name"]].append(d)
                if s["name"] == "runtime_ready":
                    acc[node]["runtime_ready_lo"].append(runtime_ready_lower_bound_s(
                        d, (p.get("payload") or {}).get("attempts"), s.get("resolution_us")))
    return {node: {"pods": int(sum(v["pods"])),
                   **{k: (sum(v[k]) / len(v[k]) if v[k] else None)
                      for k in ("image_ready", "runtime_ready", "runtime_ready_lo")}}
            for node, v in sorted(acc.items())}


def multinode_rows(store: Any, prefixes: Sequence[str]) -> List[Dict[str, Any]]:
    """Rows by total N for one variant: a single ladder, or lockstep per-node ladders.

    With several *prefixes* the k-th rung of each is combined into one point; the
    ladders must have the same rungs, or the step would not be lockstep -- refused.
    """
    per = {p: {r["rung"]: r for r in ladder_rows(store, p)} for p in prefixes}
    rung_sets = {p: sorted(rows) for p, rows in per.items()}
    if len({tuple(v) for v in rung_sets.values()}) > 1:
        raise ValueError(f"lockstep ladders have different rungs: {rung_sets}")
    runs = {p: _runs_by_rung(store, p) for p in prefixes}
    out = []
    for n in rung_sets[prefixes[0]]:
        rows = [per[p][n] for p in prefixes]
        rr = [r for p in prefixes for r in runs[p].get(n, [])]
        starts = [float(r["start_time"]) for r in rr if r.get("start_time")]
        ends = [float(r["end_time"]) for r in rr if r.get("end_time")]
        wall = (max(ends) - min(starts)) if starts and ends else None
        tasks = sum(r["tasks"] for r in rows)
        failed = sum(r["failed"] for r in rows)
        phases: Dict[str, Optional[float]] = {}
        # The harness's l1 spans, as the Backend comparison and the deck use them.
        for k in ("admit", "agent", "commit"):
            vals = [(r.get("span_phase_s") or {}).get(k) for r in rows]
            if all(v is not None for v in vals) and tasks:
                phases[k] = sum(v * r["tasks"] for v, r in zip(vals, rows)) / tasks
            else:
                phases[k] = None
        out.append({
            "total_n": n * len(prefixes) if len(prefixes) > 1 else n,
            "per_node_n": n if len(prefixes) > 1 else None,
            "tasks": tasks, "failed": failed, "passed": sum(r["passed"] for r in rows),
            "wall_s": wall,
            "executed_tasks_per_hour": ((tasks - failed) / wall * 3600) if wall else None,
            "phase_s": phases,
            "by_node": _stage_by_node(store, rr),
            "prefixes": list(prefixes),
        })
    return out


def lockstep_groups(ladder_names: Sequence[str], nodes: Sequence[str]) -> Dict[str, List[str]]:
    """``<base>_<node>`` ladders sharing a base, for 2+ nodes: candidate lockstep groups."""
    by_base: Dict[str, List[str]] = defaultdict(list)
    for name in ladder_names:
        for node in nodes:
            if name.endswith("_" + node):
                by_base[name[: -len(node) - 1]].append(name)
    return {b: sorted(v) for b, v in by_base.items() if len(v) >= 2}
