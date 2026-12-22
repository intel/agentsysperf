#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Compute + persist the ScalingAnalyzer verdict for an imported sweep.

`agentsysperf sweep import` writes `sweeps`/`sweep_points` but does NOT run the
analyzer, so a sweep imported from `point.json` cells has no row in
`analyzer_verdicts`. The dashboard's Concurrency Sweep tab reads only *persisted*
verdicts (`_cs_load` -> `query_verdicts(sid, analyzer_name="scaling")`), so an
imported sweep renders "No scaling verdict for this sweep" — no knee, no
bottleneck, no recommendations. This closes that gap.

**The load-bearing argument: `logical_cpus` must be the CPUSET's logical CPU
count, not the machine's.** `_classify_bottleneck` fires
`scheduler_oversubscription` on `runqueue_max > 1.5 * logical_cpus`. On this
cluster the sandbox pods are confined by the NRI `reserved` balloon to 5 logical
CPUs on a 384-logical machine. Pass 384 and that test can never fire, so a run
that is in fact wildly oversubscribed gets misreported as `cpu_bound` or
`headroom_remaining`. Same reasoning as the importer's `vcpu_basis_kind =
cpuset_cores`: the basis is what the work is actually confined to.

Usage:
  .venv/bin/python scripts/persist_sweep_verdict.py <sweep_id> [--logical-cpus N]

With no --logical-cpus, the basis is read from the sweep's own points
(`metadata.logical_cpus_in_cpuset`), and we ABORT rather than guess if absent.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace


def resolve_logical_cpus(points: list[dict]) -> tuple[int, str]:
    """Return (logical_cpus, provenance). Abort-don't-degrade if unknowable."""
    for p in points:
        meta = p.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = {}
        meta = meta or {}
        v = meta.get("logical_cpus_in_cpuset")
        if v:
            return int(v), "sweep point metadata.logical_cpus_in_cpuset"
    raise SystemExit(
        "ABORT: no logical_cpus_in_cpuset in any sweep point's metadata, so the "
        "bottleneck classification basis is unknown. Pass --logical-cpus "
        "explicitly with the size of the cpuset the agents actually ran in "
        "(NOT the machine's core count)."
    )


def strip_scope_mismatched_runqueue(points: list[dict]) -> tuple[list[dict], int]:
    """Neutralise a node-wide run queue when the basis is a cpuset.

    `_classify_bottleneck` fires `scheduler_oversubscription` on
    `runqueue_max > 1.5 * logical_cpus`. Our collector sourced runqueue from
    `/proc/stat`'s `procs_running`, which is NODE-WIDE (~30-400 on a busy
    384-CPU box), while `logical_cpus` is the pods' cpuset (2-16). The test
    therefore fired on *every* cell of *every* confined sweep, including
    N=1 cells that were 80% idle -- masking the real cpu_bound signature and
    emitting "more cores will not help", which is the opposite of the truth.

    There is no cheap cpuset-scoped run queue in /proc/stat, so rather than
    feed a wrong number into a threshold we drop it and let classification
    fall through to the cpuset-scoped cpu/mem/io signals. Points whose
    metadata does not claim `cpu_scope == "cpuset"` are left untouched.

    Dropped means None, not 0.0: both keep the rule from firing, but 0.0 also
    lands in the verdict's evidence as `runqueue_max_at_knee: 0.0`, which reads
    as a measured empty run queue. The analyzer now treats None as "not
    measurable at this scope" and says so in its recommendations.
    """
    fixed, n = [], 0
    for p in points:
        meta = p.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = {}
        meta = meta or {}
        cpuset_scoped = meta.get("cpu_scope") == "cpuset"
        has_cpuset_runq = meta.get("runqueue_scope") == "cpuset"
        if cpuset_scoped and not has_cpuset_runq and p.get("runqueue_max"):
            p = dict(p)
            p["runqueue_max"] = None
            n += 1
        fixed.append(p)
    return fixed, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_id")
    ap.add_argument("--logical-cpus", type=int, default=None,
                    help="Logical CPUs in the cpuset the agents were confined to")
    a = ap.parse_args()

    from agentsysperf.analyzers.scaling import ScalingAnalyzer
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store

    store = open_store(store_dsn())
    points = store.query_sweep_points(a.sweep_id)
    if not points:
        raise SystemExit(f"ABORT: sweep {a.sweep_id} has no points")

    if a.logical_cpus:
        logical, prov = a.logical_cpus, "--logical-cpus flag"
    else:
        logical, prov = resolve_logical_cpus(points)

    print(f"sweep        : {a.sweep_id}")
    print(f"points       : {len(points)}")
    print(f"logical_cpus : {logical}  (from {prov})")

    points, n_stripped = strip_scope_mismatched_runqueue(points)
    if n_stripped:
        print(f"runqueue     : DROPPED node-wide runqueue_max on {n_stripped}/"
              f"{len(points)} cpuset-scoped point(s); oversubscription test "
              f"is not measurable at cpuset scope, so it is not applied")

    # Per-task breakdown drives the UI's per-task knee table. Our sweep runs a
    # single synthetic task, so this is one entry -- still worth passing so the
    # evidence shape matches what the dashboard expects.
    per_task: dict[str, list] = {}
    for p in points:
        per_task.setdefault("toolcall-batch", []).append(p)

    result = ScalingAnalyzer().analyze_sweep(
        points, logical_cpus=logical, per_task_points=per_task or None
    )
    if result is None:
        raise SystemExit("ABORT: analyzer returned no result (too few cells?)")

    store.store_analysis_results(
        run_id=a.sweep_id, results=[replace(result, span_id=a.sweep_id)]
    )

    ev = result.evidence or {}
    knee = ev.get("knee") or {}
    print(f"\nverdict      : {result.verdict}  (confidence {result.confidence:.2f})")
    print(f"bottleneck   : {ev.get('bottleneck')}")
    if knee:
        print(f"knee         : concurrency={knee.get('concurrency')} "
              f"density={knee.get('density')} "
              f"throughput={knee.get('throughput_at_knee')}/min "
              f"runqueue={knee.get('runqueue_max_at_knee')}")
    # Print every recommendation: the caveats (threshold calibration, and an
    # unmeasurable run queue) come last, and truncating hid them.
    for r in result.recommendations or []:
        print(f"  - {r}")

    check = store.query_verdicts(a.sweep_id, analyzer_name="scaling")
    print(f"\npersisted    : {len(check)} scaling verdict row(s) -> dashboard "
          f"will now render the verdict block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
