#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Node-side runner for a multi-node sweep — run this ON each Xeon node.

The node half of a multi-node sweep (``scripts/multinode_aggregate.py`` is the
coordinator half): register this
node in a sweep group with full provenance, run its density ladder, and write the
per-cell rollups. The coordinator later aggregates (``multinode_aggregate.py``)
from the shared store a DSN names, or from the per-node DBs it pulls; nothing
here talks to other nodes.

The store: ``--store-dsn`` or ``--db`` if given, else ``$AGENTSYSPERF_STORE_DSN``,
else a private ``./multinode_<group>.db`` rather than the canonical results.db.

Two execution modes:

  --dry-run    Register the group + this node's provenance and emit the planned
               density ladder WITHOUT running any workload. Verifies the schema,
               provenance capture, and ladder arithmetic in seconds. Safe to run
               anywhere with no DSN set (it writes only the private DB).

  (default)    Additionally execute the sweep via HarborSweep. Requires Harbor,
               a replay fixture, and real task data — expect hours.

Usage
-----
    # Verify wiring on this node (no workload):
    python scripts/multinode_node_sweep.py --group mngrp-demo --scenario s1_density --dry-run

    # Oversubscription ladder, dry:
    python scripts/multinode_node_sweep.py --group g1 --scenario s2_oversubscription --dry-run

    # Real sweep:
    python scripts/multinode_node_sweep.py --group g1 --output-dir out \
        --fixture fixtures/tb2.jsonl --tasks task-a task-b
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Density ladders per scenario (design doc, Experiment Matrix Dimension 2).
#
# s2_oversubscription keeps the low densities deliberately: _kneedle needs a RISING
# region to locate a knee, and returns None on a pure-decline curve. A ladder that starts
# already saturated yields no knee at all.
LADDERS = {
    "s1_density": [0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
    "s2_oversubscription": [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0],
    "s3_pipeline": [0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, help="sweep group id (same on every node)")
    p.add_argument("--label", default="", help="human label for the experiment")
    p.add_argument("--scenario", default="s1_density", choices=sorted(LADDERS),
                   help="which density ladder to run")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--db", default="",
                       help="SQLite store path (default: ./multinode_<group>.db, "
                            "unless $AGENTSYSPERF_STORE_DSN names a store)")
    where.add_argument("--store-dsn", default=None,
                       help="result-store DSN (default: $AGENTSYSPERF_STORE_DSN)")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="directory for per-cell run artifacts (default: the SQLite "
                        "store's directory, or cwd for a DSN)")
    p.add_argument("--host-id", default="", help="override hostname")
    p.add_argument("--basis", default="physical_cores",
                   choices=["physical_cores", "logical_cpus"],
                   help="density denominator (default: physical_cores)")
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--benchmark", default="tb2")
    p.add_argument("--numa-policy", default="unpinned")
    p.add_argument("--fixture", default="", help="replay fixture path (real runs)")
    p.add_argument("--tasks", nargs="*", default=[], help="task ids (real runs)")
    p.add_argument("--max-density", type=float, default=0.0,
                   help="truncate the ladder at this density (for a short trial)")
    p.add_argument("--dry-run", action="store_true",
                   help="register + plan only; run no workload")
    p.add_argument("--sweep-dry-run", action="store_true",
                   help="run a real HarborSweep in dry_run mode (synthesizes cells, "
                        "no Harbor/fixture needed) — exercises the full "
                        "sweep->group->aggregate path end to end")
    p.add_argument("--llm-mode", default="replay", choices=["replay", "off", "record"],
                   help="LLM mode for the sweep (default: replay)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    from agentsysperf.home import store_dsn
    from agentsysperf.multinode import (
        SweepGroup, capture_node_identity, register_group, register_node,
    )
    from agentsysperf.storage import open_store

    # A named store (flag or env) wins; otherwise a private per-group SQLite file,
    # so a --dry-run never writes group rows into the canonical results.db.
    dsn = args.store_dsn or (None if args.db else store_dsn())
    if dsn:
        store = open_store(dsn)
        default_output_dir = Path(".")
    else:
        db_path = Path(args.db) if args.db else Path(f"multinode_{args.group}.db")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        store = open_store(str(db_path))
        default_output_dir = db_path.parent
    args.output_dir = args.output_dir or default_output_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Capture this node's identity BEFORE running anything ──────────
    identity = capture_node_identity(host_id=args.host_id or None)
    print(f"\n=== node identity: {identity.host_id} ===")
    print(f"  cpu            : {identity.cpu_model}")
    print(f"  cores          : {identity.physical_cores} physical / "
          f"{identity.logical_cpus} logical")
    print(f"  numa nodes     : {identity.numa_nodes}")
    print(f"  memory         : {identity.mem_total_mb} MB")
    print(f"  kernel         : {identity.kernel}")
    print(f"  microcode      : {identity.microcode}")
    print(f"  governor       : {identity.governor}")
    print(f"  thp            : {identity.thp}")
    print(f"  perf_paranoid  : {identity.perf_event_paranoid}")

    if identity.governor and identity.governor.startswith("mixed:"):
        print("  WARNING: mixed frequency governors on this node — "
              "frequency behavior is not uniform.")

    # ── 2. Resolve the density basis and ladder ──────────────────────────
    basis = (identity.physical_cores if args.basis == "physical_cores"
             else identity.logical_cpus)
    if not basis:
        print("ERROR: could not determine core count for the density basis.",
              file=sys.stderr)
        return 2

    ladder = list(LADDERS[args.scenario])
    if args.max_density:
        ladder = [d for d in ladder if d <= args.max_density]
        if not ladder:
            print(f"ERROR: --max-density {args.max_density} removed every rung.",
                  file=sys.stderr)
            return 2

    spec = {
        "scenario": args.scenario,
        "densities": ladder,
        "replicates": args.replicates,
        "vcpu_basis_kind": args.basis,
        "benchmark": args.benchmark,
        "numa_policy": args.numa_policy,
        "fixture": args.fixture or None,
        "tasks": args.tasks,
    }

    group = SweepGroup(group_id=args.group, label=args.label,
                       scenario=args.scenario, spec=spec)
    register_group(store, group)
    register_node(store, group_id=args.group, identity=identity)
    print(f"\nregistered node in group {args.group!r} -> {store.describe()}")

    # ── 3. Show the planned ladder ───────────────────────────────────────
    logical = identity.logical_cpus or 1
    oversub_threshold = 1.5 * logical
    print(f"\n=== planned ladder ({args.scenario}) ===")
    print(f"  basis = {basis} ({args.basis}); "
          f"oversub verdict needs runqueue_max > {oversub_threshold:g} (1.5 x {logical})")
    print(f"  {'density':>8}  {'concurrency':>11}  {'conc/logical':>12}   note")
    for d in ladder:
        conc = round(d * basis)
        ratio = conc / logical
        note = ""
        if ratio >= 1.5:
            note = "may trip scheduler_oversubscription (if agents are runnable)"
        elif ratio >= 1.0:
            note = "at/over logical CPU count"
        print(f"  {d:>8g}  {conc:>11d}  {ratio:>12.2f}   {note}")
    print(f"\n  total cells = {len(ladder)} densities x {args.replicates} replicates "
          f"= {len(ladder) * args.replicates}")

    if args.dry_run:
        print("\n--dry-run: registration + plan only, no workload executed.")
        print(json.dumps({"group_id": args.group, "host_id": identity.host_id,
                          "basis": basis, "densities": ladder,
                          "cells": len(ladder) * args.replicates}, indent=2))
        return 0

    # ── 4. Real sweep ────────────────────────────────────────────────────
    # A sweep still needs tasks to name the cells. --sweep-dry-run synthesizes
    # the cell results, so it needs no fixture even in replay mode.
    if not args.tasks:
        print("\nERROR: a sweep needs --tasks (use --dry-run to verify wiring "
              "without running anything).", file=sys.stderr)
        return 2
    if not args.sweep_dry_run and args.llm_mode == "replay" and not args.fixture:
        print("\nERROR: --llm-mode replay needs --fixture. Use --sweep-dry-run to "
              "exercise the full path without one.", file=sys.stderr)
        return 2

    from agentsysperf.sweep.spec import SweepSpec

    sweep_spec = SweepSpec(
        output_dir=args.output_dir,
        densities=ladder,
        replicates=args.replicates,
        tasks=args.tasks,
        benchmark=args.benchmark,
        vcpu_basis=basis,
        vcpu_basis_kind=args.basis,
        numa_policy=args.numa_policy,
        llm_mode=args.llm_mode,
        fixture=Path(args.fixture) if args.fixture else None,
    )
    print(f"\nrunning sweep (dry_run={args.sweep_dry_run}, llm_mode={args.llm_mode})")
    try:
        from agentsysperf.sweep.harbor_sweep import HarborSweep

        # Pass our store so the sweep's rows land in the same DB as the group
        # registration — otherwise aggregation can't find them.
        sweep = HarborSweep(sweep_spec, store=store)
        sweep_id = sweep.run(sweep_id=f"{args.group}--{identity.host_id}",
                             dry_run=args.sweep_dry_run)
        # Link AFTER the sweep so the sweeps row exists for the UPDATE.
        register_node(store, group_id=args.group, identity=identity,
                      sweep_id=sweep_id)
        print(f"sweep complete: {sweep_id} (linked to group {args.group})")
        n = len(store.query_sweep_points(sweep_id))
        print(f"sweep_points recorded: {n}")
        if not n:
            print("WARNING: sweep produced no points — aggregation will be empty.",
                  file=sys.stderr)
    except Exception as e:  # noqa: BLE001 — report, don't mask
        print(f"\nERROR: sweep failed: {type(e).__name__}: {e}", file=sys.stderr)
        print("Node provenance is still registered; rerun the sweep once fixed.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
