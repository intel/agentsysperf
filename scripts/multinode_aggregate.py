#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Coordinator-side aggregation for a multi-node sweep group.

The coordinator half of a multi-node sweep (``scripts/multinode_node_sweep.py``
is the node half): read the
per-node sweeps of one group, run ``ScalingAnalyzer`` per node (each with ITS OWN
logical_cpus, since the oversubscription ratio is per-node), and print
Deliverable 1 — the cross-node knee table — plus a comparability report.

Runs entirely offline against the collected store; it never touches a node.

Usage
-----
    python scripts/multinode_aggregate.py --group mngrp-demo
    python scripts/multinode_aggregate.py --db out/multinode.db --group g1 --json report.json

With no ``--db`` it reads the store ``--store-dsn`` or ``$AGENTSYSPERF_STORE_DSN``
names, else the canonical results.db (where ``sweep import --group-id`` writes).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    where = p.add_mutually_exclusive_group()
    where.add_argument("--db", default="",
                       help="SQLite store holding the group, e.g. a node's multinode_<group>.db")
    where.add_argument("--store-dsn", default=None,
                       help="result-store DSN (default: $AGENTSYSPERF_STORE_DSN)")
    p.add_argument("--group", required=True, help="sweep group id")
    p.add_argument("--json", default="", help="also write the full report here")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _fmt(v, width=12, prec=2):
    if v is None:
        return "-".rjust(width)
    if isinstance(v, float):
        return f"{v:.{prec}f}".rjust(width)
    return str(v).rjust(width)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    from agentsysperf.home import store_dsn
    from agentsysperf.multinode.group import aggregate_group
    from agentsysperf.storage import open_store

    if args.db:
        db = Path(args.db)
        if not db.exists():
            print(f"ERROR: no such DB: {db}", file=sys.stderr)
            return 2
        # Read-write, as before: a DB pulled from a node on an older schema migrates.
        store = open_store(str(db))
    else:
        store = open_store(args.store_dsn or store_dsn(), read_only=True)
    agg = aggregate_group(store, args.group)

    if not agg["n_nodes"]:
        print(f"ERROR: group {args.group!r} has no registered nodes in {store.describe()}.",
              file=sys.stderr)
        return 2

    print(f"\n=== sweep group: {agg['group_id']} ===")
    print(f"  nodes registered : {agg['n_nodes']}")
    print(f"  sweeps linked    : {agg['n_sweeps']}")

    # ── Comparability first: an incomparable group makes the table misleading ──
    comp = agg["comparability"]
    print("\n=== comparability ===")
    print(f"  comparable: {comp['comparable']}")
    for f in comp["findings"]:
        print(f"  - {f}")

    # ── Deliverable 1: cross-node knee table ──────────────────────────────
    print("\n=== Deliverable 1 — cross-node knee table ===")
    if not agg["per_node"]:
        print("  (no sweeps linked yet — nodes registered but no sweep data)")
    else:
        hdr = (f"  {'host':<18}{'cpu':<22}{'cores':>7}{'numa':>6}"
               f"{'knee_d':>9}{'agents':>8}{'thr@knee':>10}{'thr/vCPU':>10}  bottleneck")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for p in agg["per_node"]:
            # Truncate the host: a full FQDN otherwise overflows the column and
            # shifts every following field out of alignment.
            host = (p.get("host_id") or "?")[:17]
            if p.get("error"):
                print(f"  {host:<18}{p['error']}")
                continue
            cpu = (p.get("cpu_model") or "?")[:20]
            print(f"  {host:<18}{cpu:<22}"
                  f"{str(p.get('physical_cores') or '-'):>7}"
                  f"{str(p.get('numa_nodes') or '-'):>6}"
                  f"{_fmt(p.get('knee_density'), 9)}"
                  f"{str(p.get('knee_concurrency') or '-'):>8}"
                  f"{_fmt(p.get('throughput_at_knee'), 10)}"
                  f"{_fmt(p.get('efficiency_at_knee'), 10, 3)}"
                  f"  {p.get('bottleneck') or p.get('verdict') or '-'}")

    # ── Primary Question 1: does density normalization hold across nodes? ──
    spread = agg["knee_spread"]
    print("\n=== Primary Question 1 — does the knee land at the same density? ===")
    if spread.get("n_nodes_with_knee", 0) < 2:
        print(f"  Only {spread.get('n_nodes_with_knee', 0)} node(s) produced a knee — "
              f"need >=2 to answer. Not answerable yet.")
    else:
        print(f"  knee density range : {spread['knee_density_min']:g} .. "
              f"{spread['knee_density_max']:g}")
        print(f"  spread             : {spread['knee_density_spread']:g}")
        if spread["density_normalization_holds"]:
            print("  VERDICT: knees agree within 50% — density normalization holds; "
                  "density is a valid cross-node x-axis.")
        else:
            print("  VERDICT: knees DIVERGE — density is NOT sufficient as a "
                  "cross-node x-axis. Check l3_per_node / dram_bw_per_node_gbs "
                  "as covariates before claiming SKU scaling.")

    if args.json:
        Path(args.json).write_text(json.dumps(agg, indent=2, default=str))
        print(f"\nfull report written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
