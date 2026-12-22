#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Single-node vs multinode run-streams ladders -> CSV + charts.

    .venv/bin/python scripts/run-streams/aggregate_multinode.py \
        --variant "1 node=mn1_k8s_master1" \
        --variant "2 nodes, 1 driver (spread)=mn2A_k8s_spread" \
        --variant "2 nodes, 2 drivers (lockstep)=mn2B_k8s_master1,mn2B_k8s_master2" \
        --out-dir /tmp/agentsysperf_ladder/multinode

A variant with several comma-separated prefixes is a lockstep group: its per-node
ladders are combined rung by rung (agentsysperf.streams.multinode). The first
variant is the baseline for the scaling ratio. Reads the SQLite store read-only.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

# Categorical slots 1-3 of the validated reference palette (light surface).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a"]


def _load_fig():
    spec = importlib.util.spec_from_file_location("cb", HERE / "compare_backends.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", action="append", required=True,
                    help="'label=prefix[,prefix...]'; first one is the baseline")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    from agentsysperf.home import sqlite_store_path
    from agentsysperf.storage import open_store
    from agentsysperf.streams.multinode import multinode_rows

    store = open_store(str(sqlite_store_path()), read_only=True)
    variants = []
    for spec in args.variant:
        label, _, prefixes = spec.partition("=")
        variants.append((label.strip(), multinode_rows(
            store, [p.strip() for p in prefixes.split(",") if p.strip()])))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base = {r["total_n"]: r for r in variants[0][1]}
    with (args.out_dir / "multinode.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "total_n", "per_node_n", "tasks", "failed", "passed", "wall_s",
                    "executed_tasks_per_hour", "vs_baseline", "admit_s", "agent_s",
                    "commit_s", "node", "pods", "image_ready_s", "runtime_ready_s",
                    "runtime_ready_lo_s"])
        for label, rows in variants:
            for r in rows:
                b = base.get(r["total_n"])
                ratio = (r["executed_tasks_per_hour"] / b["executed_tasks_per_hour"]
                         if b and b["executed_tasks_per_hour"] and r["executed_tasks_per_hour"]
                         else None)
                for node, s in (r["by_node"] or {"": {}}).items():
                    w.writerow([label, r["total_n"], r["per_node_n"], r["tasks"], r["failed"],
                                r["passed"], r["wall_s"], r["executed_tasks_per_hour"], ratio,
                                r["phase_s"]["admit"], r["phase_s"]["agent"],
                                r["phase_s"]["commit"], node, s.get("pods"),
                                s.get("image_ready"), s.get("runtime_ready"),
                                s.get("runtime_ready_lo")])

    cb = _load_fig()
    cb.COLORS.update({label: PALETTE[i % len(PALETTE)] for i, (label, _) in enumerate(variants)})

    def series(key, fn=None):
        return {label: ([r["total_n"] for r in rows],
                        [(fn(r) if fn else r[key]) for r in rows], ".1f")
                for label, rows in variants}

    figs = {
        "throughput": cb._fig("Executed tasks per hour vs total slots", "tasks / hour",
                              series("executed_tasks_per_hour")),
        "vs_baseline": cb._fig(f"Throughput ÷ '{variants[0][0]}'", "ratio",
                               {label: ([r["total_n"] for r in rows],
                                        [(r["executed_tasks_per_hour"] /
                                          base[r["total_n"]]["executed_tasks_per_hour"])
                                         if r["total_n"] in base and
                                         base[r["total_n"]]["executed_tasks_per_hour"]
                                         else None for r in rows], ".2f")
                                for label, rows in variants[1:]}, ref=1.0),
        "provision": cb._fig("Pod provisioning per task (mean)", "seconds",
                             series(None, lambda r: r["phase_s"]["admit"])),
        "image_ready_max_node": cb._fig("image_ready, slowest node (mean per pod)", "seconds",
                                        series(None, lambda r: max(
                                            (s["image_ready"] or 0) for s in r["by_node"].values())
                                            if r["by_node"] else None)),
    }
    for name, fig in figs.items():
        fig.write_image(args.out_dir / f"{name}.png", width=900, height=420, scale=2)
    print(f"wrote {args.out_dir}/multinode.csv and {len(figs)} PNGs")
    for label, rows in variants:
        print(label)
        for r in rows:
            nodes = ", ".join(f"{n}: {s['pods']} pods img {s['image_ready'] or 0:.1f}s"
                              for n, s in r["by_node"].items())
            print(f"  N={r['total_n']:>3}  {r['executed_tasks_per_hour'] or 0:7.0f}/h  "
                  f"failed {r['failed']:>3}/{r['tasks']:<3}  [{nodes}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
