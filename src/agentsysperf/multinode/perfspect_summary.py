#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Read a PerfSpect ``*_metrics_summary.csv``, in either of its two shapes.

PerfSpect writes a *different table shape* depending on how the collection was
scoped, and the difference is silent:

* ``perfspect metrics`` (system scope) →
  ``metric,mean,min,max,stddev`` — one row per metric, already aggregated.
* ``perfspect metrics --cpus 97-104,289-296`` →
  ``metric,CPU97,CPU98,…`` — one COLUMN per monitored CPU and no aggregate at all.

A reader that only knows the first shape returns an empty dict for the second,
and the caller then reports "no metrics produced" for a capture that in fact
succeeded. That is why this lives in the package instead of being inlined: the
capture script and the dashboard both parse these files, and a fix applied to one
copy would leave the other reading zero rows.

The per-CPU shape is aggregated as an **unweighted mean across the monitored
CPUs**. For ``CPU utilization %`` that is exactly the right number — the share of
the *cpuset* that is busy. For the TMA percentages it is an approximation: a
cycle-weighted mean would be stricter, and PerfSpect does not publish per-CPU
cycle counts in the summary. So :attr:`PerfSpectSummary.spread` carries the
min/max per metric, which is what shows whether the CPUs were uniform enough for
the mean to mean anything.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: Column names of the system-scope (pre-aggregated) shape.
_AGGREGATE_COLUMNS = ("mean", "min", "max", "stddev")


@dataclass
class PerfSpectSummary:
    """One parsed summary file.

    ``scope`` is derived from the header, not from what the caller believes it
    asked for — a capture whose ``--cpus`` was silently ignored would otherwise be
    read as cpuset-scoped when it is node-wide.
    """

    scope: str = "unknown"          # "system" | "per_cpu"
    means: Dict[str, float] = field(default_factory=dict)
    spread: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    cpus: List[str] = field(default_factory=list)
    path: Optional[Path] = None

    def __bool__(self) -> bool:
        return bool(self.means)

    @property
    def n_cpus(self) -> int:
        return len(self.cpus)


def parse_summary(path: Path) -> PerfSpectSummary:
    """Parse one ``*_metrics_summary.csv``. Never raises; returns empty on error."""
    try:
        with open(path) as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                return PerfSpectSummary(path=path)
            cols = [h.strip() for h in header[1:]]
            per_cpu = [c for c in cols if c.upper().startswith("CPU")]
            if per_cpu and not any(c in _AGGREGATE_COLUMNS for c in cols):
                scope, value_idx = "per_cpu", list(range(1, len(cols) + 1))
            elif "mean" in cols:
                scope, value_idx = "system", [1 + cols.index("mean")]
            else:
                return PerfSpectSummary(path=path)

            means: Dict[str, float] = {}
            spread: Dict[str, Tuple[float, float]] = {}
            for row in reader:
                if not row:
                    continue
                name = row[0].strip()
                if not name:
                    continue
                vals: List[float] = []
                for i in value_idx:
                    if i >= len(row):
                        continue
                    try:
                        vals.append(float(row[i]))
                    except (TypeError, ValueError):
                        continue
                if not vals:
                    continue
                means[name] = sum(vals) / len(vals)
                if scope == "per_cpu":
                    spread[name] = (min(vals), max(vals))
    except OSError:
        return PerfSpectSummary(path=path)
    return PerfSpectSummary(scope=scope, means=means, spread=spread,
                            cpus=per_cpu if scope == "per_cpu" else [], path=path)


def read_node_summary(node_dir: Path) -> PerfSpectSummary:
    """Parse the summary inside one capture's node directory (empty if absent)."""
    files = sorted(Path(node_dir).glob("*_metrics_summary.csv"))
    return parse_summary(files[0]) if files else PerfSpectSummary()


__all__ = ["PerfSpectSummary", "parse_summary", "read_node_summary"]
