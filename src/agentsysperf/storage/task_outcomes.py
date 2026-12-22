#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""How a stored run's tasks count: passed, scored, execution errors.

``task_results.status`` (migration 0012) tells a wrong answer from a task that did
not run: ``scored`` (the benchmark gave a verdict), ``unscored`` (the agent ran and
nothing judged it) and ``error`` (the environment never came up, or the agent never
reached the model). The pass rate is taken over the scored tasks only, as
``run_driver`` takes it, so every reader that shows one counts with these helpers
and none of them shows an execution error as a wrong answer.

A row with no status (stored before 0012) counts as it always did, in the pass
rate's denominator: nothing recorded says it did not run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping


@dataclass(frozen=True)
class TaskCounts:
    """A run's (or a rung's) tasks: how many, how many passed, how many were not scored."""

    total: int
    passed: int
    errors: int = 0
    unscored: int = 0

    @property
    def scored(self) -> int:
        """The pass rate's denominator: the tasks neither in error nor unscored."""
        return self.total - self.errors - self.unscored

    def passed_label(self) -> str:
        """``"1/2"``: passed over scored."""
        return f"{self.passed}/{self.scored}"

    def summary(self, *, rate: bool = False) -> str:
        """``"1/2 passed (50%)"``, then the tasks the rate leaves out, when there are any:
        ``"0/1 passed, 1 execution error"``; ``"none scored, 2 execution errors"``."""
        if self.scored or not (self.errors or self.unscored):
            out = f"{self.passed_label()} passed"
            if rate:
                out += f" ({self.passed / self.scored * 100:.0f}%)" if self.scored else " (—)"
        else:
            out = "none scored"
        if self.errors:
            out += f", {self.errors} execution error{'' if self.errors == 1 else 's'}"
        if self.unscored:
            out += f", {self.unscored} unscored"
        return out


def task_counts(tasks: Iterable[Mapping[str, Any]]) -> TaskCounts:
    """Counts from ``task_results`` rows (``query_tasks``). Only a task outside error and
    unscored can have passed: an errored row's verdict, if any, judged a task its agent
    did not finish."""
    total = passed = errors = unscored = 0
    for t in tasks:
        total += 1
        status = t.get("status")
        if status == "error":
            errors += 1
        elif status == "unscored":
            unscored += 1
        elif t.get("passed"):
            passed += 1
    return TaskCounts(total, passed, errors, unscored)


def run_counts(run: Mapping[str, Any]) -> TaskCounts:
    """Counts from a ``runs`` row: ``total_tasks`` and ``passed_tasks``, and the
    metadata's ``execution_failures`` and ``unscored_tasks`` (0 on a run stored
    before they were recorded)."""
    meta = run.get("metadata")
    meta = meta if isinstance(meta, Mapping) else {}
    return TaskCounts(int(run.get("total_tasks") or 0), int(run.get("passed_tasks") or 0),
                      int(meta.get("execution_failures") or 0),
                      int(meta.get("unscored_tasks") or 0))


def rung_counts(row: Mapping[str, Any]) -> TaskCounts:
    """Counts from a ladder rung (a ``streams.summary.ladder_rows`` row): its task runs,
    those that passed, ended in an execution error (``failed``) or went unscored."""
    return TaskCounts(int(row["tasks"]), int(row["passed"]), int(row.get("failed") or 0),
                      int(row.get("unscored") or 0))


def without_tasks(records: Iterable[Any], task_ids: Iterable[str]) -> List[Any]:
    """*records* minus those of *task_ids*: each task's own span and every span under it.

    Records are ``MeasurementRecord`` objects or ``{span_id, ...}`` dicts. An errored
    task's spans time a failed model call or a provisioning wait, and an analyzer that
    reads them diagnoses that as the workload (a dead endpoint as inference-dominant).
    """
    ids = set(task_ids)
    if not ids:
        return list(records)

    def ours(record: Any) -> bool:
        sid = (record.get("span_id") if isinstance(record, Mapping)
               else getattr(record, "span_id", None)) or ""
        return sid in ids or any(sid.startswith(f"{t}/") for t in ids)

    return [r for r in records if not ours(r)]


__all__ = ["TaskCounts", "rung_counts", "run_counts", "task_counts", "without_tasks"]
