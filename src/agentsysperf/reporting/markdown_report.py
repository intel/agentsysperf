#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Markdown report generator.

A lightweight, dependency-free :class:`ReportGenerator` — useful for quick text
reports, PR comments, and CI artifacts where a .pptx is overkill. Consumes the
same ResultStore API as the PowerPoint generator (get_run / query_tasks /
query_verdicts / query_measurements), so it works against any backend.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentsysperf.protocols import ResultStore
from agentsysperf.storage.provenance import built_from
from agentsysperf.storage.task_outcomes import task_counts

logger = logging.getLogger(__name__)


class MarkdownReportGenerator:
    """Render a benchmark run as a single Markdown file."""

    name: str = "markdown"
    output_formats = frozenset(["md"])

    def generate_report(self, *, run_id: str, store: ResultStore, output_path: Path) -> Path:
        logger.info("Generating Markdown report for run %s", run_id)
        run = (store.get_run(run_id) if hasattr(store, "get_run") else None) or {}
        tasks = store.query_tasks(run_id)
        measurements = (
            store.query_measurements(run_id) if hasattr(store, "query_measurements") else []
        )

        lines: List[str] = []
        lines += self._header(run_id, run, tasks)
        lines += self._provenance(run)
        lines += self._task_table(tasks, measurements,
                                  _metadata(run).get("stopped_early_tasks") or {})
        lines += self._verdicts(run_id, store, run, tasks)
        lines += self._layer_coverage(measurements)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n")
        logger.info("Markdown report saved to %s", output_path)
        return output_path

    # ── sections ───────────────────────────────────────────────────────

    @staticmethod
    def _header(run_id: str, run: Dict[str, Any], tasks: List[Dict[str, Any]]) -> List[str]:
        # Over the scored tasks: a task that never reached the model (status error) is
        # not a wrong answer, and counting it gave a dead endpoint's run the header of
        # a genuine 0/2.
        counts = task_counts(tasks)
        bench = run.get("benchmark_id") or "—"
        out = [
            f"# AgentSysPerf Report — `{run_id}`",
            "",
            f"- **Benchmark:** {bench}",
            f"- **Tasks:** {counts.summary(rate=True)}",
        ]
        if counts.errors:
            out.append(f"- **Execution errors:** {counts.errors} of {counts.total} task(s) "
                       "(status error: not scored, and out of the pass rate; the task "
                       "table's Error column says why)")
        stopped = _metadata(run).get("stopped_early_tasks") or {}
        if stopped:
            out.append(f"- **Stopped early:** {len(stopped)} task(s) whose agent loop ended "
                       "before it submitted (the task table's Stopped early column says why)")
        # Omit Model entirely rather than printing "—" for a run that made no
        # LLM call: an em-dash reads as "unknown", which invites the reader to
        # assume a model was used and the field simply was not captured.
        if run.get("model"):
            out.append(f"- **Model:** {run['model']}")
        out += [
            f"- **Hardware:** {run.get('hardware_sku') or '—'}",
            "",
        ]
        return out

    @staticmethod
    def _provenance(run: Dict[str, Any]) -> List[str]:
        meta = _metadata(run)
        plat = meta.get("platform") or {}
        env = meta.get("environment") or {}
        # What built the driver (run_driver._provenance): the version above does not change
        # between commits, so a shared report names the build only through these.
        built = built_from(meta.get("provenance"))

        uarch = plat.get("microarchitecture")
        if uarch and plat.get("uarch_source"):
            uarch = f"{uarch} (via {plat['uarch_source']})"

        governor = env.get("cpu_governor")
        if governor and governor != "performance":
            # Flagged inline: a run collected under a scaling governor is not
            # comparable to one collected under 'performance'.
            governor = f"{governor} ⚠ not 'performance'"

        # Only emit rows that are actually present — keeps the report honest.
        rows = [
            ("Optimization profile", run.get("optimization_profile")),
            ("NUMA policy", run.get("numa_policy")),
            ("Microarchitecture", uarch),
            ("CPU governor", governor),
            ("perf_event_paranoid", env.get("perf_event_paranoid")),
            ("Owner", run.get("owner_id")),
            ("Host", run.get("host_id")),
            ("AgentSysPerf version", run.get("agentsysperf_version")),
            ("Source ref", built["source_ref"]),
            ("Contract source ref", built["contract_source_ref"]),
            ("Driver image", built["driver_image"]),
            ("Contract driver image", built["contract_driver_image"]),
            ("Status", run.get("status")),
        ]
        present = [(k, v) for k, v in rows if v not in (None, "")]
        if not present:
            return []
        out = ["## Provenance", "", "| Field | Value |", "|---|---|"]
        out += [f"| {k} | {v} |" for k, v in present]
        out.append("")
        return out

    @staticmethod
    def _task_table(tasks: List[Dict[str, Any]], measurements: List[Dict[str, Any]],
                    stopped: Optional[Dict[str, str]] = None) -> List[str]:
        if not tasks:
            return ["## Tasks", "", "_No task results recorded._", ""]
        # Index L1/L3 hot metrics per task_id from the measurement payloads.
        by_task: Dict[str, Dict[str, Any]] = {}
        for m in measurements:
            tid = m.get("task_id")
            if tid is None:
                continue
            slot = by_task.setdefault(tid, {})
            p = m.get("payload", {})
            if m.get("layer") == "l3":
                # A task can have several l3 spans (per turn); keep the last
                # non-null value, rounded for display.
                if p.get("ipc") is not None:
                    slot["ipc"] = round(float(p["ipc"]), 2)
                if p.get("cache_miss_pct") is not None:
                    slot["cache_miss_pct"] = round(float(p["cache_miss_pct"]), 1)
        # Status beside Passed: an error row's ✗ would read as a wrong answer. The Error
        # column appears when some task has one.
        errors = any(t.get("error") for t in tasks)
        stopped = stopped or {}
        out = [
            "## Tasks", "",
            "| Task | Status | Passed | Duration (s) | IPC | Cache miss % |"
            + (" Error |" if errors else "") + (" Stopped early |" if stopped else ""),
            "|---|---|---|---|---|---|" + ("---|" if errors else "")
            + ("---|" if stopped else ""),
        ]
        for t in tasks:
            tid = t.get("task_id", "—")
            hw = by_task.get(tid, {})
            dur = t.get("duration_s")
            dur_s = f"{dur:.1f}" if dur is not None else "—"
            status = t.get("status")
            # Only a scored task (or one stored before status existed) has a verdict.
            mark = "—" if status in ("error", "unscored") else ("✓" if t.get("passed") else "✗")
            row = (f"| {tid} | {status or '—'} | {mark} | "
                   f"{dur_s} | {hw.get('ipc', '—')} | {hw.get('cache_miss_pct', '—')} |")
            if errors:
                row += f" {_cell(t.get('error'))} |"
            if stopped:
                row += f" {_cell(stopped.get(tid))} |"
            out.append(row)
        out.append("")
        return out

    @staticmethod
    def _verdicts(run_id: str, store: ResultStore, run: Dict[str, Any],
                  tasks: List[Dict[str, Any]]) -> List[str]:
        try:
            verdicts = store.query_verdicts(run_id)
        except Exception:
            verdicts = []
        # Analyzers see only the tasks that ran (run_driver records which it left out);
        # a run stored before that was analyzed over its errored tasks' spans too.
        errors = task_counts(tasks).errors
        if errors and "analysis_excluded_tasks" not in _metadata(run):
            note = (f"_Stored before execution errors were left out of the analysis: these "
                    f"verdicts include the spans of the {errors} task(s) in status error, "
                    f"which time failed calls or waits, not the workload._")
        elif errors and errors == len(tasks):
            note = "_No analyzer ran: every task ended in an execution error._"
        elif errors:
            note = f"_Left out of the analysis: the {errors} task(s) in status error._"
        else:
            note = None
        cached = _metadata(run).get("gateway_cache_hit_tasks") or {}
        if cached:
            # Scored, so not among the errors above, but their `reason` spans time cache
            # reads (run_driver leaves them out of the analysis too).
            hits = (f"_Left out of the analysis: the {len(cached)} task(s) with model calls "
                    f"a response cache answered, whose timings are cache reads, not inference._")
            note = f"{note}\n\n{hits}" if note else hits
        if not verdicts:
            return ["## Analyzer verdicts", "", note, ""] if note else []
        # Include the task the verdict is about. Without it a per-task analyzer
        # on an N-task run renders as N byte-identical rows, which reads as a
        # duplication bug rather than as per-task results. query_verdicts
        # already returns task_id; only the rendering was dropping it.
        # "Rule confidence": the value is fixed per rule branch, not computed from
        # this run's data, so a bare "Confidence" read as a measured certainty.
        out = [
            "## Analyzer verdicts", "",
            "| Analyzer | Task | Verdict | Rule confidence |", "|---|---|---|---|",
        ]
        for v in verdicts:
            conf = v.get("confidence")
            conf_s = f"{conf * 100:.0f}%" if isinstance(conf, (int, float)) else "—"
            # A run-scoped verdict (no task) is labelled as such rather than
            # borrowing a task id it does not belong to. The store writes the
            # literal "unknown" for a verdict with no span_id
            # (postgres_store.store_analysis_results), so both it and a NULL mean
            # run-wide here.
            task = v.get("task_id")
            task = "_run-wide_" if task in (None, "", "unknown") else task
            out.append(
                f"| {v.get('analyzer_name', '—')} | {task} | "
                f"{v.get('verdict', '—')} | {conf_s} |"
            )
        out += ["", "_Rule confidence is the value each analyzer rule carries, the same for "
                    "every task that matches the rule; it is not computed from this run's "
                    "data or calibrated (docs/ANALYZER_GUIDE.md)._"]
        out.append("")
        if note:
            out += [note, ""]
        return out

    @staticmethod
    def _layer_coverage(measurements: List[Dict[str, Any]]) -> List[str]:
        if not measurements:
            return []
        counts: Dict[str, int] = {}
        for m in measurements:
            counts[m.get("layer", "?")] = counts.get(m.get("layer", "?"), 0) + 1
        cov = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        return [f"_Measurement coverage — {cov}_", ""]


def _metadata(run: Dict[str, Any]) -> Dict[str, Any]:
    """The run's metadata as a dict, whether the store decoded it or not."""
    meta = run.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except (ValueError, TypeError):
            meta = None
    return meta if isinstance(meta, dict) else {}


def _cell(text: Any, limit: int = 160) -> str:
    """*text* as one Markdown table cell: one line, no column breaks, at most *limit* chars."""
    if not text:
        return "—"
    one = " ".join(str(text).split()).replace("|", "\\|")
    return one if len(one) <= limit else one[:limit - 1] + "…"


__all__ = ["MarkdownReportGenerator"]
