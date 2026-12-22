#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What `agentsysperf run` prints after a run, and what `telemetry list` shows.

The per-task table is read back from the store, so what is shown is what was
written; its status column comes from the task's ``status``, not from
``passed`` alone, so an unscored task is not dressed up as a wrong answer.
"""
from __future__ import annotations

from rich.console import Console
from typer.testing import CliRunner

from agentsysperf.cli import _metrics_table, app
from agentsysperf.protocols import MeasurementRecord


def _render(table) -> str:
    console = Console(record=True, width=200, force_terminal=False, color_system=None)
    console.print(table)
    return console.export_text()


def test_metrics_table_renders_tasks_with_l1_and_l3_rows(store):
    store.persist_run(
        run_id="ux", metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
        task_results=[
            ("terminal-bench/fix-git", {"passed": True, "duration_s": 12.0, "status": "scored"}),
            ("terminal-bench/hello-world", {"passed": False, "duration_s": 8.0, "status": "unscored"}),
        ],
        records=[
            MeasurementRecord(span_id="terminal-bench/fix-git", layer="l1",
                              payload={"cpu_pct_mean": 42.5}),
            MeasurementRecord(span_id="terminal-bench/hello-world", layer="l1",
                              payload={"cpu_pct_mean": 10.0}),
            MeasurementRecord(span_id="terminal-bench/fix-git", layer="l3",
                              payload={"ipc": 1.234, "cache_miss_pct": 3.21}),
        ],
    )
    text = _render(_metrics_table(store, "ux"))

    assert "fix-git" in text and "PASS" in text
    # Unscored is its own state: the agent's self-report is not a FAIL.
    assert "hello-world" in text and "UNSCORED" in text and "FAIL" not in text
    assert "42.5" in text and "1.23" in text and "3.2" in text
    assert "IPC" in text and "Cache Miss %" in text
    # The footer: 1 of the 1 scored task passed (the unscored one is not in the
    # denominator), 20 s total, average CPU over the two l1 rows.
    assert _footer(text)[:4] == ["Total/Avg", "1/1", "20.0", "26.2"]
    assert "Throughput: 6.00 tasks/min" in text


def _footer(text: str) -> list:
    """The Total/Avg row's cells."""
    (row,) = [ln for ln in text.splitlines() if "Total/Avg" in ln]
    return [c.strip() for c in row.strip("│┃ ").split("│")]


#: One task of each outcome: a pass, a wrong answer, an execution error, and a task that
#: ran and that nothing scored.
_MIXED = [
    ("terminal-bench/a", {"passed": True, "duration_s": 10.0, "status": "scored"}),
    ("terminal-bench/b", {"passed": False, "duration_s": 10.0, "status": "scored"}),
    ("terminal-bench/c", {"passed": False, "duration_s": 0.1, "status": "error"}),
    ("terminal-bench/d", {"passed": True, "duration_s": 10.0, "status": "unscored"}),
]


def test_the_footer_counts_passed_over_scored_in_a_mixed_run(store):
    """The footer said 1/4 here while the line above it, the reports and db ls said 1/2:
    it divided by every task, the errored and unscored ones included."""
    from agentsysperf.storage.task_outcomes import task_counts

    store.persist_run(run_id="mixed4",
                      metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
                      task_results=_MIXED)
    text = _render(_metrics_table(store, "mixed4"))
    assert _footer(text)[1] == "1/2" == task_counts(store.query_tasks("mixed4")).passed_label()


def _stub_run(monkeypatch, store, outcomes):
    """`agentsysperf run` over stub tasks whose results are *outcomes* ({id: TaskResult
    kwargs}), into *store*."""
    from agentsysperf.protocols import TaskResult, TaskSpec

    class Adapter:
        def run_task(self, task, *, agent_invoker):
            return TaskResult(task_id=task.id, **outcomes[task.id])

    monkeypatch.setattr("agentsysperf.run_driver._build_adapter_and_tasks",
                        lambda _cfg: (Adapter(), [TaskSpec(id=i, instruction="")
                                                  for i in outcomes]))
    monkeypatch.setattr("agentsysperf.run_driver._build_invoker",
                        lambda _cfg: (object(), "noop", "driver"))
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)


def test_the_run_line_counts_passed_over_scored_beside_the_errors(store, monkeypatch):
    """"P/(T-E) of the rest passed" divided by the unscored task too."""
    _stub_run(monkeypatch, store, {
        "a": {"passed": True, "extra": {"measured_s": 2.0}},
        "b": {"passed": False, "extra": {"measured_s": 2.0}},
        "c": {"passed": False, "error": "model generation failed 3 times: HTTP 500"},
        "d": {"passed": True, "extra": {"measured_s": 2.0, "unscored": True}},
    })
    res = CliRunner().invoke(app, ["run", "-b", "synthetic_cpu", "--run-id", "cli-mixed4"],
                             env={"COLUMNS": "200"})
    assert res.exit_code == 1, res.output
    out = " ".join(res.output.split())
    assert ("Run cli-mixed4: 1 of 4 task(s) ended in an execution error (stored with status "
            "error: not scored, not in the throughput); 1/2 of the rest passed, 1 unscored, "
            in out), out
    assert "Total/Avg │ 1/2 │" in out


def test_the_run_line_leaves_an_unscored_task_out_of_the_pass_rate(store, monkeypatch):
    _stub_run(monkeypatch, store, {
        "a": {"passed": True, "extra": {"measured_s": 2.0}},
        "d": {"passed": True, "extra": {"measured_s": 2.0, "unscored": True}},
    })
    res = CliRunner().invoke(app, ["run", "-b", "synthetic_cpu", "--run-id", "cli-unscored"],
                             env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "Run cli-unscored: 1/1 passed, 1 unscored, " in out, out
    assert "Total/Avg │ 1/1 │" in out


def test_metrics_table_omits_l3_columns_when_no_l3_row_exists(store):
    store.persist_run(
        run_id="nol3", metadata={"start_time": 1, "benchmark_id": "synthetic-cpu"},
        task_results=[("linalg", {"passed": True, "duration_s": 1.0, "status": "scored"})],
        records=[MeasurementRecord(span_id="linalg", layer="l1", payload={"cpu_pct_mean": 99.0})],
    )
    text = _render(_metrics_table(store, "nol3"))
    assert "linalg" in text and "99.0" in text
    assert "IPC" not in text and "Cache Miss" not in text


def test_metrics_table_names_the_tasks_that_left_native_tool_calls(store):
    reason = "after turn 3, 2 replies in a row named no action"
    store.persist_run(
        run_id="react", metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                                  "react_fallback_tasks": {"terminal-bench/fix-git": reason}},
        task_results=[
            ("terminal-bench/fix-git", {"passed": True, "duration_s": 12.0, "status": "scored"}),
            ("terminal-bench/hello-world", {"passed": False, "duration_s": 8.0, "status": "scored"}),
        ],
    )
    text = _render(_metrics_table(store, "react"))
    assert "ReACT fallback" in text and reason in text and "1 task(s)" in text
    # Without a fallback there is no column of dashes.
    store.persist_run(run_id="plain", metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
                      task_results=[("terminal-bench/a", {"passed": True, "duration_s": 1.0,
                                                          "status": "scored"})])
    assert "ReACT" not in _render(_metrics_table(store, "plain"))


def test_throughput_counts_only_the_tasks_that_ran(store):
    store.persist_run(
        run_id="mixed", metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
        task_results=[
            ("terminal-bench/a", {"passed": False, "duration_s": 30.0, "status": "scored"}),
            ("terminal-bench/b", {"passed": False, "duration_s": 0.1, "status": "error"}),
        ],
    )
    text = " ".join(_render(_metrics_table(store, "mixed")).split())
    # 1 task in 30 s, not 2 in 30.1 s.
    assert "Throughput: 2.00 tasks/min over the 1 task(s) that ran; 1 ended in an error" in text
    assert "ERROR" in text


def test_a_run_whose_every_task_errored_has_no_throughput(store):
    # Validation: one task failed at provisioning in 0.04 s and read as 1670 tasks/min.
    store.persist_run(
        run_id="dead", metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
        task_results=[("terminal-bench/a", {"passed": False, "duration_s": 0.036,
                                            "status": "error"})],
    )
    text = " ".join(_render(_metrics_table(store, "dead")).split())
    assert "No throughput: every task ended in an execution error." in text
    assert "tasks/min" not in text


def test_metrics_table_is_none_for_a_run_with_no_tasks(store):
    store.persist_run(run_id="empty", metadata={"start_time": 1, "benchmark_id": "x"})
    assert _metrics_table(store, "empty") is None


def test_telemetry_list_shows_advertised_events_and_the_profile_cross_reference():
    result = CliRunner().invoke(app, ["telemetry", "list"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "Advertised events" in result.output
    assert "perf_stat" in result.output
    # The footer is computed from installed profiles against installed plugins.
    assert ("Not advertised by any installed plugin" in result.output
            or "advertised by some installed plugin" in result.output)
    assert "agentsysperf preflight" in result.output


_STOPPED = ("after turn 2 and 1 command(s): Empty model reply twice in a row "
            "(finish_reason=length); with finish_reason=length the output budget went to "
            "reasoning: raise AGENTSYSPERF_LLM_MAX_TOKENS")


def test_metrics_table_names_the_tasks_whose_loop_stopped_early(store):
    store.persist_run(
        run_id="stopped", metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                                    "stopped_early_tasks": {"terminal-bench/fix-git": _STOPPED}},
        task_results=[
            ("terminal-bench/fix-git", {"passed": True, "duration_s": 12.0, "status": "scored"}),
            ("terminal-bench/hello-world", {"passed": True, "duration_s": 8.0, "status": "scored"}),
        ],
    )
    text = _render(_metrics_table(store, "stopped"))
    assert "Stopped early" in text and "after turn 2 and 1 command(s)" in text
    assert "1 task(s)" in text
    store.persist_run(run_id="ran-out", metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
                      task_results=[("terminal-bench/a", {"passed": True, "duration_s": 1.0,
                                                          "status": "scored"})])
    assert "Stopped early" not in _render(_metrics_table(store, "ran-out"))


def test_db_show_names_the_tasks_whose_loop_stopped_early(store, monkeypatch):
    store.persist_run(
        run_id="stopped-show",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                  "stopped_early_tasks": {"terminal-bench/fix-git": _STOPPED}},
        task_results=[("terminal-bench/fix-git", {"passed": True, "duration_s": 1.0,
                                                  "status": "scored"})],
    )
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    result = CliRunner().invoke(app, ["db", "show", "stopped-show"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "stopped early: 1 task(s): terminal-bench/fix-git" in result.output
