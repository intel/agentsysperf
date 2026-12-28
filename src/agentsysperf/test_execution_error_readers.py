#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Every reader of a stored run leaves execution errors out of the pass rate.

`agentsysperf run` stores a task whose agent never reached the model with status
``error`` and prints it as one; the other readers counted ``passed`` over every row,
so a dead endpoint's run read as a genuine 0/2. The runs here are made the way
`agentsysperf run -b terminal-bench` makes them: run_benchmark with the Terminal-Bench
adapter, the real litellm agent and litellm itself against a local endpoint, with only
the task environment and the oracle faked (agent_loops/test_litellm_unmocked.py).

* ``dead``: the endpoint answers HTTP 500, so both tasks are errors.
* ``mixed``: task a runs a command, submits and passes; task b's calls get HTTP 500.
* ``scored``: both tasks run a command and submit, and the oracle says 0.
* ``unauthorized``: the endpoint answers HTTP 401, so the run stops at task a (an error)
  and stores task b as not run, with no duration.

Run: pytest src/agentsysperf/test_execution_error_readers.py -q
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from agentsysperf.agent_loops.test_litellm_unmocked import (
    _Endpoint,
    _fake_terminal_bench,
    _tool_reply,
)
from agentsysperf.storage.task_outcomes import TaskCounts, task_counts, without_tasks


@pytest.fixture(autouse=True)
def _no_cluster(no_cluster):
    """The pages discover nodes with kubectl; a test reaches no cluster."""


def _solve_unless_b(n: int, body: Dict[str, Any]):
    """A command, then submit; HTTP 500 for every call of task b."""
    if any("do b" in str(m.get("content")) for m in body["messages"]):
        return 500, {"error": {"message": "upstream down", "code": 500}}
    acted = any(m.get("role") == "assistant" for m in body["messages"])
    return _tool_reply(n, "submit" if acted else "shell",
                       {} if acted else {"command": "echo hi"})


#: The RunSummary run_benchmark returned for each seeded run that finished.
_SUMMARIES: Dict[str, Any] = {}


@pytest.fixture(scope="module")
def seeded(module_store_factory):
    """A store holding the runs above."""
    from agentsysperf import run_driver as rd

    store = module_store_factory()
    runs = {"dead": (dict(status=500, message="upstream down"), 0.0),
            "mixed": (dict(reply=_solve_unless_b), 1.0),
            "scored": (dict(reply=_solve_unless_b), 0.0),
            "unauthorized": (dict(status=401, message="invalid api key"), 0.0)}
    with pytest.MonkeyPatch.context() as mp:
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                    "all_proxy"):
            mp.delenv(var, raising=False)
        mp.setenv("NO_PROXY", "127.0.0.1,localhost")
        mp.setenv("no_proxy", "127.0.0.1,localhost")
        for run_id, (endpoint, reward) in runs.items():
            tasks = ("a", "b") if run_id != "scored" else ("a", "c")
            _fake_terminal_bench(mp, tasks, reward)
            cfg = rd.RunConfig(
                benchmark="terminal_bench", agent="litellm", model="openai/test-model",
                api_key="test-key", run_id=run_id, max_turns=10, profile="minimal")
            with _Endpoint(**endpoint) as ep:
                cfg.api_base = ep.base_url
                try:
                    _SUMMARIES[run_id] = rd.run_benchmark(cfg, store=store, stamp=1)
                except rd.RunAbortedError:
                    assert run_id == "unauthorized"
    statuses = {r: sorted(t["status"] for t in store.query_tasks(r)) for r in runs}
    assert statuses == {"dead": ["error", "error"], "mixed": ["error", "scored"],
                        "scored": ["scored", "scored"], "unauthorized": ["error", "error"]}, statuses
    return store


# ── the counting rule ──────────────────────────────────────────────────────────

def test_the_pass_rate_is_over_the_scored_tasks(seeded):
    assert task_counts(seeded.query_tasks("dead")) == TaskCounts(2, 0, errors=2)
    assert task_counts(seeded.query_tasks("mixed")) == TaskCounts(2, 1, errors=1)
    assert task_counts(seeded.query_tasks("scored")) == TaskCounts(2, 0)
    assert TaskCounts(2, 0, errors=2).summary(rate=True) == "none scored, 2 execution errors"
    assert TaskCounts(2, 1, errors=1).summary(rate=True) == "1/1 passed (100%), 1 execution error"
    assert TaskCounts(2, 0).summary(rate=True) == "0/2 passed (0%)"
    assert TaskCounts(3, 1, unscored=1).summary() == "1/2 passed, 1 unscored"


def test_rows_without_a_status_count_as_they_always_did():
    """Rows stored before task_results.status existed carry NULL: nothing says they did
    not run, so they stay in the denominator."""
    assert task_counts([{"passed": 1, "status": None}, {"passed": 0}]) == TaskCounts(2, 1)


def test_an_errored_tasks_records_are_the_ones_left_out():
    recs = [{"span_id": s} for s in ("t/a", "t/a/turn_0_llm", "t/ab", "t/b/admit", "run")]
    assert [r["span_id"] for r in without_tasks(recs, {"t/a", "t/b"})] == ["t/ab", "run"]
    assert without_tasks(recs, set()) == recs


# ── agentsysperf report ────────────────────────────────────────────────────────

def _md(store, run_id, tmp_path):
    from agentsysperf.reporting import MarkdownReportGenerator

    out = tmp_path / f"{run_id}.md"
    MarkdownReportGenerator().generate_report(run_id=run_id, store=store, output_path=out)
    return out.read_text()


def test_the_markdown_report_does_not_give_a_dead_endpoint_a_scored_header(seeded, tmp_path):
    dead = _md(seeded, "dead", tmp_path)
    assert "- **Tasks:** none scored, 2 execution errors" in dead
    assert "passed (0%)" not in dead
    assert "- **Execution errors:** 2 of 2 task(s)" in dead
    rows = [ln for ln in dead.splitlines() if ln.startswith("| terminal-bench/")]
    assert len(rows) == 2
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[1:3] == ["error", "—"], "status error, and no ✗ that reads as a wrong answer"
        assert cells[-1].startswith("model generation failed 3 times: ")
        assert "upstream down" in cells[-1]

    mixed = _md(seeded, "mixed", tmp_path)
    assert "- **Tasks:** 1/1 passed (100%), 1 execution error" in mixed
    assert "| terminal-bench/a | scored | ✓ |" in mixed

    scored = _md(seeded, "scored", tmp_path)
    assert "- **Tasks:** 0/2 passed (0%)" in scored
    assert "Execution errors" not in scored and "| Error |" not in scored
    assert "| terminal-bench/a | scored | ✗ |" in scored


def test_the_pptx_title_slide_and_task_table_count_errors_apart(seeded, tmp_path):
    pptx = pytest.importorskip("pptx")
    XeonPowerPointGenerator = pytest.importorskip(
        "agentsysperf_intel.reporting").XeonPowerPointGenerator

    out = XeonPowerPointGenerator().generate_report(
        run_id="mixed", store=seeded, output_path=tmp_path / "mixed.pptx")
    deck = pptx.Presentation(str(out))
    text = "\n".join(shape.text_frame.text for slide in deck.slides for shape in slide.shapes
                     if shape.has_text_frame)
    assert "Passed: 1 of 1 scored (100%)" in text and "Failed: 0" in text
    assert "Execution errors: 1 (not scored)" in text
    cells = {shape.table.cell(r, 0).text: shape.table.cell(r, 2).text
             for slide in deck.slides for shape in slide.shapes if shape.has_table
             for r in range(1, len(shape.table.rows))}
    assert cells == {"terminal-bench/a": "PASS", "terminal-bench/b": "ERROR"}


def test_the_pptx_renders_a_run_that_stopped_before_its_last_task(seeded, tmp_path):
    """A task the run never got to has no duration; formatting None ended the deck."""
    pptx = pytest.importorskip("pptx")
    XeonPowerPointGenerator = pytest.importorskip(
        "agentsysperf_intel.reporting").XeonPowerPointGenerator

    assert {t["task_id"]: t["duration_s"] for t in seeded.query_tasks("unauthorized")}[
        "terminal-bench/b"] is None
    out = XeonPowerPointGenerator().generate_report(
        run_id="unauthorized", store=seeded, output_path=tmp_path / "unauthorized.pptx")
    deck = pptx.Presentation(str(out))
    rows = {shape.table.cell(r, 0).text: (shape.table.cell(r, 2).text, shape.table.cell(r, 3).text)
            for slide in deck.slides for shape in slide.shapes if shape.has_table
            for r in range(1, len(shape.table.rows))}
    assert rows["terminal-bench/b"] == ("ERROR", "N/A")


# ── agentsysperf db ls ─────────────────────────────────────────────────────────

def test_db_ls_shows_passed_over_scored_and_the_errors(seeded, monkeypatch):
    from typer.testing import CliRunner

    from agentsysperf.cli import app

    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", seeded.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    res = CliRunner().invoke(app, ["db", "ls"], env={"COLUMNS": "250"})
    assert res.exit_code == 0, res.output
    rows = {cells[0]: cells[-3:] for line in res.output.splitlines()
            if (cells := [c.strip() for c in line.strip("│ ").split("│")])
            and cells[0] in ("dead", "mixed", "scored", "unauthorized")}
    assert rows == {"dead": ["2", "0/0", "2"], "mixed": ["2", "1/1", "1"],
                    "scored": ["2", "0/2", "—"], "unauthorized": ["2", "0/0", "2"]}


# ── the analyzers ──────────────────────────────────────────────────────────────

def test_no_analyzer_reads_an_errored_tasks_spans(seeded):
    """The dead endpoint's failed calls were diagnosed as the workload: breakdown said
    inference_dominant 90% and the phase profiler phase_profile_reason 90%."""
    assert seeded.query_verdicts("dead") == []
    assert seeded.get_run("dead")["metadata"]["analysis_excluded_tasks"] == [
        "terminal-bench/a", "terminal-bench/b"]
    silent = dict(_SUMMARIES["dead"].coverage.analyzers_silent)
    assert silent and set(silent.values()) == {
        "not run: every task ended in an execution error"}

    mixed = seeded.query_verdicts("mixed")
    assert mixed, "the task that ran is still analyzed"
    assert not [v for v in mixed if str(v.get("task_id")).startswith("terminal-bench/b")]
    assert seeded.get_run("mixed")["metadata"]["analysis_excluded_tasks"] == ["terminal-bench/b"]
    assert seeded.get_run("scored")["metadata"]["analysis_excluded_tasks"] is None


def test_the_report_says_which_verdicts_left_the_errored_tasks_out(seeded, store, tmp_path):
    assert "_No analyzer ran: every task ended in an execution error._" in _md(
        seeded, "dead", tmp_path)
    assert "_Left out of the analysis: the 1 task(s) in status error._" in _md(
        seeded, "mixed", tmp_path)
    assert "Left out of the analysis" not in _md(seeded, "scored", tmp_path)

    # A run analyzed before: its verdicts include the errored task's spans.
    from agentsysperf.protocols import AnalysisResult

    store.store_run_metadata(run_id="old", metadata={"start_time": 1, "execution_failures": 1})
    store.store_task_result(run_id="old", task_id="t", result={
        "passed": False, "status": "error", "error": "pod never became Ready"})
    store.store_analysis_results(run_id="old", results=[AnalysisResult(
        analyzer_name="phase_profiler", verdict="phase_profile_admit", confidence=0.9,
        evidence={})])
    store._get_connection().commit()
    old = _md(store, "old", tmp_path)
    assert "phase_profile_admit" in old
    assert "_Stored before execution errors were left out of the analysis: these verdicts " \
           "include the spans of the 1 task(s) in status error" in old


# ── the dashboards' Terminal-Bench > Agent Performance page ────────────────────

_ROOT = Path(__file__).resolve().parents[2]


def _page(app: str, store, monkeypatch, run=None):
    """Render the Agent Performance page of *app* over *store*, on *run* when given."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    if not (_ROOT / app).exists():
        pytest.skip(f"{app} is not in this checkout")
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    st.cache_data.clear()  # the loaders' cache outlives one AppTest
    at = AppTest.from_file(str(_ROOT / app), default_timeout=180)
    at.session_state["nav_page"] = "Terminal-Bench::Agent Performance"
    at.run()
    if run is not None:
        at.selectbox(key="tb2_run").set_value(run).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _task_table(at):
    (df,) = [d.value for d in at.dataframe if {"Task", "Status"} <= set(d.value.columns)]
    return {row["Task"]: row for _, row in df.iterrows()}


def _infos(at):
    return [e.value or "" for kind in (at.warning, at.info, at.caption) for e in kind]


def test_agent_performance_marks_the_errored_tasks_and_profiles_the_rest(seeded, monkeypatch):
    at = _page("multinode_demo.py", seeded, monkeypatch, run="mixed")
    tasks = _task_table(at)
    assert tasks["a"]["Status"] == "scored" and tasks["a"]["Error"] == "—"
    assert tasks["b"]["Status"] == "error"
    assert tasks["b"]["Error"].startswith("model generation failed 3 times: ")
    texts = _infos(at)
    assert any(t.startswith("**1 of 2 task(s) ended in an execution error** (b)") for t in texts)
    assert "Data source: `mixed`, leaving out the 1 task(s) in status `error`" in texts


def test_agent_performance_draws_no_phase_profile_for_a_dead_endpoint(seeded, monkeypatch):
    """It said 'Inference dominates (100% wall-clock) ... Top solution: Speculative
    decoding' about two tasks whose every model call had failed."""
    at = _page("multinode_demo.py", seeded, monkeypatch, run="dead")
    assert {t: r["Status"] for t, r in _task_table(at).items()} == {"a": "error", "b": "error"}
    texts = _infos(at)
    assert any(t.startswith("Every task of `dead` ended in an execution error") for t in texts)
    assert not any("Inference dominates" in t for t in texts)


def test_demo_app_agent_performance_marks_the_errored_tasks(seeded, monkeypatch):
    # demo_app reads the newest run: `unauthorized`, whose task a errored and task b never ran.
    at = _page("demo_app.py", seeded, monkeypatch)
    assert _task_table(at)["a"]["Status"] == "error"
    texts = _infos(at)
    assert any(t.startswith("**2 of 2 task(s) ended in an execution error** (a, b)") for t in texts)
    assert any(t.startswith("Every task of `unauthorized` ended in an execution error") for t in texts)


def test_run_level_pass_labels_count_over_the_scored_tasks(seeded):
    """From the runs row, as `db ls`, Start Here and the launch result read it."""
    from agentsysperf.dashboard.start_here import _last_characterize
    from agentsysperf.storage.task_outcomes import run_counts

    assert run_counts(seeded.get_run("dead")).summary() == "none scored, 2 execution errors"
    assert run_counts(seeded.get_run("mixed")).summary() == "1/1 passed, 1 execution error"
    assert run_counts(seeded.get_run("scored")).passed_label() == "0/2"
    # Start Here's last single run is the newest: `unauthorized`, both tasks errored.
    passed = _last_characterize(seeded)["metrics"][0]
    assert passed == ("Passed", "0/0", "litellm · 2 execution errors")


def test_a_rungs_pass_label_counts_over_its_scored_task_runs():
    """The Concurrency Ladder result tiles (Start Here, the launch page) put this beside
    the rung's tasks/h."""
    from agentsysperf.storage.task_outcomes import rung_counts

    rung = {"rung": 2, "tasks": 2, "failed": 1, "passed": 0, "unscored": 0}
    assert rung_counts(rung).summary() == "0/1 passed, 1 execution error"
    assert rung_counts({**rung, "failed": 0}).summary() == "0/2 passed"


def test_the_ladder_page_shows_no_per_task_cost_for_a_rung_in_which_nothing_executed(
        store, monkeypatch):
    """Its per-task figures divide by the task runs that executed, so a rung whose every
    task run errored has none (None), and the Per rung table shows a blank, not a 0."""
    import pandas as pd
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    if not (_ROOT / "multinode_demo.py").exists():
        pytest.skip("multinode_demo.py is not in this checkout")
    sched = {"backend": "sandbox", "backend_cpus": 288, "mode": "unpinned"}
    for run_id, slots, errored in (("lad_n1_s0_a", 1, 0), ("lad_n2_s0_a", 2, 1),
                                   ("lad_n2_s1_b", 2, 1)):
        store.store_run_metadata(run_id=run_id, metadata={
            "start_time": 100, "end_time": 160, "total_tasks": 1, "passed_tasks": 1 - errored,
            "execution_failures": errored,
            "stream_scheduling": {**sched, "requested_slots": slots}})
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    st.cache_data.clear()
    at = AppTest.from_file(str(_ROOT / "multinode_demo.py"), default_timeout=180)
    at.session_state["nav_page"] = "Agent Concurrency::Concurrency Ladder"
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    (table,) = [d.value for d in at.dataframe if "container CPU-s/task" in d.value.columns]
    by_rung = {int(r["N"]): r for _, r in table.iterrows()}
    assert by_rung[1]["container CPU-s/task"] == 0.0 and by_rung[1]["granted core-s/task"] == 60.0
    assert (by_rung[2]["tasks"], by_rung[2]["errors"]) == (2, 2)
    assert pd.isna(by_rung[2]["container CPU-s/task"]) and pd.isna(by_rung[2]["granted core-s/task"])
