#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""MarkdownReportGenerator + `agentsysperf report` CLI.

Run: pytest src/agentsysperf/reporting/test_markdown_report.py -q
"""
from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from agentsysperf.cli import app
from agentsysperf.protocols import AnalysisResult, MeasurementRecord, ReportGenerator
from agentsysperf.reporting import MarkdownReportGenerator

runner = CliRunner()


def _seed(store):
    store.store_run_metadata(run_id="r", metadata={
        "start_time": 1, "benchmark_id": "terminal-bench", "model": "gpt-4o-mini",
        "hardware_sku": "Granite Rapids test-sku", "owner_id": "testuser",
        "optimization_profile": "amx_bf16"})
    store.store_task_result(run_id="r", task_id="largest-eigenval",
                           result={"passed": True, "duration_s": 12.5})
    store.store_task_result(run_id="r", task_id="log-summary",
                           result={"passed": False, "duration_s": 4.0})
    store.store_measurements(run_id="r", records=[
        MeasurementRecord(span_id="r::largest-eigenval", layer="l3",
                          payload={"ipc": 3.2, "cache_miss_pct": 5.0})])
    store.store_analysis_results(run_id="r", results=[
        AnalysisResult(analyzer_name="cpu_bound", verdict="core_bound",
                       confidence=0.9, evidence={}, recommendations=[], span_id="largest-eigenval")])
    store._get_connection().commit()


def test_protocol_conformance():
    assert isinstance(MarkdownReportGenerator(), ReportGenerator)


def test_markdown_report_content(tmp_path, store):
    _seed(store)
    out = tmp_path / "r.md"
    MarkdownReportGenerator().generate_report(run_id="r", store=store, output_path=out)
    text = out.read_text()
    # header + summary
    assert "# AgentSysPerf Report" in text and "`r`" in text
    assert "1/2 passed" in text
    assert "Granite Rapids test-sku" in text
    # provenance (only-present rows)
    assert "amx_bf16" in text and "testuser" in text
    # task table with hw metrics joined from measurements
    assert "largest-eigenval" in text and "3.2" in text
    # verdict
    assert "cpu_bound" in text and "core_bound" in text


def test_report_handles_empty_run(tmp_path, store):
    store.store_run_metadata(run_id="empty", metadata={"start_time": 0})
    store._get_connection().commit()
    out = tmp_path / "e.md"
    MarkdownReportGenerator().generate_report(run_id="empty", store=store, output_path=out)
    text = out.read_text()
    assert "No task results recorded" in text


def test_cli_report_md(tmp_path, monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    _seed(store)
    out = tmp_path / "cli.md"
    res = runner.invoke(app, ["report", "r", "--format", "md", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.exists() and "AgentSysPerf Report" in out.read_text()


def test_cli_report_missing_run(tmp_path, monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    res = runner.invoke(app, ["report", "nope", "--format", "md"])
    assert res.exit_code == 1


def test_cli_report_bad_format(tmp_path, monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    _seed(store)
    res = runner.invoke(app, ["report", "r", "--format", "html"])
    assert res.exit_code == 2
    assert "no installed report generator produces 'html'" in res.output


def test_pptx_without_a_plugin_points_at_the_intel_plugin(monkeypatch):
    from agentsysperf import cli

    monkeypatch.setattr(cli, "discover_report_generators", lambda: {})
    import pytest
    with pytest.raises(ValueError, match="plugins/intel"):
        cli._pick_report_generator("pptx")


# ── per-task verdicts are distinguishable; no fabricated model ──


def _seed_multitask(store):
    """Two tasks, one per-task analyzer — the shape that rendered as duplicates."""
    store.store_run_metadata(run_id="m", metadata={
        "start_time": 1, "benchmark_id": "synthetic-cpu"})
    for tid in ("linalg", "compile"):
        store.store_task_result(run_id="m", task_id=tid,
                                result={"passed": True, "duration_s": 3.0})
    store.store_analysis_results(run_id="m", results=[
        AnalysisResult(analyzer_name="cpu_bound", verdict="core_bound",
                       confidence=0.92, evidence={}, span_id="linalg"),
        AnalysisResult(analyzer_name="cpu_bound", verdict="core_bound",
                       confidence=0.92, evidence={}, span_id="compile"),
    ])
    store._get_connection().commit()


def test_verdict_rows_name_their_task(tmp_path, store):
    """Two same-verdict rows must be distinguishable.

    Before: both rows rendered as `| cpu_bound | core_bound | 92% |`, so a
    12-task run looked like a duplication bug rather than per-task results.
    """
    _seed_multitask(store)
    out = tmp_path / "m.md"
    MarkdownReportGenerator().generate_report(run_id="m", store=store, output_path=out)

    verdict_rows = [
        ln for ln in out.read_text().splitlines()
        if ln.startswith("|") and "cpu_bound" in ln
    ]
    assert len(verdict_rows) == 2, verdict_rows
    assert len(set(verdict_rows)) == 2, f"rows are indistinguishable: {verdict_rows}"
    assert any("linalg" in r for r in verdict_rows)
    assert any("compile" in r for r in verdict_rows)


def test_no_model_row_when_the_run_called_no_llm(tmp_path, store):
    """A no-LLM run must not advertise a model.

    `synthetic_cpu` uses NoOpAgentInvoker, but RunConfig.model carries a default
    regardless, so every synthetic report printed `Model: gpt-4o-mini`.
    """
    _seed_multitask(store)  # metadata has no "model" key
    out = tmp_path / "m.md"
    MarkdownReportGenerator().generate_report(run_id="m", store=store, output_path=out)

    text = out.read_text()
    assert "**Model:**" not in text
    assert "gpt-4o-mini" not in text


def test_model_row_still_shown_when_a_model_was_used(tmp_path, store):
    """The omission must be conditional, not a removal of the field."""
    _seed(store)
    out = tmp_path / "r.md"
    MarkdownReportGenerator().generate_report(run_id="r", store=store, output_path=out)

    assert "**Model:** gpt-4o-mini" in out.read_text()


def test_run_scoped_verdict_is_labelled_not_blank(tmp_path, store):
    """A verdict with no task gets an explicit label, not an empty cell."""
    store.store_run_metadata(run_id="w", metadata={"start_time": 1})
    store.store_task_result(run_id="w", task_id="t", result={"passed": True})
    store.store_analysis_results(run_id="w", results=[
        AnalysisResult(analyzer_name="scaling", verdict="knee_at_4",
                       confidence=0.8, evidence={})])
    store._get_connection().commit()
    out = tmp_path / "w.md"
    MarkdownReportGenerator().generate_report(run_id="w", store=store, output_path=out)

    row, = [
        ln for ln in out.read_text().splitlines()
        if ln.startswith("|") and "scaling" in ln
    ]
    assert "_run-wide_" in row


def test_the_report_names_a_scored_task_whose_agent_loop_stopped_early(tmp_path, store):
    why = ("after turn 2 and 1 command(s): Empty model reply twice in a row "
           "(finish_reason=length)")
    store.persist_run(
        run_id="se", metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                               "stopped_early_tasks": {"terminal-bench/a": why}},
        task_results=[(f"terminal-bench/{t}", {"passed": True, "duration_s": 1.0,
                                               "status": "scored"}) for t in ("a", "b")],
    )
    out = MarkdownReportGenerator().generate_report(run_id="se", store=store,
                                                    output_path=tmp_path / "se.md")
    text = out.read_text()

    assert "2/2 passed (100%)" in text
    assert "- **Stopped early:** 1 task(s) whose agent loop ended before it submitted" in text
    (row_a,) = [ln for ln in text.splitlines() if ln.startswith("| terminal-bench/a ")]
    (row_b,) = [ln for ln in text.splitlines() if ln.startswith("| terminal-bench/b ")]
    assert why in row_a and row_b.endswith("| — |")
    assert "Stopped early |" in text


def test_the_report_has_no_stopped_early_column_when_no_loop_stopped_early(tmp_path, store):
    _seed(store)
    text = MarkdownReportGenerator().generate_report(
        run_id="r", store=store, output_path=tmp_path / "r.md").read_text()
    assert "Stopped early" not in text


def test_the_report_names_the_build_that_measured_the_run(tmp_path, store):
    """The image records which commit drove a run (runs.metadata.provenance), and the
    Provenance table showed only AgentSysPerf version, the same for every commit."""
    store.persist_run(
        run_id="built", metadata={
            "start_time": 1, "benchmark_id": "terminal-bench", "agentsysperf_version": "2.0.0rc1",
            "provenance": {"source_ref": "v2.0.0rc1-5-g4567cdef",
                           "image_source_ref": "v2.0.0rc1-7-g89abcdef-dirty",
                           "driver_image": "agentsysperf-driver:2.0.0rc1",
                           "chart": "agentsysperf-driver-0.2.3"}},
        task_results=[("terminal-bench/fix-git", {"passed": True, "status": "scored"})])
    out = tmp_path / "built.md"
    MarkdownReportGenerator().generate_report(run_id="built", store=store, output_path=out)
    text = out.read_text()
    # Stored before 2.0.0rc5: source_ref was the contract's, image_source_ref the running
    # image's. Read in today's terms, the image's is the source. 2.0.0rc4's chart passed
    # only the contract's image, so that is what driver_image holds, not what ran.
    assert "| Source ref | v2.0.0rc1-7-g89abcdef-dirty |" in text
    assert "| Contract source ref | v2.0.0rc1-5-g4567cdef |" in text
    assert "| Contract driver image | agentsysperf-driver:2.0.0rc1 |" in text
    assert "| Driver image |" not in text
    store.persist_run(
        run_id="other", metadata={
            "start_time": 1, "benchmark_id": "terminal-bench", "agentsysperf_version": "2.0.0rc5",
            "provenance": {"source_ref": "v2.0.0rc1-7-g89abcdef",
                           "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
                           "driver_image": "agentsysperf-driver:pr-89abcdef",
                           "contract_driver_image": "agentsysperf-driver:2.0.0rc1",
                           "chart": "agentsysperf-driver-0.2.4"}},
        task_results=[("terminal-bench/fix-git", {"passed": True, "status": "scored"})])
    MarkdownReportGenerator().generate_report(run_id="other", store=store, output_path=out)
    text = out.read_text()
    assert "| Source ref | v2.0.0rc1-7-g89abcdef |" in text
    assert "| Contract source ref | v2.0.0rc1-5-g4567cdef |" in text
    assert "| Driver image | agentsysperf-driver:pr-89abcdef |" in text
    assert "| Contract driver image | agentsysperf-driver:2.0.0rc1 |" in text
    # A host run records none: no row says "—" for it.
    _seed(store)
    MarkdownReportGenerator().generate_report(run_id="r", store=store, output_path=out)
    assert "Source ref" not in out.read_text()
