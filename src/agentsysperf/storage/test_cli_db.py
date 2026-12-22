#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`agentsysperf db ls/show/rm` against the canonical store.

The CLI resolves its store from ``$AGENTSYSPERF_STORE_DSN``; each test points
that env var at the isolated ``store`` fixture's DSN so the CLI and the test's
seeding share one schema.

Run: pytest src/agentsysperf/storage/test_cli_db.py -q
"""
from __future__ import annotations

from typer.testing import CliRunner

from agentsysperf.cli import app
from agentsysperf.protocols import MeasurementRecord

runner = CliRunner()


def _seed(store):
    store.store_run_metadata(run_id="run_a", metadata={
        "start_time": 100, "benchmark_id": "terminal-bench", "model": "gpt-4o-mini",
        "total_tasks": 2, "passed_tasks": 1, "owner_id": "testuser"})
    store.store_task_result(run_id="run_a", task_id="t1", result={"passed": True})
    store.store_measurements(run_id="run_a", records=[
        MeasurementRecord(span_id="run_a::t1", layer="l1", payload={"ipc": 1.0})])
    store._get_connection().commit()


def test_db_ls(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    _seed(store)
    # Wide enough for the eight columns: at rich's default 80 the table folds the
    # cells across lines (overflow="fold"), and the run id no longer reads as one word.
    res = runner.invoke(app, ["db", "ls"], env={"COLUMNS": "250"})
    assert res.exit_code == 0, res.output
    assert "run_a" in res.output and "terminal-bench" in res.output


def test_db_ls_empty(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    res = runner.invoke(app, ["db", "ls"])
    assert res.exit_code == 0
    assert "No runs" in res.output


def test_db_show(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    _seed(store)
    res = runner.invoke(app, ["db", "show", "run_a"])
    assert res.exit_code == 0, res.output
    assert "terminal-bench" in res.output
    assert "'l1': 1" in res.output or "l1" in res.output


def test_db_show_missing(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    _seed(store)
    res = runner.invoke(app, ["db", "show", "nope"])
    assert res.exit_code == 1


def test_db_rm_with_yes(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    _seed(store)
    res = runner.invoke(app, ["db", "rm", "run_a", "--yes"])
    assert res.exit_code == 0, res.output
    assert "Deleted 1" in res.output
    # gone + cascaded
    assert store.get_run("run_a") is None
    assert store.query_measurements("run_a") == []


def test_db_rm_aborts_without_confirm(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    _seed(store)
    res = runner.invoke(app, ["db", "rm", "run_a"], input="n\n")
    assert res.exit_code != 0  # aborted
    assert store.get_run("run_a") is not None, "run deleted despite abort"


def _show(store, monkeypatch, run_id):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    res = runner.invoke(app, ["db", "show", run_id], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    return res.output


def test_db_show_keeps_an_execution_error_out_of_the_pass_rate(store, monkeypatch):
    """`db show` printed total_tasks 2 and passed_tasks 0 and nothing else, so a run whose
    endpoint died read as a scored 0/2. It counts as db ls and the report do now: over the
    scored tasks, with each task's status and the error beside it."""
    store.persist_run(
        run_id="mixed",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench", "total_tasks": 2,
                  "passed_tasks": 0, "execution_failures": 1, "status": "complete"},
        task_results=[
            ("terminal-bench/fix-git", {"passed": False, "status": "error",
                                        "error": "model generation failed 3 times: [500] down"}),
            ("terminal-bench/hello-world", {"passed": False, "status": "scored", "reward": 0.0}),
        ])
    out = _show(store, monkeypatch, "mixed")
    assert "tasks: 2, 0/1 passed (0%), 1 execution error" in out
    assert "terminal-bench/fix-git: error: model generation failed 3 times: [500] down" in out
    assert "terminal-bench/hello-world: scored, failed" in out
    assert "passed_tasks" not in out and "total_tasks" not in out


def test_db_show_says_a_run_with_only_errors_scored_nothing_and_why_it_aborted(store, monkeypatch):
    store.persist_run(
        run_id="dead",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench", "total_tasks": 2,
                  "passed_tasks": 0, "execution_failures": 2, "status": "aborted",
                  "abort_reason": "the endpoint answered 401: check OPENAI_API_KEY"},
        task_results=[
            ("terminal-bench/fix-git", {"passed": False, "status": "error",
                                        "error": "HTTP 401 from the endpoint"}),
            ("terminal-bench/hello-world", {"passed": False, "status": "error",
                                            "error": "not run: the endpoint answered 401"}),
        ])
    out = _show(store, monkeypatch, "dead")
    assert "tasks: 2, none scored, 2 execution errors" in out
    assert "abort reason: the endpoint answered 401: check OPENAI_API_KEY" in out
    assert "terminal-bench/hello-world: error: not run: the endpoint answered 401" in out


def test_db_show_names_the_build_that_measured_the_run(store, monkeypatch):
    store.persist_run(
        run_id="built",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                  "provenance": {"source_ref": "v2.0.0rc1-5-g4567cdef",
                                 "driver_image": "agentsysperf-driver:2.0.0rc1",
                                 "chart": "agentsysperf-driver-0.2.4"}},
        task_results=[("terminal-bench/fix-git", {"passed": True, "status": "scored"})])
    out = _show(store, monkeypatch, "built")
    assert "source_ref: v2.0.0rc1-5-g4567cdef" in out
    assert "driver_image: agentsysperf-driver:2.0.0rc1" in out
    assert "contract_" not in out, "not recorded, not shown"
    # Another image than the contract's: what ran, and the contract's beside it.
    store.persist_run(
        run_id="other",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                  "provenance": {"source_ref": "v2.0.0rc1-7-g89abcdef",
                                 "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
                                 "driver_image": "agentsysperf-driver:pr-89abcdef",
                                 "contract_driver_image": "agentsysperf-driver:2.0.0rc1",
                                 "chart": "agentsysperf-driver-0.2.4"}},
        task_results=[("terminal-bench/fix-git", {"passed": True, "status": "scored"})])
    out = _show(store, monkeypatch, "other")
    assert "  source_ref: v2.0.0rc1-7-g89abcdef" in out
    assert "contract_source_ref: v2.0.0rc1-5-g4567cdef" in out
    assert "  driver_image: agentsysperf-driver:pr-89abcdef" in out
    assert "contract_driver_image: agentsysperf-driver:2.0.0rc1" in out
    # A record from before 2.0.0rc5, a run on toolkit.image under 2.0.0rc4's chart (the
    # contract's ref as source_ref, the image's beside it, the contract's image as
    # driver_image), reads in the same terms: that image is the contract's.
    store.persist_run(
        run_id="old",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench",
                  "provenance": {"source_ref": "v2.0.0rc1-5-g4567cdef",
                                 "image_source_ref": "v2.0.0rc1-7-g89abcdef",
                                 "driver_image": "agentsysperf-driver:2.0.0rc1",
                                 "chart": "agentsysperf-driver-0.2.3"}},
        task_results=[("terminal-bench/fix-git", {"passed": True, "status": "scored"})])
    out = _show(store, monkeypatch, "old")
    assert "  source_ref: v2.0.0rc1-7-g89abcdef" in out
    assert "contract_source_ref: v2.0.0rc1-5-g4567cdef" in out
    assert "contract_driver_image: agentsysperf-driver:2.0.0rc1" in out
    assert "  driver_image:" not in out, "which image ran was not recorded"
