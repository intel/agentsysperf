#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Dashboard pages that read the result store render on a host that has none, and
an empty page names a command that fills it.

A fresh host has no results.db, and neither has a fresh dashboard-chart install (a
SQLite store on an empty hostPath). A read-only SQLite store opens its file lazily, so
the failure shows at the first query, not at ``open_store``: a page that queries outside
its own guard fails with "unable to open database file" where it should say there is
nothing to show yet.

Rendered with ``AppTest`` against the real ``multinode_demo.py`` (the dashboard image's
entrypoint), so this is a checkout invariant and skips when that file is absent.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

_ROOT = Path(__file__).resolve().parents[3]
_APP = _ROOT / "multinode_demo.py"
#: Both dashboards, for the pages they share.
_APPS = [pytest.param(_ROOT / name, id=name, marks=pytest.mark.skipif(
    not (_ROOT / name).exists(), reason=f"{name} is not in this checkout"))
    for name in ("demo_app.py", "multinode_demo.py")]

#: The synthetic-cpu baselines page in each dashboard. multinode_demo files it under
#: Cluster (it describes the node, not a benchmark); demo_app keeps the old place.
_BASELINES = {"demo_app.py": "Terminal-Bench::Hardware Baselines",
              "multinode_demo.py": "Cluster::Synthetic CPU Baselines"}


@pytest.fixture(autouse=True)
def _no_cluster(no_cluster):
    """The pages discover nodes with kubectl; a test reaches no cluster."""


#: Pages that open the store themselves and own a "no store" message for its absence.
_STORE_PAGES = ("Terminal-Bench::Where an agent task's wall clock goes",
                "Agent Concurrency::Concurrency Ladder",
                "Agent Concurrency::Where the CPU goes")


@pytest.mark.skipif(not _APP.exists(), reason="multinode_demo.py is not in this checkout")
@pytest.mark.parametrize("home", ["empty", "missing"])
@pytest.mark.parametrize("page", _STORE_PAGES)
def test_a_store_page_says_there_is_no_store_rather_than_failing(page, home, tmp_path,
                                                                  monkeypatch):
    root = tmp_path / "home"
    if home == "empty":
        root.mkdir()
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(root))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)

    at = AppTest.from_file(str(_APP), default_timeout=120)
    at.session_state["nav_page"] = page
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("No result store" in (i.value or "") for i in at.info)


def _render(app, page, home, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(home))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    # The pages fall back to legacy JSON under $TMPDIR; an empty one keeps a
    # developer's leftover scratch output out of the assertions.
    monkeypatch.setenv("TMPDIR", str(home.parent))
    # The loaders are st.cache_data, and that cache outlives one AppTest: without a
    # clear, a page renders the previous test's store.
    st.cache_data.clear()
    at = AppTest.from_file(str(app), default_timeout=180)
    at.session_state["nav_page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _texts(at):
    return [e.value or "" for kind in (at.error, at.warning, at.info) for e in kind]


def _store_quickstart_run(home, *, l3=True):
    """What `agentsysperf run --benchmark synthetic_cpu` stores: a synthetic-cpu run
    with l1 and l3 records per workload span. On a host without `perf` access
    ``l3_perf`` stays silent and the run carries l1 only (``l3=False``)."""
    from agentsysperf.protocols import MeasurementRecord
    from agentsysperf.storage.sqlite_store import SQLiteResultStore

    home.mkdir()
    store = SQLiteResultStore(db_path=home / "results.db")
    store.store_run_metadata(run_id="synthetic_cpu_1", metadata={
        "start_time": 1, "benchmark_id": "synthetic-cpu"})
    records = []
    for task, ipc, miss in (("compile", 2.8, 4.0), ("linalg", 1.9, 61.0)):
        records.append(
            MeasurementRecord(task, "l1", {"duration_us": 3_000_000, "cpu_time_s": 3.0,
                                           "cpu_pct_mean": 99.0, "rss_kb_peak": 190_000}))
        if l3:
            records.append(MeasurementRecord(task, "l3", {"ipc": ipc, "cache_miss_pct": miss}))
    store.store_measurements(run_id="synthetic_cpu_1", records=records)


@pytest.mark.parametrize("app", _APPS)
def test_hardware_baselines_draws_the_run_quickstart_a_stores(app, tmp_path, monkeypatch):
    """README Quickstart A says its run is visible to the dashboards. This page read
    only the terminal-bench run or a /tmp JSON fixture (demo_app), and with neither
    told the user to run an example script."""
    _store_quickstart_run(tmp_path / "home")
    at = _render(app, _BASELINES[app.name], tmp_path / "home", monkeypatch)
    assert not at.error, [e.value for e in at.error]
    assert len(at.get("plotly_chart")) >= 2


@pytest.mark.skipif(not _APP.exists(), reason="multinode_demo.py is not in this checkout")
def test_the_old_hardware_baselines_key_still_opens_the_synthetic_baselines(tmp_path,
                                                                            monkeypatch):
    """A browser tab left open across the move holds the old key in session state."""
    _store_quickstart_run(tmp_path / "home")
    at = _render(_APP, "Terminal-Bench::Hardware Baselines", tmp_path / "home", monkeypatch)
    assert "Synthetic CPU Baselines" in [t.value for t in at.title]
    assert len(at.get("plotly_chart")) >= 2


@pytest.mark.skipif(not _APP.exists(), reason="multinode_demo.py is not in this checkout")
def test_the_cluster_nav_offers_no_page_that_cannot_hold_a_result():
    """Tau-Bench cannot score, Optimization Hypotheses reads EMON columns a cluster
    without SEP never has, and the synthetic baselines describe a node, not a benchmark."""
    import ast

    tree = ast.parse(_APP.read_text())
    nav = next(ast.literal_eval(n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "_NAV_PAGES" for t in n.targets))
    assert "Tau-Bench" not in nav and "Workflows" not in nav
    assert "Synthetic CPU Baselines" in nav["Cluster"]
    for section in ("Terminal-Bench", "SWE-Bench"):
        assert "Optimization Hypotheses" not in nav[section]
        assert "Hardware Baselines" not in nav[section]


@pytest.mark.parametrize("app", _APPS)
def test_hardware_baselines_without_pmu_records_draws_no_zero_bars(app, tmp_path,
                                                                    monkeypatch):
    """Quickstart A on a host without `perf` access stores l1 only. Charted, that run
    put every workload at IPC 0 and cache-miss 0, which reads as a measurement."""
    _store_quickstart_run(tmp_path / "home", l3=False)
    at = _render(app, _BASELINES[app.name], tmp_path / "home", monkeypatch)
    assert not at.error, [e.value for e in at.error]
    assert not at.get("plotly_chart")
    assert len(at.info) == 1 and "no PMU (L3) records" in at.info[0].value, \
        [e.value for e in at.info]
    # The hint must name a command that writes the store this page reads; the
    # example script writes JSON files the page never consults once a run exists.
    assert "agentsysperf run --benchmark synthetic_cpu" in at.info[0].value
    assert "run_synthetic_l1_l3" not in at.info[0].value
    assert len(at.dataframe) == 1 and "ipc" not in at.dataframe[0].value.columns


@pytest.mark.parametrize("app", _APPS)
def test_hardware_baselines_with_no_run_names_the_command_that_makes_one(app, tmp_path,
                                                                         monkeypatch):
    (tmp_path / "home").mkdir()
    at = _render(app, _BASELINES[app.name], tmp_path / "home", monkeypatch)
    assert not at.error, [e.value for e in at.error]
    assert any("agentsysperf run --benchmark synthetic_cpu" in t for t in _texts(at))


#: (app, page) for every benchmark section each dashboard has; multinode_demo.py has no
#: Tau-Bench section.
_BENCH_PAGES = [pytest.param(*a.values, page, id=f"{page}-{a.id}", marks=a.marks)
                for a in _APPS
                for page in ("Tau-Bench::Agent Performance", "SWE-Bench::Agent Performance",
                             "Terminal-Bench::Agent Performance")
                if not (page.startswith("Tau") and a.id == "multinode_demo.py")]


@pytest.mark.parametrize("app, page", _BENCH_PAGES)
def test_an_empty_benchmark_page_points_at_a_command_that_fills_it(app, page, tmp_path,
                                                                   monkeypatch):
    """`python -m agentsysperf.benchmarks.<x>.adapter` has no __main__ and prints nothing;
    on multinode_demo the Terminal-Bench page reads only a stored run, which
    run_phase_profiler_tb2.py --dry-run never writes."""
    (tmp_path / "home").mkdir()
    texts = _texts(_render(app, page, tmp_path / "home", monkeypatch))
    assert not any("python -m agentsysperf.benchmarks" in t for t in texts), texts
    if page.startswith("Tau"):
        assert any("not registered" in t for t in texts), texts
    if page.startswith("SWE"):
        assert any("agentsysperf run -b swe-bench" in t for t in texts), texts
    if page.startswith("Terminal") and app.name == "multinode_demo.py":
        assert not any("run_phase_profiler_tb2.py" in t for t in texts), texts


@pytest.mark.skipif(not _APP.exists(), reason="multinode_demo.py is not in this checkout")
def test_optimization_hypotheses_names_only_a_source_that_can_fill_it(tmp_path, monkeypatch):
    """The page is off the nav but still opens by name. Its empty state said it filled
    from PhaseProfiler "or the bottleneck analysis", a panel no dashboard has any more."""
    (tmp_path / "home").mkdir()
    at = _render(_APP, "Terminal-Bench::Optimization Hypotheses", tmp_path / "home",
                 monkeypatch)
    (empty,) = [t for t in _texts(at) if t.startswith("No stored analyzer findings")]
    assert "PhaseProfiler" in empty
    assert "bottleneck" not in empty.lower()


# ── an unreachable store is reported, not shown as an empty one ─────────────────
#: The pages that used to swallow a failed open: the landing page and the sweep page.
_OPENING_PAGES = ("Dashboard", "Terminal-Bench::Scaling")


@pytest.mark.parametrize("page", _OPENING_PAGES)
@pytest.mark.parametrize("app", _APPS)
def test_a_store_that_cannot_be_reached_is_reported(app, page, tmp_path, monkeypatch):
    pytest.importorskip("psycopg")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(home))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    # Port 1 on loopback refuses at once: the database is down.
    monkeypatch.setenv("AGENTSYSPERF_STORE_URL",
                       "postgresql://asp:s3cret-pw@127.0.0.1:1/asp?connect_timeout=3")
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    st.cache_data.clear()
    at = AppTest.from_file(str(app), default_timeout=180)
    at.session_state["nav_page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Could not open the result store: StoreError" in (e.value or "")
               for e in at.error), _texts(at)
    assert not [t for t in _texts(at) if "s3cret-pw" in t]


@pytest.mark.parametrize("page", _OPENING_PAGES)
@pytest.mark.parametrize("app", _APPS)
def test_a_fresh_host_is_not_reported_as_a_store_failure(app, page, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()                    # no results.db yet
    at = _render(app, page, home, monkeypatch)
    assert not [e.value for e in at.error if "result store" in (e.value or "")], _texts(at)
