#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The dashboard_data DAL — store-first with verbatim JSON fallback, artifact
resolution, and parity with the legacy direct read.

Run: pytest src/agentsysperf/storage/test_dashboard_data.py -q
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import agentsysperf.dashboard_data as dal
from agentsysperf.protocols import MeasurementRecord

#: An invented run in the shape of a run's measurement_records.json (testdata/MANIFEST.json).
#: Absent from an installed package, which ships no testdata.
RECORDS = Path(__file__).resolve().parent / "testdata" / "measurement_records" / "synthetic_l1_l3.records.json"


def test_fallback_reads_legacy_json_verbatim(tmp_path, monkeypatch):
    # Empty store -> DAL must fall back to the legacy JSON path, byte-identical.
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "empty_home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    payload = [
        {"span_id": "run::t", "layer": "l1", "payload": {"duration_us": 5, "ipc": 1.2}},
        {"span_id": "run::t", "layer": "l3", "payload": {"cache_miss_pct": 30.0}},
    ]
    (legacy / "measurement_records.json").write_text(json.dumps(payload))

    got = dal.get_records("terminal-bench", fallback_paths=[legacy])
    assert got == payload, "fallback did not return the legacy JSON verbatim"


def test_store_takes_precedence_over_fallback(tmp_path, monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    # Seed the canonical store with a benchmark + run + measurements.
    store.store_run_metadata(run_id="r1", metadata={"start_time": 1, "benchmark_id": "terminal-bench"})
    store.store_measurements(run_id="r1", records=[
        MeasurementRecord(span_id="r1::a", layer="l1", payload={"ipc": 9.9})])
    store._get_connection().commit()

    # A legacy path also exists but must be IGNORED (store wins).
    legacy = tmp_path / "legacy"; legacy.mkdir()
    (legacy / "measurement_records.json").write_text(
        json.dumps([{"span_id": "x", "layer": "l1", "payload": {"ipc": 0.0}}]))

    got = dal.get_records("terminal-bench", fallback_paths=[legacy])
    assert len(got) == 1 and got[0]["payload"]["ipc"] == 9.9, "store did not take precedence"


def test_layer_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "h"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    legacy = tmp_path / "legacy"; legacy.mkdir()
    (legacy / "measurement_records.json").write_text(json.dumps([
        {"span_id": "s", "layer": "l1", "payload": {}},
        {"span_id": "s", "layer": "l3", "payload": {}},
    ]))
    l3 = dal.get_records("b", fallback_paths=[legacy], layer="l3")
    assert len(l3) == 1 and l3[0]["layer"] == "l3"


def test_artifact_fallback_glob(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "h"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    emon_dir = tmp_path / "emon"; emon_dir.mkdir()
    csv = emon_dir / "x_system_view_summary.csv"
    csv.write_text("metric,value\n")
    got = dal.get_artifact_path("tb", kind="emon_csv",
                               fallback_dirs=[emon_dir],
                               fallback_patterns=["*_system_view_summary.csv"])
    assert got == csv


def test_artifact_source_says_which_answer_it_gave(tmp_path, monkeypatch, store):
    """A registered artifact belongs to the run; a scratch-dir glob does not.

    get_artifact_path cannot tell the two apart, so a panel could show a file
    left over from an unrelated run beside a fresh one with no warning.
    """
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    scratch = tmp_path / "scratch"; scratch.mkdir()
    stale = scratch / "old_perf.csv"
    stale.write_text("# left over\n")
    kw = dict(kind="perf_csv", fallback_dirs=[scratch], fallback_patterns=["*_perf.csv"])

    assert dal.artifact_source("tb", kind="perf_csv") == (None, "missing")
    assert dal.artifact_source("tb", **kw) == (stale, "scratch")

    registered = tmp_path / "run" / "perf.csv"
    registered.parent.mkdir()
    registered.write_text("# counters\n")
    store.store_run_metadata(run_id="r1", metadata={"start_time": 1, "benchmark_id": "tb"})
    store.store_artifact(run_id="r1", kind="perf_csv", name="perf.csv", path=registered)
    store._get_connection().commit()

    assert dal.artifact_source("tb", **kw) == (registered, "store")
    assert dal.get_artifact_path("tb", **kw) == registered


@pytest.mark.skipif(not RECORDS.exists(), reason="testdata not installed")
def test_parity_with_legacy_loader_on_a_run_directory(tmp_path, monkeypatch):
    """DAL fallback must reproduce EXACTLY what demo_app's load_benchmarks built
    from the same JSON (the span->layer rollup), on a run directory laid out as the
    dashboards' fallback paths are."""
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "empty"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    src = tmp_path / "synthetic_l1_l3"
    src.mkdir()
    shutil.copyfile(RECORDS, src / "measurement_records.json")

    # Legacy loader logic (copied from demo_app.load_benchmarks).
    raw = json.loads((src / "measurement_records.json").read_text())
    spans: dict = {}
    for r in raw:
        spans.setdefault(r["span_id"], {})[r["layer"]] = r["payload"]
    legacy_rows = []
    for sid, layers in spans.items():
        l1, l3 = layers.get("l1", {}), layers.get("l3", {})
        legacy_rows.append((sid.split("::")[-1], l1.get("ipc"), l3.get("ipc")))

    # Same transform fed by the DAL fallback.
    recs = dal.get_records("terminal-bench", fallback_paths=[src])
    spans2: dict = {}
    for r in recs:
        spans2.setdefault(r["span_id"], {})[r["layer"]] = r["payload"]
    dal_rows = []
    for sid, layers in spans2.items():
        l1, l3 = layers.get("l1", {}), layers.get("l3", {})
        dal_rows.append((sid.split("::")[-1], l1.get("ipc"), l3.get("ipc")))

    assert sorted(map(str, dal_rows)) == sorted(map(str, legacy_rows)), \
        "DAL fallback diverged from the legacy loader on real data"


def test_serial_runs_exclude_run_streams_task_runs(monkeypatch, store):
    """A ladder started after a serial run must not replace it on the TB pages."""
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    for rid, start, md in [
        ("serial", 1, {}),
        ("lad_n4_s0_fix-git", 3, {"stream_scheduling": {"requested_slots": 4}}),
        ("named_n1_s0_x", 4, {}),                              # ladder id, no metadata
        ("custom", 5, {"stream_scheduling": {"backend": "docker"}}),  # metadata, any id
        ("serial2", 2, {"stream_scheduling": None}),           # what `run` writes
    ]:
        store.store_run_metadata(run_id=rid, metadata={
            "start_time": start, "benchmark_id": "terminal-bench", **md})
    store.store_measurements(run_id="serial", records=[
        MeasurementRecord(span_id="terminal-bench/t", layer="l1", payload={"ipc": 1.0})])
    store._get_connection().commit()

    assert [r["run_id"] for r in dal.serial_runs("terminal-bench")] == ["serial2", "serial"]
    # run_id pins the read; without it the newest (a ladder task) would be read.
    assert dal.get_records("terminal-bench", run_id="serial")[0]["payload"]["ipc"] == 1.0
    assert dal.get_records("terminal-bench") == []
    monkeypatch.setenv("AGENTSYSPERF_DASH_EXCLUDE_RUNS", " serial2 , other")
    assert [r["run_id"] for r in dal.serial_runs("terminal-bench")] == ["serial"]
