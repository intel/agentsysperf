#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The live dashboard (``live_dashboard.py``) shows no heuristic Bottleneck Analysis.

Its Bottleneck Analysis section ran ``MemoryBandwidthAnalyzer`` over the run it had just
taken and listed the analyzer's patterns and hand-typed "Solutions", as the panel the
other two dashboards dropped did. The analyzer is not valid for agentic workloads (its
docstring says why), so the section is gone; the page around it still renders.

Rendered with ``AppTest`` against the real ``live_dashboard.py``, so this is a checkout
invariant and skips when that file is absent.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

_APP = Path(__file__).resolve().parents[3] / "live_dashboard.py"

pytestmark = pytest.mark.skipif(not _APP.exists(), reason="live_dashboard.py is not in this checkout")

#: One workload row as ``run_benchmark`` in the app records it after a click.
_ROW = {"task": "linalg", "run_id": "live_1", "timestamp": 0.0, "duration_ms": 3000.0,
        "cpu_time_s": 3.0, "cpu_pct": 99.0, "rss_mb": 190.0, "ipc": 1.2,
        "cache_miss_pct": 72.0}


def test_the_live_dashboard_has_no_bottleneck_analysis(tmp_path, monkeypatch):
    # The app reads its phase records from the temp dir; give it one record there so
    # the Phase Analysis section, which follows where the panel was, builds records.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    phase = tmp_path / "agentsysperf_phase_tb2"
    phase.mkdir()
    (phase / "measurement_records.json").write_text(json.dumps([
        {"span_id": "task/turn_0_cmd", "layer": "l1",
         "payload": {"kind": "execution", "duration_us": 1_000_000}}]))
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)

    at = AppTest.from_file(str(_APP), default_timeout=120)
    # A cache-miss rate above 70% at IPC 1.2 is what the analyzer called weight_streaming.
    at.session_state["benchmark_results"] = [dict(_ROW)]
    at.session_state["run_count"] = 1
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    headers = [h.value for h in at.subheader]
    assert "Bottleneck Analysis" not in headers
    assert "Phase Analysis (Agentic Pipeline)" in headers
    shown = " ".join(e.value or "" for kind in (at.markdown, at.success, at.caption)
                     for e in kind)
    assert "Solutions" not in shown and "memory bottleneck" not in shown.lower()


def _render(tmp_path, monkeypatch, rows):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    at = AppTest.from_file(str(_APP), default_timeout=120)
    at.session_state["benchmark_results"] = rows
    at.session_state["run_count"] = 1
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return {m.label: m.value for m in at.metric}, [c.value for c in at.caption]


def test_ipc_and_cache_miss_the_l3_layer_did_not_record_are_not_shown_as_zero(
        tmp_path, monkeypatch):
    # L3 derives both only from counters that counted; a host without them records neither.
    unrecorded = {**_ROW, "ipc": None, "cache_miss_pct": None}
    metrics, _ = _render(tmp_path, monkeypatch, [unrecorded])
    assert (metrics["Avg IPC"], metrics["Avg Cache Miss"]) == ("not recorded", "not recorded")

    metrics, captions = _render(tmp_path, monkeypatch, [dict(_ROW), {**unrecorded, "task": "io"}])
    assert metrics["Avg IPC"] == "1.20 (1 of 2 tasks)"
    assert metrics["Avg Cache Miss"] == "72.0% (1 of 2 tasks)"
    assert "IPC not recorded: io" in captions and "Cache miss rate not recorded: io" in captions
