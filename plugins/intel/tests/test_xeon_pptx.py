#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Unit tests for XeonPowerPointGenerator.

Tests the PowerPoint report generator without requiring real benchmark data.
Uses mock ResultStore to verify slide generation logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

pytest.importorskip("agentsysperf_intel")

from agentsysperf_intel.reporting.xeon_pptx import XeonPowerPointGenerator


class MockResultStore:
    """Mock ResultStore for testing."""

    name: str = "mock"

    def __init__(self, tasks: List[Dict[str, Any]], verdicts: List[Dict[str, Any]]) -> None:
        self.tasks = tasks
        self.verdicts = verdicts

    def query_tasks(self, run_id: str, workload_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return mock tasks, optionally filtered by workload_type."""
        if workload_type:
            return [t for t in self.tasks if t.get("workload_type") == workload_type]
        return self.tasks

    def query_verdicts(self, run_id: str, analyzer_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return mock verdicts, optionally filtered by analyzer."""
        if analyzer_name:
            return [v for v in self.verdicts if v.get("analyzer_name") == analyzer_name]
        return self.verdicts


def test_generator_initialization():
    """Test that generator initializes with correct attributes."""
    generator = XeonPowerPointGenerator()
    assert generator.name == "xeon_pptx"
    assert generator.output_formats == frozenset(["pptx"])


def test_generate_report_empty_data(tmp_path: Path):
    """Test report generation with empty data (should not crash)."""
    generator = XeonPowerPointGenerator()
    store = MockResultStore(tasks=[], verdicts=[])
    output_path = tmp_path / "empty_report.pptx"

    result_path = generator.generate_report(
        run_id="test_run_empty",
        store=store,
        output_path=output_path,
    )

    assert result_path.exists()
    assert result_path.suffix == ".pptx"
    assert result_path.stat().st_size > 0  # Non-empty file


def test_generate_report_with_tasks(tmp_path: Path):
    """Test report generation with task data."""
    tasks = [
        {
            "task_id": "task_001",
            "workload_type": "linalg",
            "passed": True,
            "duration_s": 12.5,
            "num_turns": 3,
            "num_commands": 8,
        },
        {
            "task_id": "task_002",
            "workload_type": "compile",
            "passed": False,
            "duration_s": 18.3,
            "num_turns": 5,
            "num_commands": 12,
        },
    ]

    verdicts = [
        {
            "task_id": "task_001",
            "analyzer_name": "breakdown",
            "verdict": "inference_dominant",
            "confidence": 0.90,
            "evidence": {
                "inference_pct": 65.0,
                "execution_pct": 25.0,
                "orchestration_pct": 10.0,
            },
            "recommendations": ["Consider faster model for lower latency"],
        },
        {
            "task_id": "task_001",
            "analyzer_name": "cpu_bound",
            "verdict": "io_bound",
            "confidence": 0.85,
            "evidence": {
                "ipc": 1.8,
                "cpu_utilization": 0.65,
                "llc_miss_per_s": 120000,
            },
            "recommendations": ["Profile network latency for hosted LLM calls"],
        },
        {
            "task_id": "task_001",
            "analyzer_name": "cache",
            "verdict": "l3_resident",
            "confidence": 0.92,
            "evidence": {
                "cache_miss_pct": 1.5,
                "llc_miss_per_s": 100000,
            },
            "recommendations": ["Working set fits comfortably in L3 cache"],
        },
    ]

    generator = XeonPowerPointGenerator()
    store = MockResultStore(tasks=tasks, verdicts=verdicts)
    output_path = tmp_path / "report_with_data.pptx"

    result_path = generator.generate_report(
        run_id="test_run_001",
        store=store,
        output_path=output_path,
    )

    assert result_path.exists()
    assert result_path.stat().st_size > 0


def test_generate_report_from_a_run_the_driver_stored(store, tmp_path: Path):
    """The rows `agentsysperf run` writes, not mock rows.

    run_benchmark leaves task_results.workload_type NULL, so query_tasks returns the
    key with None. ``.get("workload_type", "unknown")`` then handed None to
    matplotlib's bar(), and `agentsysperf report <run> --format pptx` failed for every
    stored run. The mock tests above always set workload_type.
    """
    from agentsysperf.protocols import AnalysisResult
    from agentsysperf.run_driver import RunConfig, run_benchmark

    run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=2, run_id="pptx_rows"),
                  store=store, stamp=1)
    tasks = store.query_tasks("pptx_rows")
    assert len(tasks) == 2 and all(t["workload_type"] is None for t in tasks)
    # Verdicts keyed to those tasks, whatever counters this host could read.
    store.store_analysis_results(run_id="pptx_rows", results=[
        AnalysisResult(verdict=verdict, confidence=0.9, evidence=evidence,
                       span_id=t["task_id"], analyzer_name=name)
        for t in tasks
        for name, verdict, evidence in (
            ("cpu_bound", "core_bound", {"ipc": 1.2}),
            ("breakdown", "execution_heavy",
             {"inference_pct": 0.0, "execution_pct": 90.0, "orchestration_pct": 10.0}),
            ("cache", "l3_resident", {"cache_miss_pct": 1.5, "llc_miss_per_s": 1e5}),
        )
    ])

    out = XeonPowerPointGenerator().generate_report(
        run_id="pptx_rows", store=store, output_path=tmp_path / "stored.pptx",
    )

    assert out.exists() and out.stat().st_size > 0


def _title_slide_text(path: Path) -> str:
    pptx = pytest.importorskip("pptx")
    first = pptx.Presentation(str(path)).slides[0]
    return "\n".join(shape.text_frame.text for shape in first.shapes if shape.has_text_frame)


def test_the_title_slide_shows_the_cpu_model_and_date_the_run_recorded(store, tmp_path: Path):
    """Every deck said "Hardware: Intel Xeon EMR", named one fixed model, and dated
    itself the day it was made, whatever the run had recorded."""
    from datetime import datetime

    started = 1_790_000_000
    store.persist_run(
        run_id="recorded",
        metadata={"start_time": started, "benchmark_id": "terminal-bench",
                  "hardware_sku": "Intel(R) Xeon(R) Platinum 8380 CPU @ 2.30GHz",
                  "model": "openai/gpt-4o-mini"},
        task_results=[("terminal-bench/a", {"passed": True, "duration_s": 1.0,
                                            "status": "scored"})],
    )
    text = _title_slide_text(XeonPowerPointGenerator().generate_report(
        run_id="recorded", store=store, output_path=tmp_path / "recorded.pptx"))

    assert "Hardware: Intel(R) Xeon(R) Platinum 8380 CPU @ 2.30GHz" in text
    assert f"Date: {datetime.fromtimestamp(started):%Y-%m-%d}" in text
    assert "EMR" not in text
    # The run's model and no other: the fixed name the deck used to print is gone.
    assert [ln for ln in text.splitlines() if "Model" in ln] == ["Model: openai/gpt-4o-mini"]


def test_the_title_slide_says_not_recorded_for_what_the_run_did_not_record(store,
                                                                           tmp_path: Path):
    store.persist_run(
        run_id="bare", metadata={"benchmark_id": "terminal-bench"},
        task_results=[("terminal-bench/a", {"passed": False, "duration_s": 1.0,
                                            "status": "scored"})],
    )
    text = _title_slide_text(XeonPowerPointGenerator().generate_report(
        run_id="bare", store=store, output_path=tmp_path / "bare.pptx"))

    assert "Date: not recorded" in text
    assert "Hardware: not recorded" in text
    assert "Model: not recorded" in text


def test_the_title_slide_shows_what_the_driver_recorded_about_its_host(store, tmp_path: Path):
    """What `agentsysperf run` records: the host's CPU model name as hardware_sku, and
    no model for an agent that calls none (synthetic_cpu)."""
    from agentsysperf.platform.detect import detect_platform
    from agentsysperf.run_driver import RunConfig, run_benchmark

    run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="host_rows"),
                  store=store, stamp=1_790_000_000)
    run = store.get_run("host_rows")
    assert run["hardware_sku"] == detect_platform().model_name and run["model"] is None

    text = _title_slide_text(XeonPowerPointGenerator().generate_report(
        run_id="host_rows", store=store, output_path=tmp_path / "host.pptx"))
    assert f"Hardware: {run['hardware_sku']}" in text
    assert "Model: not recorded" in text


def test_categorize_recommendation():
    """Test recommendation categorization logic."""
    generator = XeonPowerPointGenerator()

    # Test various categories
    assert generator._categorize_recommendation("Consider faster model for lower latency") == "Model Selection"
    assert generator._categorize_recommendation("Enable hugepages to reduce TLB misses") == "System Configuration"
    assert generator._categorize_recommendation("Optimize for memory bandwidth") == "Memory Optimization"
    assert generator._categorize_recommendation("Large L3 cache will help") == "Cache Optimization"
    assert generator._categorize_recommendation("Higher core count SKU recommended") == "CPU SKU Selection"
    assert generator._categorize_recommendation("Consider async execution") == "Execution Efficiency"
    assert generator._categorize_recommendation("Profile with VTune") == "General Optimization"


def test_hex_to_rgb():
    """Test hex color conversion."""
    generator = XeonPowerPointGenerator()

    assert generator._hex_to_rgb("#0071C5") == (0, 113, 197)
    assert generator._hex_to_rgb("#FFFFFF") == (255, 255, 255)
    assert generator._hex_to_rgb("#000000") == (0, 0, 0)
    assert generator._hex_to_rgb("0071C5") == (0, 113, 197)  # Without '#'


def test_query_breakdown_data():
    """Test breakdown data aggregation."""
    tasks = [
        {"task_id": "task_001", "workload_type": "linalg", "passed": True},
        {"task_id": "task_002", "workload_type": "compile", "passed": True},
    ]

    verdicts = [
        {
            "task_id": "task_001",
            "analyzer_name": "breakdown",
            "verdict": "inference_dominant",
            "evidence": {"inference_pct": 60.0, "execution_pct": 30.0, "orchestration_pct": 10.0},
        },
        {
            "task_id": "task_002",
            "analyzer_name": "breakdown",
            "verdict": "execution_heavy",
            "evidence": {"inference_pct": 20.0, "execution_pct": 70.0, "orchestration_pct": 10.0},
        },
    ]

    generator = XeonPowerPointGenerator()
    store = MockResultStore(tasks=tasks, verdicts=verdicts)

    df = generator._query_breakdown_data("test_run", store)

    assert len(df) == 2
    assert "task_id" in df.columns
    assert "workload_type" in df.columns
    assert "inference_pct" in df.columns
    assert df.loc[df["task_id"] == "task_001", "inference_pct"].values[0] == 60.0
    assert df.loc[df["task_id"] == "task_002", "execution_pct"].values[0] == 70.0


@pytest.mark.parametrize("status,left_out", [("error", "Execution errors: 2 (not scored)"),
                                             ("unscored", "Unscored: 2")])
def test_the_title_slide_shows_no_pass_rate_for_a_run_with_no_scored_task(
        store, tmp_path: Path, status, left_out):
    # 0 of 0 scored is not a 0% pass rate: nothing was judged.
    store.persist_run(
        run_id=f"none_{status}", metadata={"benchmark_id": "terminal-bench"},
        task_results=[(f"terminal-bench/{t}", {"passed": False, "duration_s": 1.0,
                                               "status": status}) for t in ("a", "b")],
    )
    text = _title_slide_text(XeonPowerPointGenerator().generate_report(
        run_id=f"none_{status}", store=store, output_path=tmp_path / f"{status}.pptx"))

    assert "Passed: none scored" in text and "%" not in text
    assert "Failed" not in text, "a failed count of 0 out of 0 scored says nothing"
    assert left_out in text
