#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""MemoryBandwidthAnalyzer says what it did not measure.

Three defects this pins, each of which made a verdict read as stronger than the
data behind it:

1. ``tma_memory_bound`` was hardcoded to ``None``, so the TMA clauses of
   ``cross_numa_traffic`` and ``bandwidth_saturation`` were dead on every
   platform. It is now read from the perfspect payload, and absent when the
   part reports no TMA.
2. A span with no perfspect record has no DRAM bandwidth and no TMA, yet a
   clean verdict claimed 0.8 confidence. The evidence now names the unmeasured
   signals, says whether the memory subsystem was measured at all, and the
   clean verdict drops to 0.4 with a coverage caveat.
3. ``cross_numa_traffic`` inferred a NUMA penalty from an IPC deficit alone and
   recommended NUMA pinning for spans whose memory was never observed. It now
   requires a measured remote-access ratio, which no installed plugin reports.

These changes were first made without a test; this file is that test.
"""

from __future__ import annotations

import pytest

from agentsysperf.analyzers import MemoryBandwidthAnalyzer
from agentsysperf.platform import PlatformInfo
from agentsysperf.protocols import MeasurementRecord

SPAN = "task/turn_0_cmd"


def _analyzer() -> MemoryBandwidthAnalyzer:
    # No L3 budget and no DRAM peak, so neither depends on the host running
    # the test.
    return MemoryBandwidthAnalyzer(platform=PlatformInfo())


def _l3(**over) -> dict:
    payload = {
        "kind": "execution",
        "measured_host": "node-a",
        "ipc": 3.8,
        "cache_miss_pct": 5.0,
        "branch_miss_pct": 1.0,
        "duration_s": 5.0,
    }
    payload.update(over)
    return payload


def _l1(**over) -> dict:
    payload = {
        "kind": "execution",
        "measured_host": "node-a",
        "cpu_pct_mean": 95.0,
        "rss_kb_peak": 200_000,
        "duration_us": 5_000_000,
    }
    payload.update(over)
    return payload


def _verdict(l3: dict, l1: dict, perfspect: dict | None = None):
    records = [
        MeasurementRecord(span_id=SPAN, layer="l3", payload=l3),
        MeasurementRecord(span_id=SPAN, layer="l1", payload=l1),
    ]
    if perfspect is not None:
        records.append(MeasurementRecord(span_id=SPAN, layer="perfspect", payload=perfspect))
    results = list(_analyzer().analyze(records))
    assert len(results) == 1
    return results[0]


def _patterns(result) -> list[str]:
    return [p["pattern"] for p in result.evidence["patterns_matched"]]


# ─── a clean verdict is only as strong as its coverage ───────────────

def test_a_clean_verdict_without_perfspect_names_what_was_not_measured():
    result = _verdict(_l3(), _l1())

    assert result.verdict == "no_memory_bottleneck"
    assert result.evidence["memory_subsystem_measured"] is False
    unmeasured = set(result.evidence["unmeasured_signals"])
    assert {"memory_bandwidth_gbs", "tma_memory_bound", "tma_backend_bound",
            "numa_remote_access_ratio"} <= unmeasured
    # The measured inputs are not listed as unmeasured.
    assert "ipc" not in unmeasured and "cache_miss_pct" not in unmeasured


def test_a_clean_verdict_without_perfspect_is_priced_and_caveated():
    """It tells the reader to stop looking at memory, so it must not overclaim."""
    result = _verdict(_l3(), _l1())

    assert result.confidence == 0.4
    assert result.recommendations[0].startswith("Coverage caveat")
    assert "never measured" in result.recommendations[0]


def test_a_clean_verdict_with_perfspect_keeps_full_confidence():
    result = _verdict(_l3(), _l1(), {"backend_bound": 0.10, "tma_memory_bound": 0.05,
                                     "retiring": 0.80})

    assert result.verdict == "no_memory_bottleneck"
    assert result.confidence == 0.8
    assert result.evidence["memory_subsystem_measured"] is True
    assert not any(r.startswith("Coverage caveat") for r in result.recommendations)


def test_a_bottleneck_verdict_also_says_what_was_not_measured():
    """The same coverage fields ride on the positive branch."""
    result = _verdict(_l3(ipc=0.8, cache_miss_pct=80.0), _l1())

    assert result.verdict.startswith("memory_bottleneck_")
    assert result.evidence["memory_subsystem_measured"] is False
    assert "memory_bandwidth_gbs" in result.evidence["unmeasured_signals"]
    # The trunk's scope evidence is kept alongside the coverage fields.
    assert result.evidence["l3_measured_host"] == "node-a"


# ─── tma_memory_bound comes from the data, not a constant ────────────

def test_tma_memory_bound_is_read_from_the_perfspect_payload():
    result = _verdict(_l3(), _l1(), {"tma_memory_bound": 0.1629})

    assert result.evidence["signals"]["tma_memory_bound"] == pytest.approx(16.29)
    assert "tma_memory_bound" not in result.evidence["unmeasured_signals"]


def test_tma_memory_bound_is_unmeasured_when_the_part_reports_no_tma():
    """E-core parts emit no TMA rows, so the payload has no key at all."""
    result = _verdict(_l3(), _l1(), {"memory_bandwidth_gbs": 0.69})

    assert result.evidence["memory_subsystem_measured"] is True
    assert "tma_memory_bound" in result.evidence["unmeasured_signals"]
    assert "tma_memory_bound" not in result.evidence["signals"]


# ─── cross_numa_traffic needs a NUMA measurement ─────────────────────

def test_an_ipc_deficit_alone_no_longer_diagnoses_numa_traffic():
    """IPC 0.6 at a 20% miss rate used to clear the IPC-model heuristic."""
    result = _verdict(_l3(ipc=0.6, cache_miss_pct=20.0), _l1())

    assert "cross_numa_traffic" not in _patterns(result)
    assert not any(s["triggered_by"] == "cross_numa_traffic"
                   for s in result.evidence["solutions"])


def test_a_measured_remote_access_ratio_still_diagnoses_numa_traffic():
    """The pattern is gated on its instrument, not removed."""
    result = _verdict(_l3(), _l1(), {"numa_remote_access_ratio": 35.0,
                                     "tma_memory_bound": 0.40})

    assert "cross_numa_traffic" in _patterns(result)
