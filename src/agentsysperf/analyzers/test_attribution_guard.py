#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins the attribution guard on the three microarchitecture analyzers.

The defect is a verdict that is a constant function of the corpus rather than a
measurement of it. Against the stored corpus these three analyzers returned
``dram_bound`` 743/743, ``memory_bound`` 739/743 (and ``cpu_bound`` never), and
a memory bottleneck 745/745 — including on spans where the driver was blocked on
an HTTPS call to a hosted model at 2.6% of one core, where the recommendation
read "Consider Xeon SKU with higher memory bandwidth (DDR5-4800+)".

The payloads below are shaped from real rows in ~/.agentsysperf/results.db.
"""

from __future__ import annotations

import pytest

from agentsysperf.analyzers import CacheAnalyzer, CPUBoundAnalyzer, MemoryBandwidthAnalyzer
from agentsysperf.analyzers._attribution_guard import (
    attribution_refusal,
    counters_are_span_scoped,
    scope_evidence,
)
from agentsysperf.protocols import MeasurementRecord


def _l3(**over) -> dict:
    """An l3 payload with the field names and magnitudes the probe really emits."""
    payload = {
        "kind": "execution",
        "measured_host": "worker1",
        "ipc": 1.53,
        "branch_miss_pct": 3.2,
        "llc_miss_per_s": 42_000_000.0,
        "cache_miss_pct": 62.9,
        "duration_s": 5.0,
        "events": {"instructions": 1e9, "cycles": 6.5e8},
    }
    payload.update(over)
    return payload


def _l1(**over) -> dict:
    payload = {
        "kind": "execution",
        "measured_host": "worker1",
        "measured_scope": "harness_process",
        "cpu_time_s": 0.13,
        "cpu_pct_mean": 2.63,
        "duration_us": 5_000_000,
        "rss_kb_peak": 402_000,
        "sample_count": 48,
    }
    payload.update(over)
    return payload


def _records(l3: dict | None, l1: dict | None, span_id="task/turn_0_cmd"):
    out = []
    if l3 is not None:
        out.append(MeasurementRecord(span_id=span_id, layer="l3", payload=l3))
    if l1 is not None:
        out.append(MeasurementRecord(span_id=span_id, layer="l1", payload=l1))
    return out


# ─── the guard itself ────────────────────────────────────────────────

def test_an_inference_span_is_refused():
    assert attribution_refusal(l3=_l3(kind="inference"), l1=_l1(kind="inference")) == (
        "span_is_remote_inference_wait"
    )


def test_hosts_that_disagree_are_refused():
    reason = attribution_refusal(
        l3=_l3(measured_host="192.0.2.9"), l1=_l1(measured_host="master1")
    )
    assert reason == "l1_l3_measured_host_mismatch"


@pytest.mark.parametrize("l3_host", ["local", "", None, "unknown"])
def test_an_unresolved_host_is_not_treated_as_a_mismatch(l3_host):
    """"local" is the L3 probe's word for "no host was set", not a hostname.

    Concluding a mismatch from it would refuse every single-host run.
    """
    assert attribution_refusal(
        l3=_l3(measured_host=l3_host), l1=_l1(measured_host="master1")
    ) is None


def test_a_matching_local_execution_span_is_allowed_through():
    assert attribution_refusal(l3=_l3(), l1=_l1(), require_l1=True) is None


def test_a_missing_l1_is_refused_only_when_the_analyzer_divides_by_it():
    assert attribution_refusal(l3=_l3(), l1=None, require_l1=True) == "no_l1_cpu_attribution"
    assert attribution_refusal(l3=_l3(), l1=None) is None


def test_heavily_multiplexed_counters_are_refused():
    """Below 50% enabled the counts are a >2x extrapolation, not a measurement.

    Measured on this node, all sessions counting the same node over the same
    interval: 1 session = 100% enabled; 2 = 83%, cycles 19% apart; 3 = 41-62%,
    33% apart. A 30% spread on cycles moves IPC across any fixed threshold.
    """
    assert attribution_refusal(
        l3=_l3(counter_enabled_pct_min=41.0, counters_multiplexed=True)
    ) == "l3_counters_multiplexed"


def test_mild_multiplexing_is_reported_not_refused():
    """Above the floor the scaled estimate is noisy but usable."""
    assert attribution_refusal(
        l3=_l3(counter_enabled_pct_min=83.0, counters_multiplexed=True)
    ) is None


def test_multiplexing_is_refused_for_a_cache_only_analyzer_too():
    """CacheAnalyzer thresholds cache_miss_pct straight off these counters.

    Unlike the sibling-span rule, this one is NOT gated on require_l1: it
    invalidates the l3 counters themselves.
    """
    assert attribution_refusal(
        l3=_l3(counter_enabled_pct_min=30.0), require_l1=False
    ) == "l3_counters_multiplexed"


def test_an_unrecorded_enabled_fraction_does_not_refuse():
    """Forward-only, and no stored l3 row has it — 745 of 745.

    Refusing on absence would refuse the whole existing corpus over a question it
    cannot answer either way. `scope_evidence` reports None so a reader sees
    "unqualified" rather than a reassuring number.
    """
    assert attribution_refusal(l3=_l3(), l1=_l1(), require_l1=True) is None
    assert scope_evidence(l3=_l3())["l3_counter_enabled_pct_min"] is None


def test_the_enabled_fraction_is_reported_on_every_verdict():
    ev = scope_evidence(l3=_l3(counter_enabled_pct_min=83.0,
                               counters_multiplexed=True))
    assert ev["l3_counter_enabled_pct_min"] == 83.0
    assert ev["l3_counters_multiplexed"] is True


def test_a_wrong_machine_outranks_multiplexing():
    """Order matters: the most fundamental reason is the one reported."""
    reason = attribution_refusal(
        l3=_l3(measured_host="192.0.2.9", counter_enabled_pct_min=10.0),
        l1=_l1(measured_host="master1"),
    )
    assert reason == "l1_l3_measured_host_mismatch"


def test_cpu_shared_with_a_sibling_task_is_refused():
    """psutil's scope is the process, so two concurrent tasks get one CPU number.

    Each sibling span is credited the union of both tasks' work in full, and
    nothing in the payload said so until the sampler recorded the thread count.
    """
    assert attribution_refusal(
        l3=_l3(), l1=_l1(peak_concurrent_span_threads=4), require_l1=True
    ) == "l1_cpu_shared_with_sibling_spans"


def test_one_span_thread_is_not_a_refusal():
    assert attribution_refusal(
        l3=_l3(), l1=_l1(peak_concurrent_span_threads=1), require_l1=True
    ) is None


def test_an_absent_thread_count_is_not_refused():
    """Written forward-only, and every stored l1 row came from the serial driver.

    `run_driver` uses ThreadPoolExecutor(max_workers=1), so one span thread is
    the truth for the whole corpus; the concurrent path emits no l1 rows at all.
    Refusing on absence would refuse exactly the rows that are correct.
    """
    assert attribution_refusal(l3=_l3(), l1=_l1(), require_l1=True) is None


def test_a_shared_process_costs_a_cache_only_analyzer_nothing():
    """CacheAnalyzer reads l3 alone and is handed l1 only to compare hosts."""
    assert attribution_refusal(
        l3=_l3(), l1=_l1(peak_concurrent_span_threads=8)
    ) is None


def test_inference_outranks_host_mismatch():
    """Order matters: the most fundamental reason should be the one reported."""
    reason = attribution_refusal(
        l3=_l3(kind="inference", measured_host="worker1"), l1=_l1(measured_host="master1")
    )
    assert reason == "span_is_remote_inference_wait"


# ─── the analyzers ───────────────────────────────────────────────────

def _verdicts(analyzer, records):
    return [r for r in analyzer.analyze(records)]


def test_cpu_bound_refuses_an_llm_span_instead_of_recommending_ddr5():
    records = _records(_l3(kind="inference"), _l1(kind="inference"), "task/turn_0_llm")
    results = _verdicts(CPUBoundAnalyzer(), records)
    assert len(results) == 1
    assert results[0].verdict == "not_attributable:span_is_remote_inference_wait"
    assert results[0].confidence == 0.0
    assert not any("DDR5" in r for r in results[0].recommendations)


def test_cache_refuses_an_llm_span_instead_of_claiming_dram_bound():
    records = _records(_l3(kind="inference"), None, "task/turn_0_llm")
    results = _verdicts(CacheAnalyzer(), records)
    assert len(results) == 1
    assert results[0].verdict.startswith("not_attributable:")


def test_memory_bandwidth_refuses_an_llm_span():
    records = _records(_l3(kind="inference"), _l1(kind="inference"), "task/turn_0_llm")
    results = _verdicts(MemoryBandwidthAnalyzer(), records)
    assert len(results) == 1
    assert results[0].verdict.startswith("not_attributable:")


def test_cpu_bound_refuses_cross_host_pairs_rather_than_dividing_them():
    """242 stored spans divided master1 CPU seconds by another host's wall clock."""
    records = _records(_l3(measured_host="192.0.2.5"), _l1(measured_host="master1"))
    results = _verdicts(CPUBoundAnalyzer(), records)
    assert results[0].verdict == "not_attributable:l1_l3_measured_host_mismatch"
    assert results[0].evidence["l1_measured_host"] == "master1"
    assert results[0].evidence["l3_measured_host"] == "192.0.2.5"


def test_a_missing_l1_no_longer_reads_as_an_idle_cpu():
    """cpu_time_s defaulted to 0, so "no data" classified as io_bound."""
    results = _verdicts(CPUBoundAnalyzer(), _records(_l3(), None))
    assert results[0].verdict == "not_attributable:no_l1_cpu_attribution"


def test_the_analyzers_still_classify_an_attributable_span():
    """The guard must not be a blanket refusal — that would be its own defect."""
    records = _records(_l3(), _l1())
    for analyzer in (CPUBoundAnalyzer(), CacheAnalyzer(), MemoryBandwidthAnalyzer()):
        results = _verdicts(analyzer, records)
        assert results, f"{analyzer.name} produced nothing for an attributable span"
        assert not results[0].verdict.startswith("not_attributable:"), analyzer.name


# ─── absolute counter rates vs measurement scope ─────────────────────

def _saturated_core(scope):
    """A span that used one full core, with node-noise-level LLC misses."""
    return _records(
        _l3(measured_scope=scope, llc_miss_per_s=4.2e7, cache_miss_pct=62.9, duration_s=3.0),
        _l1(cpu_time_s=3.01, duration_us=3_000_000),
    )


def test_node_wide_llc_rate_does_not_outrank_the_spans_own_cpu_time():
    """The bug test_run_integration caught: a CPU exerciser called memory_bound.

    10M misses/s was calibrated as a workload property. Read off ``perf -a`` on a
    384-thread host, background activity alone clears it, so the memory_bound
    branch preempted the whole tree — 739 of 743 stored spans, and a synthetic
    exerciser pegging one core, all recommended DDR5-4800+.
    """
    result = next(iter(CPUBoundAnalyzer().analyze(_saturated_core("node"))))
    assert result.verdict == "core_bound"
    assert result.evidence["memory_bound_gate_met_but_unscoped"] is True
    assert not any("DDR5" in r for r in result.recommendations)


def test_span_scoped_counters_are_still_trusted_over_cpu_time():
    """The demotion is about scope, not about disliking memory_bound.

    With the counters confined to the span's own CPUs the rate does describe the
    span, so a saturated core that really is starved for bandwidth still says so.
    """
    result = next(iter(CPUBoundAnalyzer().analyze(_saturated_core("cores:97-104"))))
    assert result.verdict == "memory_bound"
    assert "memory_bound_gate_met_but_unscoped" not in result.evidence


@pytest.mark.parametrize(
    "scope,expected",
    [("node", False), (None, False), ("", False), ("cores:97-104", True),
     ("cgroup:/kubepods/pod123", True), ("pid:4412", True)],
)
def test_only_a_narrowed_scope_counts_as_span_scoped(scope, expected):
    """Unrecorded scope reads as node-wide: `perf -a` was the shipped default."""
    assert counters_are_span_scoped(_l3(measured_scope=scope)) is expected


def test_every_verdict_names_its_host_and_scope():
    """A verdict that does not say where it came from cannot be checked."""
    for analyzer in (CPUBoundAnalyzer(), CacheAnalyzer(), MemoryBandwidthAnalyzer()):
        result = next(iter(analyzer.analyze(_records(_l3(measured_scope="node"), _l1()))))
        assert result.evidence["l3_measured_host"] == "worker1", analyzer.name
        assert result.evidence["l3_measured_scope"] == "node", analyzer.name


def test_a_refusal_explains_how_to_make_the_span_attributable():
    results = _verdicts(CPUBoundAnalyzer(), _records(_l3(kind="inference"), _l1(kind="inference")))
    assert results[0].recommendations
    assert "refusal_explanation" in results[0].evidence
