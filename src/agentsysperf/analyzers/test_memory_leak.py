#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins MemoryLeakAnalyzer to an actual time series.

The analyzer used to build its x-axis from each span's own ``duration_us`` — a
length, not a position — so it regressed peak RSS against how long each span took,
in arrival order. On all 21 stored runs that produced ``gc_pressure`` at confidence
0.75 from an r² of 0.0041: a fit explaining 0.4% of the variance, published as a
finding. The x-axis is now ``span_started_at_ns``, which the L1 probe records.
"""

from __future__ import annotations

from agentsysperf.analyzers.memory_leak import MemoryLeakAnalyzer
from agentsysperf.protocols import MeasurementRecord as MR

_BASE_NS = 812_004_991_338  # a monotonic reading, as time.monotonic_ns() returns


def _l1(rss_mb, at_minutes, *, timeline=True, span="t/turn"):
    payload = {
        "kind": "execution",
        "rss_kb_peak": int(rss_mb * 1024),
        "duration_us": 2_000_000,
    }
    if timeline:
        payload["span_started_at_ns"] = int(_BASE_NS + at_minutes * 60 * 1e9)
    return MR(span_id=f"{span}_{at_minutes}", layer="l1", payload=payload)


def _only(records):
    out = list(MemoryLeakAnalyzer().analyze(records))
    assert len(out) == 1, f"expected one verdict, got {len(out)}"
    return out[0]


def test_records_without_a_timeline_are_refused_not_regressed():
    """The stored corpus: 21 of 21 runs, all previously given a gc_pressure verdict."""
    recs = [_l1(400 + i * 3, i, timeline=False) for i in range(8)]
    res = _only(recs)
    assert res.verdict == "not_attributable:l1_records_carry_no_timeline"
    assert res.confidence == 0.0
    assert res.evidence["untimed_l1_records"] == 8


def test_a_refusal_does_not_read_as_leak_free():
    """"Nothing determined" and "no leak" must not look the same to a reader."""
    res = _only([_l1(400, i, timeline=False) for i in range(5)])
    assert "not" in res.recommendations[0].lower()
    assert res.verdict != "stable"


def test_a_failed_fit_is_refused_rather_than_called_gc_pressure():
    """r² below the floor with no sawtooth is a failed regression, not a finding.

    This is the exact branch that turned "the line does not fit" into a published
    verdict at confidence 0.75.
    """
    # One transient spike and back: 500 MB of spread, so not flat; one reversal,
    # so not a sawtooth; and no line describes it (r² = 0.007). Nothing here
    # supports "leak", "stable" or "GC" — the honest answer is that the run does
    # not resolve a trend.
    spike = [400, 401, 400, 900, 401, 400, 402, 401]
    res = _only([_l1(v, i * 0.5) for i, v in enumerate(spike)])
    assert res.verdict.startswith("not_attributable:"), res.verdict
    assert res.evidence["r_squared"] < MemoryLeakAnalyzer.MIN_R_SQUARED


def test_a_steady_run_is_stable_even_though_r_squared_is_near_zero():
    """r² is uninformative when there is no variance to explain.

    RSS holding within 2 MB of 400 is stable; a regression on that noise fits
    terribly (r² ~ 0.001) and refusing on that basis would be its own defect.
    """
    noisy = [400, 402, 399, 401, 400, 403, 398, 401]
    res = _only([_l1(v, i * 0.5) for i, v in enumerate(noisy)])
    assert res.verdict == "stable"
    assert res.evidence["r_squared"] < 0.05


def test_sampling_jitter_is_not_called_gc_pressure():
    """The sawtooth needs real amplitude, not just alternating signs.

    ±1 MB on a 400 MB process reverses direction constantly; that is jitter.
    """
    jitter = [(x, 400 + (1 if i % 2 else -1)) for i, x in enumerate(range(8))]
    series = [(t * 30.0, v) for t, v in jitter]
    assert MemoryLeakAnalyzer()._alternates(series) is False


def test_a_real_leak_is_still_detected():
    """The floor must not have made the analyzer useless — it is a floor, not a mute."""
    recs = [_l1(400 + i * 12, i) for i in range(10)]  # +12 MB/min, near-perfect fit
    res = _only(recs)
    assert res.verdict == "leak_suspected"
    assert 11.0 < res.evidence["rss_growth_mb_per_min"] < 13.0


def test_the_slope_is_per_minute_of_elapsed_time():
    """The old x-axis was span duration, so the "MB/min" unit was fictional."""
    res = _only([_l1(100 + i * 5, i) for i in range(8)])  # 5 MB per minute
    assert abs(res.evidence["rss_growth_mb_per_min"] - 5.0) < 0.01
    assert abs(res.evidence["span_minutes"] - 7.0) < 0.01


def test_arrival_order_does_not_decide_initial_and_final():
    """Records are sorted by time, so "initial"/"final" mean earliest/latest."""
    recs = [_l1(400 + i * 12, i) for i in range(10)]
    forward = _only(recs).evidence
    backward = _only(list(reversed(recs))).evidence
    assert forward["initial_rss_mb"] == backward["initial_rss_mb"]
    assert forward["final_rss_mb"] == backward["final_rss_mb"]
    assert forward["initial_rss_mb"] < forward["final_rss_mb"]


def test_gc_pressure_requires_an_actual_sawtooth():
    """RSS that repeatedly climbs and falls back — positive evidence, not a bad fit."""
    saw = [400, 460, 405, 470, 410, 465, 402, 468, 407]
    res = _only([_l1(v, i * 0.5) for i, v in enumerate(saw)])
    assert res.verdict == "gc_pressure"
    assert res.evidence["sawtooth"] is True


def test_a_stable_run_is_reported_stable():
    """A flat, well-fit series is a real answer and must not be swallowed."""
    res = _only([_l1(400 + i * 0.01, i) for i in range(10)])
    assert res.verdict == "stable"


def test_fewer_than_three_timed_samples_yields_nothing():
    """Below the regression minimum, with no untimed records to explain: silence.

    Distinct from a refusal — there is no defect to report, just too little data,
    and the run may legitimately have had two spans.
    """
    assert list(MemoryLeakAnalyzer().analyze([_l1(400, 0), _l1(401, 1)])) == []
