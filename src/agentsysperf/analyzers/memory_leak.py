#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""MemoryLeakAnalyzer — detects memory leaks via RSS growth analysis.

Uses linear regression on RSS time-series to detect monotonic growth
patterns that indicate leaks, vs stable patterns (healthy) or sawtooth
patterns (GC pressure).

**There has to be a time series.** This analyzer previously built its x-axis from
each span's own ``duration_us`` — a length, not a position — so it regressed peak
RSS against how long each span happened to take, in whatever order the records
arrived. That is not a trend over time, and the r² it produced was a measure of
nothing: on the stored corpus it reported ``gc_pressure`` at confidence 0.75 off
an r² of 0.0041, i.e. the fit explained 0.4% of the variance and the verdict was
published anyway. ``initial_rss_mb`` and ``final_rss_mb`` were likewise the first
and last records in arrival order, not the earliest and latest in time.

The x-axis is now ``payload["span_started_at_ns"]``, which the L1 probe records.
Rows written before it existed carry no timeline, and the fix for those is to
re-measure, not to reinterpret: they get a typed refusal. Same for a fit too poor
to support any verdict — ``gc_pressure`` was the branch that turned a failed
regression into a finding, so it now requires evidence of an actual sawtooth
(alternating sign) rather than merely a low r².
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional, Sequence

from agentsysperf.protocols import AnalysisContext, AnalysisResult, MeasurementRecord

logger = logging.getLogger(__name__)


class MemoryLeakAnalyzer:
    """Detects memory leaks from L1 RSS time-series.

    Classification:
    - Monotonic growth (slope > threshold, high r²) → leak_suspected
    - Stable (low slope, high r²) → stable
    - Sawtooth (low r², varying slope) → gc_pressure

    Thresholds:
    - Leak: slope > 1 MB/min AND r² > 0.7
    - Stable: slope < 0.5 MB/min
    - GC pressure: alternating growth/shrink across the run AND r² < 0.5

    Requires ``span_started_at_ns`` on the l1 payloads to place each sample on the
    run's timeline; without it there is no series to fit and the analyzer refuses.
    """

    name: str = "memory_leak"
    input_layers = frozenset(["l1"])

    #: Below this, a linear fit explains too little of the variance to support any
    #: verdict — including a negative one. 0.3 is a floor, not a calibration: it
    #: exists to stop a failed regression from being reported as a finding.
    MIN_R_SQUARED = 0.3

    def analyze(
        self,
        records: Sequence[MeasurementRecord],
        *,
        context: Optional[AnalysisContext] = None,
    ) -> Iterable[AnalysisResult]:
        """Analyze memory growth across all L1 records in the run."""
        # Extract the RSS series, positioned on the run's timeline by the span's
        # start. Records missing that key predate it being recorded; there is no
        # way to place them in time, so they are counted and refused, not guessed.
        rss_series = []
        untimed = 0
        for rec in records:
            if rec.layer != "l1":
                continue
            rss_kb = rec.payload.get("rss_kb_peak")
            if rss_kb is None:
                continue
            started_at_ns = rec.payload.get("span_started_at_ns")
            if started_at_ns is None:
                untimed += 1
                continue
            rss_series.append((started_at_ns / 1e9, rss_kb / 1024.0))  # (time_s, rss_mb)

        if untimed and len(rss_series) < 3:
            yield self._refuse(
                "l1_records_carry_no_timeline",
                "these l1 records have no span_started_at_ns, so the samples "
                "cannot be ordered in time and there is no series to fit; "
                "re-measure with a current L1 probe",
                {"untimed_l1_records": untimed, "timed_l1_records": len(rss_series)},
            )
            return

        if len(rss_series) < 3:
            # Need at least 3 points for meaningful regression
            logger.debug(
                "MemoryLeakAnalyzer: only %d L1 records, skipping (need >= 3)",
                len(rss_series),
            )
            return

        # In time order, so "initial" and "final" mean what they say and the fit
        # is against elapsed time rather than arrival order.
        rss_series.sort(key=lambda p: p[0])

        # Fit linear regression
        slope, r_squared = self._fit_linear(rss_series)

        # A fit this poor cannot support a verdict in either direction. The old
        # code read a low r² as positive evidence of GC sawtooth and published it
        # at confidence 0.75; r²=0.0041 means the line explains 0.4% of the
        # variance, which is a failed regression, not a finding.
        #
        # The floor does not apply to a flat run. r² is 1 - SS_res/SS_tot, so when
        # there is almost no variance to explain it goes to zero however good the
        # answer is: RSS holding within a couple of MB of 400 is *stable*, and
        # refusing to say so because a regression on noise fit badly would be its
        # own kind of wrong. Checked before the floor, on the raw spread.
        sawtooth = self._alternates(rss_series)
        flat = self._is_flat(rss_series)
        if not flat and r_squared < self.MIN_R_SQUARED and not sawtooth:
            yield self._refuse(
                "no_trend_resolvable",
                f"a linear fit explains only {r_squared * 100:.1f}% of the RSS "
                f"variance and the samples show no consistent sawtooth, so "
                f"neither growth nor stability is distinguishable from noise",
                {
                    "r_squared": float(r_squared),
                    "rss_growth_mb_per_min": float(slope),
                    "sample_count": len(rss_series),
                    "span_minutes": (rss_series[-1][0] - rss_series[0][0]) / 60.0,
                },
            )
            return

        # Classify
        if slope > 1.0 and r_squared > 0.7:
            verdict = "leak_suspected"
            confidence = min(r_squared, 0.95)
            recommendations = [
                f"Memory growth detected: {slope:.1f} MB/min",
                "Profile with py-spy or valgrind to identify leak source",
                "Check for unbounded cache growth in agent framework",
            ]
        elif abs(slope) < 0.5:
            verdict = "stable"
            confidence = 0.90
            recommendations = [
                "RSS is stable after warmup — no leak detected",
            ]
        elif sawtooth and r_squared < 0.5:
            verdict = "gc_pressure"
            confidence = 0.75
            recommendations = [
                "RSS repeatedly grows and falls back — consistent with GC sawtooth",
                "Consider tuning GC parameters or reducing allocation rate",
            ]
        else:
            verdict = "growing"
            confidence = 0.70
            recommendations = [
                f"RSS growing at {slope:.1f} MB/min",
                "Monitor over longer run to confirm leak vs warmup",
            ]

        evidence = {
            "rss_growth_mb_per_min": float(slope),
            "r_squared": float(r_squared),
            "sample_count": len(rss_series),
            # Earliest and latest in time — the series is sorted above. These were
            # previously the first and last records in arrival order.
            "initial_rss_mb": rss_series[0][1],
            "final_rss_mb": rss_series[-1][1],
            # How long the trend was observed over. A slope in MB/min extrapolated
            # from a 40-second window is not a leak rate, and the reader needs the
            # window to judge that.
            "span_minutes": round((rss_series[-1][0] - rss_series[0][0]) / 60.0, 3),
            "sawtooth": sawtooth,
        }
        if untimed:
            # Some records were dropped for having no timeline. Say so, or the
            # sample_count above reads as the whole run.
            evidence["untimed_l1_records_excluded"] = untimed

        yield AnalysisResult(
            verdict=verdict,
            confidence=confidence,
            evidence=evidence,
            recommendations=recommendations,
            span_id=None,  # Run-wide analysis, not per-span
            analyzer_name=self.name,
        )

    def _refuse(self, reason: str, explanation: str, evidence: dict) -> AnalysisResult:
        """A typed refusal, in the same shape the other analyzers use.

        Emitted rather than returning nothing: a silent skip is indistinguishable
        from a run that was never analysed, and "no leak reported" would then read
        as "no leak found".
        """
        return AnalysisResult(
            verdict=f"not_attributable:{reason}",
            confidence=0.0,
            evidence={**evidence, "refusal_reason": reason,
                      "refusal_explanation": explanation},
            recommendations=[
                "Do not read this run as leak-free — nothing was determined.",
                "Re-measure with more, longer-lived spans to resolve an RSS trend.",
            ],
            span_id=None,
            analyzer_name=self.name,
        )

    @staticmethod
    def _is_flat(series: list[tuple[float, float]], rel: float = 0.02) -> bool:
        """True when RSS never moves more than ``rel`` of its own level.

        Used to keep the r² floor from refusing a run that is simply steady: with
        no variance to explain, a low r² says nothing about the answer's quality.
        """
        y = [rss for _, rss in series]
        mean = sum(y) / len(y)
        return mean > 0 and (max(y) - min(y)) / mean < rel

    @staticmethod
    def _alternates(series: list[tuple[float, float]], rel: float = 0.05) -> bool:
        """True when RSS repeatedly grows and falls back by a real amount.

        Positive evidence for ``gc_pressure``. A low r² on its own only says the
        line does not fit, which is equally consistent with a step change, a
        spike, or noise — so the verdict needs the shape, not just the bad fit.

        Two requirements, both needed: at least two direction reversals, so a
        single dip does not qualify; and swings of at least ``rel`` of mean RSS,
        so ±1 MB of sampling jitter on a 400 MB process is not called GC churn.
        """
        y = [rss for _, rss in series]
        mean = sum(y) / len(y)
        if mean <= 0:
            return False
        floor = mean * rel
        deltas = [b - a for a, b in zip(y, y[1:]) if abs(b - a) >= floor]
        if len(deltas) < 3:
            return False
        reversals = sum(
            1 for x, y_ in zip(deltas, deltas[1:]) if (x > 0) != (y_ > 0)
        )
        return reversals >= 2

    def _fit_linear(self, series: list[tuple[float, float]]) -> tuple[float, float]:
        """Fit y = mx + b to time-series, return (slope, r²).

        Simple least-squares linear regression.
        """
        n = len(series)
        if n < 2:
            return 0.0, 0.0

        x = [t for t, _ in series]
        y = [rss for _, rss in series]

        # Normalize time to minutes for interpretable slope
        x_min = [(t - x[0]) / 60.0 for t in x]

        mean_x = sum(x_min) / n
        mean_y = sum(y) / n

        ss_xx = sum((xi - mean_x) ** 2 for xi in x_min)
        ss_yy = sum((yi - mean_y) ** 2 for yi in y)
        ss_xy = sum((x_min[i] - mean_x) * (y[i] - mean_y) for i in range(n))

        if ss_xx == 0:
            return 0.0, 0.0

        slope = ss_xy / ss_xx
        intercept = mean_y - slope * mean_x

        # Compute r²
        y_pred = [slope * xi + intercept for xi in x_min]
        ss_res = sum((y[i] - y_pred[i]) ** 2 for i in range(n))
        r_squared = 1 - (ss_res / ss_yy) if ss_yy > 0 else 0.0

        return slope, r_squared


__all__ = ["MemoryLeakAnalyzer"]
