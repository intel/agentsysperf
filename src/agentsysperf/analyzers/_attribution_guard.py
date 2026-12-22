#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Shared attribution guard for the CPU-microarchitecture analyzers.

``CPUBoundAnalyzer``, ``CacheAnalyzer`` and ``MemoryBandwidthAnalyzer`` all read
node-wide ``perf stat -a`` counters out of an ``l3`` record and pair them with a
process-wide ``psutil`` reading out of an ``l1`` record. Neither scope is the
span. Left unguarded that produced verdicts which were constant functions of the
corpus rather than measurements of it:

======================  =========================================
``cache``               ``dram_bound`` on 743 of 743 spans
``cpu_bound``           ``memory_bound`` on 739 of 743; never once ``cpu_bound``
``memory_bandwidth``    a memory bottleneck on 745 of 745
======================  =========================================

Two independent reasons those numbers cannot be believed, both checkable from
the records themselves:

**The span is a remote-inference wait.** 466 of the corpus' ``l3`` rows carry
``payload["kind"] == "inference"`` and a span id ending ``_llm``. The driver is
blocked on an HTTPS call to a remote model for the whole span — measured at
2.6% of one core. A microarchitecture bottleneck verdict there describes
whatever else the node was doing, and it recommended *"Consider Xeon SKU with
higher memory bandwidth (DDR5-4800+)"* on the strength of it.

**The two layers describe different machines.** ``l1`` samples the driver
process (master1); ``l3`` shells ``perf`` over ssh to whichever host
``AGENTSYSPERF_L3_HOST`` names. In the stored corpus 242 spans pair
``measured_host='master1'`` with an ``l3`` host that is a *worker's* IP address,
so ``cpu_time_s / duration_s`` divided one machine's CPU
seconds by another machine's wall clock, and then compared the result against a
threshold calibrated on neither.

The guard **refuses** rather than skipping. A skipped span is indistinguishable
from a span that was never measured, which is the failure mode migration 0013
exists to prevent; a refusal names why. Refusals carry ``confidence=0.0`` and a
``not_attributable:<reason>`` verdict, and their recommendations describe how to
make the span attributable instead of what CPU to buy.

Nothing here backfills or reinterprets a stored row: the guard runs at analysis
time on the records it is handed.
"""

from __future__ import annotations

from typing import Mapping, Optional

from agentsysperf.protocols import AnalysisResult

#: ``payload["kind"]`` values whose spans are, by construction, a wait on a
#: remote service rather than local computation. The driver holds the span open
#: across an HTTPS round trip to a hosted model, so local counters over that
#: window describe the rest of the machine.
REMOTE_WAIT_KINDS = frozenset({"inference"})

#: ``measured_host`` values that name no specific machine. ``"local"`` is the
#: L3 probe's own word for "no AGENTSYSPERF_L3_HOST was set", which is the
#: harness node — but the l1 sampler writes its resolved hostname, so the two
#: are not string-comparable and a mismatch cannot be concluded from them.
_UNRESOLVED_HOSTS = frozenset({None, "", "local", "localhost", "unknown"})

#: Below this counter-enabled percentage an ``l3`` row is refused rather than
#: thresholded.
#:
#: Not a taste call. When the PMU is oversubscribed, ``perf`` time-slices the
#: events and then **scales the counts up** to estimate the full interval, so a
#: row at 40% enabled is a 2.5x extrapolation from the part of the window that was
#: actually counted. Measured on this node, every session counting the same whole
#: node over the same interval: **1 concurrent session = 100% enabled; 2 = 83%,
#: with cycles 19% apart; 3 = 41-62%, 33% apart; 4 = 28-40%.** A 30% spread on
#: cycles moves IPC across any fixed threshold, so at that point the verdict is a
#: property of PMU contention rather than of the workload.
#:
#: 50% is where the extrapolation factor passes 2x — more of the window was
#: unobserved than observed. Above it the scaled estimate is noisy but usable and
#: the exact fraction is reported on every verdict instead
#: (:func:`scope_evidence`), which is the same reported-vs-enforced split the rest
#: of this module uses.
#:
#: Compared against the **minimum** interval, not the mean, and the difference is
#: not academic. perf scales each interval independently, so one interval at 1%
#: enabled contributes a **100x** extrapolation to the span's sum. Measured
#: end-to-end here, one 3-second span against three rival whole-node sessions:
#: ``counter_enabled_pct_min = 1.0`` while ``counter_enabled_pct_mean = 92.71`` —
#: the mean sails past this floor and the min catches it, and the span's IPC came
#: back 3.595 against 2.885 for the same workload measured alone. A 25% error
#: published at full confidence is exactly what this refuses.
MIN_COUNTER_ENABLED_PCT = 50.0

_REASON_TEXT = {
    "span_is_remote_inference_wait": (
        "this span is a remote model call: the process is blocked on the network "
        "for its duration, so local CPU counters over the window describe other "
        "work on the machine, not this span"
    ),
    "l1_l3_measured_host_mismatch": (
        "the l1 and l3 records were captured on different hosts, so any ratio "
        "combining them (cpu_time_s / duration_s) has a numerator and a "
        "denominator from different machines"
    ),
    "l3_counters_multiplexed": (
        "the PMU was oversubscribed for this capture, so perf counted the events "
        "for only part of the window and scaled the results up — the counters are "
        "an extrapolation of more than 2x, and a verdict thresholded on them "
        "describes counter contention as much as the workload"
    ),
    "l1_cpu_shared_with_sibling_spans": (
        "more than one thread held an open span while this one was open, so the "
        "l1 CPU fields are the whole process's work — the union of every "
        "concurrent task — credited in full to this span alone"
    ),
    "no_l1_cpu_attribution": (
        "no l1 record accompanies this span, so cpu_utilization would be a "
        "default of 0 rather than a measurement — which reads as 'idle'"
    ),
}

_REASON_FIX = {
    "span_is_remote_inference_wait": [
        "For inference spans read the trace (tokens, latency, cost), not the PMU.",
        "To make a local counter meaningful here, serve the model locally and "
        "re-measure; a hosted endpoint puts the work on someone else's CPU.",
    ],
    "l1_l3_measured_host_mismatch": [
        "Run the driver on the host being profiled, or set AGENTSYSPERF_L3_HOST "
        "to the host the driver runs on, so both layers describe one machine.",
        "Until then, treat l3 as node context for the remote host and l1 as "
        "driver cost — do not divide one by the other.",
    ],
    "l3_counters_multiplexed": [
        "Collect fewer events per capture: the PMU has a fixed number of "
        "general-purpose counters, and asking for more than fit forces perf to "
        "time-slice them.",
        "Make sure only ONE process on the node collects node-wide counters — two "
        "concurrent `perf stat -a` sessions measured 83% enabled here and three "
        "measured 41-62%. See agentsysperf.measurements._node_lease.",
        "Check that no exclusive-PMU collector is holding the counters (the "
        "agentsysperf-emon plugin stands down with AGENTSYSPERF_DISABLE_EMON=1).",
    ],
    "l1_cpu_shared_with_sibling_spans": [
        "Run one task per PROCESS, not per thread: psutil's scope is the process, "
        "so a process that owns exactly one task makes l1 correct by construction.",
        "Until then read cell-level aggregates (throughput, node CPU) and do not "
        "divide one task's l1 CPU by its own wall clock.",
    ],
    "no_l1_cpu_attribution": [
        "Check that the l1 sampler ran for this span (a span shorter than one "
        "sample interval emits no l1 record).",
        "See runner.py's span/thread rules: work on a thread other than the one "
        "that opened the span is not attributed to it.",
    ],
}


def _host_known(host: object) -> bool:
    return isinstance(host, str) and host.strip().lower() not in _UNRESOLVED_HOSTS


def attribution_refusal(
    *,
    l3: Optional[Mapping] = None,
    l1: Optional[Mapping] = None,
    require_l1: bool = False,
) -> Optional[str]:
    """Return a refusal reason for this span, or ``None`` if it is attributable.

    Checked in order of how badly each one invalidates the verdict.

    Parameters
    ----------
    l3, l1
        The two payloads, or ``None`` when the layer is absent.
    require_l1
        Set by analyzers that divide by an l1 field. ``CacheAnalyzer`` reads only
        l3, so a missing l1 costs it nothing and it leaves this ``False``.
    """
    l3 = l3 or {}
    l1 = l1 or {}

    kind = l3.get("kind") or l1.get("kind")
    if kind in REMOTE_WAIT_KINDS:
        return "span_is_remote_inference_wait"

    if counters_are_cgroup_scoped(l3):
        # The counters AND the CPU seconds come from the task pod's own cgroup, read on
        # the node that ran it (agentsysperf/measurements/l3_cgroup). The l1 record is
        # the driver process on another node; no ratio here needs it, so neither its
        # host nor its sibling spans can invalidate this verdict. Multiplexing still can.
        enabled = l3.get("counter_enabled_pct_min")
        if isinstance(enabled, (int, float)) and enabled < MIN_COUNTER_ENABLED_PCT:
            return "l3_counters_multiplexed"
        return None

    l1_host, l3_host = l1.get("measured_host"), l3.get("measured_host")
    if _host_known(l1_host) and _host_known(l3_host) and l1_host != l3_host:
        return "l1_l3_measured_host_mismatch"

    # Not gated on require_l1: this invalidates the l3 counters themselves, which
    # are the primary input for all three analyzers — CacheAnalyzer thresholds
    # cache_miss_pct straight off them.
    #
    # Absent means "not recorded", and here that must NOT refuse: the field is
    # written forward-only and no stored l3 row has it (745 of 745), so refusing on
    # absence would refuse the entire existing corpus over a question it cannot
    # answer either way. The fraction IS reported on every verdict via
    # scope_evidence, so a reader sees None rather than a reassuring number.
    enabled = l3.get("counter_enabled_pct_min")
    if isinstance(enabled, (int, float)) and enabled < MIN_COUNTER_ENABLED_PCT:
        return "l3_counters_multiplexed"

    # Only for analyzers that divide by an l1 field. CacheAnalyzer is handed l1
    # solely to compare hosts, so a process shared with siblings costs it nothing.
    #
    # Absent key means "not recorded", and here that does NOT license a refusal:
    # the field is written forward-only, and every l1 row in the stored corpus
    # came from the serial driver (`ThreadPoolExecutor(max_workers=1)`), where one
    # span thread is the truth. The concurrent path emits no l1 rows at all —
    # its coroutines share one native tid, so the tid-keyed registry pops the
    # wrong record. Refusing on absence would therefore refuse the only rows that
    # are correct.
    if require_l1 and int(l1.get("peak_concurrent_span_threads") or 0) > 1:
        return "l1_cpu_shared_with_sibling_spans"

    if require_l1 and not l1:
        return "no_l1_cpu_attribution"

    return None


def counters_are_cgroup_scoped(l3: Optional[Mapping] = None) -> bool:
    """True when the l3 row was counted on the task pod's own cgroup by the node's
    observer and carries that cgroup's CPU seconds (``cpu_seconds``) for the same window,
    so no l1 field is needed for any ratio."""
    l3 = l3 or {}
    return l3.get("measured_scope") == "environment_cgroup" and l3.get("cpu_seconds") is not None


def counters_are_span_scoped(l3: Optional[Mapping] = None) -> bool:
    """True only when the l3 counters were confined to the span's own CPUs.

    The L3 probe's default is ``perf stat -a`` — the whole node, every other
    process included — and it records that as ``measured_scope='node'``. It
    reports ``cores:<range>`` when given a core range and the target string
    (``cgroup:...``, ``pid:...``) when narrowed that way; only those cases are
    span-scoped.

    Absent scope returns ``False``. Rows written before the probe recorded scope
    carry none, and the shipped default for all of them was ``perf -a``, so
    "unknown" is much closer to node-wide than to span-scoped. Guessing the
    other way would silently license the very inference this module exists to
    stop.

    Why any of this matters: an *absolute* counter rate is not scope-portable.
    ``llc_miss_per_s > 10_000_000`` was calibrated as a property of a workload,
    but read off a 384-thread node it is cleared by background activity alone,
    which is how ``CPUBoundAnalyzer`` came to answer ``memory_bound`` for 739 of
    743 spans — including a synthetic CPU exerciser pegging one core.
    """
    scope = (l3 or {}).get("measured_scope")
    if not isinstance(scope, str) or not scope.strip():
        return False
    return scope.strip().lower() != "node"


def scope_evidence(l3: Optional[Mapping] = None, l1: Optional[Mapping] = None) -> dict:
    """The scope fields a reader needs to judge a verdict, for every verdict.

    Deliberately *reported* and not enforced. Whether node-wide counters may be
    attributed to a span at all is the open per-task-attribution question — it is
    not settled here, and a guard that refused on scope would pre-empt it. What
    is settled: a verdict that does not say which machine and what scope it came
    from cannot be checked by anyone.

    ``measured_scope`` is absent on rows written before the L3 probe recorded it.
    ``None`` here means "not recorded", never "node".
    """
    l3, l1 = l3 or {}, l1 or {}
    return {
        "l3_measured_host": l3.get("measured_host"),
        "l3_measured_scope": l3.get("measured_scope"),
        "l1_measured_host": l1.get("measured_host") or None,
        "l1_measured_scope": l1.get("measured_scope") or None,
        # How much of the window the PMU actually counted. None on every row
        # written before the probe recorded it — which is all 745 stored l3 rows,
        # so absent here means "unqualified", never "100%".
        "l3_counter_enabled_pct_min": l3.get("counter_enabled_pct_min"),
        "l3_counters_multiplexed": l3.get("counters_multiplexed"),
        # 1 = this span had the process to itself; >1 = its CPU is shared with
        # sibling tasks; None = written before the sampler recorded it.
        "l1_peak_concurrent_span_threads": l1.get("peak_concurrent_span_threads"),
    }


def refusal_result(
    reason: str,
    *,
    span_id: str,
    analyzer_name: str,
    evidence: Optional[Mapping] = None,
) -> AnalysisResult:
    """Build the typed refusal this analyzer emits instead of a bottleneck verdict."""
    detail = dict(evidence or {})
    detail["refusal_reason"] = reason
    detail["refusal_explanation"] = _REASON_TEXT.get(reason, reason)
    return AnalysisResult(
        verdict=f"not_attributable:{reason}",
        confidence=0.0,
        evidence=detail,
        recommendations=_REASON_FIX.get(
            reason, ["Make the span's counters attributable before reading a verdict."]
        ),
        span_id=span_id,
        analyzer_name=analyzer_name,
    )


__all__ = [
    "MIN_COUNTER_ENABLED_PCT",
    "counters_are_cgroup_scoped",
    "REMOTE_WAIT_KINDS",
    "attribution_refusal",
    "counters_are_span_scoped",
    "refusal_result",
    "scope_evidence",
]
