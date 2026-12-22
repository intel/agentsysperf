#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""NetworkLatencyAnalyzer — what the task's network cost each phase, and why.

``PhaseProfiler`` can say ``admit`` took 38 s. The ``net`` measurement layer
(:mod:`agentsysperf.measurements.net`) says how many bytes and packets crossed
the environment's interfaces while it was open. This analyzer answers the
question those two only imply: **was the phase's wall time spent moving data,
computing on it, or waiting?** On a CPU-architecture benchmark those three lead
to opposite conclusions — more cores, a faster link, or neither.

What it can conclude, and how
-----------------------------

There is no RTT in the input. Interface counters carry bytes, packets, errors
and drops — never a round-trip time. So the latency verdict is *inferred*, from
three measured relationships:

1. **Wire-busy fraction.** Take the highest throughput any phase in this run
   actually achieved (``peak_bytes_per_s``) as the host's demonstrated
   capability, then ask how long *this* phase's bytes would have taken at that
   rate (``wire_time_s``). A phase that spent most of its duration at that rate
   was moving data (bandwidth-bound). A phase that moved real volume but only
   used a small fraction of the demonstrated rate had an idle wire — the bytes
   were not the limiter, the gaps between them were.
   This is a **within-run relative** comparison. It makes no claim about the
   link's actual capacity, which nothing here measures.
2. **Average packet size.** Near-MTU packets are bulk transfer, where cost
   scales with bytes. Small packets are request/response chatter, where cost
   scales with round trips — and where a high packet *rate* is itself a CPU cost
   (per-packet softirq/interrupt work), which matters on a core-scaling study.
   Read it as a *shape*, not a wire fact: a veth's counters are post-GRO, so a
   bulk phase legitimately reports 3-4 KB per "packet" — above the 1500 B MTU.
3. **CPU time in the same span**, when L1 is also recording. This is the
   *harness process*' CPU (``runner.py`` samples its own ``cpu_times()``), not
   the container's, so busy cores here mean AgentSysPerf itself was working —
   staging, hashing, uploading — while the wire idled. Cheap and worth naming,
   because it is harness overhead masquerading as workload time.

What it cannot conclude
-----------------------

* **No DNS/TLS/TTFB, no per-request latency.** That needs a request-scoped
  ``NetworkTelemetry`` protocol (host-side, not built). When this
  analyzer finds a latency-limited phase, the honest next step it recommends is
  that measurement — not a number it made up.
* **Nothing about CPU inside the environment.** L1's ``cpu_time_s`` is the
  harness process', so a phase that was neither on the wire nor on the harness'
  cores is reported as ``environment``: the time went inside the pod (its own
  compute, its scheduling, or a remote wait) and this analyzer cannot say which.
* **Nothing about LLM/gateway traffic.** The agent loop talks to the gateway
  from the host process, so the task's namespace never sees those bytes. A
  ``reason`` phase absent from this report is absent because nobody measured its
  network, not because it had none. The evidence says so explicitly in
  ``phases_time_only``.
* **Nothing about the image pull**, which happens before the namespace exists.
  An ``admit`` phase carrying a cumulative (``environment_start``) baseline is
  flagged in ``cumulative_baseline_phases``: it is a total since the environment
  came up, not a delta, and it is not comparable to a diffed phase.

Thresholds below are first-cut engineering judgement, not calibrated constants —
no hardware run has been analyzed with them yet. They are stated as module
constants so a calibration pass can move them in one place, and the verdict
confidences reflect the uncertainty.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from agentsysperf.analyzers.phase_profiler import PHASE_ORDER
from agentsysperf.protocols import AnalysisContext, AnalysisResult, MeasurementRecord

logger = logging.getLogger(__name__)

# ── Classification thresholds (first-cut estimates — calibrate) ──

#: Below this, a task's total traffic cannot explain a multi-second phase at any
#: plausible link speed, so the network is exonerated rather than characterized.
NEGLIGIBLE_TASK_BYTES = 256 * 1024
#: Same idea per phase.
NEGLIGIBLE_PHASE_BYTES = 64 * 1024

#: A phase whose bytes would take at least this share of its own duration at the
#: run's demonstrated peak rate really was moving data for most of the phase.
WIRE_DOMINANT_PCT = 60.0

#: Harness CPU time this share of a phase's wall clock means the harness process
#: was busy — an idle wire alongside it is AgentSysPerf's own work, not the link.
CPU_BUSY_PCT = 50.0

#: Loss is only a finding above BOTH of these. A veth pair reports a stray drop
#: at environment start (an unanswered broadcast, a closed socket) on a link
#: behaving perfectly, and the first hardware run tripped ``network_lossy`` on
#: 1 packet in 9,934 — burying the real bandwidth finding underneath it.
LOSS_MIN_PACKETS = 8
LOSS_MIN_RATE_PCT = 0.01

#: Average bytes per packet. Ethernet's MTU is 1500, so near it is bulk
#: transfer; a few hundred bytes is request/response chatter whose cost is round
#: trips, not bandwidth.
BULK_PACKET_BYTES = 1000.0
CHATTY_PACKET_BYTES = 300.0

#: A phase only counts as the peak-rate basis if it moved real volume over a
#: real interval. A 2 KB read in 3 ms would otherwise "demonstrate" a rate no
#: sustained transfer can reach, and every other phase would look latency-bound.
PEAK_MIN_BYTES = 1024 * 1024
PEAK_MIN_DURATION_S = 0.5

#: Packet rate above which per-packet host processing (softirq, interrupts) is
#: itself worth reporting on a core-scaling study.
HIGH_PACKET_RATE = 20_000.0

_SCOPE_NOTE = (
    "environment-side interface counters only: excludes the host-side "
    "LLM/gateway traffic of the agent loop and the container image pull"
)

#: Why an average packet may exceed the MTU. Carried in the evidence so a reader
#: does not take a 3 KB "packet" for a measurement error.
_PACKET_NOTE = (
    "avg_packet_bytes is post-GRO: the kernel coalesces received segments before "
    "the veth counter sees them, so bulk phases read well above the 1500 B MTU. "
    "Use it as traffic shape, not as an on-wire frame size"
)

#: What L1's cpu_time_s actually covers, recorded next to every CPU figure below.
_CPU_SCOPE = "harness_process"


@dataclass
class _PhaseNet:
    """Accumulated network counters for one phase of one task."""

    phase: str
    span_count: int = 0
    duration_s: float = 0.0
    rx_bytes: int = 0
    tx_bytes: int = 0
    packets: int = 0
    errors: int = 0
    dropped: int = 0
    baselines: Set[str] = field(default_factory=set)
    interfaces: Set[str] = field(default_factory=set)
    cpu_time_s: float = 0.0
    #: False as soon as one span in this bucket had no L1 record — a partial CPU
    #: sum would understate the cores' share and mislabel compute as network.
    cpu_known: bool = True

    @property
    def total_bytes(self) -> int:
        return self.rx_bytes + self.tx_bytes

    @property
    def bytes_per_s(self) -> Optional[float]:
        return self.total_bytes / self.duration_s if self.duration_s > 0 else None

    @property
    def packets_per_s(self) -> Optional[float]:
        return self.packets / self.duration_s if self.duration_s > 0 else None

    @property
    def avg_packet_bytes(self) -> Optional[float]:
        return self.total_bytes / self.packets if self.packets > 0 else None

    @property
    def cpu_pct(self) -> Optional[float]:
        if not self.cpu_known or self.duration_s <= 0:
            return None
        return self.cpu_time_s / self.duration_s * 100.0


def _split_task_and_phase(record: MeasurementRecord) -> Tuple[str, str]:
    """Recover ``(task_id, phase)`` from a net record.

    ``phase_span`` builds ids as ``{task_id}/{phase}`` and puts the phase in
    ``node_id``, and task ids themselves contain slashes
    (``terminal-bench/demo``), so the node_id is what makes the split
    unambiguous. Falls back to trimming the last component for a record that
    predates the convention.
    """
    node_id = str(record.payload.get("node_id") or "")
    span_id = record.span_id
    suffix = f"/{node_id}"
    if node_id and span_id.endswith(suffix):
        return span_id[: -len(suffix)], node_id
    head, sep, tail = span_id.rpartition("/")
    if sep:
        return head, node_id or tail
    return span_id, node_id or span_id


def _phase_sort_key(phase: str) -> Tuple[int, str]:
    """Pipeline order first, then anything else (per-turn spans) alphabetically."""
    return (PHASE_ORDER.index(phase) if phase in PHASE_ORDER else len(PHASE_ORDER), phase)


def _mb(num_bytes: float) -> float:
    return num_bytes / (1024.0 * 1024.0)


def _mbit_s(bytes_per_s: float) -> float:
    return bytes_per_s * 8.0 / 1_000_000.0


def _classify_limiter(
    *,
    total_bytes: int,
    wire_pct: Optional[float],
    cpu_pct: Optional[float],
    avg_packet_bytes: Optional[float],
) -> str:
    """Name what held the phase, from the three measured relationships.

    Returns one of ``negligible`` / ``bandwidth`` / ``harness`` / ``latency`` /
    ``environment`` / ``unknown``. ``unknown`` is a real answer here: with no
    peak-rate basis in the run there is nothing to compare a phase against, and
    guessing would be worse than saying so.

    ``cpu_pct`` is the **harness process**' CPU share (see :data:`_CPU_SCOPE`),
    which is why the busy-cores branch is named ``harness`` and not ``cpu``:
    nothing here can see the container's own cores.
    """
    if total_bytes < NEGLIGIBLE_PHASE_BYTES:
        return "negligible"
    if wire_pct is None:
        return "unknown"
    if wire_pct >= WIRE_DOMINANT_PCT:
        return "bandwidth"
    # The wire was mostly idle despite real volume. Who held the phase?
    if cpu_pct is not None and cpu_pct >= CPU_BUSY_PCT:
        return "harness"
    if avg_packet_bytes is not None and avg_packet_bytes <= CHATTY_PACKET_BYTES:
        return "latency"
    if cpu_pct is None:
        return "unknown"
    # Neither the wire nor the harness was busy, and the traffic was bulk-shaped:
    # the time went inside the environment — the pod's own compute, its
    # scheduling, or a remote service thinking — and none of that is measured here.
    return "environment"


def _traffic_shape(avg_packet_bytes: Optional[float]) -> str:
    if avg_packet_bytes is None:
        return "unknown"
    if avg_packet_bytes >= BULK_PACKET_BYTES:
        return "bulk"
    if avg_packet_bytes <= CHATTY_PACKET_BYTES:
        return "chatty"
    return "mixed"


class NetworkLatencyAnalyzer:
    """Per-task network profile over the pipeline phases.

    One :class:`AnalysisResult` per task, with ``span_id`` set to the task id so
    each persists as its own ``analyzer_verdicts`` row (that table is unique on
    ``(run_id, task_id, analyzer_name)``; a run-scoped verdict per analyzer would
    collapse them all into one).
    """

    name: str = "network_latency"
    #: Only ``net`` is required. L1 is used opportunistically for the CPU
    #: cross-check and deliberately NOT declared: declaring it would make the
    #: run's coverage report say this analyzer "needs layer l1" on a net-only
    #: run, when in fact it works there — with one classification less.
    input_layers = frozenset(["net"])

    def analyze(
        self,
        records: Sequence[MeasurementRecord],
        *,
        context: Optional[AnalysisContext] = None,
    ) -> Iterable[AnalysisResult]:
        net_records = [r for r in records if r.layer == "net"]
        if not net_records:
            return

        l1_by_span, phases_with_time = self._index_l1(records)
        tasks = self._group(net_records, l1_by_span)
        peak_rate, peak_basis = self._peak_rate(tasks)

        for task_id, phases in sorted(tasks.items()):
            result = self._analyze_task(
                task_id=task_id,
                phases=phases,
                peak_rate=peak_rate,
                peak_basis=peak_basis,
                phases_with_time=phases_with_time.get(task_id, set()),
            )
            if result is not None:
                yield result

    # ── Input shaping ────────────────────────────────────────────────

    @staticmethod
    def _index_l1(
        records: Sequence[MeasurementRecord],
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Set[str]]]:
        """L1 payloads by span id, and the phases each task has *timing* for.

        The second half is the honesty half: it is how the report can say that
        ``reason`` and ``act`` were measured for time but not for network (the
        net probe covers phase spans only, and its counters would not include
        gateway traffic anyway).
        """
        by_span: Dict[str, Dict[str, Any]] = {}
        phases: Dict[str, Set[str]] = {}
        for rec in records:
            if rec.layer != "l1":
                continue
            payload = dict(rec.payload)
            by_span[rec.span_id] = payload
            phase = payload.get("phase")
            if not phase:
                continue
            # Both kinds of phase-tagged span sit exactly one level under the
            # task id — `task/admit` from the adapter, `task/turn_0_llm` from the
            # agent loop — so trimming the last component yields the task.
            # Untagged sub-spans (`task/admit/provision`) never reach here.
            task_id = rec.span_id.rpartition("/")[0] or rec.span_id
            phases.setdefault(task_id, set()).add(str(phase))
        return by_span, phases

    @staticmethod
    def _group(
        net_records: Sequence[MeasurementRecord],
        l1_by_span: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, _PhaseNet]]:
        """Bucket net records into ``task -> phase -> counters``."""
        tasks: Dict[str, Dict[str, _PhaseNet]] = {}
        for rec in net_records:
            task_id, phase = _split_task_and_phase(rec)
            bucket = tasks.setdefault(task_id, {}).setdefault(phase, _PhaseNet(phase=phase))
            payload = rec.payload

            bucket.span_count += 1
            bucket.duration_s += float(payload.get("duration_s") or 0.0)
            bucket.rx_bytes += int(payload.get("rx_bytes") or 0)
            bucket.tx_bytes += int(payload.get("tx_bytes") or 0)
            bucket.packets += int(payload.get("rx_packets") or 0)
            bucket.packets += int(payload.get("tx_packets") or 0)
            bucket.errors += int(payload.get("rx_errors") or 0)
            bucket.errors += int(payload.get("tx_errors") or 0)
            bucket.dropped += int(payload.get("rx_dropped") or 0)
            bucket.dropped += int(payload.get("tx_dropped") or 0)
            if payload.get("baseline"):
                bucket.baselines.add(str(payload["baseline"]))
            for iface in str(payload.get("interfaces") or "").split(","):
                if iface:
                    bucket.interfaces.add(iface)

            l1 = l1_by_span.get(rec.span_id)
            if l1 is None or l1.get("cpu_time_s") is None:
                bucket.cpu_known = False
            else:
                bucket.cpu_time_s += float(l1["cpu_time_s"])
        return tasks

    @staticmethod
    def _peak_rate(
        tasks: Dict[str, Dict[str, _PhaseNet]],
    ) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
        """The best sustained throughput anything in this run demonstrated.

        Computed run-wide, not per task: the host and its link are shared, so
        every task's phases are evidence about the same pipe — and a single task
        rarely has enough qualifying phases to establish a peak at all.
        """
        best: Optional[float] = None
        basis: Optional[Dict[str, Any]] = None
        for task_id, phases in tasks.items():
            for phase, pn in phases.items():
                if pn.total_bytes < PEAK_MIN_BYTES or pn.duration_s < PEAK_MIN_DURATION_S:
                    continue
                rate = pn.bytes_per_s
                if rate is None or (best is not None and rate <= best):
                    continue
                best = rate
                basis = {
                    "task_id": task_id,
                    "phase": phase,
                    "bytes": pn.total_bytes,
                    "duration_s": round(pn.duration_s, 3),
                    "mbit_s": round(_mbit_s(rate), 1),
                }
        return best, basis

    # ── Per-task analysis ────────────────────────────────────────────

    def _analyze_task(
        self,
        *,
        task_id: str,
        phases: Dict[str, _PhaseNet],
        peak_rate: Optional[float],
        peak_basis: Optional[Dict[str, Any]],
        phases_with_time: Set[str],
    ) -> Optional[AnalysisResult]:
        total_bytes = sum(pn.total_bytes for pn in phases.values())
        total_loss = sum(pn.errors + pn.dropped for pn in phases.values())
        total_packets = sum(pn.packets for pn in phases.values())
        loss_rate_pct = (
            total_loss / total_packets * 100.0 if total_packets else (100.0 if total_loss else 0.0)
        )
        lossy = total_loss >= LOSS_MIN_PACKETS and loss_rate_pct >= LOSS_MIN_RATE_PCT

        table: Dict[str, Dict[str, Any]] = {}
        for phase in sorted(phases, key=_phase_sort_key):
            pn = phases[phase]
            # The phase that set the peak rate is its own denominator, so it reads
            # 100% busy no matter what the link can really do. Flag it rather than
            # let a self-referential 100% pass for a measurement.
            is_peak_basis = bool(
                peak_basis
                and peak_basis.get("task_id") == task_id
                and peak_basis.get("phase") == phase
            )
            rate = pn.bytes_per_s
            wire_time_s = (
                pn.total_bytes / peak_rate if peak_rate and peak_rate > 0 else None
            )
            wire_pct = (
                wire_time_s / pn.duration_s * 100.0
                if wire_time_s is not None and pn.duration_s > 0
                else None
            )
            limiter = _classify_limiter(
                total_bytes=pn.total_bytes,
                wire_pct=wire_pct,
                cpu_pct=pn.cpu_pct,
                avg_packet_bytes=pn.avg_packet_bytes,
            )
            table[phase] = {
                "span_count": pn.span_count,
                "duration_s": round(pn.duration_s, 3),
                "rx_bytes": pn.rx_bytes,
                "tx_bytes": pn.tx_bytes,
                "total_bytes": pn.total_bytes,
                "total_mb": round(_mb(pn.total_bytes), 2),
                "share_of_task_pct": (
                    round(pn.total_bytes / total_bytes * 100.0, 1) if total_bytes else 0.0
                ),
                "packets": pn.packets,
                "packets_per_s": round(pn.packets_per_s, 1) if pn.packets_per_s else None,
                "avg_packet_bytes": (
                    round(pn.avg_packet_bytes, 1) if pn.avg_packet_bytes else None
                ),
                "mbit_s": round(_mbit_s(rate), 2) if rate else None,
                "wire_time_s": round(wire_time_s, 3) if wire_time_s is not None else None,
                "wire_busy_pct": round(wire_pct, 1) if wire_pct is not None else None,
                "is_peak_basis": is_peak_basis,
                # Harness-scoped, and named so: see _CPU_SCOPE. A container-side
                # CPU figure would need a cgroup reader the net layer does not have.
                "harness_cpu_time_s": round(pn.cpu_time_s, 3) if pn.cpu_known else None,
                "harness_cpu_pct_of_phase": (
                    round(pn.cpu_pct, 1) if pn.cpu_pct is not None else None
                ),
                "traffic_shape": _traffic_shape(pn.avg_packet_bytes),
                "limiter": limiter,
                "errors": pn.errors,
                "dropped": pn.dropped,
                "baseline": "mixed" if len(pn.baselines) > 1 else next(iter(pn.baselines), None),
                "interfaces": sorted(pn.interfaces),
            }

        dominant = max(table, key=lambda p: table[p]["total_bytes"]) if table else None
        verdict, confidence = self._verdict(
            table=table, dominant=dominant, total_bytes=total_bytes,
            lossy=lossy, peak_rate=peak_rate,
        )

        evidence: Dict[str, Any] = {
            "task_id": task_id,
            "phases": table,
            "total_bytes": total_bytes,
            "total_mb": round(_mb(total_bytes), 2),
            "total_packets": total_packets,
            "total_errors": sum(pn.errors for pn in phases.values()),
            "total_dropped": sum(pn.dropped for pn in phases.values()),
            "loss_rate_pct": round(loss_rate_pct, 4),
            "lossy": lossy,
            "dominant_phase": dominant,
            "dominant_share_pct": table[dominant]["share_of_task_pct"] if dominant else None,
            "peak_bytes_per_s": round(peak_rate, 1) if peak_rate else None,
            "peak_mbit_s": round(_mbit_s(peak_rate), 1) if peak_rate else None,
            # Without a qualifying phase there is no denominator, so every
            # wire_busy_pct is None and the limiters read "unknown". Say which.
            "peak_basis": peak_basis,
            "phases_measured": sorted(table, key=_phase_sort_key),
            "phases_time_only": sorted(
                (phases_with_time - set(table)), key=_phase_sort_key
            ),
            "cumulative_baseline_phases": sorted(
                (p for p, row in table.items() if row["baseline"] != "span_open"),
                key=_phase_sort_key,
            ),
            "scope_note": _SCOPE_NOTE,
            "packet_note": _PACKET_NOTE,
            "cpu_scope": _CPU_SCOPE,
            "thresholds": {
                "wire_dominant_pct": WIRE_DOMINANT_PCT,
                "harness_cpu_busy_pct": CPU_BUSY_PCT,
                "chatty_packet_bytes": CHATTY_PACKET_BYTES,
                "bulk_packet_bytes": BULK_PACKET_BYTES,
                "negligible_task_bytes": NEGLIGIBLE_TASK_BYTES,
                "loss_min_packets": LOSS_MIN_PACKETS,
                "loss_min_rate_pct": LOSS_MIN_RATE_PCT,
                "calibrated": False,
            },
        }

        return AnalysisResult(
            verdict=verdict,
            confidence=confidence,
            evidence=evidence,
            recommendations=self._recommendations(
                table=table, dominant=dominant, total_bytes=total_bytes,
                total_loss=total_loss, lossy=lossy, loss_rate_pct=loss_rate_pct,
                total_packets=total_packets, peak_basis=peak_basis,
                phases_time_only=evidence["phases_time_only"],
            ),
            span_id=task_id,
            analyzer_name=self.name,
        )

    @staticmethod
    def _verdict(
        *,
        table: Dict[str, Dict[str, Any]],
        dominant: Optional[str],
        total_bytes: int,
        lossy: bool,
        peak_rate: Optional[float],
    ) -> Tuple[str, float]:
        """Name the finding, most consequential first.

        Real loss outranks everything: dropped packets mean retransmits, which
        inflate every duration in the run and make throughput comparisons across
        runs invalid — so it has to be said before any characterization built on
        those same durations. *Real* is the load-bearing word: see
        :data:`LOSS_MIN_PACKETS` for why a single drop must not claim the top slot.
        """
        if lossy:
            return "network_lossy", 0.9
        if total_bytes < NEGLIGIBLE_TASK_BYTES:
            # Directly measured, but only over the phases that have counters.
            return "network_light", 0.75
        if dominant is None:
            return "network_unclassified", 0.3

        limiter = table[dominant]["limiter"]
        cpu_known = table[dominant]["harness_cpu_pct_of_phase"] is not None
        if limiter == "bandwidth":
            # 0.6 when this phase set the peak: "busiest phase in the run" is the
            # honest content of the finding, and it cannot be more certain than that.
            return f"network_bandwidth_bound_{dominant}", (
                0.6 if table[dominant]["is_peak_basis"] else 0.8
            )
        if limiter == "harness":
            return f"network_harness_cpu_bound_{dominant}", 0.8
        if limiter == "latency":
            # Inferred from packet size and an idle wire — no RTT was measured.
            return f"network_latency_limited_{dominant}", 0.65 if cpu_known else 0.5
        if limiter == "environment":
            return f"network_environment_bound_{dominant}", 0.6
        if limiter == "negligible":
            return "network_light", 0.7
        return f"network_unclassified_{dominant}", 0.4 if peak_rate else 0.3

    @staticmethod
    def _recommendations(
        *,
        table: Dict[str, Dict[str, Any]],
        dominant: Optional[str],
        total_bytes: int,
        total_loss: int,
        lossy: bool,
        loss_rate_pct: float,
        total_packets: int,
        peak_basis: Optional[Dict[str, Any]],
        phases_time_only: Sequence[str],
    ) -> List[str]:
        recs: List[str] = []

        lossy_phases = [p for p, row in table.items() if row["errors"] or row["dropped"]]
        if lossy:
            recs.append(
                f"Packet loss/errors on {', '.join(lossy_phases)} "
                f"({total_loss} of {total_packets} packets, {loss_rate_pct:.3f}%): "
                "retransmits inflate every duration in this run, so treat its "
                "throughput and phase timings as unreliable. Check veth/NIC queue "
                "depth on the host, and re-run at lower sweep density before "
                "comparing numbers."
            )
        elif total_loss:
            # Recorded, not promoted: a stray drop is normal on a veth pair, and
            # letting it win the verdict hid a real bandwidth finding once already.
            recs.append(
                f"Trace loss on {', '.join(lossy_phases)} ({total_loss} of "
                f"{total_packets} packets, {loss_rate_pct:.3f}%) is below the "
                f"{LOSS_MIN_RATE_PCT}% / {LOSS_MIN_PACKETS}-packet reporting "
                "threshold — recorded for the record, not treated as a finding."
            )

        if dominant is None:
            return recs

        row = table[dominant]
        mb = row["total_mb"]
        limiter = row["limiter"]

        if total_bytes < NEGLIGIBLE_TASK_BYTES:
            recs.append(
                f"Network is not a factor for this task ({mb:.2f} MB total across "
                "measured phases): look to the CPU/cache/memory analyzers for its "
                "cost. Note this covers the task's own container only."
            )
        elif limiter == "bandwidth":
            recs.append(
                f"{dominant} is bandwidth-bound: {mb:.1f} MB at "
                f"{row['mbit_s']:.1f} Mbit/s kept the wire busy "
                f"{row['wire_busy_pct']:.0f}% of the phase. Cores will not shorten "
                "it — reduce the bytes (local registry mirror, wheel cache in the "
                "image) or widen the link."
            )
            if row["is_peak_basis"]:
                recs.append(
                    f"Read that with care: {dominant} is itself the run's peak-rate "
                    "basis, so its 100% wire-busy figure is arithmetic, not evidence — "
                    "it says 'the fastest phase in this run', not 'the link was "
                    "saturated'. A second phase or run moving comparable volume, or a "
                    "link measurement, is what would confirm it."
                )
        elif limiter == "harness":
            recs.append(
                f"{dominant} moved {mb:.1f} MB but the AgentSysPerf process itself was "
                f"on-CPU {row['harness_cpu_pct_of_phase']:.0f}% of the phase with the "
                f"wire idle {100 - row['wire_busy_pct']:.0f}% of the time: the cost is "
                "harness-side work around the transfer (hashing, tarring, uploading), "
                "not the transfer. It is measurement overhead inside a measured phase — "
                "profile the harness before reading this as workload behaviour."
            )
        elif limiter == "latency":
            recs.append(
                f"{dominant} looks latency-limited: {mb:.1f} MB in "
                f"{row['packets']} packets ({row['avg_packet_bytes']:.0f} B/packet) "
                f"used only {row['wire_busy_pct']:.0f}% of the demonstrated rate. "
                "That is request/response chatter, so the cost is round trips. "
                "Quantifying it needs per-request telemetry (a request-scoped "
                "NetworkTelemetry protocol, not built) — interface counters cannot give an RTT."
            )
        elif limiter == "environment":
            recs.append(
                f"{dominant}'s time went inside the environment: {mb:.1f} MB "
                f"(wire busy {row['wire_busy_pct']:.0f}%) with the harness process at "
                f"{row['harness_cpu_pct_of_phase']:.0f}% CPU. Neither the link nor "
                "AgentSysPerf held the phase, so it was the pod — its own compute, its "
                "scheduling, or a remote wait — and nothing here measures inside it. "
                "Check the phase's sub-spans (admit/provision vs admit/stage) to narrow it."
            )
        elif limiter == "unknown" and peak_basis is None:
            recs.append(
                f"No phase in this run moved {PEAK_MIN_BYTES // 1024} KB in "
                f"{PEAK_MIN_DURATION_S}s or more, so there is no demonstrated rate to "
                "compare against and the bandwidth-vs-latency split is unavailable. "
                "Volume and packet shape below are still measured."
            )

        if row["packets_per_s"] and row["packets_per_s"] > HIGH_PACKET_RATE:
            recs.append(
                f"{dominant} sustained {row['packets_per_s']:.0f} packets/s: at that "
                "rate per-packet host processing (softirq, interrupts) is itself a "
                "core cost, and NIC offload/coalescing settings are worth recording "
                "as part of the platform description."
            )

        # Amortizable-vs-intrinsic is the split that turns bytes into an action.
        if dominant in ("admit", "commit") and total_bytes >= NEGLIGIBLE_TASK_BYTES:
            where = (
                "provisioning and staging" if dominant == "admit"
                else "the verifier's own setup"
            )
            recs.append(
                f"The bytes are in {dominant} ({where}), i.e. harness overhead paid "
                "per task rather than work the agent did. It is amortizable — "
                "pre-pulled images, a warm pool, a wheel cache baked into the image — "
                "and it should not be reported as the workload's network behaviour."
            )

        if phases_time_only:
            recs.append(
                f"No network figure exists for {', '.join(phases_time_only)}: the "
                "probe covers phase spans only, and the agent's LLM traffic leaves "
                "from the host process, not the task's container. Do not read the "
                "absence as silence on the wire."
            )

        return recs


__all__ = ["NetworkLatencyAnalyzer"]
