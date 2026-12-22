#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""cgroup_cpu :class:`Measurement` — per-phase CPU for the *task's own container*.

What it answers: **how much CPU did this task actually burn, and was it allowed
to?** Every other CPU number in this harness has the wrong scope for that
question:

============  ==================================  ====================================
``l1``        the harness *process*                the driver, ~2% of a core while it
                                                   waits on a remote model
``l1_system`` the driver's *node*                  384 threads, everything else too
``l3_perf``   a node, via ``perf stat -a``         same, and often a different machine
**this**      the task's **container**             the unit of work
============  ==================================  ====================================

So this is the only layer whose scope is the thing being benchmarked. It is what
makes an agents-per-vCPU denominator a measurement rather than a configured
ratio.

**Throttling is the payload's real headline.** ``nr_throttled`` /
``throttled_usec`` separate "the CPU was busy" from "a CFS quota froze me" —
opposite conclusions, one about the machine and one about a misconfiguration. On
this cluster every sandbox runs under ``cpu.max = 100000 100000`` (exactly one
CPU) and harbor task images set ``cpus = 1`` of their own, so the risk is live.
Measured here: four spinners in a 1-CPU pod got 5.068 CPU-seconds over a 5 s
window with **50 of 52 periods throttled**. A percentage-based source such as
``docker stats`` would have reported ~100% and read as *saturated*, with no way to
say the container wanted four times more.

Per-span emission shape::

    MeasurementRecord(
        span_id="terminal-bench/fix-git/agent",
        layer="cgroup_cpu",
        payload={
            "kind": "agent_step", "node_id": "agent",
            "duration_s": 12.4,
            "scope": "environment_cgroup",
            "baseline": "span_open",
            "cpu_seconds": 9.9,          # usage_usec delta / 1e6
            "cpu_cores_used": 0.80,      # cpu_seconds / duration_s
            "usage_usec": 9_900_000, "user_usec": ..., "system_usec": ...,
            # cumulative, for checking the windows are contiguous
            "usage_usec_at_open": 2_246_827, "usage_usec_at_close": 12_146_827,
            "nr_periods": 124, "nr_throttled": 3, "throttled_usec": 41_000,
            "throttled_period_pct": 2.4,
            "quota_cores": 1.0, "quota_fill_pct": 80.0,
            "cpus_effective": "97-104,289-296",
            "measured_host": "node-b",
        },
    )

Cost, and why phase spans only by default: one ``exec`` per reading, taken just
outside the span being measured (see ``track_span``), so on the enclosing task's
wall clock rather than the span's — the same tax
:mod:`agentsysperf.measurements.net` documents, and on the sandbox backend it
crosses the router, a capped serialization point. Two readings per phase span is
noise (~9.3 ms p50 per exec here). Covering every span means two execs per agent
turn on the channel the agent is using, which would lengthen the ``agent``
window, between the agent's own commands, by the act of measuring it. Pass
``phases_only=False`` when per-turn CPU matters more than per-turn timing.

Which windows that leaves, which is the thing to check before quoting a total:
``admit``, the ``agent`` window and ``commit``. The middle one exists only because
:func:`agentsysperf.benchmarks.phase_spans.agent_window_span` brackets the agent
loop for this purpose — until it did, this layer's rows were ``admit`` and
``commit`` alone (verified across 383 stored runs), so a "container CPU per task"
read off them was provisioning plus verifier with the agent's own work missing.
``usage_usec_at_open``/``_at_close`` are how a reader confirms the three windows
are contiguous rather than trusting that they are.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from agentsysperf.benchmarks.environments.base import CgroupCpuStats
from agentsysperf.measurements.net.probe import PHASE_NODE_IDS
from agentsysperf.protocols import MeasurementRecord, NullMeasurement

logger = logging.getLogger(__name__)


class CgroupCpuMeasurement(NullMeasurement):
    """Per-span CPU deltas, read from the task's own cgroup.

    One instance per run. Needs a source bound by the adapter for the thread
    running the task (``phase_spans.env_cgroup_cpu`` does this); with no source
    bound the plugin emits nothing, which is the correct outcome for a run whose
    backend cannot report cgroup accounting.
    """

    name: str = "cgroup_cpu"
    layer: str = "cgroup_cpu"

    def __init__(self, *, phases_only: bool = True) -> None:
        super().__init__()
        self._phases_only = phases_only
        self._ctx: Optional[Any] = None
        self._lock = threading.Lock()
        # span_id -> (t0_monotonic, baseline_or_None, kind, node_id, source)
        self._open: Dict[str, Tuple[float, Optional[CgroupCpuStats], str, str, Any]] = {}
        #: Whether any environment ever offered cgroup stats. Drives skip_reason.
        self._saw_source = False

    @property
    def skip_reason(self) -> str:
        """Why this probe emitted nothing, for the run's coverage report.

        Silence usually means the benchmark's environment has no cgroup of its own
        (an in-process simulator, a local subprocess, a cgroup-v1 host) — not that
        the probe is broken. Saying so keeps a coverage line from reading like a
        defect.
        """
        if not self._saw_source:
            return "no environment offered cgroup CPU accounting"
        return "cgroup CPU was unreadable for every span"

    # ── Lifecycle ────────────────────────────────────────────────────

    def set_context(self, ctx: Any) -> None:
        """Called by :class:`~agentsysperf.runner.RunContext` at start()."""
        self._ctx = ctx

    def start(self, *, run_id: str, output_dir: Path) -> None:
        logger.info(
            "cgroup_cpu: per-%s container CPU + CFS throttling (run=%s)",
            "phase" if self._phases_only else "span", run_id,
        )

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        if self._ctx is None:
            return
        if self._phases_only and node_id not in PHASE_NODE_IDS:
            return
        source = self._ctx.cgroup_source()
        if source is None:
            return  # no environment bound on this thread — nothing to read
        self._saw_source = True
        with self._lock:
            self._open[span_id] = (
                time.monotonic(), _read(source), kind, node_id, source,
            )

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        with self._lock:
            opened = self._open.pop(span_id, None)
        if opened is None:
            return ()
        t0, baseline, kind, node_id, source = opened

        after = _read(source)
        if after is None:
            # The environment went away (torn down before the span closed, or
            # never came up). No reading, no record — not a zero.
            return ()
        duration_s = time.monotonic() - t0

        if baseline is None:
            # Unreadable when the span opened, which for `admit` is the normal
            # case: the container is created inside it. Report cumulative
            # counters and say so, rather than discarding the one phase whose
            # setup CPU is often the largest. On a REUSED pool pod these
            # cumulative values include previous tasks — which is exactly what
            # `baseline` tells a reader, so it must never be dropped from the
            # payload.
            deltas: Optional[Dict[str, int]] = {
                name: getattr(after, name)
                for name in (
                    "usage_usec", "user_usec", "system_usec",
                    "nr_periods", "nr_throttled", "throttled_usec",
                )
            }
            baseline_kind = "environment_start"
        else:
            deltas = after.since(baseline)
            baseline_kind = "span_open"

        if deltas is None:
            logger.warning(
                "cgroup_cpu: counters for %s went backwards (pool pod reused "
                "mid-span?); emitting no record rather than negative CPU time",
                span_id,
            )
            return ()

        if baseline is not None and baseline.host and after.host \
                and baseline.host != after.host:
            # A pool pod swapped for one on another node can leave every delta
            # non-negative while the window spans two machines. The CPU seconds
            # would look plausible and belong to neither node.
            logger.warning(
                "cgroup_cpu: %s opened on %s and closed on %s; emitting no "
                "record rather than one window attributed to two nodes",
                span_id, baseline.host, after.host,
            )
            return ()

        payload: Dict[str, Any] = {
            "kind": kind,
            "node_id": node_id,
            "duration_s": duration_s,
            # What the numbers describe. Named distinctly from l1's
            # "harness_process" and l1_system's "node" so no reader has to infer
            # which of the three CPU layers a row came from.
            "scope": "environment_cgroup",
            "baseline": baseline_kind,
            **deltas,
            "cpu_seconds": deltas["usage_usec"] / 1e6,
            # The cumulative counter at each end of the window, alongside the delta
            # between them. Both readings are already taken — this only stops
            # throwing the absolute values away — so it costs no extra exec.
            #
            # What it buys: contiguity. A window's `usage_usec_at_open` must equal
            # the previous window's `usage_usec_at_close`, or the container burned
            # CPU while no span was open and the per-phase rows do not add up to the
            # task. That check is the difference between "we measured three windows"
            # and "we measured all of it", and it is the only way to size the CPU
            # this layer's own two execs contribute to the span they measure.
            #
            # None at `admit` open, where the container does not exist yet: absent
            # reads as unmeasured, and a 0 there would claim a fresh cgroup on a
            # REUSED pool pod, whose counters start wherever the last task left them.
            "usage_usec_at_open": (
                baseline.usage_usec if baseline is not None else None
            ),
            "usage_usec_at_close": after.usage_usec,
        }
        if after.host:
            payload["measured_host"] = after.host
        if after.cpus_effective:
            # The CPUs the cgroup may run on. NOT a private allocation: every pod
            # on this cluster shares one NRI balloon, so this bounds the core
            # count rather than reserving it.
            payload["cpus_effective"] = after.cpus_effective

        if duration_s > 0:
            # Both sides in the same unit, so this is a true core count: 0.8 means
            # the container consumed eight tenths of a CPU over the window.
            payload["cpu_cores_used"] = deltas["usage_usec"] / (duration_s * 1e6)

        # Throttling. Reported only when the kernel actually accounted for it:
        # `nr_throttled == 0` from a cgroup with no CFS accounting is
        # indistinguishable from "never throttled", and this layer's whole value
        # is telling those apart. `fields_present` is the only thing that can.
        if "nr_periods" in after.fields_present:
            payload["throttling_measured"] = True
            if deltas["nr_periods"] > 0:
                # Rate over PERIODS, never over elapsed time: nr_periods advances
                # only while the cgroup is runnable (an idle pod logged 8 periods
                # in 3 s of 100 ms periods), so duration/period is not the
                # denominator.
                payload["throttled_period_pct"] = (
                    100.0 * deltas["nr_throttled"] / deltas["nr_periods"]
                )
            # Deliberately no throttled_usec/duration ratio: throttled_usec is
            # summed across threads and legitimately exceeds wall clock (11.82 s
            # of freeze in a 5 s window, measured), so such a percentage would
            # exceed 100 and read as a probe bug.
        else:
            payload["throttling_measured"] = False

        if after.quota_usec is not None and after.period_usec:
            quota_cores = after.quota_usec / after.period_usec
            payload["quota_cores"] = quota_cores
            if duration_s > 0 and quota_cores > 0:
                # How close to the ceiling the container ran. 100% with
                # throttled_period_pct high is "the limit bound this task";
                # 100% with no throttling is "the limit is exactly right".
                payload["quota_fill_pct"] = 100.0 * (
                    deltas["usage_usec"] / (duration_s * 1e6) / quota_cores
                )
        elif after.period_usec:
            # cpu.max was the literal `max`: unlimited, which is a fact worth
            # recording rather than an absent key that reads as "not looked at".
            payload["quota_cores"] = None
            payload["quota_unlimited"] = True

        return (
            MeasurementRecord(span_id=span_id, layer=self.layer, payload=payload),
        )

    def stop(self) -> Iterable[MeasurementRecord]:
        with self._lock:
            leaked = list(self._open)
            self._open.clear()
        if leaked:
            logger.debug(
                "cgroup_cpu: %d span(s) never finalized: %s", len(leaked), leaked
            )
        return ()


def _read(source: Any) -> Optional[CgroupCpuStats]:
    """One reading, or None for any reason at all.

    A probe must not break the workload it measures, and an environment that is
    not up yet is the expected case at ``admit`` open, not an error.
    """
    try:
        return source()
    except Exception:
        logger.debug("cgroup_cpu: read failed", exc_info=True)
        return None


__all__ = ["CgroupCpuMeasurement"]
