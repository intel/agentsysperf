#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Centralized measurement dispatch — the developer-facing run API.

This module provides the infrastructure that makes running benchmarks
with measurements trivially composable.  The developer experience::

    from agentsysperf.runner import RunContext, track_span

    ctx = RunContext(
        measurements=[L3PerfMeasurement(target="self")],
        output_dir=Path(f"{_TMP}/my_run"),
    )

    with ctx:
        for task in adapter.list_tasks():
            with track_span(ctx, task.id, kind="synthetic_cpu", node_id=task.id):
                adapter.run_task(task, agent_invoker=invoker)

    for record in ctx.records:
        print(record.layer, record.payload.get("ipc"))

The :func:`track_span` context manager drives all registered
:class:`Measurement` plugins automatically — plugins never need to be
called manually.  This is the centralized dispatch that makes adding a
new measurement layer (L1, L2, L4, L5, VTune) a single-file exercise
for contributors.

Design: :class:`RunContext` is **scoped** (not process-global).  Tests
create their own context.  Concurrent runs don't interfere.  The sampler
(if L1 is registered) attaches to the context, not to the process.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from agentsysperf.protocols import Measurement, MeasurementRecord
import tempfile

# Scratch root for run artifacts. gettempdir() honours TMPDIR and falls
# back to "/tmp", so this resolves to the same paths as the hardcoded
# /tmp literals it replaced while no longer pinning output to a
# world-writable directory on systems that configure TMPDIR elsewhere.
_TMP = tempfile.gettempdir()

logger = logging.getLogger(__name__)

__all__ = [
    "PMU_OWNER_ENV",
    "PMU_OWNER_PRIORITY",
    "RunContext",
    "track_span",
    "SpanRecord",
]

#: Which PMU-programming probe wins when more than one is registered, best first.
#:
#: ``l3_perf`` leads for a reason that is about portability, not seniority: it
#: drives plain ``perf``, which works on any modern kernel and any vendor's CPU,
#: and three analyzers depend on its layer. ``perfspect`` computes Intel's
#: top-down (TMA) formulas and cannot yield a comparable breakdown on another
#: vendor's pipeline. A PMU probe from a plugin is not listed: it ranks after both
#: (see :func:`_pmu_rank`), so installing one never takes the counters from a
#: built-in layer. **The default measurement configuration of a benchmark meant for
#: cross-vendor comparison must not depend on one vendor's tooling** — the
#: Intel-specific layers are additive context, selected deliberately by profile,
#: never the baseline.
#:
#: Secondary consideration in the same direction: ``perfspect`` needs a 30 s span
#: to emit anything at all, so on short spans it wins the PMU and produces nothing.
PMU_OWNER_PRIORITY = ("l3_perf", "perfspect")

#: Names the PMU owner for this run (``AGENTSYSPERF_PMU_OWNER=perfspect``), ahead
#: of :data:`PMU_OWNER_PRIORITY`. An alias for the documented choice, which is a
#: measurement profile (``--measurement-profile intel-deep`` selects perfspect):
#: a profile is recorded on the run, the variable is not. Ignored, with a WARNING
#: naming why, when the named probe is not registered or cannot collect here — a
#: probe that cannot collect must never win and leave every other PMU layer
#: already dropped.
PMU_OWNER_ENV = "AGENTSYSPERF_PMU_OWNER"

#: Stamped on a probe that lost the PMU election; read by
#: ``run_driver._measurement_skip_reason`` for the run's coverage line.
_PMU_DENIED_ATTR = "_pmu_election_denied"


def _pmu_owner_override() -> str:
    """The probe :data:`PMU_OWNER_ENV` names, or ``""`` when it is unset."""
    return os.environ.get(PMU_OWNER_ENV, "").strip()


def _pmu_rank(probe: Any) -> tuple:
    """Sort key: the :data:`PMU_OWNER_ENV` choice, then :data:`PMU_OWNER_PRIORITY`;
    unknown probes sort last.

    Deterministic for unknowns (by name) rather than arbitrary: a third-party PMU
    probe must not silently outrank the portable default, and two runs of the same
    configuration must elect the same owner.
    """
    name = getattr(probe, "name", type(probe).__name__)
    if name == _pmu_owner_override():
        return (0, 0, name)
    try:
        return (1, PMU_OWNER_PRIORITY.index(name), name)
    except ValueError:
        return (2, 0, name)


def _pmu_can_collect(probe: Any) -> bool:
    """A PMU probe's own ``pmu_available()``; one without the hook is assumed able,
    and reports for itself at start, as before the hook existed."""
    check = getattr(probe, "pmu_available", None)
    if check is None:
        return True
    try:
        return bool(check())
    except Exception as exc:  # a check that crashed has not shown it can collect
        logger.warning("PMU availability check for %r failed: %s",
                       getattr(probe, "name", type(probe).__name__), exc)
        return False


# =============================================================================
# SpanRecord — lightweight per-span aggregate container
# =============================================================================


@dataclass
class SpanRecord:
    """Tracks one in-flight span and sampler aggregates accumulated during it.

    Populated by :class:`PsutilSampler` (when active) between the span's
    open and close.  Read by L1SubSpanMeasurement in finalize_span.
    """

    span_id: str
    kind: str
    node_id: str
    tid: int
    started_at_ns: int
    phase: str = ""
    sample_count: int = 0
    # Time-weighted mean of proc.cpu_percent(), not the arithmetic mean of the
    # samples. The sampler aims for a fixed interval but does not achieve one —
    # a tick that lands late covers a longer window and must count for more.
    # Weighting by elapsed time makes the estimate insensitive to that jitter;
    # an unweighted mean is not (see _run).
    cpu_pct_mean: float = 0.0
    cpu_pct_peak: float = 0.0
    rss_kb_peak: int = 0
    num_threads_peak: int = 0
    # Accumulators behind cpu_pct_mean: sum(pct * dt) and sum(dt). Kept on the
    # record because the sampler is shared across concurrently-active spans, so
    # per-span state cannot live on the sampler.
    _pct_weighted_sum: float = 0.0
    _pct_weight_total: float = 0.0
    # Process-wide CPU seconds elapsed while this span was open, matching the
    # process-wide scope of cpu_pct_mean. On a multi-threaded workload this can
    # exceed the span's wall duration (that is what >1 core means), and spans
    # that overlap in time each count the same CPU seconds — so these do not
    # sum to a run total. Compare against duration_s, do not aggregate.
    cpu_time_s: float = 0.0
    #: Peak number of DISTINCT THREADS holding an open span while this one was
    #: open, over the sampler's ticks. 1 means this span had the process to
    #: itself; 0 means no tick landed inside it.
    #:
    #: Threads, not spans, because nesting is per-thread: the registry keeps a
    #: stack per tid, so a task span with its phase and sub-spans stacked above
    #: it is one thread and containment makes their shared process CPU correct.
    #: A *second* thread with its own span is a sibling task, and then every
    #: field above is the union of both tasks' work credited in full to each —
    #: which nothing downstream could detect. Recorded here so the l1 record can
    #: carry it and the analyzers can refuse. Under one-process-per-task this
    #: is 1 by construction and the refusal never fires.
    peak_concurrent_span_threads: int = 0
    closed_at_ns: int = 0

    def duration_us(self) -> int:
        if self.closed_at_ns and self.started_at_ns:
            return (self.closed_at_ns - self.started_at_ns) // 1000
        return 0


# =============================================================================
# SpanRegistry — thread-keyed map of active spans (for sampler reads)
# =============================================================================


class SpanRegistry:
    """Thread-keyed map of active spans within a RunContext."""

    def __init__(self) -> None:
        self._by_tid: Dict[int, List[SpanRecord]] = {}
        self._lock = threading.Lock()

    def push(self, record: SpanRecord) -> None:
        with self._lock:
            self._by_tid.setdefault(record.tid, []).append(record)

    def pop(self, span_id: str, tid: int) -> Optional[SpanRecord]:
        with self._lock:
            stack = self._by_tid.get(tid)
            if not stack:
                return None
            top = stack[-1]
            if top.span_id != span_id:
                logger.warning(
                    "span pop mismatch on tid %d: expected %s, got %s",
                    tid, span_id, top.span_id,
                )
            stack.pop()
            if not stack:
                self._by_tid.pop(tid, None)
            return top

    def current(self, tid: int) -> Optional[SpanRecord]:
        stack = self._by_tid.get(tid)
        return stack[-1] if stack else None

    def all_active(self) -> List[SpanRecord]:
        with self._lock:
            return [s for stack in self._by_tid.values() for s in stack]


# =============================================================================
# PsutilSampler — opt-in daemon thread for L1 resource metrics
# =============================================================================


class PsutilSampler:
    """Background daemon that polls psutil for CPU/RSS between ticks.

    Attaches to a :class:`SpanRegistry` and updates streaming aggregates
    on active :class:`SpanRecord` instances.  Opt-in: only started when
    a measurement plugin that needs it (e.g. L1) is present.

    ``sample_interval_ms`` is a LOWER BOUND, not a rate. This is a Python
    thread contending for the GIL with the workload it is measuring, so it is
    descheduled for as long as the workload holds the GIL. Measured on this
    project's own synthetic tasks: 20ms configured yields ~116ms actual during
    a 3s CPU-bound task (26 samples, not the ~150 the setting implies).

    Two consequences worth knowing before quoting these fields:

    * ``cpu_pct_peak`` is the max over however many samples landed. A short
      burst between two ticks is invisible to it.
    * ``cpu_pct_mean`` is time-weighted precisely because the interval is not
      dependable — see :attr:`SpanRecord.cpu_pct_mean`.

    Keep this loop cheap for the same reason: its cost is measurement error,
    and it grows the interval it is already failing to hit.
    """

    def __init__(
        self,
        registry: SpanRegistry,
        *,
        sample_interval_ms: float = 20.0,
    ) -> None:
        self._registry = registry
        self._interval_s = sample_interval_ms / 1000.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Any = None
        # Wall clock of the previous tick. Each cpu_percent() reading is the
        # average since the previous call on the same Process object, so this is
        # the left edge of the window that reading describes.
        self._last_tick_ns: int = 0
        # Warn once, not per tick: the condition persists for the whole
        # concurrent stretch and a per-tick warning at 20 ms would bury the run's
        # real log — and its own cost would be measurement error.
        self._warned_shared: bool = False

    def process_cpu_time(self) -> float:
        """Cumulative CPU seconds (user+system) for the whole process.

        Span CPU time is process-scoped, not thread-scoped, for two reasons:

        1. **The work usually runs on a different thread than the span.**
           ``run_driver`` opens the span on the loop thread and submits the task
           to a ``ThreadPoolExecutor``, so a thread-scoped reading attributed
           ~0 CPU to a fully CPU-bound task.
        2. **Scope must match.** ``cpu_pct_mean`` above is already process-wide
           (``proc.cpu_percent()``). Pairing a process-wide percentage with a
           single-thread time in the same payload made the two disagree by the
           thread count, and ``cpu_time_s / duration_s`` is compared against a
           threshold calibrated on the percentage.

        Uses ``cpu_times()`` rather than summing ``threads()``: the latter sees
        only threads alive at the sample instant, so a worker that finishes
        before the span closes takes its CPU time with it.
        """
        proc = self._ensure_proc()
        try:
            t = proc.cpu_times()
            return float(t.user + t.system)
        except Exception:
            return 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._ensure_proc()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="agentsysperf-sampler", daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout_s: float = 1.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def _ensure_proc(self) -> Any:
        if self._proc is None:
            import os
            import psutil
            self._proc = psutil.Process(os.getpid())
            # Priming call: cpu_percent(interval=None) returns 0.0 the first
            # time and measures from here on. Stamp the clock at the same
            # moment so the first real tick has a true left edge — otherwise
            # _last_tick_ns is 0, tick_start_ns falls back to now_ns, and dt_s
            # is 0 for spans already open, which routes them into the
            # zero-window path with a reading that spans pre-span CPU.
            self._proc.cpu_percent(interval=None)
            self._last_tick_ns = time.monotonic_ns()
        return self._proc

    def _run(self) -> None:
        """Poll psutil and fold each reading into every active span.

        Deliberately cheap. This loop runs on the machine being measured, so its
        own cost is measurement error: it previously called ``proc.threads()``
        every tick to fill a cache nothing ever read, and that call's cost scales
        with thread count. On a 220-thread process it stretched the nominal 20ms
        interval to ~2s, which collapsed a 2-second span to a single sample and
        made ``cpu_pct_mean`` report 0.0 for a fully saturated core. Add nothing
        per-tick whose cost grows with process size.
        """
        proc = self._ensure_proc()
        while not self._stop_event.is_set():
            try:
                proc_cpu = proc.cpu_percent(interval=None)
                rss = proc.memory_info().rss
                num_threads = proc.num_threads()
                now_ns = time.monotonic_ns()
                # Left edge of the window this reading describes: the previous
                # tick on this Process object, since that is what cpu_percent()
                # measures from. Seeded in _ensure_proc at the priming call, so
                # even the first tick here has a real left edge; the `or now_ns`
                # only guards a sampler driven without _ensure_proc.
                tick_start_ns = self._last_tick_ns or now_ns
                self._last_tick_ns = now_ns

                active = self._registry.all_active()
                # One set over the open spans — cost grows with span count, not
                # with process size, which is the rule this loop lives by.
                n_threads = len({s.tid for s in active})
                if n_threads > 1 and not self._warned_shared:
                    # Said at run time as well as recorded, because the analysis
                    # that reads the refusal may happen days later on another box.
                    self._warned_shared = True
                    logger.warning(
                        "%d threads hold an open span at once: l1 CPU/RSS is "
                        "process-scoped, so each of these spans is credited the "
                        "union of all of their work. Per-span CPU is not "
                        "per-task here — see peak_concurrent_span_threads on the "
                        "l1 records.", n_threads,
                    )

                for span in active:
                    span.sample_count += 1
                    if n_threads > span.peak_concurrent_span_threads:
                        span.peak_concurrent_span_threads = n_threads
                    # Weight this reading by how much of its window lies inside
                    # the span, and by nothing else. A tick that lands late
                    # covers proportionally more time and must count for more;
                    # but the first tick after a span opens describes a window
                    # that began BEFORE the span did, and crediting the span for
                    # that pre-span CPU is how a 220-thread process (whose
                    # thread creation is itself expensive) read 1.5x its true
                    # utilization.
                    overlap_start_ns = max(tick_start_ns, span.started_at_ns)
                    dt_s = max(now_ns - overlap_start_ns, 0) / 1e9
                    if dt_s > 0:
                        span._pct_weighted_sum += proc_cpu * dt_s
                        span._pct_weight_total += dt_s
                        span.cpu_pct_mean = (
                            span._pct_weighted_sum / span._pct_weight_total
                        )
                    elif span.sample_count == 1:
                        # Span opened and closed inside one tick: no overlap to
                        # weight by, so this reading is all there is.
                        span.cpu_pct_mean = proc_cpu
                    if proc_cpu > span.cpu_pct_peak:
                        span.cpu_pct_peak = proc_cpu
                    if rss > span.rss_kb_peak * 1024:
                        span.rss_kb_peak = rss // 1024
                    if num_threads > span.num_threads_peak:
                        span.num_threads_peak = num_threads
            except Exception:
                logger.debug("sampler tick failed", exc_info=True)

            self._stop_event.wait(self._interval_s)


# =============================================================================
# RunContext — scoped container for one benchmark run
# =============================================================================


class RunContext:
    """Scoped run container.  Holds measurements, collects records.

    Use as a context manager for automatic start/stop::

        with RunContext(measurements=[l3, l1]) as ctx:
            with track_span(ctx, "task-1", kind="cpu", node_id="linalg"):
                do_work()
        print(ctx.records)

    Or call start()/stop() manually for advanced control.
    """

    def __init__(
        self,
        *,
        measurements: Optional[Sequence[Measurement]] = None,
        output_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        sampler_interval_ms: float = 20.0,
        result_store: Optional[Any] = None,
        run_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        self.output_dir = output_dir or Path(f"{_TMP}/agentsysperf_scratch/{self.run_id}")
        # Optional ResultStore: when provided, stop() atomically persists the
        # run (metadata + measurements + spans) to it IN ADDITION to the JSON
        # (dual-write). Default None means JSON-only — so callers that never opt
        # in (e.g. live_dashboard's per-click runs) don't churn the canonical
        # store. run_metadata is merged into what's persisted.
        self._result_store = result_store
        # Set by stop() when that persist failed, so a caller about to write the
        # rest of the run (task results, verdicts) can refuse instead of
        # committing half a run.
        self.persist_error: Optional[BaseException] = None
        self._run_metadata: Dict[str, Any] = dict(run_metadata or {})
        self._measurements: List[Measurement] = list(measurements or [])
        self._records: List[MeasurementRecord] = []
        # Step-level execution trace (StepTrace rows). Populated by the agent
        # loop at task completion; persisted by the runner. Parallel to
        # _records (hardware) — together they're the full per-step picture.
        self._step_traces: List[Any] = []
        # (task_id, ProvisionFacts) pairs: how each task's environment was
        # built, reported by the environment itself. Kept here rather than
        # inside the facts objects because a pooled sandbox outlives the task
        # that claimed it — the environment knows how it came up, only the
        # caller knows which task it came up for.
        self._provisions: List[Any] = []
        self._lock = threading.Lock()
        self._started = False

        self.registry = SpanRegistry()
        #: Held for the run when this process owns the node-wide layers.
        self._node_lease: Optional[Any] = None
        self._sampler: Optional[PsutilSampler] = None
        self._sampler_interval_ms = sampler_interval_ms
        # tid -> a reader of the environment that thread's task is running in.
        self._net_sources: Dict[int, Any] = {}
        # Same, for the environment's own cgroup CPU accounting.
        self._cgroup_sources: Dict[int, Any] = {}
        self._env_identities: Dict[int, Any] = {}

    @property
    def records(self) -> List[MeasurementRecord]:
        """All measurement records emitted during this run."""
        return list(self._records)

    @property
    def step_traces(self) -> List[Any]:
        """All StepTrace rows accumulated during this run (thread-safe copy)."""
        with self._lock:
            return list(self._step_traces)

    def add_step_traces(self, traces: Sequence[Any]) -> None:
        """Append StepTrace rows (called by the agent loop per task)."""
        with self._lock:
            self._step_traces.extend(traces)

    @property
    def provisions(self) -> List[Any]:
        """All ``(task_id, ProvisionFacts)`` pairs collected (thread-safe copy)."""
        with self._lock:
            return list(self._provisions)

    def add_provision(self, task_id: Optional[str], facts: Any) -> None:
        """Record how one task's environment was provisioned.

        Called from ``env_provision_facts`` around the environment start, on the
        failure path as much as the success one: a provision that timed out is
        the row a reader most needs, and it is exactly the row a
        success-only hook would drop.
        """
        if facts is None:
            return
        with self._lock:
            self._provisions.append((task_id, facts))

    @property
    def measurements(self) -> List[Measurement]:
        return list(self._measurements)

    # ── Environment counter sources (net telemetry) ───────────────────
    #
    # A measurement that reads the *task's environment* — its container's
    # network counters, say — cannot find that environment on its own: probes
    # are constructed per run and know nothing about benchmarks, while the
    # adapter that owns the container knows nothing about which probes are
    # registered. The RunContext is where the two already meet (``set_context``
    # below), so the adapter deposits a reader here and the probe picks it up.

    def set_net_source(self, source: Optional[Any]) -> None:
        """Bind (or clear, with None) the network counter source for THIS thread.

        Thread-keyed, not run-wide: a density sweep runs N tasks concurrently in
        one RunContext, each with its own container, and one shared slot would
        read task A's container for task B's span. Spans are opened on the thread
        that runs the task, so the thread is the correct key — the same reason
        :class:`SpanRegistry` is keyed that way.
        """
        tid = threading.get_native_id()
        with self._lock:
            if source is None:
                self._net_sources.pop(tid, None)
            else:
                self._net_sources[tid] = source

    def net_source(self) -> Optional[Any]:
        """The counter source bound for the calling thread, if any."""
        with self._lock:
            return self._net_sources.get(threading.get_native_id())

    def set_cgroup_source(self, source: Optional[Any]) -> None:
        """Bind (or clear, with None) the cgroup CPU source for THIS thread.

        Deliberately a second slot rather than a generic keyed registry: two
        sources is not enough to justify the indirection, and re-plumbing the
        working ``net`` path to add one would be a wider change than the feature.
        Same thread-keying, for the same reason.
        """
        tid = threading.get_native_id()
        with self._lock:
            if source is None:
                self._cgroup_sources.pop(tid, None)
            else:
                self._cgroup_sources[tid] = source

    def cgroup_source(self) -> Optional[Any]:
        """The cgroup CPU source bound for the calling thread, if any."""
        with self._lock:
            return self._cgroup_sources.get(threading.get_native_id())

    def set_env_identity(self, identity: Optional[Any]) -> None:
        """Bind (or clear) a callable returning ``{"pod", "node"}`` for THIS thread's
        environment: which pod on which node the task runs in. The layers that ask a
        node-local observer for the pod's own counters (``l3_cgroup``) need exactly this
        and nothing else about the environment."""
        tid = threading.get_native_id()
        with self._lock:
            if identity is None:
                self._env_identities.pop(tid, None)
            else:
                self._env_identities[tid] = identity

    def env_identity(self) -> Optional[Any]:
        with self._lock:
            return self._env_identities.get(threading.get_native_id())

    def env_pod_known(self) -> None:
        """THIS thread's environment has its pod up on a node now; called by the environment
        while it provisions. Tells each measurement that prepares for a pod
        (``observe_env_pod``; ``l3_cgroup`` opens the pod's counter set), so that work
        overlaps the rest of provisioning rather than waiting at the next span. It runs
        inside ``admit/provision``, so a hook only hands its work to a thread of its own."""
        for m in self._measurements:
            hook = getattr(m, "observe_env_pod", None)
            if hook is None:
                continue
            try:
                hook()
            except Exception:
                logger.warning(
                    "Measurement %r raised in observe_env_pod; continuing",
                    getattr(m, "name", type(m).__name__), exc_info=True,
                )

    def _needs_sampler(self) -> bool:
        """Check if any registered measurement declares it needs the sampler."""
        for m in self._measurements:
            if getattr(m, "_needs_sampler", False):
                return True
            if getattr(m, "layer", "") == "l1":
                return True
        return False

    def _elect_node_layer_owner(self) -> None:
        """Drop node-wide probes unless this process owns this node's lease.

        Runs before anything starts, because the damage is done by *starting* a
        second node-wide collector, not by its records. Only taken when a
        node-scoped probe is actually registered, so a task-scoped run never
        touches the lock file and never contends with a concurrent sweep.

        The dropped probes stay in the caller's list (``run_benchmark`` reports
        coverage from the discovered set, not from ours) and are stamped with a
        reason, so the run says "another process owns it" rather than leaving a
        gap that reads as a broken probe. See
        :mod:`agentsysperf.measurements._node_lease`.
        """
        node_scoped = [m for m in self._measurements
                       if getattr(m, "node_scoped", False)]
        if not node_scoped:
            return

        from agentsysperf.measurements._node_lease import (
            DENIED_ATTR, DENIED_REASON, NodeLayerLease,
        )

        lease = NodeLayerLease()
        if lease.acquire():
            self._node_lease = lease
            return

        names = sorted(getattr(m, "name", type(m).__name__) for m in node_scoped)
        logger.warning(
            "another process on this node owns the node-wide layers; running "
            "without %s. Task-scoped layers (l1, net, cgroup_cpu) are "
            "unaffected. Concurrent node-wide collection multiplexes the PMU: "
            "three simultaneous `perf stat -a` sessions measured here returned "
            "22-91%% counter-enabled fractions and cycle counts diverging by "
            "2.7x, so this is a refusal to publish counters that would look "
            "valid and not be.", ", ".join(names),
        )
        for m in node_scoped:
            try:
                setattr(m, DENIED_ATTR, DENIED_REASON)
            except Exception:       # a probe with __slots__ and no such slot
                logger.debug("could not stamp %r with the lease denial", m)
        self._measurements = [m for m in self._measurements
                              if not getattr(m, "node_scoped", False)]

    def _elect_pmu_owner(self) -> None:
        """Keep exactly ONE PMU-programming probe in this process; drop the rest.

        The node lease above arbitrates between *processes* and is blind to this:
        ``discover_measurements()`` returns every plugin and ``run_benchmark``
        registers all of them, so a default run started ``l3_perf`` *and*
        ``perfspect`` against the same PMU and they multiplexed each other.

        Measured, not inferred: with both registered, a CPU exerciser's l3 row came
        back at ``counter_enabled_pct_min`` far below the floor and
        ``CPUBoundAnalyzer`` refused it; with ``AGENTSYSPERF_DISABLE_PERFSPECT=1``
        the identical run read ``core_bound``.

        **Enforced rather than merely configurable, on purpose.** This is meant to
        be cloned and run by other vendors on other silicon; "you could have
        configured it correctly" is not a defence for published counters that were
        time-sliced. Which probe wins is expressible in a profile
        (:mod:`agentsysperf.profiles`); *that only one wins* is not.

        The loser keeps nothing — a PMU probe has no useful degraded mode — but it
        is stamped with a reason, so the coverage line says "another layer owns the
        PMU" instead of leaving a gap that reads as a broken tool.
        """
        pmu = [m for m in self._measurements if getattr(m, "pmu_exclusive", False)]
        if len(pmu) < 2:
            return

        # A probe that cannot collect here must not win: it would stand down at
        # start, and every other PMU layer would already have been dropped.
        unable = {id(m) for m in pmu if not _pmu_can_collect(m)}
        ranked = sorted(pmu, key=lambda m: (id(m) in unable, _pmu_rank(m)))
        owner, losers = ranked[0], ranked[1:]
        owner_name = getattr(owner, "name", type(owner).__name__)
        loser_names = [getattr(m, "name", type(m).__name__) for m in losers]
        logger.warning(
            "%d PMU-programming probes were registered in this process; keeping "
            "%r and standing down %s. They share one fixed set of hardware "
            "counters, so running them together time-slices the PMU and every "
            "affected row is a scaled extrapolation — measured here as a CPU "
            "exerciser being refused as multiplexed. Choose explicitly with a "
            "profile (--measurement-profile intel-deep for perfspect) or %s=<probe> "
            "if this is not the one you wanted.",
            len(pmu), owner_name, ", ".join(repr(n) for n in loser_names), PMU_OWNER_ENV,
        )
        # The alias was set and did not decide the election: say so, rather than
        # let an exported variable look honoured when it was not.
        wanted = _pmu_owner_override()
        if wanted and wanted != owner_name:
            named = [m for m in pmu if getattr(m, "name", type(m).__name__) == wanted]
            why = (
                f"it cannot collect on this host (tool/driver/permission)" if named
                else f"no registered PMU probe is named {wanted!r} "
                     f"(registered: {', '.join(sorted(repr(n) for n in [owner_name, *loser_names]))})"
            )
            logger.warning(
                "%s=%s was ignored: %s; %r owns the PMU for this run.",
                PMU_OWNER_ENV, wanted, why, owner_name,
            )
        for m in losers:
            m_name = getattr(m, "name", type(m).__name__)
            reason = (
                f"cannot collect on this host (tool/driver/permission), so "
                f"{owner_name} owns the PMU for this run"
                if id(m) in unable else
                f"another PMU layer ({owner_name}) owns the hardware counters for "
                f"this run (choose this one with a measurement profile, or "
                f"{PMU_OWNER_ENV}={m_name}); two PMU collectors in one process "
                f"time-slice the same counters and both readings become scaled "
                f"extrapolations"
            )
            try:
                setattr(m, _PMU_DENIED_ATTR, reason)
            except Exception:
                logger.debug("could not stamp %r with the PMU denial", m)
        drop = {id(m) for m in losers}
        self._measurements = [m for m in self._measurements if id(m) not in drop]

    def start(self) -> None:
        """Start all measurements and the sampler (if needed)."""
        if self._started:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._elect_node_layer_owner()
        self._elect_pmu_owner()

        if self._needs_sampler():
            self._sampler = PsutilSampler(
                self.registry, sample_interval_ms=self._sampler_interval_ms,
            )
            self._sampler.start()

        for m in self._measurements:
            if hasattr(m, "set_context"):
                m.set_context(self)
            try:
                m.start(run_id=self.run_id, output_dir=self.output_dir)
            except Exception:
                logger.warning(
                    "Measurement %r failed to start; continuing without it",
                    getattr(m, "name", type(m).__name__), exc_info=True,
                )
        self._started = True

    def stop(self) -> None:
        """Stop all measurements and the sampler; collect final records."""
        if not self._started:
            return
        for m in self._measurements:
            try:
                for rec in m.stop() or ():
                    self._records.append(rec)
            except Exception:
                logger.warning(
                    "Measurement %r failed in stop()",
                    getattr(m, "name", type(m).__name__), exc_info=True,
                )
        if self._sampler is not None:
            self._sampler.stop()
            self._sampler = None
        # Released here rather than at interpreter exit so the next worker in a
        # queue can own the node layers as soon as this run is finished with them.
        if self._node_lease is not None:
            self._node_lease.release()
            self._node_lease = None
        self._started = False

        # Serialize records to JSON for analysis (kept during the transition —
        # dual-write; JSON-reading dashboards/exporter still work).
        self._serialize_records()

        # Dual-write: also persist atomically to the ResultStore if one was
        # provided. measurements + spans come from this context; task_results
        # and analyzer verdicts are caller-supplied (the runner doesn't own
        # them), so callers that have them should call persist_run directly with
        # the full set. Failure here must not crash stop() — JSON already wrote —
        # but it is kept on persist_error: a caller that then commits task
        # results on their own leaves a run with no spans or measurements.
        if self._result_store is not None:
            try:
                meta = {"start_time": 0, **self._run_metadata}
                self._result_store.persist_run(
                    run_id=self.run_id,
                    metadata=meta,
                    records=self._records,
                    spans=self._step_traces,
                    provisions=self._provisions,
                    artifacts=self._collect_artifacts(),
                )
            except Exception as e:
                self.persist_error = e
                logger.warning(
                    "RunContext failed to persist run %s to the store (JSON is intact)",
                    self.run_id, exc_info=True,
                )

    def _collect_artifacts(self) -> List[Dict[str, Any]]:
        """Gather bulk on-disk files the measurements produced.

        A measurement that writes a file too large for the relational store (an
        EMON pyEDP CSV, a flame graph) declares it by implementing
        ``artifacts() -> Iterable[{"kind", "name", "path"}]``. Called after
        every ``m.stop()``, so post-processing has already produced the file.

        Registration is what makes the file addressable by run_id instead of
        rediscovered by globbing scratch dirs (the artifacts table's whole
        purpose). Paths that no longer exist are skipped — the store's readers
        filter on existence anyway, so a dead row buys nothing.
        """
        out: List[Dict[str, Any]] = []
        for m in self._measurements:
            if not hasattr(m, "artifacts"):
                continue
            try:
                declared = list(m.artifacts() or ())
            except Exception:
                logger.warning(
                    "Measurement %r failed in artifacts()",
                    getattr(m, "name", type(m).__name__), exc_info=True,
                )
                continue
            for art in declared:
                try:
                    kind = art["kind"]
                    name = art["name"]
                    path = Path(art["path"]).expanduser().resolve()
                except Exception:
                    logger.warning(
                        "Measurement %r returned invalid artifact declaration: %r",
                        getattr(m, "name", type(m).__name__), art, exc_info=True,
                    )
                    continue

                if not path.exists():
                    logger.warning(
                        "Measurement %r declared artifact %s that is not on disk; "
                        "skipping registration",
                        getattr(m, "name", type(m).__name__), path,
                    )
                    continue
                out.append({"kind": kind, "name": name, "path": str(path)})
        return out

    def _append_records(self, records: List[MeasurementRecord]) -> None:
        with self._lock:
            self._records.extend(records)

    def _serialize_records(self) -> None:
        """Serialize measurement records to JSON for later analysis."""
        import json

        records_file = self.output_dir / "measurement_records.json"
        try:
            with open(records_file, "w") as f:
                data = [
                    {
                        "span_id": r.span_id,
                        "layer": r.layer,
                        "payload": dict(r.payload),
                    }
                    for r in self._records
                ]
                json.dump(data, f, indent=2)
            logger.info("Serialized %d records to %s", len(self._records), records_file)
        except Exception as e:
            logger.warning("Failed to serialize records: %s", e)

    def __enter__(self) -> "RunContext":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


# =============================================================================
# track_span — the one context manager developers use around work units
# =============================================================================


@contextmanager
def track_span(
    ctx: RunContext,
    span_id: str,
    *,
    kind: str = "task",
    node_id: str = "",
    phase: str = "",
) -> Iterator[SpanRecord]:
    """Open a measurement span around a unit of work.

    All registered :class:`Measurement` plugins receive ``observe_span``
    on entry and ``finalize_span`` on exit — automatically.  Records are
    collected into ``ctx.records``.

    Usage::

        with track_span(ctx, task.id, kind="synthetic_cpu", node_id=task.id) as span:
            adapter.run_task(task, agent_invoker=invoker)
        # span.duration_us() now reflects wall time

    Nested spans are supported::

        with track_span(ctx, "outer", kind="task", node_id="main"):
            with track_span(ctx, "inner", kind="llm_call", node_id="planner"):
                call_llm()

    Plugin exceptions are caught and logged — a buggy probe never crashes
    the measured workload. A BaseException out of ``finalize_span`` (a cancelled
    task's TaskCancelled) is raised once the span has been closed.

    The span's clock runs between the plugins, not around them: every
    ``observe_span`` runs before the start is stamped, and every
    ``finalize_span`` after the end is. A plugin's reading is not the work. The
    ``net`` and ``cgroup_cpu`` readings are each an exec into the environment, so
    stamping first counted the two opening reads in the ``agent`` and ``commit``
    durations. Each plugin still brackets the work: its opening reading is taken
    before the start, its closing one after the end.
    """
    tid = threading.get_native_id()

    for m in ctx._measurements:
        try:
            m.observe_span(span_id=span_id, kind=kind, node_id=node_id)
        except Exception:
            logger.warning(
                "Measurement %r raised in observe_span; continuing",
                getattr(m, "name", type(m).__name__), exc_info=True,
            )

    # Process-scoped, deliberately — see PsutilSampler.process_cpu_time. The
    # span-opening thread is frequently not the thread doing the work. Read after
    # the plugins, so their CPU is not counted as the span's.
    cpu_time_at_entry = 0.0
    if ctx._sampler is not None:
        cpu_time_at_entry = ctx._sampler.process_cpu_time()

    record = SpanRecord(
        span_id=span_id,
        kind=kind,
        node_id=node_id,
        tid=tid,
        started_at_ns=time.monotonic_ns(),
        phase=phase,
    )
    # Pushed only now, so the sampler does not credit the plugins' reads to it.
    ctx.registry.push(record)

    try:
        yield record
    finally:
        record.closed_at_ns = time.monotonic_ns()
        if ctx._sampler is not None:
            cpu_time_at_exit = ctx._sampler.process_cpu_time()
            record.cpu_time_s = max(0.0, cpu_time_at_exit - cpu_time_at_entry)

        span_records: List[MeasurementRecord] = []
        held: Optional[BaseException] = None
        for m in ctx._measurements:
            try:
                for rec in m.finalize_span(span_id) or ():
                    span_records.append(rec)
            except Exception:
                logger.warning(
                    "Measurement %r raised in finalize_span(%s); skipping",
                    getattr(m, "name", type(m).__name__),
                    span_id, exc_info=True,
                )
            except BaseException as e:
                # TaskCancelled, from a cancelled task's closing read through its
                # environment. Raised only once the span is closed: escaping here
                # skipped the other plugins (the span's l1 record among them) and
                # the pop, which left the span registered, so the enclosing
                # span's pop and l1 record found it instead of their own.
                if held is None:
                    held = e

        ctx._append_records(span_records)
        ctx.registry.pop(span_id, tid)
        if held is not None:
            raise held
