#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A span's clock runs between the measurement plugins, not around them.

``track_span`` used to stamp the start before calling ``observe_span``, so the
opening reads of ``net`` and ``cgroup_cpu`` (an exec into the pod each, through the
router) were counted in the ``agent`` and ``commit`` durations. What has to hold:

* every plugin's ``observe_span`` runs before the start stamp, and its
  ``finalize_span`` after the end stamp;
* each plugin's readings still bracket the work: opening reading before the start,
  closing reading after the end;
* the span's process CPU time and its sampler aggregates do not include what a
  plugin burned while reading;
* ``l1_subspan`` still finds the span in the registry when it finalizes.

Orderings are asserted on timestamps, not durations, so they do not depend on how
loaded the machine is.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Iterable, List

from agentsysperf.benchmarks.environments.base import CgroupCpuStats, NetCounters
from agentsysperf.measurements.cgroup_cpu import CgroupCpuMeasurement
from agentsysperf.measurements.l1_subspan import L1SubSpanMeasurement
from agentsysperf.measurements.net import NetTelemetryMeasurement
from agentsysperf.protocols import MeasurementRecord, NullMeasurement
from agentsysperf.runner import RunContext, track_span


class _Clocked(NullMeasurement):
    """Records when it was called, and whether the span was visible to the sampler."""

    name = "clocked"
    layer = "clocked"

    def __init__(self) -> None:
        super().__init__()
        self.ctx: Any = None
        self.observed_at: List[int] = []
        self.finalized_at: List[int] = []
        self.registered_at_open: List[bool] = []
        self.registered_at_close: List[bool] = []

    def set_context(self, ctx: Any) -> None:
        self.ctx = ctx

    def _registered(self, span_id: str) -> bool:
        return any(s.span_id == span_id for s in self.ctx.registry.all_active())

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        self.registered_at_open.append(self._registered(span_id))
        self.observed_at.append(time.monotonic_ns())

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        self.finalized_at.append(time.monotonic_ns())
        self.registered_at_close.append(self._registered(span_id))
        return ()


def test_plugins_run_outside_the_span_clock(tmp_path):
    plugin = _Clocked()
    with RunContext(measurements=[plugin], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t/commit", kind="governance", node_id="commit",
                        phase="commit") as span:
            pass
    (opened,), (closed,) = plugin.observed_at, plugin.finalized_at
    assert opened < span.started_at_ns, "the opening read was inside the span"
    assert span.closed_at_ns < closed, "the closing read was inside the span"
    assert plugin.registered_at_open == [False], "the sampler would credit the read to it"
    assert plugin.registered_at_close == [True], "l1_subspan reads the span there"


class _TimedSource:
    """A probe source that stamps each read, like an exec that takes a while."""

    def __init__(self, make) -> None:
        self.make = make
        self.read_at: List[int] = []

    def __call__(self):
        self.read_at.append(time.monotonic_ns())
        time.sleep(0.02)  # an exec round trip; makes the ordering unmistakable
        return self.make(len(self.read_at))


def test_net_and_cgroup_reads_bracket_the_span_from_outside(tmp_path):
    """The two exec-backed probes, through the real runner, on the agent window."""
    net_src = _TimedSource(lambda n: NetCounters(rx_bytes=1000 * n, interfaces=("eth0",)))
    cg_src = _TimedSource(lambda n: CgroupCpuStats(usage_usec=500 * n))
    probes = [CgroupCpuMeasurement(), NetTelemetryMeasurement()]
    with RunContext(measurements=probes, output_dir=tmp_path) as ctx:
        ctx.set_net_source(net_src)
        ctx.set_cgroup_source(cg_src)
        with track_span(ctx, "t/agent", kind="agent_step", node_id="agent") as span:
            work_at = time.monotonic_ns()

    for src in (net_src, cg_src):
        opening, closing = src.read_at
        assert opening < span.started_at_ns <= work_at <= span.closed_at_ns < closing
    by_layer = {r.layer: r.payload for r in ctx.records}
    assert by_layer["net"]["rx_bytes"] == 1000, "the delta must still bracket the work"
    assert by_layer["cgroup_cpu"]["usage_usec"] == 500
    # Each probe's own window is its two reads, so it covers the whole span.
    for layer in ("net", "cgroup_cpu"):
        assert by_layer[layer]["duration_s"] * 1e6 >= span.duration_us()


class _BurnsCpu(NullMeasurement):
    name = "burns"
    layer = "burns"

    @staticmethod
    def _burn(seconds: float) -> None:
        end = time.process_time() + seconds
        while time.process_time() < end:
            pass

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        self._burn(0.2)

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        self._burn(0.2)
        return ()


def test_cpu_a_plugin_burns_is_not_the_spans_cpu_time(tmp_path):
    """l1's cpu_time_s is process CPU over the span: a plugin's read is not in it."""
    l1 = L1SubSpanMeasurement()
    with RunContext(measurements=[_BurnsCpu(), l1], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t/commit", kind="governance", node_id="commit",
                        phase="commit") as span:
            pass
    assert span.cpu_time_s < 0.1, f"{span.cpu_time_s:.3f} s: the plugins' 0.4 s leaked in"
    (rec,) = [r for r in ctx.records if r.layer == "l1"]
    assert rec.payload["span_started_at_ns"] == span.started_at_ns


def test_a_plugin_that_raises_at_open_leaves_no_span_registered(tmp_path):
    """A BaseException out of observe_span (TaskCancelled from a probe source) used
    to leave the span pushed with nothing to pop it."""

    class _Cancels(NullMeasurement):
        name = "cancels"
        layer = "cancels"

        def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
            raise KeyboardInterrupt

    with RunContext(measurements=[_Cancels()], output_dir=tmp_path) as ctx:
        try:
            with track_span(ctx, "t/agent", kind="agent_step", node_id="agent"):
                raise AssertionError("the body must not run")
        except KeyboardInterrupt:
            pass
        assert ctx.registry.current(threading.get_native_id()) is None


def test_a_cancelled_read_at_close_still_closes_the_span(tmp_path):
    """A cancelled task's closing net and cgroup_cpu reads raise TaskCancelled (a
    BaseException) through its environment. It escaped finalize_span, skipping the
    other plugins and the pop: the span's l1 record was lost and the span stayed
    registered, so the enclosing span's pop and l1 record found it instead. Now
    the span closes first and the cancellation is raised after."""
    from agentsysperf.benchmarks.environments.base import TaskCancelled

    reads: List[int] = []

    def source():
        reads.append(1)
        if len(reads) > 1:
            raise TaskCancelled("cancelled")
        return NetCounters(rx_bytes=1, interfaces=("eth0",))

    probes = [NetTelemetryMeasurement(), L1SubSpanMeasurement()]
    with RunContext(measurements=probes, output_dir=tmp_path) as ctx:
        ctx.set_net_source(source)
        try:
            with track_span(ctx, "t", kind="task", node_id="task"):
                with track_span(ctx, "t/agent", kind="agent_step", node_id="agent"):
                    raise TaskCancelled("in the agent")
        except TaskCancelled:
            pass
        else:
            raise AssertionError("the cancellation must still propagate")
        assert ctx.registry.all_active() == []
    assert sorted(r.span_id for r in ctx.records if r.layer == "l1") == ["t", "t/agent"]
