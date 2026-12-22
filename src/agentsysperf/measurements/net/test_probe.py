#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The ``net`` measurement: per-phase deltas, and what it refuses to report.

Two shapes of test here. The first drives the probe's protocol methods directly
with a scripted counter source, because that is where the reporting decisions
live (skip / delta / cumulative / no-record). The second drives a real
:class:`RunContext` through ``track_span`` to pin that the plumbing — the
thread-keyed source on the context, the layer namespacing in the runner —
actually connects.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List, Optional

from agentsysperf.benchmarks.environments.base import NetCounters
from agentsysperf.measurements.net import NetTelemetryMeasurement
from agentsysperf.runner import RunContext, track_span


class _Source:
    """A counter source returning each scripted reading in turn."""

    def __init__(self, *readings: Optional[NetCounters]) -> None:
        self._readings: List[Optional[NetCounters]] = list(readings)
        self.calls = 0

    def __call__(self) -> Optional[NetCounters]:
        self.calls += 1
        if not self._readings:
            return None
        return self._readings.pop(0)


class _Ctx:
    """Just the slice of RunContext the probe uses."""

    def __init__(self, source: Any) -> None:
        self._source = source

    def net_source(self) -> Any:
        return self._source


def _run(probe: NetTelemetryMeasurement, *, node_id: str, kind: str = "governance",
         span_id: str = "task/x") -> List[Any]:
    probe.start(run_id="r", output_dir=Path("/tmp"))
    probe.observe_span(span_id=span_id, kind=kind, node_id=node_id)
    return list(probe.finalize_span(span_id))


def _counters(rx: int, tx: int = 0, **kw: Any) -> NetCounters:
    return NetCounters(rx_bytes=rx, tx_bytes=tx, interfaces=("eth0",), **kw)


# ── What it reports ─────────────────────────────────────────────────────────

def test_a_phase_span_gets_the_delta_between_its_two_readings():
    src = _Source(_counters(1_000, 100), _counters(9_000, 400))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    (record,) = _run(probe, node_id="commit")
    assert record.layer == "net"
    assert record.payload["rx_bytes"] == 8_000
    assert record.payload["tx_bytes"] == 300
    assert record.payload["baseline"] == "span_open"
    assert record.payload["node_id"] == "commit"
    assert record.payload["interfaces"] == "eth0"
    assert record.payload["scope"] == "environment"
    assert src.calls == 2


def test_rates_are_derived_from_the_spans_own_duration():
    src = _Source(_counters(0), _counters(1_000))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    (record,) = _run(probe, node_id="admit")
    assert record.payload["duration_s"] > 0
    expected = 1_000 / record.payload["duration_s"]
    assert record.payload["rx_bytes_per_s"] == expected


def test_an_unreadable_baseline_reports_cumulative_and_says_so():
    """``admit`` is the normal case: the container is created inside the span.

    Dropping it would lose the phase whose network cost — image staging, setup
    installs — is usually the largest one in the task.
    """
    src = _Source(None, _counters(5_000, 250))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    (record,) = _run(probe, node_id="admit")
    assert record.payload["baseline"] == "environment_start"
    assert record.payload["rx_bytes"] == 5_000
    assert record.payload["tx_bytes"] == 250


# ── What it refuses to report ───────────────────────────────────────────────

def test_no_source_bound_means_no_record():
    """A backend that cannot read counters produces silence, not zeros."""
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(None))
    assert _run(probe, node_id="commit") == []


def test_no_context_means_no_record():
    """The plugin can be loaded by a caller that never set a context."""
    assert _run(NetTelemetryMeasurement(), node_id="commit") == []


def test_an_unreadable_final_reading_means_no_record():
    """Environment torn down before the span closed: nothing was measured."""
    src = _Source(_counters(1_000), None)
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe, node_id="commit") == []


def test_counters_going_backwards_mean_no_record():
    """A recreated container / reused pool pod makes the pair meaningless."""
    src = _Source(_counters(1_000_000), _counters(4_096))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe, node_id="act") == []


def test_a_source_that_raises_is_absorbed():
    def _boom() -> NetCounters:
        raise RuntimeError("router refused")

    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(_boom))
    assert _run(probe, node_id="commit") == []


def test_finalizing_a_span_that_was_never_observed_is_harmless():
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(_Source(_counters(1))))
    assert list(probe.finalize_span("never/opened")) == []


def test_the_skip_reason_distinguishes_the_two_silences():
    """A coverage line has to say *why*: no such backend vs. failed reads."""
    unbound = NetTelemetryMeasurement()
    unbound.set_context(_Ctx(None))
    _run(unbound, node_id="commit")
    assert unbound.skip_reason == "no environment offered network counters"

    broken = NetTelemetryMeasurement()
    broken.set_context(_Ctx(_Source(None, None)))
    _run(broken, node_id="commit")
    assert broken.skip_reason == "counters were unreadable for every span"


def test_stop_emits_nothing_and_drops_leaked_spans():
    src = _Source(_counters(1), _counters(2))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    probe.observe_span(span_id="task/admit", kind="governance", node_id="admit")
    assert list(probe.stop()) == []
    assert list(probe.finalize_span("task/admit")) == []


# ── Which spans are covered ─────────────────────────────────────────────────

def test_per_turn_spans_are_skipped_by_default():
    """Two execs per agent turn would inflate the very phase being measured."""
    src = _Source(_counters(1_000), _counters(2_000))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe, node_id="cmd_3", kind="execution") == []
    assert src.calls == 0, "must not even read the counters"


def test_sub_spans_are_skipped_by_default():
    src = _Source(_counters(1_000), _counters(2_000))
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe, node_id="admit_provision") == []


def test_every_span_is_covered_when_asked():
    src = _Source(_counters(1_000), _counters(2_000))
    probe = NetTelemetryMeasurement(phases_only=False)
    probe.set_context(_Ctx(src))
    (record,) = _run(probe, node_id="cmd_3", kind="execution")
    assert record.payload["rx_bytes"] == 1_000
    assert record.payload["kind"] == "execution"


# ── The source lives on the RunContext, per thread ──────────────────────────

def test_the_source_is_scoped_to_the_binding_thread():
    """A density sweep runs N tasks concurrently, each with its own container."""
    ctx = RunContext()
    ctx.set_net_source(_Source(_counters(1)))
    seen: List[Any] = []

    def _other() -> None:
        seen.append(ctx.net_source())

    t = threading.Thread(target=_other)
    t.start()
    t.join()
    assert seen == [None]
    assert ctx.net_source() is not None


def test_unbinding_removes_only_this_threads_source():
    ctx = RunContext()
    ctx.set_net_source(_Source(_counters(1)))
    ctx.set_net_source(None)
    assert ctx.net_source() is None


def test_records_reach_the_run_through_track_span():
    """End to end over the real runner: layer namespacing included."""
    probe = NetTelemetryMeasurement()
    with RunContext(measurements=[probe]) as ctx:
        ctx.set_net_source(_Source(_counters(1_000), _counters(3_500)))
        with track_span(ctx, "task/commit", kind="governance",
                        node_id="commit", phase="commit"):
            pass
    (record,) = [r for r in ctx.records if r.layer == "net"]
    assert record.payload["rx_bytes"] == 2_500
    assert record.span_id == "task/commit"


# ── Which node the bytes crossed ────────────────────────────────────────────

def test_the_readings_host_becomes_measured_host():
    """The pod's node has to reach the store, or a net row cannot be attributed."""
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(_Source(_counters(1_000, host="worker2"),
                                   _counters(4_000, host="worker2"))))
    (rec,) = _run(probe, node_id="act", span_id="t/act")
    assert rec.payload["measured_host"] == "worker2"


def test_a_backend_that_cannot_name_its_node_omits_the_key():
    """Absent beats guessed: the consumer is told the node is unknown."""
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(_Source(_counters(1_000), _counters(4_000))))
    (rec,) = _run(probe, node_id="act", span_id="t/act")
    assert "measured_host" not in rec.payload
    assert rec.payload["rx_bytes"] == 3_000  # the delta still reports


def test_a_window_that_straddles_two_nodes_emits_no_record():
    """A pool pod swapped for one on another node leaves the deltas positive.

    ``since()`` cannot catch it — nothing went backwards — so the bytes would look
    plausible and belong to neither node.
    """
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(_Source(_counters(1_000, host="worker1"),
                                   _counters(9_000, host="worker2"))))
    assert _run(probe, node_id="act", span_id="t/act") == []


def test_a_cumulative_baseline_still_reports_its_host():
    """``admit`` reads its baseline before the container exists (host unknown)."""
    probe = NetTelemetryMeasurement()
    probe.set_context(_Ctx(_Source(None, _counters(7_000, host="worker1"))))
    (rec,) = _run(probe, node_id="admit", span_id="t/admit")
    assert rec.payload["baseline"] == "environment_start"
    assert rec.payload["measured_host"] == "worker1"
