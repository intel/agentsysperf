#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The ``cgroup_cpu`` measurement: per-phase container CPU, and what it refuses.

Two shapes of test, as in ``net``'s: the protocol methods driven directly with a
scripted source (that is where the reporting decisions live), then a real
:class:`RunContext` through ``track_span`` to pin that the thread-keyed plumbing
actually connects.

The magnitudes are the ones measured on this cluster, so a regression shows up as
a number that stopped matching reality rather than as an abstract assertion:
a 1-CPU pod given four spinners consumed **5.068 CPU-seconds in a 5 s window with
50 of 52 periods throttled and 11.82 s of aggregate freeze**.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from agentsysperf.benchmarks.environments.base import CgroupCpuStats
from agentsysperf.measurements.cgroup_cpu import CgroupCpuMeasurement
from agentsysperf.runner import RunContext, track_span

_ACCOUNTED = (
    "usage_usec", "user_usec", "system_usec",
    "nr_periods", "nr_throttled", "throttled_usec",
)


class _Source:
    """A source returning each scripted reading in turn."""

    def __init__(self, *readings: Optional[CgroupCpuStats]) -> None:
        self._readings: List[Optional[CgroupCpuStats]] = list(readings)
        self.calls = 0

    def __call__(self) -> Optional[CgroupCpuStats]:
        self.calls += 1
        if not self._readings:
            return None
        return self._readings.pop(0)


class _Ctx:
    """Just the slice of RunContext the probe uses."""

    def __init__(self, source: Any) -> None:
        self._source = source

    def cgroup_source(self) -> Any:
        return self._source


def _stats(usage_usec: int, **kw: Any) -> CgroupCpuStats:
    kw.setdefault("quota_usec", 100_000)
    kw.setdefault("period_usec", 100_000)
    kw.setdefault("cpus_effective", "97-104,289-296")
    kw.setdefault("fields_present", _ACCOUNTED)
    kw.setdefault("host", "worker1")
    return CgroupCpuStats(usage_usec=usage_usec, **kw)


def _run(probe: CgroupCpuMeasurement, *, node_id: str = "act",
         kind: str = "execution", span_id: str = "task/act") -> List[Any]:
    probe.start(run_id="r", output_dir=Path("/tmp"))
    probe.observe_span(span_id=span_id, kind=kind, node_id=node_id)
    return list(probe.finalize_span(span_id))


# ── What it reports ─────────────────────────────────────────────────────────

def test_a_phase_span_reports_the_delta_and_a_true_core_count():
    src = _Source(_stats(1_000_000), _stats(9_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe)

    assert rec.layer == "cgroup_cpu"
    assert rec.payload["usage_usec"] == 8_000_000
    assert rec.payload["cpu_seconds"] == 8.0
    assert rec.payload["baseline"] == "span_open"
    # Distinct from l1's "harness_process" and l1_system's "node", so nobody has
    # to infer which of the three CPU layers a stored row came from.
    assert rec.payload["scope"] == "environment_cgroup"
    assert rec.payload["measured_host"] == "worker1"
    # usage and duration are both times, so the ratio is a core count.
    assert rec.payload["cpu_cores_used"] > 0


def test_throttling_is_reported_as_a_rate_over_periods_not_over_time():
    """nr_periods advances only while the cgroup is runnable.

    An idle pod logged 8 periods across 3 s of 100 ms periods, so
    ``duration / period`` is NOT the denominator and would understate the rate.
    """
    src = _Source(
        _stats(0, nr_periods=0, nr_throttled=0),
        _stats(5_068_000, nr_periods=52, nr_throttled=50, throttled_usec=11_816_691),
    )
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe)

    assert rec.payload["nr_throttled"] == 50
    assert rec.payload["throttled_period_pct"] == 50 / 52 * 100
    assert rec.payload["throttling_measured"] is True


def test_no_throttled_time_percentage_is_published():
    """``throttled_usec`` sums across threads and legitimately exceeds wall clock.

    11.82 s of freeze inside a 5 s window was measured here. Any
    throttled_usec/duration ratio would exceed 100% and read as a probe bug.
    """
    src = _Source(_stats(0), _stats(5_068_000, throttled_usec=11_816_691))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe)

    assert rec.payload["throttled_usec"] == 11_816_691   # the raw counter, yes
    assert not any("throttled" in k and "pct" in k and "period" not in k
                   for k in rec.payload)


def test_quota_is_reported_with_how_full_it_ran():
    src = _Source(_stats(0), _stats(5_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe)

    assert rec.payload["quota_cores"] == 1.0          # 100000/100000
    assert rec.payload["quota_fill_pct"] > 0
    assert rec.payload["cpus_effective"] == "97-104,289-296"


def test_an_unlimited_cgroup_says_so_rather_than_omitting_the_key():
    """Absent would read as "not looked at"; unlimited is a measured fact."""
    src = _Source(
        _stats(0, quota_usec=None), _stats(1_000_000, quota_usec=None),
    )
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe)

    assert rec.payload["quota_unlimited"] is True
    assert rec.payload["quota_cores"] is None
    assert "quota_fill_pct" not in rec.payload


# ── What it refuses ─────────────────────────────────────────────────────────

def test_a_kernel_without_cfs_accounting_is_not_called_unthrottled():
    """The distinction a bare 0 cannot make, and this layer's whole point.

    ``nr_throttled == 0`` from a cgroup with no CFS accounting is identical by
    value to "ran freely", so the record must not imply the second.
    """
    unaccounted = ("usage_usec", "user_usec", "system_usec")
    src = _Source(
        _stats(0, fields_present=unaccounted),
        _stats(9_000_000, fields_present=unaccounted),
    )
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe)

    assert rec.payload["throttling_measured"] is False
    assert "throttled_period_pct" not in rec.payload


def test_counters_going_backwards_emit_no_record():
    """A warm-pool pod handed to another task mid-span is the normal case here."""
    src = _Source(_stats(1_316_394_052), _stats(4_096))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe) == []


def test_a_window_spanning_two_nodes_emits_no_record():
    """Every delta can be non-negative while the window covers two machines."""
    src = _Source(_stats(1_000_000, host="worker1"), _stats(9_000_000, host="worker2"))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe) == []


def test_an_unreadable_close_emits_no_record_not_a_zero():
    src = _Source(_stats(1_000_000), None)
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe) == []


def test_an_unreadable_open_reports_cumulative_and_labels_it():
    """`admit` creates the container inside itself, so no baseline exists yet.

    Discarding the phase whose setup CPU is often the largest would be worse; but
    on a reused pool pod these totals include earlier tasks, so the label is
    load-bearing.
    """
    src = _Source(None, _stats(9_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe, node_id="admit", kind="governance")

    assert rec.payload["baseline"] == "environment_start"
    assert rec.payload["usage_usec"] == 9_000_000


def test_the_cumulative_counter_is_published_at_both_ends():
    """The delta answers "how much"; the absolutes answer "of what window".

    Both readings are taken either way, so publishing them costs no extra exec —
    and without them a reader cannot tell a complete set of windows from one with
    a hole in it.
    """
    src = _Source(_stats(2_246_827), _stats(12_146_827))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe, node_id="agent", kind="agent_step",
                  span_id="task/agent")

    assert rec.payload["usage_usec"] == 9_900_000
    assert rec.payload["usage_usec_at_open"] == 2_246_827
    assert rec.payload["usage_usec_at_close"] == 12_146_827


def test_cpu_burned_between_two_spans_is_visible_in_the_payload():
    """The check the agent window exists to make passable.

    Span A closes at 2.0 s of container CPU and span B opens at 3.0 s, so one
    CPU-second was spent while no span was open. Per-phase rows that "add up" only
    because nothing was watching the gap are the failure this catches.
    """
    src = _Source(_stats(1_000_000), _stats(2_000_000),
                  _stats(3_000_000), _stats(5_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (a,) = _run(probe, node_id="admit", kind="governance", span_id="task/admit")
    (b,) = _run(probe, node_id="commit", kind="governance", span_id="task/commit")

    unattributed = b.payload["usage_usec_at_open"] - a.payload["usage_usec_at_close"]
    assert unattributed == 1_000_000
    assert a.payload["usage_usec"] + b.payload["usage_usec"] == 3_000_000


def test_an_unreadable_open_has_no_cumulative_at_open():
    """`admit` again: absent, not 0. A 0 would claim a fresh cgroup, and a reused
    pool pod's counters start wherever the last task left them."""
    src = _Source(None, _stats(9_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    (rec,) = _run(probe, node_id="admit", kind="governance")

    assert rec.payload["usage_usec_at_open"] is None
    assert rec.payload["usage_usec_at_close"] == 9_000_000


def test_a_source_that_raises_does_not_break_the_span():
    class _Boom:
        def __call__(self) -> Any:
            raise RuntimeError("pod is gone")

    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(_Boom()))
    assert _run(probe) == []


# ── Coverage of which spans ─────────────────────────────────────────────────

def test_non_phase_spans_are_skipped_by_default():
    """Two execs per agent turn would inflate `act` by the act of measuring it."""
    src = _Source(_stats(0), _stats(1_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    assert _run(probe, node_id="turn_0_cmd") == []
    assert src.calls == 0


def test_the_agent_window_is_a_span_this_probe_attaches_to():
    """The two halves of the fix have to agree or the fix does nothing.

    `agent_window_span` opens the only span covering the agent's work; this probe
    attaches by `node_id` alone. If the constant and the attach list drift apart
    the container goes unmeasured for the whole agent phase again — silently, since
    a skipped span emits no record and no warning.
    """
    from agentsysperf.benchmarks.phase_spans import AGENT_WINDOW_NODE_ID
    from agentsysperf.measurements.net.probe import PHASE_NODE_IDS

    assert AGENT_WINDOW_NODE_ID in PHASE_NODE_IDS

    src = _Source(_stats(0), _stats(1_000_000))
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(src))
    assert len(_run(probe, node_id=AGENT_WINDOW_NODE_ID, kind="agent_step",
                    span_id="task/agent")) == 1


def test_every_span_is_covered_when_asked():
    src = _Source(_stats(0), _stats(1_000_000))
    probe = CgroupCpuMeasurement(phases_only=False)
    probe.set_context(_Ctx(src))
    assert len(_run(probe, node_id="turn_0_cmd")) == 1


def test_no_bound_source_means_no_records_and_a_named_reason():
    probe = CgroupCpuMeasurement()
    probe.set_context(_Ctx(None))
    assert _run(probe) == []
    assert probe.skip_reason == "no environment offered cgroup CPU accounting"


# ── Through a real RunContext ───────────────────────────────────────────────

def test_the_thread_keyed_plumbing_connects(tmp_path):
    probe = CgroupCpuMeasurement()
    with RunContext(measurements=[probe], output_dir=tmp_path) as ctx:
        ctx.set_cgroup_source(_Source(_stats(1_000_000), _stats(5_000_000)))
        with track_span(ctx, "task/act", kind="execution", node_id="act"):
            pass
        ctx.set_cgroup_source(None)

    (rec,) = [r for r in ctx.records if r.layer == "cgroup_cpu"]
    assert rec.payload["usage_usec"] == 4_000_000
    assert rec.payload["cpu_seconds"] == 4.0


def test_a_source_bound_on_another_thread_is_not_read(tmp_path):
    """One shared slot would read task A's container for task B's span."""
    import threading

    probe = CgroupCpuMeasurement()
    with RunContext(measurements=[probe], output_dir=tmp_path) as ctx:
        t = threading.Thread(
            target=lambda: ctx.set_cgroup_source(_Source(_stats(1), _stats(2)))
        )
        t.start()
        t.join()
        with track_span(ctx, "task/act", kind="execution", node_id="act"):
            pass

    assert [r for r in ctx.records if r.layer == "cgroup_cpu"] == []
