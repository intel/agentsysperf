#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for ScalingAnalyzer knee detection + bottleneck classification.

Pins the curve shapes that must classify a given way so threshold edits can't
silently change verdicts:
  * a throughput curve that flattens has a detectable knee,
  * the bottleneck at the knee is read from node telemetry, not assumed,
  * a still-rising curve reports headroom, not a false knee.
"""
from __future__ import annotations

from agentsysperf.analyzers.scaling import ScalingAnalyzer, _kneedle

LOGICAL = 256  # EMR


def _pt(density, concurrency, throughput, p95, cpu_avg, cpu_peak,
        runqueue_max, mem_avail=1_000_000.0, iowait=0.0):
    return {
        "density": density, "concurrency": concurrency,
        "throughput_per_min": throughput, "p95_trial_latency_s": p95,
        "cpu_avg": cpu_avg, "cpu_peak": cpu_peak, "runqueue_max": runqueue_max,
        "ctx_sw_per_s": 5000.0, "mem_avail_mb_min": mem_avail, "iowait_pct_avg": iowait,
    }


def test_kneedle_flattening_curve():
    # Throughput rises then flattens: knee near where slope drops.
    xs = [0.25, 0.5, 1.0, 2.0, 4.0]
    ys = [10.0, 20.0, 38.0, 42.0, 43.0]  # flattens after density ~1.0
    i = _kneedle(xs, ys)
    assert i is not None
    assert xs[i] in (0.5, 1.0)  # elbow sits at the bend


def test_kneedle_linear_no_knee():
    # Perfectly linear throughput → no elbow.
    xs = [0.25, 0.5, 1.0, 2.0, 4.0]
    ys = [10.0, 20.0, 40.0, 80.0, 160.0]
    assert _kneedle(xs, ys) is None


def test_cpu_bound_knee():
    # Flattening throughput + CPU pegged at the knee → cpu_bound.
    points = [
        _pt(0.25, 64, 10.0, 5.0, 25.0, 40.0, 10),
        _pt(0.5, 128, 20.0, 5.5, 50.0, 70.0, 20),
        _pt(1.0, 256, 38.0, 7.0, 92.0, 99.0, 60),   # knee: CPU pegged
        _pt(2.0, 512, 41.0, 12.0, 96.0, 100.0, 120),
        _pt(4.0, 1024, 42.0, 25.0, 98.0, 100.0, 200),
    ]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out is not None
    assert "cpu_bound" in out.verdict
    assert out.evidence["knee"] is not None
    assert out.evidence["knee"]["density"] in (0.5, 1.0)


def test_scheduler_oversubscription_knee():
    # Runqueue far exceeds logical CPUs at the knee → scheduler-bound,
    # even though CPU% is not pegged.
    points = [
        _pt(0.5, 128, 20.0, 5.0, 40.0, 60.0, 50),
        _pt(1.0, 256, 35.0, 6.0, 55.0, 75.0, 120),
        _pt(2.0, 512, 40.0, 9.0, 60.0, 80.0, 600),   # runqueue 600 >> 1.5*256
        _pt(4.0, 1024, 41.0, 18.0, 62.0, 82.0, 1200),
    ]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out is not None
    assert "scheduler_oversubscription" in out.verdict


def test_headroom_when_still_scaling():
    # Throughput still climbing linearly, CPU low → no knee, headroom.
    points = [
        _pt(0.1, 26, 10.0, 5.0, 5.0, 10.0, 5),
        _pt(0.2, 51, 20.0, 5.0, 10.0, 18.0, 8),
        _pt(0.4, 102, 40.0, 5.0, 20.0, 30.0, 12),
        _pt(0.8, 205, 80.0, 5.0, 38.0, 55.0, 20),
    ]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out is not None
    assert out.verdict in ("no_knee_within_swept_range", "saturating:headroom_remaining")
    assert out.evidence["bottleneck"] == "headroom_remaining"


def test_insufficient_data():
    out = ScalingAnalyzer().analyze_sweep([_pt(1.0, 256, 30.0, 5.0, 50.0, 70.0, 30)],
                                          logical_cpus=LOGICAL)
    assert out.verdict == "insufficient_data"


def test_per_task_breakdown():
    points = [
        _pt(0.5, 128, 20.0, 5.0, 50.0, 70.0, 20),
        _pt(1.0, 256, 38.0, 7.0, 92.0, 99.0, 60),
        _pt(2.0, 512, 41.0, 12.0, 96.0, 100.0, 120),
    ]
    per_task = {"mteb-retrieve": points}
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL,
                                          per_task_points=per_task)
    assert "per_task" in out.evidence
    assert "mteb-retrieve" in out.evidence["per_task"]
    assert "bottleneck" in out.evidence["per_task"]["mteb-retrieve"]


# ── unmeasured run queue ─────────────────────────────────────────────
#
# A cpuset-confined sweep deliberately leaves `runqueue_max`
# unset: the sweep confines pods to a cpuset, and /proc/stat's procs_running
# is node-wide, so there is no cpuset-scoped number to report. The analyzer
# used to average that absence into 0.0, which made the oversubscription rule
# unfalsifiable AND published `runqueue_max_at_knee: 0.0` as if measured.

def _no_runqueue(p):
    q = dict(p)
    q["runqueue_max"] = None
    q["ctx_sw_per_s"] = None
    return q


def test_absent_runqueue_is_reported_as_null_not_zero():
    points = [_no_runqueue(p) for p in [
        _pt(0.125, 1, 812.0, 0.09, 4.7, 5.5, 0),
        _pt(0.25, 2, 1600.0, 0.10, 8.9, 12.2, 0),
        _pt(0.5, 4, 3100.0, 0.11, 17.6, 24.1, 0),
        _pt(1.0, 8, 6000.0, 0.13, 35.2, 45.7, 0),
        _pt(1.5, 12, 8300.0, 0.16, 51.6, 72.3, 0),
        _pt(2.0, 16, 9500.0, 0.20, 64.7, 80.4, 0),
        _pt(3.0, 24, 10500.0, 0.28, 77.5, 89.9, 0),
    ]]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=16)

    assert out.evidence["knee"]["runqueue_max_at_knee"] is None, (
        "a 0.0 here reads as an empty run queue — a measurement nobody made"
    )
    assert all(c["runqueue_max"] is None for c in out.evidence["curve"])
    assert out.evidence["runqueue_unmeasured"] is True
    assert any("could not be evaluated" in r for r in out.recommendations), (
        "the verdict must not imply the scheduler rule was tested and passed"
    )


def test_absent_runqueue_does_not_fire_the_oversubscription_rule():
    """0.0 could never trip the rule, but None must not either — and the
    CPU-based classification below it has to still work."""
    points = [_no_runqueue(p) for p in [
        _pt(0.5, 128, 20.0, 5.0, 50.0, 70.0, 0),
        _pt(1.0, 256, 38.0, 7.0, 92.0, 99.0, 0),
        _pt(2.0, 512, 41.0, 12.0, 96.0, 100.0, 0),
    ]]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert "cpu_bound" in out.verdict


def test_measured_runqueue_still_reported():
    """The caveat must not appear when the sweep did measure the run queue."""
    points = [
        _pt(0.5, 128, 20.0, 5.0, 40.0, 60.0, 50),
        _pt(1.0, 256, 35.0, 6.0, 55.0, 75.0, 120),
        _pt(2.0, 512, 40.0, 9.0, 60.0, 80.0, 600),
    ]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out.evidence["runqueue_unmeasured"] is False
    assert not any("could not be evaluated" in r for r in out.recommendations)


def test_high_iowait_classifies_io_bound():
    """The io_bound rule had never been exercised, because the only writer that
    feeds it emitted a hardcoded ``iowait_pct_avg: 0.0``. The signature that used
    to be invisible is this one: CPU nearly idle, throughput flat, and the box
    blocked on I/O — which read as ``headroom_remaining``."""
    points = [_no_runqueue(p) for p in [
        _pt(0.5, 4, 20.0, 5.0, 6.0, 9.0, 0, iowait=0.4),
        _pt(1.0, 8, 22.0, 9.0, 7.0, 11.0, 0, iowait=28.0),
        _pt(2.0, 16, 22.5, 18.0, 7.3, 12.0, 0, iowait=41.0),
    ]]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=16)
    assert "io_bound" in out.verdict, out.verdict
    assert out.evidence["curve"][-1]["iowait_pct_avg"] == 41.0


def test_absent_iowait_does_not_fire_or_fabricate_the_io_rule():
    """None must neither trip the rule nor be published as a measured 0.0."""
    points = [_no_runqueue(p) for p in [
        _pt(0.5, 128, 20.0, 5.0, 50.0, 70.0, 0, iowait=None),
        _pt(1.0, 256, 38.0, 7.0, 92.0, 99.0, 0, iowait=None),
        _pt(2.0, 512, 41.0, 12.0, 96.0, 100.0, 0, iowait=None),
    ]]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert "io_bound" not in out.verdict
    assert "cpu_bound" in out.verdict  # the rules below it still work
    assert all(c["iowait_pct_avg"] is None for c in out.evidence["curve"])


def _curve(hosts_by_density=None, host_key="pod_nodes_measured", in_metadata=False):
    """A flattening 4-point curve, optionally tagged with execution hosts."""
    raw = [
        _pt(0.25, 64, 10.0, 2.0, 30.0, 40.0, 4),
        _pt(0.5, 128, 20.0, 3.0, 55.0, 70.0, 8),
        _pt(1.0, 256, 38.0, 6.0, 88.0, 99.0, 16),
        _pt(2.0, 512, 41.0, 12.0, 96.0, 100.0, 40),
    ]
    for p in raw:
        hosts = (hosts_by_density or {}).get(p["density"])
        if hosts is None:
            continue
        if in_metadata:
            p["metadata"] = {host_key: hosts}
        else:
            p[host_key] = hosts
    return raw


def test_a_verdict_names_the_machines_it_describes():
    """62 of 83 stored runs had a NULL host_id, so a verdict could not be attributed."""
    points = _curve({d: ["worker1"] for d in (0.25, 0.5, 1.0, 2.0)})
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out.evidence["execution_hosts"] == ["worker1"]
    assert out.evidence["execution_hosts_disagree"] is False


def test_hosts_are_read_from_the_metadata_blob_too():
    """store_sweep_point spills non-column keys into JSON, so where this lands
    depends on the schema version rather than the writer's intent."""
    points = _curve({d: ["worker2"] for d in (0.25, 0.5, 1.0, 2.0)},
                    in_metadata=True)
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out.evidence["execution_hosts"] == ["worker2"]


def test_a_curve_that_mixes_machines_is_caveated_loudly():
    """The same n=12 work measured 0.4574 cores per basis core over two nodes and
    0.9011 on one, so a curve mixing placements is not one curve."""
    points = _curve({0.25: ["worker1"], 0.5: ["worker1"],
                     1.0: ["worker2"], 2.0: ["worker2"]})
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out.evidence["execution_hosts_disagree"] is True
    assert out.evidence["execution_hosts"] == ["worker1", "worker2"]
    assert any("did NOT all run on the same machines" in r
               for r in out.recommendations), out.recommendations


def test_a_consistent_multi_host_curve_is_not_caveated():
    """Spanning nodes is fine; DISAGREEING about which nodes is not."""
    both = ["worker1", "worker2"]
    out = ScalingAnalyzer().analyze_sweep(
        _curve({d: both for d in (0.25, 0.5, 1.0, 2.0)}), logical_cpus=LOGICAL)
    assert out.evidence["execution_hosts_disagree"] is False
    assert out.evidence["execution_hosts"] == both


def test_unrecorded_placement_is_none_not_one_host():
    """Absent must not read as "they all ran here"."""
    out = ScalingAnalyzer().analyze_sweep(_curve(), logical_cpus=LOGICAL)
    assert out.evidence["execution_hosts"] is None
    assert out.evidence["execution_hosts_disagree"] is False


def test_replicates_averaged():
    # Two replicates at each density should collapse to one point each.
    points = [
        _pt(0.5, 128, 20.0, 5.0, 50.0, 70.0, 20),
        _pt(0.5, 128, 22.0, 5.2, 52.0, 72.0, 22),
        _pt(1.0, 256, 38.0, 7.0, 92.0, 99.0, 60),
        _pt(1.0, 256, 40.0, 7.2, 90.0, 99.0, 62),
        _pt(2.0, 512, 41.0, 12.0, 96.0, 100.0, 120),
    ]
    out = ScalingAnalyzer().analyze_sweep(points, logical_cpus=LOGICAL)
    assert out.evidence["n_points"] == 3  # 3 distinct densities
