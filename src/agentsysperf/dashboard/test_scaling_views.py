#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for the scaling-view figure builders — pure, no Streamlit/DB.

These cover the four current builders plus the helpers; the COMPARISON-OVERHAUL
section near the bottom is where new builders (side-by-side cpu/runqueue overlay,
delta table, per-task compare) get their tests as the UI overhaul lands.

Run: pytest src/agentsysperf/dashboard/test_scaling_views.py -q
"""
from __future__ import annotations

import pytest

from agentsysperf.dashboard.scaling_views import (
    BOTTLENECK_STYLE,
    LIMITING_FACTOR_STYLE,
    limiting_factor_band_figure,
    bottleneck_heatstrip_figure,
    throughput_knee_figure,
    throughput_compare_figure,
    efficiency_figure,
    efficiency_compare_figure,
    cpu_runqueue_figure,
    cpu_runqueue_compare_figure,
    saturation_signature_figure,
    per_task_profile_figure,
    phase_latency_figure,
    phase_growth_figure,
    phase_traffic_figure,
    phase_migration_rows,
    phase_ranking_is_thin,
    phase_caveat_text,
    iowait_is_measured,
    iowait_scope_caveat,
    retention_rows,
    marginal_gain_rows,
    packing_operating_point,
    marginal_gain_figure,
    retention_figure,
    _avg_by_density,
    _pressure_scores,
    _dominant_factor,
)


# ── fixtures ──────────────────────────────────────────────────────────────

def _pts(scale=1.0):
    """A small sweep_points-shaped list (3 densities), like query_sweep_points."""
    return [
        {"density": 0.5, "concurrency": 64, "throughput_per_min": 40 * scale,
         "p95_trial_latency_s": 5, "cpu_avg": 40, "cpu_peak": 50, "runqueue_max": 32,
         "ctx_sw_per_s": 5000, "iowait_pct_avg": 1.0, "mem_avail_mb_min": 900000},
        {"density": 1.0, "concurrency": 128, "throughput_per_min": 60 * scale,
         "p95_trial_latency_s": 8, "cpu_avg": 75, "cpu_peak": 83, "runqueue_max": 64,
         "ctx_sw_per_s": 8000, "iowait_pct_avg": 2.0, "mem_avail_mb_min": 850000},
        {"density": 2.0, "concurrency": 256, "throughput_per_min": 55 * scale,
         "p95_trial_latency_s": 14, "cpu_avg": 99, "cpu_peak": 100, "runqueue_max": 128,
         "ctx_sw_per_s": 12000, "iowait_pct_avg": 4.0, "mem_avail_mb_min": 800000},
    ]


def _curve():
    """A per-task curve, like evidence['per_task'][task]['curve']."""
    return [
        {"density": 0.5, "p95_latency": 4.0, "cpu_peak": 45},
        {"density": 1.0, "p95_latency": 9.0, "cpu_peak": 88},
        {"density": 2.0, "p95_latency": 18.0, "cpu_peak": 100},
    ]


# ── _avg_by_density helper ──────────────────────────────────────────────────

def test_avg_by_density_sorts_and_averages_replicates():
    pts = [
        {"density": 1.0, "throughput_per_min": 60},
        {"density": 0.5, "throughput_per_min": 40},
        {"density": 1.0, "throughput_per_min": 80},  # replicate at density 1.0
    ]
    out = _avg_by_density(pts, "throughput_per_min")
    assert out == [(0.5, 40.0), (1.0, 70.0)], "should sort by density and average replicates"


def test_avg_by_density_skips_missing_values():
    pts = [{"density": 1.0, "cpu_peak": None}, {"density": 0.5, "cpu_peak": 50}]
    assert _avg_by_density(pts, "cpu_peak") == [(0.5, 50.0)]


# ── throughput_knee_figure (Plot 1) ─────────────────────────────────────────

def test_knee_figure_has_throughput_and_p95_traces():
    fig = throughput_knee_figure(_pts(), knee={"density": 1.0, "concurrency": 128},
                                 bottleneck="cpu_bound")
    assert len(fig.data) == 2


def test_knee_figure_without_knee_still_builds():
    fig = throughput_knee_figure(_pts())  # no knee/bottleneck
    assert len(fig.data) == 2


def test_knee_figure_empty_points():
    fig = throughput_knee_figure([])
    assert len(fig.data) == 0


# ── cpu_runqueue_figure (Plot 2) ─────────────────────────────────────────────

def test_cpu_runqueue_figure_three_traces():
    fig = cpu_runqueue_figure(_pts())
    # cpu_peak, cpu_avg, runqueue_max
    assert len(fig.data) == 3
    names = {t.name for t in fig.data}
    assert {"CPU peak %", "CPU avg %", "Tasks waiting to run (peak)"} <= names


def test_cpu_runqueue_figure_empty():
    assert len(cpu_runqueue_figure([]).data) == 0


# ── per_task_profile_figure (Plot 3) ─────────────────────────────────────────

def test_per_task_profile_builds_with_knee():
    fig = per_task_profile_figure("terminal-bench/largest-eigenval", _curve(),
                                  knee_density=1.0, bottleneck="cpu_bound")
    # latency + cpu traces
    assert len(fig.data) == 2
    assert "largest-eigenval" in fig.layout.title.text


def test_per_task_profile_no_knee():
    fig = per_task_profile_figure("t", _curve())
    assert len(fig.data) == 2


# ── BOTTLENECK_STYLE ─────────────────────────────────────────────────────────

def test_bottleneck_style_covers_all_classes():
    for cls in ("cpu_bound", "scheduler_oversubscription", "memory_bound",
                "io_bound", "headroom_remaining"):
        color, label = BOTTLENECK_STYLE[cls]
        assert color.startswith("#") and label


# ── throughput_compare_figure (current overlay) ──────────────────────────────

def test_compare_one_trace_per_sweep():
    fig = throughput_compare_figure([
        {"label": "numa unpinned", "points": _pts(1.0), "knee": {"density": 1.0}},
        {"label": "numa pinned", "points": _pts(1.3), "knee": {"density": 1.5}},
    ])
    assert len(fig.data) == 2
    assert {t.name for t in fig.data} == {"numa unpinned", "numa pinned"}


def test_compare_skips_empty_sweep():
    fig = throughput_compare_figure([
        {"label": "good", "points": _pts()},
        {"label": "empty", "points": []},
    ])
    assert len(fig.data) == 1 and fig.data[0].name == "good"


def test_compare_handles_zero_sweeps():
    assert len(throughput_compare_figure([]).data) == 0


# ── limiting-factor pressure + band + heatstrip ──────────────────────────────

def test_pressure_scores_compute_bound_cell():
    # cpu pegged (peak 100, avg 99), low runq/iowait, plenty of memory → compute dominant
    pt = {"density": 1.0, "cpu_peak": 100, "cpu_avg": 99, "runqueue_max": 10,
          "mem_avail_mb_min": 900000, "iowait_pct_avg": 0.0}
    s = _pressure_scores(pt, logical_cpus=256)
    assert s["compute"] >= 0.99
    assert s["compute"] > s["memory"] and s["compute"] > s["scheduler"] and s["compute"] > s["io"]
    assert _dominant_factor(pt, 256) == "compute"


def test_pressure_scores_scheduler_bound_cell():
    # runqueue way over 1.5× logical_cpus → scheduler dominant (precedence)
    pt = {"density": 3.0, "cpu_peak": 100, "cpu_avg": 99, "runqueue_max": 600,
          "mem_avail_mb_min": 900000, "iowait_pct_avg": 0.0}
    assert _dominant_factor(pt, logical_cpus=256) == "scheduler"


def test_pressure_scores_headroom_cell():
    # nothing saturated → headroom
    pt = {"density": 0.25, "cpu_peak": 30, "cpu_avg": 20, "runqueue_max": 5,
          "mem_avail_mb_min": 900000, "iowait_pct_avg": 0.0}
    s = _pressure_scores(pt, logical_cpus=256)
    assert s["headroom"] >= 0.5
    assert _dominant_factor(pt, 256) == "headroom"


def test_limiting_factor_band_normalizes_to_100():
    fig = limiting_factor_band_figure(_pts(), logical_cpus=256, knee={"density": 1.0})
    # one stacked trace per limiting factor (5)
    assert len(fig.data) == 5
    assert {t.name for t in fig.data} == {"Compute", "Memory", "Scheduler", "I/O", "Headroom"}


def test_bottleneck_heatstrip_one_cell_per_density():
    fig = bottleneck_heatstrip_figure(_pts(), logical_cpus=256)
    assert len(fig.data) == 1  # single heatmap row
    z = fig.data[0].z[0]
    assert len(z) == 3  # 3 densities in _pts()


def test_limiting_factor_band_empty():
    fig = limiting_factor_band_figure([], logical_cpus=128)
    # builds; stacked traces exist but with no x points
    assert all(len(t.x) == 0 for t in fig.data)


# ── efficiency (throughput per core) ─────────────────────────────────────────

def test_efficiency_figure_normalizes_by_basis():
    fig = efficiency_figure(_pts(), vcpu_basis=128, knee={"density": 1.0},
                            bottleneck="cpu_bound")
    assert len(fig.data) == 1
    # at density 1.0 throughput=60 → per-core = 60/128
    ys = dict(zip(fig.data[0].x, fig.data[0].y))
    assert abs(ys[1.0] - 60 / 128) < 1e-9


def test_efficiency_figure_zero_basis_safe():
    # basis 0 must not divide-by-zero (clamped to 1)
    fig = efficiency_figure(_pts(), vcpu_basis=0)
    assert len(fig.data) == 1


def test_efficiency_compare_one_line_per_sweep():
    fig = efficiency_compare_figure([
        {"label": "A", "points": _pts(1.0), "vcpu_basis": 128},
        {"label": "B", "points": _pts(1.5), "vcpu_basis": 256},
    ])
    assert {t.name for t in fig.data} == {"A", "B"}
    # B has 2× the basis, so at equal throughput-scale its per-core is lower
    a = dict(zip(fig.data[0].x, fig.data[0].y))
    b = dict(zip(fig.data[1].x, fig.data[1].y))
    assert b[1.0] < a[1.0] * 1.5  # 1.5×throughput / 2×cores < 1.5× per-core


# ── cpu_runqueue_compare ─────────────────────────────────────────────────────

def test_cpu_runqueue_compare_overlays_two_sweeps():
    fig = cpu_runqueue_compare_figure([
        {"label": "A", "points": _pts(1.0)},
        {"label": "B", "points": _pts(1.2)},
    ])
    # one CPU-peak + one runqueue trace per sweep => 4
    assert len(fig.data) == 4
    names = {t.name for t in fig.data}
    assert "A · CPU peak %" in names and "B · tasks waiting" in names


# ── saturation_signature panel ───────────────────────────────────────────────

def test_saturation_signature_plots_proof_signals():
    fig = saturation_signature_figure(_pts(), logical_cpus=256,
                                      bottleneck="cpu_bound", knee={"density": 1.0})
    names = {t.name for t in fig.data}
    # tasks-waiting + ctx switches + iowait + mem avail. The waiting-tasks trace
    # is named "(whole machine)" only when the cell records
    # runqueue_is_host_wide; this fixture does not, so accept either form rather
    # than pinning the test to one scope.
    assert {"ctx switches/s", "iowait %", "mem avail (MB)"} <= names
    assert any(n.startswith("Tasks waiting to run") for n in names)


def test_saturation_signature_empty_points():
    fig = saturation_signature_figure([], logical_cpus=128)
    assert len(fig.data) == 0  # no traces, but builds without error


# ── phase × density views — the "where does saturation land" question ────────
#
# The knee views say WHEN throughput flattens; these say WHICH phase absorbed it.
# The fixture mirrors what the sandbox sweep driver writes: admit is expensive
# but flat (a pod claim costs what it costs), act is cheap but degrades, so the
# only honest reading is "the data path is what saturates".

def _phase_pts():
    def cell(density, concurrency, admit, act, commit, mb, trials):
        return {
            "density": density, "concurrency": concurrency,
            "throughput_per_min": 800 * concurrency, "completed_trials": trials,
            "metadata": {
                "phase_breakdown": {
                    "admit": {"p50_ms": admit, "p95_ms": admit * 1.2, "n": concurrency},
                    "act": {"p50_ms": act, "p95_ms": act * 1.3, "n": trials * 8},
                    "commit": {"p50_ms": commit, "p95_ms": commit * 1.2, "n": concurrency},
                },
                "phases_absent": ["retrieve", "reason"],
                "phases_absent_reason": "no vector store and no LLM in this workload",
                "phase_scope": "wall-clock on the driver (master1), per phase boundary",
                "net_rx_mb": mb / 2, "net_tx_mb": mb / 2,
                "net_scope": "pod veth, one reading per worker on each side of the loop",
                "trials_found": trials,
            },
        }
    return [
        cell(0.125, 1, 420.0, 9.1, 130.0, 2.0, 600),
        cell(1.0, 8, 430.0, 9.6, 135.0, 16.0, 4600),
        cell(3.0, 24, 445.0, 16.3, 150.0, 48.0, 7800),
    ]


def test_phase_latency_figure_one_trace_per_measured_phase():
    fig = phase_latency_figure(_phase_pts(), knee_density=1.5)
    assert len(fig.data) == 3, "three measured phases, and the two absent ones are not traces"
    assert fig.layout.yaxis.type == "log", (
        "a pod claim is ~400ms and a tool call ~10ms; on a linear axis every act "
        "point sits on the origin"
    )


def test_absent_phases_are_named_not_plotted_as_zero():
    pts = _phase_pts()
    names = " ".join(t.name for t in phase_latency_figure(pts).data)
    assert "Reason" not in names and "Retrieve" not in names
    caveat = phase_caveat_text(pts)
    assert "retrieve" in caveat and "reason" in caveat, (
        "a 3-phase measurement drawn on a 5-phase pipeline reads as two free phases"
    )
    assert "pod veth" in caveat, "the traffic scope travels with the traffic view"


def test_growth_figure_separates_expensive_from_degrading():
    fig = phase_growth_figure(_phase_pts(), knee_density=1.5)
    # Trace names carry the base value ("Admit (pod claim) (base 420.0 ms)") so a
    # reader can tell an expensive-but-flat phase from a cheap one.
    by_phase = {t.name.split(" ")[0]: list(t.y) for t in fig.data}
    admit = by_phase["Admit"]
    act = by_phase["Act"]
    assert admit[0] == 1.0 and act[0] == 1.0, "every phase is normalized to its own base"
    assert act[-1] > admit[-1] * 1.5, (
        "act degrades 1.8x while admit barely moves — the absolute chart would "
        "say the opposite, since admit is 40x larger"
    )


def test_migration_table_flags_the_phase_that_degrades():
    rows = phase_migration_rows(_phase_pts(), knee_density=1.0)
    flagged = [r["Phase"] for r in rows if r["Absorbs saturation"]]
    assert flagged == ["Act (tool call)"]
    act = next(r for r in rows if r["Phase"] == "Act (tool call)")
    assert act["At knee (ms)"] == 9.6
    assert act["Growth ×"] == pytest.approx(16.3 / 9.1, rel=1e-3)


def test_traffic_figure_shows_total_and_per_trial():
    fig = phase_traffic_figure(_phase_pts())
    names = {t.name for t in fig.data}
    assert names == {"Cell traffic (MB)", "KiB per trial"}, (
        "total MB rises just because more work happens; per-trial is the "
        "invariant that shows density buying overhead instead of work"
    )


def test_phase_views_say_so_when_the_sweep_predates_phase_timing():
    """Older sweeps have no phase_breakdown — that must read as 'not measured'."""
    for fig in (phase_latency_figure(_pts()), phase_growth_figure(_pts()),
                phase_traffic_figure(_pts())):
        assert len(fig.data) == 0
        assert "No per-phase data" in fig.layout.title.text or \
               "no net counters" in fig.layout.title.text
    assert phase_migration_rows(_pts()) == []
    assert phase_caveat_text(_pts()) == ""


def test_metadata_may_arrive_as_json_text():
    """query_sweep_points parses metadata, but a raw sqlite row does not."""
    import json

    raw = [{**p, "metadata": json.dumps(p["metadata"])} for p in _phase_pts()]
    assert len(phase_latency_figure(raw).data) == 3


# ── thin samples: admit/commit are timed ONCE per worker ─────────────────────
#
# The real sweep's lowest-density cell runs ONE agent, so its admit point is a
# single pod claim. Every growth multiple divides by that one draw. These pin the
# rule that a shape resting on n<PHASE_THIN_N is drawn and worded as such.

def test_thin_phase_is_drawn_as_markers_without_a_connecting_line():
    fig = phase_latency_figure(_phase_pts())
    by_phase = {t.name.split(" ")[0]: t for t in fig.data}
    # admit n = concurrency = 1, 8, 24 → the n=1 cell makes the series thin
    assert by_phase["Admit"].mode == "markers", (
        "a line through a single pod-claim timing asserts a trend the data "
        "cannot support"
    )
    assert "n=1-24" in by_phase["Admit"].name, "the legend must name the sample counts"
    # act n = trials*8, thousands of calls per cell → a line is earned
    assert by_phase["Act"].mode == "lines+markers"
    assert "n=" not in by_phase["Act"].name


def test_migration_rows_carry_the_sample_counts_the_ranking_rests_on():
    rows = {r["Phase"]: r for r in phase_migration_rows(_phase_pts(), knee_density=1.0)}
    assert rows["Admit (pod claim)"]["Base samples"] == 1
    assert rows["Admit (pod claim)"]["Min samples"] == 1
    assert rows["Act (tool call)"]["Base samples"] == 600 * 8


def test_phase_ranking_is_thin_names_the_weak_phases():
    thin = phase_ranking_is_thin(_phase_pts())
    assert thin is not None and "Admit (pod claim) (n=1)" in thin
    assert "Act" not in thin, "thousands of timed calls is not a thin base"


def test_phase_ranking_is_not_thin_when_every_base_is_well_sampled():
    pts = _phase_pts()
    for p in pts:  # pretend admit/commit were timed many times per cell
        for phase in ("admit", "commit"):
            p["metadata"]["phase_breakdown"][phase]["n"] = 200
    assert phase_ranking_is_thin(pts) is None
    assert phase_latency_figure(pts).data[0].mode == "lines+markers"


# ══ PACKING ════════════════════════════════════════════════════════════════
# Fixtures are the REAL rows from the store (rounded), because every guard here
# exists because of a specific sweep that would otherwise print a wrong number.

def _perf_pts():
    """An 8-core density sweep whose retention crosses 85%."""
    raw = [(1, 0.125, 812.308, 0.0745, 9.139), (2, 0.25, 1630.362, 0.0767, 9.154),
           (4, 0.5, 3168.705, 0.0799, 9.382), (8, 1.0, 6161.646, 0.083, 9.587),
           (12, 1.5, 8358.557, 0.0956, 10.457), (16, 2.0, 9575.671, 0.1109, 12.111),
           (24, 3.0, 10508.113, 0.1498, 16.348)]
    return [{"concurrency": n, "density": d, "throughput_per_min": t,
             "p95_trial_latency_s": p, "replicate": 1,
             "metadata": {"tool_call_p50_ms": tc}} for n, d, t, p, tc in raw]


def _phase_pts_5():
    """An 8-core phase sweep — 5 rungs, bottoms out at 85.48%, floor uncrossed."""
    raw = [(1, 0.125, 815.565), (2, 0.25, 1618.745), (4, 0.5, 3209.259),
           (8, 1.0, 6174.294), (12, 1.5, 8365.68)]
    return [{"concurrency": n, "density": d, "throughput_per_min": t, "replicate": 1}
            for n, d, t in raw]


def _b2_pts():
    """sweep_sweep_b2_4core — retention RISES to 180%: cold baseline, no number."""
    raw = [(1, 226.597), (2, 457.205), (4, 997.377), (8, 3270.17), (12, 4019.996)]
    return [{"concurrency": n, "density": n / 4, "throughput_per_min": t, "replicate": 1}
            for n, t in raw]


def test_retention_reproduces_the_stored_perf_ladder():
    rows = retention_rows(_perf_pts())
    got = [round(r["retention"] * 100, 1) for r in rows]
    assert got == [100.0, 100.4, 97.5, 94.8, 85.7, 73.7, 53.9]


def test_marginal_gain_is_derived_not_stored_and_decays():
    rows = marginal_gain_rows(_perf_pts())
    assert round(rows[0]["gain_per_added_claim"]) == 818
    assert round(rows[-1]["gain_per_added_claim"]) == 117
    assert rows[-1]["tool_call_p50_ms"] == 16.348, "the overlay must name the upper rung"
    assert rows[-1]["tool_call_p50_source"].startswith("metadata.tool_call_p50_ms")


def test_the_tool_call_overlay_reads_the_measured_key_on_a_density_point():
    """New points do not carry ``tool_call_p50_ms``; the overlay must not go blank.

    ``density/cell.py`` stopped publishing that key on purpose — it was the trial
    p50 divided by the step count, ~52 % high — so the 18+ stored baselines have it
    and nothing written since does. The overlay reads
    ``phase_breakdown.act.p50_ms`` first and falls back to the legacy key, and it
    reports WHICH one it used, because a series that mixed them would show a ~50 %
    step at the rung where the format changed and nothing would say so.
    """
    new = [{"concurrency": n, "density": n / 8, "throughput_per_min": t,
            "p95_trial_latency_s": 0.1, "replicate": 1,
            "metadata": {"phase_breakdown": {"act": {"p50_ms": ms, "n": 9000}}}}
           for n, t, ms in [(8, 6161.6, 0.9), (16, 9575.7, 1.4), (24, 10508.1, 2.1)]]
    rows = marginal_gain_rows(new)
    assert [r["tool_call_p50_ms"] for r in rows] == [1.4, 2.1]
    assert rows[0]["tool_call_p50_source"] == "phase_breakdown.act.p50_ms"

    # Both present: the measured key wins, and the legacy one is not averaged in.
    both = [{**p, "metadata": {**p["metadata"], "tool_call_p50_ms": 99.0}}
            for p in new]
    assert [r["tool_call_p50_ms"] for r in marginal_gain_rows(both)] == [1.4, 2.1]

    # A ladder spanning the change says so instead of silently mixing the two.
    mixed = marginal_gain_rows([*_perf_pts()[:4], *new])
    assert " + " in next(r["tool_call_p50_source"] for r in mixed
                         if r["tool_call_p50_source"])


def test_operating_point_brackets_and_never_states_a_capacity():
    op = packing_operating_point(_perf_pts())
    assert op["status"] == "ok"
    assert (op["op_concurrency"], op["next_concurrency"]) == (12, 16)
    assert op["thin_margin"] is True, "85.7% vs an 85% floor is 0.7pp on one replicate"
    assert "fits" in op["message"] and "does not" in op["message"]


def test_floor_not_crossed_refuses_the_default_landing_sweep():
    # This is the sweep _cs_rank opens the tab on. The naive "last cell above the
    # floor" rule would return 12 — which is just the ladder's last rung.
    op = packing_operating_point(_phase_pts_5())
    assert op["status"] == "floor_not_crossed"
    assert op["max_concurrency"] == 12
    assert round(op["min_retention"] * 100, 2) == 85.48
    assert "op_concurrency" not in op


def test_rising_retention_refuses_a_number_but_keeps_the_shape():
    op = packing_operating_point(_b2_pts())
    assert op["status"] == "retention_rises_above_105pct"
    assert op["peak_retention"] > 1.75
    fig = retention_figure(_b2_pts(), op=op)
    assert len(fig.data) == 1 and "RISES" in fig.layout.title.text
    assert not fig.layout.shapes, "no floor line and no marker when the number is refused"


def test_non_monotone_retention_is_refused_but_noise_is_not():
    op = packing_operating_point(_perf_pts())
    assert op["status"] == "ok", "the +0.35pp step at n=2 is noise, not a rise"
    pts = _perf_pts()
    # 97.5% at n=4 then back up to 99.0% at n=8: a +1.5pp rise, under the 105%
    # ceiling so the cold-baseline guard does not fire first.
    pts[3]["throughput_per_min"] = 6433.4
    assert packing_operating_point(pts)["status"] == "non_monotone_retention"


def test_two_rungs_is_refused_not_plotted():
    op = packing_operating_point(_perf_pts()[:2])
    assert op["status"] == "insufficient_densities"


def test_null_throughput_is_dropped_never_plotted_as_zero():
    pts = _perf_pts()
    pts[2]["throughput_per_min"] = None
    ys = list(retention_figure(pts).data[0].y)
    assert 0 not in ys and len(ys) == 6
    assert 4 not in list(retention_figure(pts).data[0].x)
    for fig in (marginal_gain_figure(pts), retention_figure(pts)):
        for tr in fig.data:
            assert all(v != 0 for v in (tr.y or [])), "a 0 here is a measurement claim"


def test_empty_input_titles_the_missing_column_and_plots_nothing():
    for fig in (marginal_gain_figure([]), retention_figure([])):
        assert fig.data == ()
        assert "unavailable, not" in fig.layout.title.text


def test_a_step_where_throughput_falls_draws_negative():
    pts = _perf_pts()
    pts[-1]["throughput_per_min"] = 9000.0  # 16 -> 24 loses throughput
    fig = marginal_gain_figure(pts)
    assert fig.data[0].y[-1] < 0, "a fall must never be clamped to 0"
    assert any("fell" in (a.text or "") for a in fig.layout.annotations)


# ── iowait provenance ────────────────────────────────────────────────────────
# A 0.0 written by the old sampler and a 0.0 read off a genuinely quiet disk are
# the same number. Only the scope marker separates them, so these two cases must
# not render the same caption.

def test_stored_cells_without_the_marker_are_not_called_low_io():
    pts = [{"density": 1.0, "iowait_pct_avg": 0.0},
           {"density": 2.0, "iowait_pct_avg": 0.0}]
    assert not any(iowait_is_measured(p) for p in pts)
    caveat = iowait_scope_caveat(pts)
    assert "never taken" in caveat
    assert "io_bound" in caveat, "must say the rule could not have fired"


def test_measured_cells_carry_no_caveat_by_either_route():
    top = [{"density": 1.0, "iowait_pct_avg": 0.4, "iowait_scope": "cpuset"}]
    # The marker travels in sweep_points.metadata once a cell round-trips the DB,
    # because store_sweep_point puts every non-column key there.
    meta = [{"density": 1.0, "iowait_pct_avg": 0.4,
             "metadata": {"iowait_scope": "cpuset"}}]
    for pts in (top, meta):
        assert all(iowait_is_measured(p) for p in pts)
        assert iowait_scope_caveat(pts) == ""


def test_one_unmarked_cell_in_a_sweep_caveats_the_whole_sweep():
    pts = [{"density": 1.0, "iowait_pct_avg": 0.4, "iowait_scope": "cpuset"},
           {"density": 2.0, "iowait_pct_avg": 0.0}]
    assert iowait_scope_caveat(pts) != ""

