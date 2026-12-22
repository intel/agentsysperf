#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The streams figures: what they draw, and what they refuse to draw as a zero.

The recorded failure these guard against is not an exception — it is a chart that
renders a flat series and reads as a result. So the assertions are mostly about
traces that must be ABSENT, and about panels that must not be shared.
"""
from __future__ import annotations

from typing import Any, Dict, List

from agentsysperf.dashboard import streams_views as V


def _row(rung: int, **kw: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "rung": rung, "tasks": 10, "failed": 0, "passed": 5,
        "wall_s": 100.0, "tasks_per_hour": 360.0 * rung,
        "driver_cpu_s_per_task": 1.0, "driver_cpu_tasks": 10,
        "driver_rss_mb": 280.0, "container_cpu_s_per_task": 7.0,
        "windows": {"admit": {"cpu_s": 40.0, "duration_s": 60.0,
                              "quota_fill_pct": 30.0,
                              "throttled_period_pct": 2.0, "n": 10},
                    "commit": {"cpu_s": 30.0, "duration_s": 40.0,
                               "quota_fill_pct": 60.0,
                               "throttled_period_pct": 20.0, "n": 10}},
        "agent_window_measured": False,
        "unattributed_container_usec": None,
        "measured_core_s_per_task": 8.0, "granted_core_s_per_task": 32.0,
        "allocation_efficiency_pct": 25.0, "tasks_per_core_hour": 450.0,
        "vcpu_basis": 288, "vcpu_basis_kind": "logical_cpus",
        "agents_per_vcpu": rung / 288, "node_cpu_pct": 0.35,
        "node_cpu_peak_pct": 1.05, "node_logical_cpus": 384.0,
        "node_busy_cpus": 1.34, "node_mem_gb": 61.3, "power_w": 327.0,
        "mode": "unpinned", "backend": "sandbox",
    }
    row.update(kw)
    return row


def _with_agent(rung: int) -> Dict[str, Any]:
    row = _row(rung, agent_window_measured=True,
               unattributed_container_usec=20_000)
    row["windows"] = dict(row["windows"])
    row["windows"]["agent"] = {"cpu_s": 1.1, "duration_s": 9.0,
                               "quota_fill_pct": 11.5,
                               "throttled_period_pct": 0.0, "n": 10}
    return row


def _trace_names(fig) -> List[str]:
    return [t.name for t in fig.data]


# ── absence is never a zero ──────────────────────────────────────────────────

def test_a_ladder_without_the_agent_window_draws_no_agent_bar():
    """A zero-height `agent` bar would say the container was idle while the agent
    worked. It was not idle; it was not measured."""
    fig = V.tier_cpu_figure([_row(1), _row(8)])
    assert "Container: agent" not in _trace_names(fig)
    assert "Container: admit" in _trace_names(fig)


def test_the_agent_bar_appears_once_the_window_exists():
    fig = V.tier_cpu_figure([_with_agent(1), _with_agent(8)])
    assert "Container: agent" in _trace_names(fig)


def test_the_quota_figure_skips_windows_it_has_no_rows_for():
    fig = V.quota_figure([_row(1)])
    assert not any("agent" in name for name in _trace_names(fig))


def test_a_rung_in_which_no_task_run_executed_gets_no_cost_bar_rather_than_a_zero():
    """ladder_rows has no per-task cost for such a rung (None), and the figure used to
    subtract it from the grant."""
    dead = _row(8, failed=10, measured_core_s_per_task=None, granted_core_s_per_task=None,
                tasks_per_core_hour=None, container_cpu_s_per_task=None)
    fig = V.allocation_figure([_row(1), dead])
    assert [list(t.y) for t in fig.data] == [[8.0, None], [24.0, None]]
    assert [a.x for a in fig.layout.annotations] == [0]


def test_empty_rows_produce_a_figure_that_says_why():
    """An empty axis looks like a broken page; an annotation explains it."""
    for builder in (V.throughput_figure, V.allocation_figure,
                    V.tier_cpu_figure, V.quota_figure):
        fig = builder([])
        assert fig.data == ()
        assert fig.layout.annotations, f"{builder.__name__} drew nothing at all"


# ── never two machines in one bar ────────────────────────────────────────────

def test_the_driver_and_the_container_are_in_separate_panels():
    """Stacking master1's harness cores onto a worker's container cores would be a
    number describing no machine."""
    fig = V.tier_cpu_figure([_with_agent(8)])
    axes = {t.name: t.xaxis for t in fig.data}
    driver = {n: a for n, a in axes.items() if not n.startswith("Container")}
    container = {n: a for n, a in axes.items() if n.startswith("Container")}
    assert set(driver.values()).isdisjoint(set(container.values()))


def test_the_host_residual_is_what_the_node_reported_minus_the_harness():
    """The gap between the two is the control plane, etcd, the router replicas and
    the dashboards — the reason the node figure is never driver cost."""
    row = _with_agent(8)          # 1.0 CPU-s/task x 10 tasks / 100 s = 0.1 cores
    fig = V.tier_cpu_figure([row])
    harness = next(t for t in fig.data if t.name == "Harness process")
    residual = next(t for t in fig.data if t.name == "Rest of the driver host")
    assert abs(harness.y[0] - 0.1) < 1e-9
    assert abs(residual.y[0] - (1.34 - 0.1)) < 1e-9


def test_an_unmeasured_node_leaves_the_residual_out_entirely():
    fig = V.tier_cpu_figure([_row(1, node_busy_cpus=None)])
    assert "Rest of the driver host" not in _trace_names(fig)


# ── the headline numbers ─────────────────────────────────────────────────────

def test_one_rung_has_no_speedup():
    """Dividing a rung by itself yields a confident 1.00x — a scaling claim from a
    single point."""
    head = V.headline_metrics([_row(1)])
    assert head["speedup"] is None
    assert head["efficiency_pct"] is None


def test_the_headline_comes_from_the_top_rung():
    head = V.headline_metrics([_row(1, wall_s=200.0), _row(8, wall_s=50.0)])
    assert head["rung"] == 8
    assert head["speedup"] == 4.0
    assert head["efficiency_pct"] == 50.0


def test_no_rows_means_no_tiles():
    """A KPI tile showing 0 reads as a measurement."""
    assert V.headline_metrics([]) is None


# ── memory, three scopes and a hole ──────────────────────────────────────────

def test_the_per_sandbox_memory_column_states_that_none_exists():
    """`cgroup_cpu` reads cpu.stat only. Showing the declared demand here would be
    a configured number wearing a measurement's label."""
    (row,) = V.memory_rows([_row(8)])
    assert row["Per-sandbox"] == "no counter exists"
    assert "61.3 GB" in row["Driver host used (MIXED)"]


def test_an_unmeasured_driver_host_memory_says_so():
    (row,) = V.memory_rows([_row(8, node_mem_gb=None)])
    assert row["Driver host used (MIXED)"] == "not measured"


def test_the_caveat_names_the_router_and_the_worker_node():
    text = V.tier_caveat([_with_agent(8)])
    assert "Router: not measured" in text
    assert "no node-level measurement" in text


def test_the_caveat_leads_with_the_agent_gap_when_there_is_one():
    text = V.tier_caveat([_row(8)])
    assert text.startswith("**The agent phase has no container measurement")


# ── start-up, phases, config ─────────────────────────────────────────────────

def _prov_row(rung: int, image_ready: float, deadline: int = 0) -> Dict[str, Any]:
    return _with_agent(rung) | {
        "provisioning": {"ok": 10, "deadline": deadline, "failed": 0,
                         "stages_s": {"image_ready": image_ready, "runtime_ready": 3.0},
                         "image_ready_by_node_s": {"worker1": image_ready,
                                                   "worker2": image_ready + 1},
                         "pods_by_node": {"worker1": 5, "worker2": 5}},
        "phase_s": {"provision": image_ready + 3, "agent": 5.0, "commit": 9.0,
                    "other": 1.0, "wall": image_ready + 18, "tasks": 10},
        "net": {"commit": {"rx_mb": 50.0, "rx_mb_per_s": 5.0},
                "admit": {"rx_mb": 6.0, "rx_mb_per_s": 1.0}},
        "net_rx_mb_per_s_total": 10.0 * rung,
    }


_NEW_BUILDERS = (V.provisioning_figure, V.image_ready_by_node_figure,
                 V.task_time_figure, V.download_figure)


def test_new_figures_say_why_they_are_empty():
    for build in _NEW_BUILDERS:
        fig = build([_row(1), _row(8)])      # rows without the new keys
        assert fig.layout.annotations, build.__name__
        assert not fig.data, build.__name__


def test_annotations_sit_on_their_bar_not_at_the_rung_as_an_index():
    """On a category axis a numeric x -- even "192" -- is read as an INDEX, so a
    label placed by rung lands 192 slots to the right and squeezes every bar."""
    rows = [_prov_row(1, 2.0), _prov_row(8, 3.0), _prov_row(192, 40.0, deadline=7)]
    for fig in (V.provisioning_figure(rows), V.task_time_figure(rows),
                V.allocation_figure(rows)):
        assert [a.x for a in fig.layout.annotations] == [0, 1, 2]
        assert fig.layout.xaxis.type == "category"
    assert "+7 timed out" in V.provisioning_figure(rows).layout.annotations[2].text


def test_legends_sit_below_the_plot_not_over_the_title():
    rows = [_prov_row(1, 2.0), _prov_row(8, 3.0)]
    for build in (V.throughput_figure, V.allocation_figure, V.quota_figure,
                  *_NEW_BUILDERS):
        legend = build(rows).layout.legend
        assert legend.orientation == "h" and legend.y < 0, build.__name__


def test_the_peak_tile_is_the_best_rung_not_the_top_one():
    rows = [_row(1, tasks_per_hour=100.0), _row(128, tasks_per_hour=6000.0),
            _row(192, tasks_per_hour=4000.0)]
    head = V.headline_metrics(rows)
    assert (head["peak_rung"], head["peak_tasks_per_hour"]) == (128, 6000.0)
    assert head["rung"] == 192


def test_config_prints_not_recorded_instead_of_dropping_the_row():
    sections = V.config_sections({"tasks": ["a"], "driver": {"host": "master1"},
                                  "sandbox": {}})
    harness = {r["Setting"]: r["Value"] for r in sections["Harness (driver)"]}
    assert harness["Host"] == "master1"
    assert "not recorded" in harness["CPU"]


def test_node_roles_name_the_driver_and_each_pod_node():
    roles = V.node_role_rows({"driver": {"host": "master1"},
                              "sandbox": {"mode": "image"},
                              "pods_by_node": {"worker1": 3, "worker2": 4}})
    assert [r["Node"] for r in roles] == ["master1", "worker1", "worker2"]
    assert "4 pods" in roles[2]["Role in this experiment"]


def test_driver_is_called_control_plane_only_when_its_node_label_says_so():
    cfg = {"driver": {"host": "master1"}, "pods_by_node": {"worker1": 3}}
    labelled = V.node_role_rows(cfg, cluster_roles={"master1": "control-plane"})
    assert "control plane" in labelled[0]["Also runs"]
    for roles in (None, {"master1": "worker"}, {"other": "control-plane"}):
        row = V.node_role_rows(cfg, cluster_roles=roles)[0]
        assert "control plane" not in row["Also runs"]
        assert "not recorded" in row["Also runs"]
    # Replay vs live LLM is not recorded per run, so the role must not name one.
    assert "replay" not in labelled[0]["Role in this experiment"]


def test_pod_placement_caption_reports_the_recorded_split():
    two = V.pods_by_node_note({"pods_by_node": {"worker1": 30, "worker2": 10}})
    assert "worker1 30 (75%)" in two and "worker2 10 (25%)" in two
    assert "round-robin" not in two and "half" not in two
    one = V.pods_by_node_note({"pods_by_node": {"worker1": 12}})
    assert "worker1" in one and "no second" in one
    assert "not recorded" in V.pods_by_node_note({})


def test_quota_note_explains_thread_bursts_only_when_the_cpuset_is_wider():
    wide = V.quota_note({"quota_cores": 1.0, "visible_cpus": 384})
    assert "**1 core**" in wide and "**384 CPUs**" in wide
    assert "thread pools" in wide
    assert "does not change with N" not in wide
    narrow = V.quota_note({"quota_cores": 2.0, "visible_cpus": 2})
    assert "**2 cores**" in narrow and "thread pools" not in narrow
    assert "not recorded" in V.quota_note({"quota_cores": None, "visible_cpus": 8})


def test_verifier_note_counts_throttled_tasks_instead_of_asserting_most():
    tasks = [{"task": "a", "commit": {"throttled_period_pct": 12.0}},
             {"task": "b", "commit": {"throttled_period_pct": 0.0}},
             {"task": "c", "commit": None}]
    note = V.verifier_throttle_note(tasks)
    assert "**1 of 2**" in note and "nearly every" not in note
    assert "pip + pytest" in note
    quiet = V.verifier_throttle_note([{"task": "b", "commit": {"throttled_period_pct": 0.0}}])
    assert "**0 of 1**" in quiet and "pip + pytest" not in quiet
    assert "No verifier window" in V.verifier_throttle_note([{"task": "c", "commit": None}])


def test_backend_rows_merge_ladders_per_backend_and_refuse_a_duplicate_rung():
    import pytest

    by = V.backend_rows({
        "k": [_row(1), _row(8)],
        "d_a": [_row(1, backend="docker"), _row(32, backend="docker")],
        "d_b": [_row(8, backend="docker")],
    })
    assert [r["rung"] for r in by["docker"]] == [1, 8, 32]
    assert [r["ladder"] for r in by["docker"]] == ["d_a", "d_b", "d_a"]
    assert [r["rung"] for r in by["k8s"]] == [1, 8]          # sandbox -> k8s
    with pytest.raises(ValueError, match="N=8"):
        V.backend_rows({"d_a": [_row(8, backend="docker")],
                        "d_b": [_row(8, backend="docker")]})


def test_backend_figures_draw_one_coloured_trace_per_backend():
    by = V.backend_rows({
        "k": [_row(1, failed=5, span_phase_s={"admit": 7.0, "agent": 5.0, "commit": 9.0})],
        "d": [_row(1, backend="docker", span_phase_s={"admit": 1.0, "agent": 19.0})],
    })
    thru = V.backend_throughput_figure(by)
    assert {t.name: t.line.color for t in thru.data} == V.BACKEND_COLORS
    # executed only: 5 of 10 ran in 100 s -> 180/h, not 360/h.
    assert next(t for t in thru.data if t.name == "k8s").y == (180.0,)
    ph = V.backend_phase_figure(by)
    # docker has no commit span: that panel gets an empty trace, not a zero.
    docker_commit = [t for t in ph.data if t.name == "docker"][2]
    assert len(docker_commit.y) == 0
    assert sum(t.showlegend for t in ph.data) == 2


def test_default_backend_ladders_is_newest_per_backend_not_most_rungs():
    ladders = [  # discover_ladders order: most rungs, then newest
        {"ladder": "rs4_docker", "backend": "docker", "rungs": [1, 8], "started": 30},
        {"ladder": "rs2_k8s", "backend": "sandbox", "rungs": [1, 8], "started": 20},
        {"ladder": "rs2_docker", "backend": "docker", "rungs": [1, 8], "started": 10},
        {"ladder": "smoke_k8s", "backend": "sandbox", "rungs": [2], "started": 5},
        {"ladder": "old_docker", "backend": "docker", "rungs": [1, 8, 16], "started": 1},
    ]
    assert V.default_backend_ladders(ladders) == ["rs4_docker", "rs2_k8s"]
    assert V.default_backend_ladders([]) == []


def test_role_load_is_drawn_per_role_and_the_self_check_is_stated():
    from agentsysperf.dashboard import streams_views as sv
    role = {"cpu_cores_mean": 1.2, "cpu_cores_p95": 2.0, "throttled_pct": None,
            "mem_mb_max": 512.0, "nodes": ["worker2"]}
    rows = [{"rung": 16, "role_load": {"roles": {"driver": role, "router": role}, "partial": False},
             "role_load_sandbox_vs_tasks": 1.07},
            {"rung": 32, "role_load": None, "role_load_sandbox_vs_tasks": None}]
    fig = sv.role_load_figure(rows)
    assert [t.name for t in fig.data] == ["Driver pod", "Router (all replicas)"]
    assert list(fig.data[0].x) == [16]          # the rung no observer answered for is absent
    assert "N=16: 1.07" in sv.role_load_note(rows)
    assert sv.role_load_note([{"rung": 8, "role_load": None}]) == ""


def test_provenance_is_a_config_section_only_when_recorded():
    from agentsysperf.dashboard import streams_views as sv
    base = {"tasks": ["a"], "runs_by_rung": {4: 4}, "repeats_by_rung": {4: 1.0}}
    assert "Provenance" not in sv.config_sections(base)
    cfg = {**base, "provenance": {
        "source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": "agentsysperf-driver:x",
        "chart": "agentsysperf-driver-0.2.4", "release": "n192/1",
        "profile": "example-cluster sha=f558b2fca8309250 commit=db7f3e0e", "driver_node": "master1",
        "contract": {"AGENTSYSPERF_SANDBOX_NODES": '["worker1", "worker2"]',
                     "AGENTSYSPERF_SANDBOX_POOL": "python-pool-worker1"}}}
    rows = {r["Setting"]: r["Value"] for r in sv.config_sections(cfg)["Provenance"]}
    assert rows["Source"] == "v2.0.0rc1-5-g4567cdef"
    assert rows["Chart / release"] == "agentsysperf-driver-0.2.4 as n192/1"
    assert rows["Task-pod nodes / gate pool"] == '["worker1", "worker2"] / python-pool-worker1'
    assert rows["Driver image"] == "agentsysperf-driver:x"
    # The Job ran another image than the contract names: what ran, then the contract's.
    other = {**cfg, "provenance": {**cfg["provenance"], "source_ref": "v2.0.0rc1-7-g89abcdef",
                                   "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
                                   "contract_driver_image": "agentsysperf-driver:2.0.0rc1"}}
    rows = {r["Setting"]: r["Value"] for r in sv.config_sections(other)["Provenance"]}
    assert rows["Source"] == "v2.0.0rc1-7-g89abcdef (the contract names v2.0.0rc1-5-g4567cdef)"
    assert rows["Driver image"] == "agentsysperf-driver:x (the contract names agentsysperf-driver:2.0.0rc1)"
    # Stored before 2.0.0rc5, the same mismatch kept the contract's ref as source_ref and
    # the image's as image_source_ref: it reads the same way.
    cfg["provenance"]["image_source_ref"] = "v2.0.0rc1-7-g89abcdef"
    rows = {r["Setting"]: r["Value"] for r in sv.config_sections(cfg)["Provenance"]}
    assert rows["Source"] == "v2.0.0rc1-7-g89abcdef (the contract names v2.0.0rc1-5-g4567cdef)"
    # 2.0.0rc4's chart passed only the contract's image: a record it started names that.
    cfg["provenance"]["chart"] = "agentsysperf-driver-0.2.3"
    rows = {r["Setting"]: r["Value"] for r in sv.config_sections(cfg)["Provenance"]}
    assert rows["Driver image"] == "not recorded (the contract names agentsysperf-driver:x)"
