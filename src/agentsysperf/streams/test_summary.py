#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Re-deriving a ladder from stored rows: the arithmetic, and what it refuses.

Every test here corresponds to a way the number could be wrong while still looking
plausible on a chart — which is the only failure mode that matters for a page whose
whole job is to publish these figures.
"""
from __future__ import annotations

from typing import Any, Dict, List

from agentsysperf.streams import summary as S


class _Store:
    """The two store methods :func:`ladder_rows` uses."""

    def __init__(self, runs: List[Dict[str, Any]],
                 measurements: Dict[str, List[Dict[str, Any]]]) -> None:
        self._runs = runs
        self._measurements = measurements

    def list_runs(self, *, limit: int = 50, **kw) -> List[Dict[str, Any]]:
        return self._runs[:limit]

    def query_measurements(self, run_id: str, layer: str = None) -> List[Dict[str, Any]]:
        rows = self._measurements.get(run_id, [])
        return [r for r in rows if layer is None or r["layer"] == layer]


def _run(run_id: str, *, slots: int, start: float = 0.0, end: float = 10.0,
         passed: int = 1, tasks: int = 1) -> Dict[str, Any]:
    return {
        "run_id": run_id, "start_time": start, "end_time": end,
        "passed_tasks": passed, "total_tasks": tasks, "model": "openai/proxy",
        "metadata": {"stream_scheduling": {
            "requested_slots": slots, "backend_cpus": 288, "backend": "sandbox",
            "mode": "unpinned",
            "backend_metadata": {"capacity_basis": {"unit": "logical_cpus"}},
        }},
    }


def _l1(span_id: str, cpu: float, rss_kb: int = 1024) -> Dict[str, Any]:
    return {"span_id": span_id, "layer": "l1",
            "payload": {"cpu_time_s": cpu, "rss_kb_peak": rss_kb}}


def _cgroup(node_id: str, cpu_s: float, *, at_open=None, at_close=None,
            quota_fill=50.0, throttled=0.0, duration=1.0) -> Dict[str, Any]:
    return {"span_id": f"t/{node_id}", "layer": "cgroup_cpu", "payload": {
        "node_id": node_id, "cpu_seconds": cpu_s, "duration_s": duration,
        "quota_fill_pct": quota_fill, "throttled_period_pct": throttled,
        "usage_usec_at_open": at_open, "usage_usec_at_close": at_close,
    }}


# ── which runs are a ladder ──────────────────────────────────────────────────

def test_a_stream_run_is_identified_by_its_metadata_not_its_name():
    """The run id is a caller's choice; `stream_scheduling` is the orchestrator's."""
    assert S.is_stream_run(_run("anything_n1_s0_x", slots=1))
    assert not S.is_stream_run({"run_id": "w0e_n8_s0_x", "metadata": {}})


def test_the_node_window_row_is_not_counted_as_a_task():
    """It is one extra `runs` row per rung and would inflate every per-task mean."""
    runs = [_run("w_n1_s0_a", slots=1),
            _run(f"w_n1{S.NODE_WINDOW_SUFFIX}", slots=1)]
    (ladder,) = S.discover_ladders(runs)
    assert ladder["tasks"] == 1


def test_ladders_are_ordered_by_rung_count_not_recency():
    """A consumer taking the first entry must get a curve, not whichever one-point
    run happened last — the `sweeps[0]` mistake the Dashboard KPI already made."""
    runs = [_run("one_n1_s0_a", slots=1, start=999.0),
            _run("many_n1_s0_a", slots=1, start=1.0),
            _run("many_n2_s0_a", slots=2, start=2.0),
            _run("many_n4_s0_a", slots=4, start=3.0)]
    assert [l["ladder"] for l in S.discover_ladders(runs)] == ["many", "one"]


def test_the_recorded_slot_count_beats_the_run_id():
    """The id is a naming convention; admission's number is what was granted."""
    run = _run("w_n4_s0_a", slots=8)
    (ladder,) = S.discover_ladders([run])
    assert ladder["rungs"] == [8]


# ── the arithmetic ───────────────────────────────────────────────────────────

def test_driver_cpu_uses_the_root_span_not_the_sum_of_nested_spans():
    """`l1` emits one row per nested span. Summing them counted the same CPU up to
    2.14x on a measured task, which is a dCost/dN curve made of double counting."""
    runs = [_run("w_n1_s0_a", slots=1, start=0.0, end=10.0)]
    store = _Store(runs, {"w_n1_s0_a": [
        _l1("t/a", 1.0), _l1("t/a/admit", 0.4), _l1("t/a/admit/provision", 0.3),
    ]})
    (row,) = S.ladder_rows(store, "w")
    assert row["driver_cpu_s_per_task"] == 1.0


def test_a_task_whose_spans_are_not_one_tree_is_skipped_not_guessed():
    """A wrong root silently halves or doubles the metric, so it is refused: the
    task contributes no driver CPU and the denominator drops with it."""
    runs = [_run("w_n1_s0_a", slots=1), _run("w_n1_s0_b", slots=1)]
    store = _Store(runs, {
        "w_n1_s0_a": [_l1("t/a", 2.0)],
        "w_n1_s0_b": [_l1("x/one", 1.0), _l1("y/two", 1.0)],
    })
    (row,) = S.ladder_rows(store, "w")
    assert row["driver_cpu_tasks"] == 1
    assert row["driver_cpu_s_per_task"] == 2.0


def test_the_rung_wall_clock_spans_the_whole_group():
    """No stored field holds it; it is max(end) - min(start) over the rung."""
    runs = [_run("w_n2_s0_a", slots=2, start=100.0, end=160.0),
            _run("w_n2_s1_b", slots=2, start=105.0, end=170.0)]
    (row,) = S.ladder_rows(_Store(runs, {}), "w")
    assert row["wall_s"] == 70.0
    assert row["tasks_per_hour"] == 2 / 70.0 * 3600.0


def test_a_rungs_throughput_counts_only_the_task_runs_that_executed():
    """A task run that ended in an execution error (a dead endpoint ends its trial after
    three failed calls, a second in) held a slot, but it is not throughput."""
    ran = _run("w_n2_s0_a", slots=2, start=0.0, end=60.0)
    errored = _run("w_n2_s1_b", slots=2, start=0.0, end=1.0, passed=0)
    errored["metadata"]["execution_failures"] = 1
    (row,) = S.ladder_rows(_Store([ran, errored], {}), "w")
    assert (row["tasks"], row["failed"], row["wall_s"]) == (2, 1, 60.0)
    assert row["tasks_per_hour"] == 60.0, "one executed task in 60 s, not two"


def _one_scored_one_errored():
    """N=2: task a ran 60 s (5 CPU-s harness, 20 in its container); task b ended in an
    execution error after 1 s, having spent 1 CPU-s in the harness and 2 in its pod."""
    ran = _run("w_n2_s0_a", slots=2, start=0.0, end=60.0)
    errored = _run("w_n2_s1_b", slots=2, start=0.0, end=1.0, passed=0)
    errored["metadata"]["execution_failures"] = 1
    return [ran, errored], {"w_n2_s0_a": [_l1("t/a", 5.0), _cgroup("admit", 20.0)],
                            "w_n2_s1_b": [_l1("t/b", 1.0), _cgroup("admit", 2.0)]}


def test_a_rungs_per_task_costs_divide_everything_spent_by_the_task_runs_that_executed():
    """Dividing by every task run let a cheap error halve the cost per task and double
    the tasks per core-hour. The errored run's CPU is still spent, so it stays in."""
    (row,) = S.ladder_rows(_Store(*_one_scored_one_errored()), "w")
    assert (row["tasks"], row["failed"], row["wall_s"]) == (2, 1, 60.0)
    assert row["container_cpu_s_per_task"] == 22.0        # (20 + 2) / 1, not / 2
    assert row["measured_core_s_per_task"] == 28.0        # (5 + 1 + 20 + 2) / 1
    assert row["granted_core_s_per_task"] == 120.0        # 2 slots x 60 s / 1
    assert row["tasks_per_core_hour"] == 3600.0 / 28.0
    # A ratio of the whole rung's spend to its grant: the divisor cancels.
    assert row["allocation_efficiency_pct"] == 100.0 * 28.0 / 120.0
    # The harness figure is the mean over the task runs with a root-span reading.
    assert (row["driver_cpu_s_per_task"], row["driver_cpu_tasks"]) == (3.0, 2)


def test_a_rung_in_which_no_task_run_executed_has_no_per_task_cost():
    """A cost per task of no task is not a zero, and a zero would read as free."""
    runs, measurements = _one_scored_one_errored()
    runs[0]["metadata"]["execution_failures"] = 1
    (row,) = S.ladder_rows(_Store(runs, measurements), "w")
    assert row["tasks_per_hour"] == 0.0
    for key in ("container_cpu_s_per_task", "measured_core_s_per_task",
                "granted_core_s_per_task", "tasks_per_core_hour"):
        assert row[key] is None, key
    assert row["allocation_efficiency_pct"] == 100.0 * 28.0 / 120.0


def test_allocation_efficiency_is_measured_over_granted():
    """One CPU per pod for the rung's whole wall clock is the grant; the measured
    part is the harness root span plus the container windows."""
    runs = [_run("w_n2_s0_a", slots=2, start=0.0, end=100.0),
            _run("w_n2_s1_b", slots=2, start=0.0, end=100.0)]
    store = _Store(runs, {
        "w_n2_s0_a": [_l1("t/a", 5.0), _cgroup("admit", 20.0)],
        "w_n2_s1_b": [_l1("t/b", 5.0), _cgroup("admit", 20.0)],
    })
    (row,) = S.ladder_rows(store, "w")
    assert row["granted_core_s_per_task"] == 100.0        # 2 slots x 100 s / 2 tasks
    assert row["measured_core_s_per_task"] == 25.0        # 5 harness + 20 container
    assert row["allocation_efficiency_pct"] == 25.0
    assert round(row["tasks_per_core_hour"]) == 144       # 3600 / 25


def test_agents_per_vcpu_carries_the_basis_it_was_divided_by():
    """A density with no basis is not comparable with anything, and the basis here
    is DECLARED LOGICAL CPUs — not the physical cores the density sweep uses."""
    (row,) = S.ladder_rows(_Store([_run("w_n8_s0_a", slots=8)], {}), "w")
    assert row["vcpu_basis"] == 288
    assert row["vcpu_basis_kind"] == "logical_cpus"
    assert row["agents_per_vcpu"] == 8 / 288


# ── coverage of the container ────────────────────────────────────────────────

def test_a_run_without_the_agent_window_is_reported_as_such():
    """The whole point of the coverage note: admit+commit is provisioning and
    scoring, and a reader must not take it for the workload."""
    runs = [_run("w_n1_s0_a", slots=1)]
    store = _Store(runs, {"w_n1_s0_a": [
        _cgroup("admit", 2.0), _cgroup("commit", 3.0)]})
    (row,) = S.ladder_rows(store, "w")
    assert row["agent_window_measured"] is False
    note = S.coverage_note([row])
    assert "`admit` + `commit` only" in note
    assert "unmeasured, not idle" in note
    # The guard in check_dashboard_pages.py greps warnings for "zero".
    assert "zero" not in note.lower()


def test_container_cpu_unattributed_between_windows_is_measured():
    """Contiguity is what makes three windows a task total. The gap here is real
    CPU nobody attributed; on a verified run it is the probe's own execs."""
    runs = [_run("w_n1_s0_a", slots=1)]
    store = _Store(runs, {"w_n1_s0_a": [
        _cgroup("admit", 2.0, at_open=None, at_close=2_000_000),
        _cgroup("agent", 1.0, at_open=2_010_000, at_close=3_010_000),
        _cgroup("commit", 3.0, at_open=3_020_000, at_close=6_020_000),
    ]})
    (row,) = S.ladder_rows(store, "w")
    assert row["agent_window_measured"] is True
    assert row["unattributed_container_usec"] == 20_000
    note = S.coverage_note([row])
    assert "20.0 ms of container CPU falls between the windows" in note
    assert "consistent with this layer's own two execs" in note


def test_a_gap_too_big_to_be_probe_overhead_is_called_out_instead():
    """The note must not be self-certifying. A missing window would otherwise
    arrive wearing the same reassurance as 10 ms of exec overhead."""
    runs = [_run("w_n1_s0_a", slots=1)]
    store = _Store(runs, {"w_n1_s0_a": [
        # 0.1 CPU-s measured across the windows, with 0.5 CPU-s falling between
        # them — the shape of a window nobody opened.
        _cgroup("admit", 0.05, at_open=None, at_close=50_000),
        _cgroup("agent", 0.05, at_open=550_000, at_close=600_000),
    ]})
    (row,) = S.ladder_rows(store, "w")
    note = S.coverage_note([row])
    assert "too much to be the probe's own execs" in note
    assert "do not add up to the task" in note


def test_a_ladder_without_the_cumulative_fields_says_it_cannot_check():
    """Absent is not contiguous. Runs predating the fields must not be reported as
    verified."""
    runs = [_run("w_n1_s0_a", slots=1)]
    store = _Store(runs, {"w_n1_s0_a": [
        _cgroup("admit", 2.0), _cgroup("agent", 1.0), _cgroup("commit", 3.0)]})
    (row,) = S.ladder_rows(store, "w")
    assert row["unattributed_container_usec"] is None
    assert "cannot be checked" in S.coverage_note([row])


# ── refusals ─────────────────────────────────────────────────────────────────

def test_efficiency_is_refused_when_the_rungs_ran_different_task_sets():
    """This is the guard that caught `--stream-multiple 2.0`: the N=6 rung ran 22
    tasks against N=1's 11, and the extra work read as scaling."""
    rows = [{"tasks": 11}, {"tasks": 22}]
    message = S.efficiency_refusal(rows)
    assert "REFUSED" in message and "[11, 22]" in message


def test_one_rung_is_not_a_refusal():
    """A single point is a legitimate run, not a defect, and must not be styled as
    one."""
    assert "REFUSED" not in S.efficiency_refusal([{"tasks": 11}])


def test_matching_task_sets_produce_no_refusal():
    assert S.efficiency_refusal([{"tasks": 11}, {"tasks": 11}]) is None


# ── ladders without _n<N>, and the node window ───────────────────────────────

def test_a_run_id_without_a_rung_is_still_a_ladder():
    """A bare --run-id (the ft8 Job's) or the minted task_sized_streams_<ts> has no
    _n<N>; its rows were dropped and the run was invisible on the Streams page."""
    runs = [_run("ft8-streams-sandbox_s0_fix-git", slots=2),
            _run("ft8-streams-sandbox_s1_fix-git_r1", slots=2),
            _run("task_sized_streams_1759000000_s0_fix-git", slots=4)]
    ladders = {l["ladder"]: l for l in S.discover_ladders(runs)}
    assert ladders["ft8-streams-sandbox"]["rungs"] == [2]
    assert ladders["ft8-streams-sandbox"]["tasks"] == 2
    assert ladders["task_sized_streams_1759000000"]["rungs"] == [4]
    (row,) = S.ladder_rows(_Store(runs, {}), "ft8-streams-sandbox")
    assert row["rung"] == 2 and row["tasks"] == 2


def _sys(cpu_avg: float, logical: int = 288) -> Dict[str, Any]:
    return {"span_id": "node", "layer": "l1_system",
            "payload": {"cpu_avg": cpu_avg, "cpu_peak": cpu_avg, "logical_cpus": logical}}


def _power(w: float) -> Dict[str, Any]:
    return {"span_id": "node", "layer": "power", "payload": {"avg_power_w": w}}


def test_node_layers_prefer_the_rung_node_window_like_summarize_does():
    """With NODE_WINDOW=1 the node reading lives on <base>__nodewindow. The page
    read the task rows instead -- whichever worker won the lease -- while
    summarize.py read the window, so the two published different node CPU."""
    runs = [_run("w_n2_s0_a", slots=2), _run("w_n2_s1_a", slots=2),
            _run(f"w_n2{S.NODE_WINDOW_SUFFIX}", slots=2)]
    store = _Store(runs, {
        "w_n2_s0_a": [_sys(90.0), _power(900.0)],
        f"w_n2{S.NODE_WINDOW_SUFFIX}": [_sys(10.0)],
    })
    (row,) = S.ladder_rows(store, "w")
    assert row["tasks"] == 2
    assert row["node_cpu_pct"] == 10.0
    # Each layer falls back on its own: no power on the window, so the task's.
    assert row["power_w"] == 900.0
    assert row["node_source"] == {"l1_system": "window", "power": "tasks"}


def test_without_a_window_the_task_rows_still_read():
    runs = [_run("w_n1_s0_a", slots=1)]
    (row,) = S.ladder_rows(_Store(runs, {"w_n1_s0_a": [_sys(40.0)]}), "w")
    assert row["node_cpu_pct"] == 40.0
    assert row["node_source"] == {"l1_system": "tasks"}


# ── provisioning, phases, configuration ──────────────────────────────────────

class _PStore(_Store):
    """Adds ``query_provisions``, which only the SQLite store has."""

    def __init__(self, runs, measurements, provisions) -> None:
        super().__init__(runs, measurements)
        self._provisions = provisions

    def query_provisions(self, run_id: str) -> List[Dict[str, Any]]:
        return self._provisions.get(run_id, [])


def _prov(outcome: str = "ok", node: str = "worker1", image_ready_s: float = 2.0,
          runtime_ready_s: float = 3.0) -> Dict[str, Any]:
    return {"op": "provision", "outcome": outcome, "node": node,
            "backend": "k8s_sandbox", "mode": "image", "runtime": "containerd",
            "runtime_version": "1.7.24", "cpus_requested": 1.0,
            "memory_mb_requested": 2048, "ready_gate": "runtime answers exec",
            "stages": [
                {"name": "image_ready", "outcome": outcome,
                 "duration_us": int(image_ready_s * 1e6)},
                {"name": "runtime_ready", "outcome": "ok",
                 "duration_us": int(runtime_ready_s * 1e6)},
            ]}


def test_a_deadline_provision_is_counted_not_averaged_in():
    """Its image_ready is the 300 s timeout; averaged in, "7 pods were rejected"
    reads as "start-up got 40 s slower"."""
    summary = S._provisioning_summary([
        _prov(image_ready_s=2.0), _prov(image_ready_s=4.0),
        _prov("deadline", image_ready_s=300.0)])
    assert summary["ok"] == 2 and summary["deadline"] == 1
    assert summary["stages_s"]["image_ready"] == 3.0


def test_image_ready_is_split_by_the_node_the_pod_landed_on():
    summary = S._provisioning_summary([
        _prov(node="worker1", image_ready_s=2.0),
        _prov(node="worker2", image_ready_s=6.0),
        _prov(node="worker2", image_ready_s=8.0)])
    assert summary["image_ready_by_node_s"] == {"worker1": 2.0, "worker2": 7.0}
    assert summary["pods_by_node"] == {"worker1": 1, "worker2": 2}


def test_task_phases_need_every_phase_or_none():
    """A missing agent window would stack as a zero-second agent."""
    run = {"start_time": 0.0, "end_time": 20.0}
    assert S._task_phases(run, [_prov()], {"commit": 5.0}) is None
    phases = S._task_phases(run, [_prov()], {"agent": 4.0, "commit": 5.0})
    assert phases == {"provision": 5.0, "agent": 4.0, "commit": 5.0,
                      "other": 6.0, "wall": 20.0}


def test_other_is_floored_because_the_phases_use_different_clocks():
    run = {"start_time": 0.0, "end_time": 10.0}
    phases = S._task_phases(run, [_prov()], {"agent": 4.0, "commit": 5.0})
    assert phases["other"] == 0.0


def test_ladder_config_skips_a_platform_record_lscpu_timed_out_on():
    """A timed-out lscpu records the dataclass defaults (0 logical CPUs) as if
    detected; the config must take a record that was actually measured."""
    bad = _run("w_n8_s0_taska", slots=8)
    bad["metadata"]["platform"] = {"physical_cores": 96, "logical_cpus": 0}
    good = _run("w_n1_s0_taskb", slots=1)
    good["metadata"]["platform"] = {"physical_cores": 192, "logical_cpus": 384}
    store = _PStore([bad, good],
                    {"w_n8_s0_taska": [{"layer": "cgroup_cpu", "payload": {
                        "cpus_effective": "0-95,192-287", "quota_cores": 1.0}}]},
                    {"w_n8_s0_taska": [_prov(node="worker1")],
                     "w_n1_s0_taskb": [_prov(node="worker2")]})
    cfg = S.ladder_config(store, "w")
    assert cfg["driver"]["logical_cpus"] == 384
    assert cfg["tasks"] == ["taska", "taskb"]
    assert cfg["pods_by_node"] == {"worker1": 1, "worker2": 1}
    assert cfg["sandbox"]["visible_cpus"] == 192
    assert cfg["sandbox"]["cpus"] == 1.0


def test_task_names_drop_the_repeat_suffix():
    assert S._task_of({"run_id": "big1_n8_s3_fix-git_r2"}) == "fix-git"
    assert S._task_of({"run_id": "big1_n8_s3_fix-git"}) == "fix-git"


def test_cpuset_counting():
    assert S._count_cpus("0-95,192-287") == 192
    assert S._count_cpus("5") == 1


def test_task_quota_rows_group_by_task_across_rungs():
    runs = [_run("w_n1_s0_heavy", slots=1), _run("w_n8_s0_heavy", slots=8),
            _run("w_n8_s1_light", slots=8)]
    meas = {
        "w_n1_s0_heavy": [_cgroup("agent", 10.0, throttled=20.0)],
        "w_n8_s0_heavy": [_cgroup("agent", 12.0, throttled=30.0)],
        "w_n8_s1_light": [_cgroup("agent", 1.0)],
    }
    rows = S.task_quota_rows(_Store(runs, meas), "w")
    assert [r["task"] for r in rows] == ["heavy", "light"]
    assert rows[0]["runs"] == 2
    assert rows[0]["agent"]["cpu_s"] == 11.0
    assert rows[0]["agent"]["throttled_period_pct"] == 25.0
    assert rows[0]["commit"] is None


def test_span_phases_are_the_root_spans_children_on_any_backend():
    """Docker writes no provision row, so `phase_s` is empty there; the harness's
    own /admit, /agent, /commit spans are what a backend comparison can use."""
    def span(sid, s):
        return {"span_id": sid, "layer": "l1", "payload": {"duration_us": s * 1e6}}
    runs = [_run("d_n1_s0_a", slots=1), _run("d_n1_s0_b", slots=1)]
    for r in runs:
        r["metadata"]["stream_scheduling"]["backend"] = "docker"
    meas = {
        "d_n1_s0_a": [span("tb/a", 10), span("tb/a/admit", 1), span("tb/a/admit/provision", 0.5),
                      span("tb/a/agent", 4), span("tb/a/commit", 3),
                      span("tb/a/turn_0_cmd", 2)],
        "d_n1_s0_b": [span("tb/b", 10), span("tb/b/admit", 3), span("tb/b/agent", 6)],
    }
    (row,) = S.ladder_rows(_Store(runs, meas), "d")
    # commit is the mean over the ONE task that has it, not (3 + 0) / 2.
    assert row["span_phase_s"] == {"admit": 2.0, "agent": 5.0, "commit": 3.0}
    assert S.discover_ladders(runs)[0]["backend"] == "docker"


# ── per-role load from the role observers ────────────────────────────────────

class _StoreWithWindows(_Store):
    def __init__(self, runs, measurements, windows):
        super().__init__(runs, measurements)
        self._windows = windows

    def get_run(self, run_id):
        return self._windows.get(run_id)


def _role(cores, core_s, *, p95=None, mem=100.0, throttled=None):
    return {"cpu_cores_mean": cores, "cpu_core_s": core_s, "cpu_cores_p95": p95 or cores,
            "mem_mb_max": mem, "throttled_s": 0.0, "throttled_pct": throttled}


def test_role_load_adds_up_over_nodes_and_keeps_the_worst_nodes_peak():
    runs = [_run("w_n2_s0_a", slots=2, start=0.0, end=100.0),
            _run("w_n2_s1_b", slots=2, start=0.0, end=100.0)]
    windows = {"w_n2__nodewindow": {"metadata": {"role_load": {"errors": [], "nodes": {
        "worker1": {"roles": {"sandbox": _role(1.0, 50.0, p95=1.5, throttled=4.0)}},
        "worker2": {"roles": {"sandbox": _role(0.5, 25.0, p95=2.0, throttled=9.0),
                              "router": _role(0.2, 20.0, mem=300.0, throttled=0.0)}},
    }}}}}
    store = _StoreWithWindows(runs, {"w_n2_s0_a": [_cgroup("admit", 30.0)],
                                     "w_n2_s1_b": [_cgroup("admit", 30.0)]}, windows)
    (row,) = S.ladder_rows(store, "w")
    sandbox = row["role_load"]["roles"]["sandbox"]
    assert sandbox["cpu_cores_mean"] == 1.5 and sandbox["cpu_core_s"] == 75.0
    assert sandbox["cpu_cores_p95"] == 2.0 and sandbox["throttled_pct"] == 9.0
    assert sorted(sandbox["nodes"]) == ["worker1", "worker2"]
    assert row["role_load"]["roles"]["router"]["throttled_pct"] == 0.0
    # 75 observer core-s against 60 in the tasks' measured windows.
    assert row["role_load_sandbox_vs_tasks"] == 75.0 / 60.0


def test_a_rung_no_observer_answered_for_has_no_role_load_not_zeros():
    runs = [_run("w_n1_s0_a", slots=1)]
    store = _StoreWithWindows(runs, {}, {"w_n1__nodewindow": {"metadata": {
        "role_load": {"nodes": {}, "errors": ["no observers"]}}}})
    (row,) = S.ladder_rows(store, "w")
    assert row["role_load"] is None and row["role_load_sandbox_vs_tasks"] is None


def test_ladder_config_carries_the_runs_provenance():
    run = _run("w_n4_s0_a", slots=4)
    run["metadata"]["provenance"] = {"source_ref": "v2.0.0rc1-5-g4567cdef",
                                     "profile": "example-cluster sha=f558b2fca8309250 commit=db7f3e0e"}
    cfg = S.ladder_config(_Store([run], {}), "w")
    assert cfg["provenance"]["source_ref"] == "v2.0.0rc1-5-g4567cdef"
    assert S.ladder_config(_Store([_run("v_n4_s0_a", slots=4)], {}), "v")["provenance"] is None


def test_pmu_per_node_is_kept_apart_and_refusals_are_named():
    runs = [_run("w_n2_s0_a", slots=2, start=0.0, end=100.0)]
    windows = {"w_n2__nodewindow": {"metadata": {"pmu": {
        "scope": "kubepods.slice",
        "nodes": {"worker1": {"ipc": 1.2, "cache_miss_pct": 30.0, "effective_ghz": 3.1},
                  "worker2": {"ipc": 0.9, "cache_miss_pct": 45.0, "effective_ghz": 2.9}},
        "errors": {"master1": "403: perf_event_paranoid=4 on this node"}}}}}
    store = _StoreWithWindows(runs, {"w_n2_s0_a": [_cgroup("admit", 30.0)]}, windows)
    (row,) = S.ladder_rows(store, "w")
    assert row["pmu"]["nodes"]["worker1"]["ipc"] == 1.2 and row["pmu"]["nodes"]["worker2"]["ipc"] == 0.9
    assert "master1" in row["pmu"]["errors"] and row["pmu"]["scope"] == "kubepods.slice"


def test_a_rung_nobody_counted_has_no_pmu_not_zeros():
    runs = [_run("w_n1_s0_a", slots=1)]
    store = _StoreWithWindows(runs, {"w_n1_s0_a": [_cgroup("admit", 30.0)]},
                              {"w_n1__nodewindow": {"metadata": {"role_load": None}}})
    (row,) = S.ladder_rows(store, "w")
    assert row["pmu"] is None


def test_unscored_tasks_are_counted_apart_from_failures():
    """A verdict nobody reached is not a failure: 1 passed, 1 failed, 1 unscored of 3."""
    runs = [_run("w_n2_s0_a", slots=2), _run("w_n2_s1_b", slots=2, passed=0),
            _run("w_n2_s0_c", slots=2, passed=0)]
    runs[2]["metadata"]["unscored_tasks"] = 1
    (row,) = S.ladder_rows(_Store(runs, {}), "w")
    assert (row["tasks"], row["passed"], row["unscored"]) == (3, 1, 1)
