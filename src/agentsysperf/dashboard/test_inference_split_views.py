#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for the wall-clock-split builders — pure, no Streamlit/DB.

Every case here exists because the naive version of the same query produced a
number that was wrong in a way a reader could not see: a filter that hid the
tasks where the agent never called the model, a nested-span sum that reversed the
ranking, a zero that read as a measurement.

Run: pytest src/agentsysperf/dashboard/test_inference_split_views.py -q
"""
from __future__ import annotations

from agentsysperf.dashboard.inference_split_views import (
    IMAGE_READY_TIMEOUT_DEFAULT_S,
    MIN_PLAUSIBLE_DEADLINE_S,
    NO_CALL_LABEL,
    PROVISION_CAP_SHARE,
    UNATTRIBUTED_STAGE_LABEL,
    absence_ledger,
    driver_cpu_figure,
    driver_cpu_rows,
    headline_share,
    provision_rows,
    provision_stage_figure,
    provisioning_figure,
    provisioning_summary,
    remote_call_ledger,
    subspan_rows,
    task_breakdown_rows,
    wall_split_figure,
)


def _verdicts():
    """Shaped like a 10-task live-model run: 3 task rows + phase pseudo-tasks."""
    def task(name, wall, inf_pct, exec_pct, orch_pct, calls):
        return {"task_id": f"terminal-bench/{name}", "analyzer_name": "breakdown",
                "evidence": {"task_duration_s": wall, "inference_pct": inf_pct,
                             "execution_pct": exec_pct, "orchestration_pct": orch_pct,
                             "inference_s": wall * inf_pct / 100,
                             "execution_s": wall * exec_pct / 100,
                             "orchestration_s": wall * orch_pct / 100,
                             "inference_calls": calls, "execution_calls": calls}}
    return [
        task("fix-git", 86.27, 86.4, 1.0, 12.5, 20),
        task("count-dataset-tokens", 125.25, 57.6, 33.2, 9.2, 15),
        # ran to the harness cap without ever calling the model
        task("crack-7z-hash", 301.92, 0.0, 0.0, 100.0, 0),
        # a phase pseudo-task: 100% orchestration BY CONSTRUCTION
        {"task_id": "terminal-bench/fix-git/admit/provision",
         "evidence": {"task_duration_s": 8.59, "inference_pct": 0.0,
                      "execution_pct": 0.0, "orchestration_pct": 100.0,
                      "inference_s": 0.0, "execution_s": 0.0,
                      "orchestration_s": 8.59, "inference_calls": 0,
                      "execution_calls": 0}},
        # all three shares absent — dropped and named, never a zero-height stack
        {"task_id": "terminal-bench/ghost",
         "evidence": {"task_duration_s": 5.0, "inference_pct": None,
                      "execution_pct": None, "orchestration_pct": None}},
    ]


def _l1():
    """Shaped like the 0903 run: a task row, depth-3 kinds, nested depth-4."""
    def row(sid, kind, cpu, dur=None, host="master1"):
        return {"span_id": sid, "layer": "l1", "task_id": sid,
                "payload": {"kind": kind, "cpu_time_s": cpu, "duration_us": dur,
                            "measured_host": host}}
    return [
        row("terminal-bench/fix-git", "terminal-bench", 2.42, 86266846),
        row("terminal-bench/fix-git/admit", "governance", 0.28),
        row("terminal-bench/fix-git/admit/provision", "governance", 0.26),  # nested
        row("terminal-bench/fix-git/admit/stage", "governance", 0.0),       # nested
        row("terminal-bench/fix-git/commit", "governance", 0.17),
        row("terminal-bench/fix-git/commit/stage", "governance", 0.02),     # nested
        row("terminal-bench/fix-git/turn_0_llm", "inference", 1.22),
        row("terminal-bench/fix-git/turn_0_cmd", "execution", 0.60),
        {"span_id": "terminal-bench/fix-git/turn_1_llm", "layer": "l3",
         "task_id": "x", "payload": {"ipc": 0.35}},  # wrong layer, must be ignored
    ]


def _spans():
    def call(task, dur_us, t_in, t_out, cost):
        return {"span_id": f"{task}/llm", "task_id": task, "span_kind": "llm_call",
                "duration_us": dur_us, "tokens_in": t_in, "tokens_out": t_out,
                "cost_usd": cost, "model_id": "bedrock/us.anthropic.claude-haiku-4-5",
                "error": None}
    return [
        call("terminal-bench/fix-git", 4022000, 4800, 170, 0.0121),
        call("terminal-bench/fix-git", 2740000, 5100, 150, 0.0130),
        call("terminal-bench/fix-git", 6722000, 5300, 210, 0.0140),
        {"span_id": "x", "task_id": "terminal-bench/fix-git", "span_kind": "tool_call",
         "duration_us": 30000},
    ]


# ── task filter ────────────────────────────────────────────────────────────

def test_phase_pseudo_tasks_are_excluded_by_depth_not_by_call_count():
    out = task_breakdown_rows(_verdicts())
    assert out["phase_rows"] == 1
    tasks = [r["task"] for r in out["rows"]]
    assert "fix-git" in tasks and "admit" not in " ".join(tasks)


def test_a_task_that_never_called_the_model_is_kept_and_labelled():
    out = task_breakdown_rows(_verdicts())
    zero = next(r for r in out["rows"] if r["task"] == "crack-7z-hash")
    assert zero["no_model_call"] is True
    assert zero["orchestration_pct"] == 100.0, "it is residual, not missing"


def test_dropping_zero_call_tasks_would_inflate_the_headline():
    rows = task_breakdown_rows(_verdicts())["rows"]
    with_all = headline_share(rows)["pct"]
    filtered = headline_share([r for r in rows if not r["no_model_call"]])["pct"]
    assert with_all < filtered - 20, (
        "this gap is why the filter is task depth, not inference_calls > 0")
    assert headline_share(rows)["n_no_call"] == 1


def test_headline_is_wall_weighted_and_carries_the_range():
    h = headline_share(task_breakdown_rows(_verdicts())["rows"])
    assert round(h["pct"], 1) == 28.6  # (74.54 + 72.14) of 513.44 s of wall
    assert (round(h["min_pct"], 1), round(h["max_pct"], 1)) == (0.0, 86.4)
    assert h["n_tasks"] == 3


def test_rows_with_no_shares_at_all_are_dropped_and_named():
    out = task_breakdown_rows(_verdicts())
    assert out["dropped_empty"] == ["terminal-bench/ghost"]
    assert all(r["task"] != "ghost" for r in out["rows"])


# ── figures ────────────────────────────────────────────────────────────────

def test_wall_split_never_draws_a_zero_height_trace():
    fig = wall_split_figure(task_breakdown_rows(_verdicts())["rows"])
    for tr in fig.data:
        assert any(v > 0 for v in tr.x), "a whole-zero series is a measurement claim"
    assert any(NO_CALL_LABEL in (a.text or "") for a in fig.layout.annotations)


def test_no_verdicts_titles_the_absence_and_plots_nothing():
    fig = wall_split_figure([])
    assert fig.data == () and "unavailable, not zero" in fig.layout.title.text


# ── driver CPU ─────────────────────────────────────────────────────────────

def test_nested_spans_are_excluded_so_the_ranking_does_not_reverse():
    cpu = driver_cpu_rows(_l1())
    gov = cpu["kinds"]["governance"]["cpu_s"]
    assert round(gov, 2) == 0.45, "admit + commit only; provision/stage are nested"
    assert round(cpu["double_counted_cpu_s"], 2) == 0.28
    assert gov < cpu["kinds"]["execution"]["cpu_s"], (
        "summing the nested rows gives 0.73 and reverses this against execution")


def test_the_task_row_is_the_denominator_not_a_kind():
    cpu = driver_cpu_rows(_l1())
    assert "terminal-bench" not in cpu["kinds"], "the task span is the total"
    assert cpu["task_cpu_s"] == 2.42
    assert round(100 * cpu["task_cpu_s"] / cpu["task_wall_s"], 1) == 2.8


def test_other_layers_are_ignored():
    assert driver_cpu_rows(_l1())["rows_total"] == 8  # the l3 row is not counted


def test_missing_measured_host_is_reported_not_pooled_silently():
    rows = _l1()
    for r in rows:
        r["payload"].pop("measured_host", None)
    cpu = driver_cpu_rows(rows)
    assert cpu["hosts"] == {} and cpu["rows_without_host"] == 8, (
        "with no host recorded the page must suppress its 'on master1' prose")


def test_all_zero_cpu_yields_an_unavailable_title_not_an_empty_chart():
    rows = [r for r in _l1() if r["layer"] == "l1"]
    for r in rows:
        r["payload"]["cpu_time_s"] = 0.0
    fig = driver_cpu_figure(driver_cpu_rows(rows))
    assert fig.data == () and "unavailable, not empty" in fig.layout.title.text


def test_a_kind_with_a_null_reading_is_counted_as_null_not_as_zero():
    rows = _l1()
    rows[6]["payload"]["cpu_time_s"] = None  # turn_0_llm
    cpu = driver_cpu_rows(rows)
    assert cpu["kinds"]["inference"]["null_cpu"] == 1
    assert cpu["kinds"]["inference"]["cpu_s"] == 0.0


# ── remote-call ledger ─────────────────────────────────────────────────────

def test_ledger_counts_only_llm_call_spans_and_reports_the_rtt_spread():
    led = remote_call_ledger(_spans())
    assert led["calls"] == 3, "tool_call spans are not model calls"
    row = led["rows"][0]
    assert (row["median RTT (s)"], row["min RTT (s)"], row["max RTT (s)"]) == (4.022, 2.74, 6.722)
    assert row["tokens in"] == 15200 and row["calls"] == 3
    assert "decode" not in str(row), "no tokens/s rate may appear in the ledger"


def test_absent_provider_usage_reads_as_absent_not_as_zero():
    spans = _spans()
    for s in spans:
        s["tokens_in"] = s["tokens_out"] = 0
    row = remote_call_ledger(spans)["rows"][0]
    assert row["tokens in"] == "provider usage fields absent"
    assert remote_call_ledger(spans)["all_tokens_zero"] is True


def test_zero_cost_with_nonzero_tokens_says_the_lookup_failed():
    spans = _spans()
    for s in spans:
        s["cost_usd"] = 0.0
    assert remote_call_ledger(spans)["rows"][0]["price-table USD"] == "price lookup failed"


def test_the_ledger_names_a_task_that_left_native_tool_calls():
    spans = _spans()
    assert remote_call_ledger(spans)["rows"][0]["ReACT fallback"] == "no"
    spans[1]["extra"] = {"turn": 1, "react_fallback": "after turn 1, 2 replies in a row named no action"}
    row = remote_call_ledger(spans)["rows"][0]
    assert row["ReACT fallback"] == "after turn 1, 2 replies in a row named no action"


def test_empty_span_list_yields_no_rows_not_a_zero_row():
    assert remote_call_ledger([])["rows"] == []


# ── absence ledger ─────────────────────────────────────────────────────────

def test_absence_ledger_names_power_teardown_and_the_unstored_mode():
    rows = absence_ledger(0, {"cpu_heavy": 336, None: 633})
    assert len(rows) == 10
    joined = " ".join(r["Not measured"] for r in rows)
    # Teardown and the provisioning mode are the two gaps the provisioning panel
    # creates by rendering: a lifecycle half, and numbers with no configuration.
    assert "Sandbox teardown" in joined
    assert "provisioning mode" in joined
    joined = " ".join(r["Consequence"] for r in rows)
    assert "perf-per-watt" in joined and "joules-per-token" in joined
    assert "never been assigned" in rows[0]["Consequence"]
    assert "cpu_heavy=336" in rows[0]["Consequence"]


def test_a_gpu_tier_span_flips_the_first_row_to_a_warning():
    rows = absence_ledger(4)
    assert rows[0]["Consequence"].startswith("⚠️ 4 span(s)")
    assert "framing needs revisiting" in rows[0]["Consequence"]


# ── sandbox provisioning ───────────────────────────────────────────────────

def _prov_verdicts():
    """Shaped like the same run on one worker node: healthy provisions plus one that
    ran to the image-mode deadline without the agent ever getting a turn."""
    out = []

    def task(name, wall, prov, admit, calls, adm_stage=0.01, com_stage=0.03):
        tid = f"terminal-bench/{name}"
        out.append({"task_id": tid, "evidence": {
            "task_duration_s": wall, "inference_pct": 50.0, "execution_pct": 10.0,
            "orchestration_pct": 40.0, "inference_s": wall / 2,
            "inference_calls": calls, "execution_calls": calls}})
        out.append({"task_id": f"{tid}/admit",
                    "evidence": {"task_duration_s": admit}})
        out.append({"task_id": f"{tid}/admit/provision",
                    "evidence": {"task_duration_s": prov}})
        out.append({"task_id": f"{tid}/admit/stage",
                    "evidence": {"task_duration_s": adm_stage}})
        out.append({"task_id": f"{tid}/commit/stage",
                    "evidence": {"task_duration_s": com_stage}})

    task("break-filter-js-from-html", 491.85, 5.05, 5.07, 30)
    task("cancel-async-tasks", 93.49, 6.97, 6.98, 6)
    task("git-multibranch", 193.0, 4.71, 4.83, 30)
    task("crack-7z-hash", 299.14, 299.03, 299.07, 0)
    return out


def test_no_provision_rows_refuses_instead_of_reporting_zero():
    summary = provisioning_summary(subspan_rows(_verdicts()[:3]))
    assert summary["status"] == "no_subspans"
    assert summary["healthy"] is None
    fig = provisioning_figure([])
    assert "unavailable, not zero" in fig.layout.title.text
    assert not fig.data


def test_a_task_without_a_provision_row_is_missing_coverage_not_a_fast_task():
    rows = subspan_rows(_prov_verdicts())
    summary = provisioning_summary(rows, tasks_total=10)
    assert summary["status"] == "partial_coverage"
    assert summary["n"] == 4 and summary["n_missing"] == 6
    # and full coverage does not warn
    assert provisioning_summary(rows, tasks_total=4)["status"] == "ok"


def test_a_timed_out_provision_is_excluded_from_the_distribution_not_averaged_in():
    rows = subspan_rows(_prov_verdicts())
    summary = provisioning_summary(rows)
    assert [r["task"] for r in summary["capped"]] == ["crack-7z-hash"]
    h = summary["healthy"]
    assert h["n"] == 3
    assert h["max_s"] == 6.97          # not 299.03
    assert h["median_s"] == 5.05
    # the mean of all four is 78.9 s, a number no provision took
    assert "mean_s" not in h


def test_the_healthy_swe_bench_style_share_is_not_flagged_as_capped():
    # 19.2% of task wall is the highest real share in the store; the cut is 50%
    rows = subspan_rows([
        {"task_id": "sympy__sympy-11618",
         "evidence": {"task_duration_s": 148.6, "inference_calls": 12}},
        {"task_id": "sympy__sympy-11618/admit/provision",
         "evidence": {"task_duration_s": 28.54}},
    ])
    assert rows[0]["provision_share_of_task"] < PROVISION_CAP_SHARE
    assert not rows[0]["capped"]
    assert not provisioning_summary(rows)["capped"]


def test_both_denominators_are_computed_and_do_not_share_a_value():
    row = next(r for r in subspan_rows(_prov_verdicts())
               if r["task"] == "cancel-async-tasks")
    assert row["provision_share_of_task"] == 6.97 / 93.49
    assert row["provision_share_of_admit"] == 6.97 / 6.98
    # admit is almost entirely provisioning; the task is not
    assert row["provision_share_of_admit"] > 0.99
    assert row["provision_share_of_task"] < 0.10


def test_the_two_staging_windows_stay_separate():
    summary = provisioning_summary(subspan_rows(_prov_verdicts()))
    assert summary["admit_stage_median_s"] == 0.01
    assert summary["commit_stage_median_s"] == 0.03


def test_a_deadline_hit_proves_image_mode_because_pool_never_waits_that_long():
    summary = provisioning_summary(subspan_rows(_prov_verdicts()))
    assert summary["image_mode_proven"]
    # without the timed-out task, mode is inference from magnitude only
    healthy_only = [v for v in _prov_verdicts()
                    if "crack-7z-hash" not in (v["task_id"] or "")]
    lean = provisioning_summary(subspan_rows(healthy_only))
    assert not lean["image_mode_proven"]
    # 4.71 s vs a measured 210 ms pool claim (POOL_CLAIM_REFERENCE_MS; it was
    # 84 ms until 0013's own rows measured the claim, and the ratio divides by it)
    assert lean["fastest_vs_pool_claim"] > 20


def test_the_timed_out_bar_is_drawn_and_marked_not_dropped():
    fig = provisioning_figure(subspan_rows(_prov_verdicts()))
    assert "crack-7z-hash" in list(fig.data[0].y)
    texts = list(fig.data[0].text)
    assert sum("TIMED OUT" in t for t in texts) == 1
    assert fig.data[0].x[0] == IMAGE_READY_TIMEOUT_DEFAULT_S - 0.97   # sorted desc


def test_both_benchmark_id_shapes_are_picked_up_in_one_call():
    # Terminal-Bench prefixes the benchmark, SWE-bench does not. A segment-count
    # filter keeps the first and silently drops the second.
    rows = subspan_rows([
        {"task_id": "terminal-bench/fix-git", "evidence": {"task_duration_s": 76.0}},
        {"task_id": "terminal-bench/fix-git/admit/provision",
         "evidence": {"task_duration_s": 6.74}},
        {"task_id": "sympy__sympy-11618", "evidence": {"task_duration_s": 148.6}},
        {"task_id": "sympy__sympy-11618/admit/provision",
         "evidence": {"task_duration_s": 28.54}},
    ])
    assert [r["task"] for r in rows] == ["sympy__sympy-11618", "fix-git"]


def test_a_fast_provision_on_a_trivial_task_is_not_called_a_timeout():
    """The nerdctl probes: a 0.18 s provision on a 0.3 s task is >50% of the task
    and is the FASTEST provisioning measured anywhere. The share test alone
    labelled it "TIMED OUT", which inverted the finding on the best backend."""
    rows = subspan_rows([
        {"task_id": "terminal-bench/fix-git",
         "evidence": {"task_duration_s": 0.30, "inference_calls": 0}},
        {"task_id": "terminal-bench/fix-git/admit/provision",
         "evidence": {"task_duration_s": 0.18}},
    ])
    assert rows[0]["provision_share_of_task"] > PROVISION_CAP_SHARE
    assert rows[0]["provision_s"] < MIN_PLAUSIBLE_DEADLINE_S
    assert not rows[0]["capped"]
    summary = provisioning_summary(rows)
    assert not summary["capped"]
    assert summary["healthy"]["median_s"] == 0.18
    assert "TIMED OUT" not in " ".join(provisioning_figure(rows).data[0].text)


# ── recorded provisioning (migration 0013) ─────────────────────────────────

def _store_row(**kw):
    """One `environment_provisions` row as `query_provisions` returns it.

    Defaults are shaped like a real image-mode row from an image-mode smoke run,
    including its four stages, so a test that overrides one field is still
    describing something that happened.
    """
    row = {
        "provision_id": 1, "run_id": "r", "task_id": "terminal-bench/fix-git",
        "op": "provision", "attempt": 1, "backend": "k8s_sandbox", "mode": "image",
        "warm_start": False, "runtime": "containerd", "runtime_version": "1.7.24",
        "runtime_binary": None, "outcome": "ok", "duration_us": 6_495_985,
        "timeout_kind": None, "timeout_s": None, "error_kind": None,
        "error_text": None, "ready_gate": "runtime answers exec", "node": "worker1",
        "image": "alexgshaw/fix-git:20251031", "cpus_requested": 1.0,
        "memory_mb_requested": 2048, "payload": {}, "seq": None,
        "stages": [
            {"name": "cr_create", "outcome": "ok", "duration_us": 15_925,
             "source": "driver_clock", "resolution_us": 1},
            {"name": "image_ready", "outcome": "ok", "duration_us": 2_182_297,
             "source": "driver_clock", "resolution_us": 1},
            {"name": "sdk_connect", "outcome": "ok", "duration_us": 2_360,
             "source": "driver_clock", "resolution_us": 1},
            {"name": "runtime_ready", "outcome": "ok", "duration_us": 4_131_562,
             "source": "driver_clock", "resolution_us": 1},
        ],
    }
    row.update(kw)
    return row


def _fix_git_verdicts(wall=71.28, admit=8.1):
    tid = "terminal-bench/fix-git"
    return [
        {"task_id": tid, "evidence": {"task_duration_s": wall, "inference_calls": 7}},
        {"task_id": f"{tid}/admit", "evidence": {"task_duration_s": admit}},
        {"task_id": f"{tid}/admit/stage", "evidence": {"task_duration_s": 0.04}},
        {"task_id": f"{tid}/commit/stage", "evidence": {"task_duration_s": 0.02}},
    ]


def test_a_recorded_row_names_the_mode_instead_of_inferring_it_from_magnitude():
    summary = provisioning_summary(provision_rows([_store_row()]))
    assert summary["mode_source"] == "recorded"
    assert summary["modes"] == ["image"] and summary["backends"] == ["k8s_sandbox"]
    assert summary["runtimes"] == ["containerd 1.7.24"] and summary["nodes"] == ["worker1"]
    # image mode is now known WITHOUT a 300 s deadline hit to infer it from
    assert summary["image_mode_proven"]
    assert not summary["capped"]


def test_the_summary_does_not_crash_on_a_row_that_has_no_at_default_timeout():
    """The fix-D crash: `provisioning_summary` read `r["at_default_timeout"]`
    unguarded, and a recorded row deliberately does not carry it."""
    rows = provision_rows([_store_row()])
    assert "at_default_timeout" not in rows[0]
    provisioning_summary(rows, tasks_total=1)          # must not raise


def _pool_row(**kw):
    return _store_row(mode="pool", warm_start=True, duration_us=210_327, image=None,
                      ready_gate="SDK reports sandbox ready", stages=[], **kw)


def test_a_warm_pool_claim_that_dominates_its_task_is_not_called_a_timeout():
    """The recorded counterpart of the nerdctl case. The real 0.21 s claim was 48.9%
    of its task — one point under the magnitude cap — so on a marginally shorter
    task the share test flags the FASTEST provisioning measured anywhere. `outcome`
    does not have a margin."""
    real = provision_rows([_pool_row()], [
        {"task_id": "terminal-bench/fix-git", "evidence": {"task_duration_s": 0.43}}])
    assert PROVISION_CAP_SHARE - 0.02 < real[0]["provision_share_of_task"] < PROVISION_CAP_SHARE
    rows = provision_rows([_pool_row()], [
        {"task_id": "terminal-bench/fix-git", "evidence": {"task_duration_s": 0.40}}])
    assert rows[0]["provision_share_of_task"] > PROVISION_CAP_SHARE
    assert not rows[0]["capped"]
    assert not provisioning_figure(rows).data[0].text[0].endswith("TIMED OUT")
    summary = provisioning_summary(rows)
    assert summary["warm_start_counts"] == {"warm": 1, "cold": 0, "unknown": 0}
    assert not summary["image_mode_proven"]


def test_an_unknown_warm_start_is_counted_apart_from_a_cold_one():
    """`None` is "the 1 s creationTimestamp quantisation cannot say", which is a
    different answer from "the controller built this pod for us"."""
    summary = provisioning_summary(provision_rows([
        _store_row(provision_id=1, task_id="a", mode="pool", warm_start=None),
        _store_row(provision_id=2, task_id="b", mode="pool", warm_start=False),
    ]))
    assert summary["warm_start_counts"] == {"warm": 0, "cold": 1, "unknown": 1}


def test_a_deadline_row_names_which_timeout_fired():
    rows = provision_rows([_store_row(
        outcome="deadline", duration_us=299_031_000, timeout_kind="image_ready",
        timeout_s=300.0, stages=[])])
    assert rows[0]["capped"] and rows[0]["status_label"] == "TIMED OUT (image_ready 300s)"
    text = " ".join(provisioning_figure(rows).data[0].text)
    # naming the deadline is the point: "TIMED OUT" alone is what let the 299 s
    # rows be attributed to the wrong subsystem
    assert "TIMED OUT (image_ready 300s)" in text
    assert provisioning_summary(rows)["healthy"] is None


def test_a_failed_provision_is_named_as_a_failure_not_as_a_slow_one():
    rows = provision_rows([
        _store_row(provision_id=1, task_id="ok-task"),
        _store_row(provision_id=2, task_id="bad-task", outcome="failed",
                   duration_us=1_900_000, error_kind="SandboxNotFoundError",
                   error_text="deleted before becoming ready", stages=[]),
    ])
    bad = next(r for r in rows if r["task"] == "bad-task")
    assert bad["status_label"] == "FAILED: SandboxNotFoundError"
    summary = provisioning_summary(rows)
    # a 1.9 s failure is FAST, so a magnitude filter would have kept it in the
    # distribution and pulled the median down
    assert summary["healthy"]["n"] == 1
    assert [r["task"] for r in summary["capped"]] == ["bad-task"]
    assert summary["outcomes"] == {"failed": 1, "ok": 1}


def test_an_untimed_provision_is_not_a_zero_second_provision():
    rows = provision_rows([
        _store_row(provision_id=1, task_id="timed"),
        _store_row(provision_id=2, task_id="untimed", duration_us=None, stages=[]),
    ])
    assert rows[1]["task"] == "untimed" and rows[1]["provision_s"] is None
    summary = provisioning_summary(rows)
    assert summary["n"] == 2 and summary["n_untimed"] == 1
    assert summary["healthy"]["n"] == 2          # it did not fail
    assert summary["healthy"]["min_s"] == 6.495985   # but it is in no statistic
    # and it gets no bar, because no bar length means "not measured"
    assert list(provisioning_figure(rows).data[0].y) == ["timed"]


def test_every_untimed_row_refuses_the_figure_rather_than_drawing_zeros():
    fig = provisioning_figure(provision_rows([_store_row(duration_us=None)]))
    assert not fig.data and "not measured" in fig.layout.title.text


def test_the_verdicts_are_the_only_source_of_the_task_share():
    """`environment_provisions` holds no task wall clock. Without the breakdown
    verdicts those keys are absent, and absent must not render as 0%."""
    bare = provision_rows([_store_row()])[0]
    assert bare["wall_s"] is None and bare["provision_share_of_task"] is None
    assert bare["admit_stage_s"] is None and bare["commit_stage_s"] is None
    joined = provision_rows([_store_row()], _fix_git_verdicts())[0]
    assert joined["wall_s"] == 71.28
    assert round(joined["provision_share_of_task"], 4) == round(6.495985 / 71.28, 4)
    assert round(joined["provision_share_of_admit"], 4) == round(6.495985 / 8.1, 4)
    assert joined["admit_stage_s"] == 0.04 and joined["commit_stage_s"] == 0.02


def test_a_stage_the_backend_cannot_observe_has_no_segment():
    """The pool claim and `docker compose up` are each one opaque call. A zero-width
    segment would say they took no time; no segment says nobody looked."""
    fig = provision_stage_figure(provision_rows([_store_row(mode="pool", stages=[])]))
    assert not fig.data and "CANNOT OBSERVE" in fig.layout.title.text
    # mixed run: only the row that recorded stages is decomposed
    mixed = provision_rows([_store_row(provision_id=1, task_id="image-task"),
                            _store_row(provision_id=2, task_id="pool-task",
                                       mode="pool", stages=[])])
    fig = provision_stage_figure(mixed)
    assert list(fig.data[0].y) == ["image-task"]


def test_the_dominant_image_mode_stage_is_the_runtime_bootstrap_not_the_pull():
    """Measured on a lab cluster with the image already cached. The magnitude heuristic
    called the whole 6.5 s "image-mode creation", which implies a registry mirror
    is the fix; 64% of it is the in-pod pip install plus uvicorn start."""
    stages = provisioning_summary(provision_rows([_store_row()]))["stage_medians"]
    assert [s["name"] for s in stages] == [
        "cr_create", "image_ready", "sdk_connect", "runtime_ready"]
    by_name = {s["name"]: s for s in stages}
    assert by_name["runtime_ready"]["share_of_provision"] > 0.6
    assert by_name["runtime_ready"]["median_s"] > by_name["image_ready"]["median_s"]


def test_the_stage_residual_is_drawn_rather_than_folded_into_a_stage():
    fig = provision_stage_figure(provision_rows([_store_row()]))
    traces = {t.name: list(t.x) for t in fig.data}
    assert UNATTRIBUTED_STAGE_LABEL in traces
    accounted = sum(traces[n][0] for n in
                    ("cr_create", "image_ready", "sdk_connect", "runtime_ready"))
    assert round(accounted + traces[UNATTRIBUTED_STAGE_LABEL][0], 6) == 6.495985


def test_a_retried_provision_keeps_its_own_bar():
    rows = provision_rows([
        _store_row(provision_id=1, attempt=1, outcome="failed", duration_us=2_000_000,
                   error_kind="SandboxRequestError", stages=[]),
        _store_row(provision_id=2, attempt=2),
    ])
    assert sorted(r["task"] for r in rows) == ["fix-git", "fix-git (attempt 2)"]
    # collapsing them would average a failure into a success
    assert provisioning_summary(rows)["healthy"]["n"] == 1


def test_a_teardown_row_is_not_drawn_as_provisioning():
    """`op` is in the natural key so teardown can land later as data. It is a
    different lifecycle half and must not join the provisioning distribution."""
    rows = provision_rows([_store_row(), _store_row(provision_id=2, op="teardown",
                                                    duration_us=900_000, stages=[])])
    assert [r["provision_s"] for r in rows] == [6.495985]


def test_the_provisioning_caveat_narrows_only_for_a_run_that_recorded_it():
    before = absence_ledger(0)
    after = absence_ledger(0, provisioning_recorded=True)
    assert len(before) == len(after) == 10
    assert "provisioning mode" in " ".join(r["Not measured"] for r in before)
    joined = " ".join(r["Not measured"] for r in after)
    assert "provisioning mode" not in joined
    assert "image CONTENT" in joined
    # teardown stays absent in both: 0013 records no teardown row
    assert "Sandbox teardown" in " ".join(r["Not measured"] for r in after)
