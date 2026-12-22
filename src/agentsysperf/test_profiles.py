#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Measurement profiles, the PMU election, and the environment fingerprint.

These three exist for one purpose: making a cross-machine comparison *checkable*.
An unrecorded configuration difference between two runs is indistinguishable from
a hardware difference, which is fatal for a benchmark whose output is
"this CPU versus that one".

The load-bearing distinction pinned here is **enforced vs expressed**: a profile
*chooses* which PMU layer collects, and the code *guarantees* only one does. A
library meant to be cloned by other vendors cannot rely on its users configuring
it correctly.
"""

from __future__ import annotations

import pytest

from agentsysperf import profiles as P
from agentsysperf.protocols import MeasurementRecord, NullMeasurement
from agentsysperf.runner import PMU_OWNER_PRIORITY, RunContext, track_span


class _Pmu(NullMeasurement):
    """A PMU-programming probe that records whether it was started."""

    node_scoped = True
    pmu_exclusive = True

    def __init__(self, name: str) -> None:
        self.name = name
        self.layer = name
        self.started = False

    def start(self, *, run_id, output_dir) -> None:
        self.started = True

    def finalize_span(self, span_id):
        return (MeasurementRecord(span_id=span_id, layer=self.layer, payload={}),)


class _Task(NullMeasurement):
    name = "task_scoped"
    layer = "task_scoped"

    def __init__(self) -> None:
        self.started = False

    def start(self, *, run_id, output_dir) -> None:
        self.started = True

    def finalize_span(self, span_id):
        return (MeasurementRecord(span_id=span_id, layer=self.layer, payload={}),)


@pytest.fixture(autouse=True)
def _isolated_lease(tmp_path, monkeypatch):
    """Point the node lease at a scratch file.

    The real one is node-global; using it here would make these tests contend with
    any benchmark running on the box — which is the failure they exist to prevent.
    """
    from agentsysperf.measurements._node_lease import LOCK_PATH_ENV

    monkeypatch.setenv(LOCK_PATH_ENV, str(tmp_path / "lease"))


# ── The PMU election ────────────────────────────────────────────────────────

def test_exactly_one_pmu_layer_survives(tmp_path):
    a, b, c = _Pmu("l3_perf"), _Pmu("perfspect"), _Pmu("vendor_pmu")
    with RunContext(measurements=[b, c, a], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    layers = {r.layer for r in ctx.records}
    assert layers == {"l3_perf"}, "two PMU collectors time-slice the same counters"
    assert a.started is True
    assert b.started is False and c.started is False


def test_l3_perf_wins_because_it_is_the_portable_one(tmp_path):
    """perfspect computes Intel TMA formulas; a plugin PMU layer needs its vendor.

    A default that depends on one vendor's tooling cannot be the baseline of a
    cross-vendor benchmark, so the priority is about portability, not seniority.
    """
    assert PMU_OWNER_PRIORITY[0] == "l3_perf"
    for loser in ("perfspect", "vendor_pmu"):
        owner, other = _Pmu("l3_perf"), _Pmu(loser)
        with RunContext(measurements=[other, owner], output_dir=tmp_path) as ctx:
            with track_span(ctx, "t", kind="k", node_id="n"):
                pass
        assert {r.layer for r in ctx.records} == {"l3_perf"}


def test_the_election_is_order_independent(tmp_path):
    """Registration order must not decide which counters a run publishes."""
    for order in ([_Pmu("perfspect"), _Pmu("l3_perf")], [_Pmu("l3_perf"), _Pmu("perfspect")]):
        with RunContext(measurements=order, output_dir=tmp_path) as ctx:
            with track_span(ctx, "t", kind="k", node_id="n"):
                pass
        assert {r.layer for r in ctx.records} == {"l3_perf"}


def test_an_unknown_pmu_probe_does_not_outrank_the_portable_default(tmp_path):
    """A third-party PMU probe must not silently take the counters."""
    known, unknown = _Pmu("l3_perf"), _Pmu("vendor_x_pmu")
    with RunContext(measurements=[unknown, known], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert {r.layer for r in ctx.records} == {"l3_perf"}


def test_a_plugin_pmu_probe_ranks_after_both_builtin_layers(tmp_path):
    """EMON left core for the separate agentsysperf-emon plugin, whose probe is
    still named ``emon``. Installing it must not take the counters from either
    built-in layer: it ranks as unknown, after perfspect."""
    assert "emon" not in PMU_OWNER_PRIORITY
    plugin, perfspect = _Pmu("emon"), _Pmu("perfspect")
    with RunContext(measurements=[plugin, perfspect], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert {r.layer for r in ctx.records} == {"perfspect"}
    assert plugin.started is False


def test_two_unknown_pmu_probes_elect_deterministically(tmp_path):
    """Same configuration must elect the same owner on every run."""
    winners = set()
    for order in ([_Pmu("zzz_pmu"), _Pmu("aaa_pmu")], [_Pmu("aaa_pmu"), _Pmu("zzz_pmu")]):
        with RunContext(measurements=order, output_dir=tmp_path) as ctx:
            with track_span(ctx, "t", kind="k", node_id="n"):
                pass
        winners |= {r.layer for r in ctx.records}
    assert winners == {"aaa_pmu"}


def test_a_single_pmu_layer_is_untouched(tmp_path):
    solo, task = _Pmu("l3_perf"), _Task()
    with RunContext(measurements=[solo, task], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert {r.layer for r in ctx.records} == {"l3_perf", "task_scoped"}


def test_task_scoped_layers_are_never_touched_by_the_pmu_election(tmp_path):
    task = _Task()
    with RunContext(measurements=[_Pmu("l3_perf"), _Pmu("perfspect"), task],
                    output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert task.started is True
    assert "task_scoped" in {r.layer for r in ctx.records}


def test_the_loser_is_stamped_with_a_reason_not_left_blank(tmp_path):
    """A gap that reads as a broken profiler sends the reader to fix the wrong thing."""
    from agentsysperf.run_driver import _measurement_skip_reason

    loser = _Pmu("perfspect")
    with RunContext(measurements=[_Pmu("l3_perf"), loser], output_dir=tmp_path):
        pass
    reason = _measurement_skip_reason(loser)
    assert "owns the hardware counters" in reason
    assert "time-slice" in reason


# ── Profiles ────────────────────────────────────────────────────────────────

def test_the_baseline_profile_contains_no_vendor_specific_layer():
    """This is the profile a published cross-vendor number must come from."""
    base = P.resolve(P.BASELINE)
    assert base is not None and base.measurements is not None
    assert "l3_perf" in base.measurements
    assert "perfspect" not in base.measurements, "TMA is an Intel pipeline model"
    # cgroup CPU is the most portable number we have — kernel CFS accounting.
    assert "cgroup_cpu" in base.measurements


def test_the_baseline_profile_demands_replay():
    """Live-LLM variance (~15%) exceeds the hardware effect being measured."""
    assert P.resolve(P.BASELINE).llm == "replay"


def test_every_builtin_profile_names_at_most_one_pmu_layer():
    for name in P.available():
        prof = P.resolve(name)
        if prof.measurements is None:
            continue
        pmu = [m for m in prof.measurements if m in PMU_OWNER_PRIORITY]
        assert len(pmu) <= 1, f"profile {name!r} names {pmu}"


def test_a_profile_naming_two_pmu_layers_is_rejected(tmp_path, monkeypatch):
    cfg = tmp_path / "agentsysperf.toml"
    cfg.write_text(
        '[profile.bad]\nmeasurements = ["l3_perf", "perfspect"]\n'
    )
    monkeypatch.setenv(P.CONFIG_ENV, str(cfg))
    with pytest.raises(ValueError, match="names 2 PMU layers"):
        P.resolve("bad")


def test_a_user_file_can_add_and_override(tmp_path, monkeypatch):
    cfg = tmp_path / "agentsysperf.toml"
    cfg.write_text(
        '[profile.mine]\nmeasurements = ["l1_subspan"]\ndescription = "custom"\n'
        '[profile.baseline]\nmeasurements = ["l1_subspan", "l3_perf"]\n'
    )
    monkeypatch.setenv(P.CONFIG_ENV, str(cfg))
    assert P.resolve("mine").description == "custom"
    assert P.resolve(P.BASELINE).measurements == ("l1_subspan", "l3_perf")


def test_a_malformed_user_file_raises_rather_than_being_ignored(tmp_path, monkeypatch):
    """A silently-ignored config produces a run whose configuration is not what
    its author believes — the exact failure this module exists to prevent."""
    cfg = tmp_path / "agentsysperf.toml"
    cfg.write_text("[profile.bad]\nmeasurements = not-valid-toml\n")
    monkeypatch.setenv(P.CONFIG_ENV, str(cfg))
    with pytest.raises(Exception):
        P.available()


def test_no_profile_means_every_layer_not_a_silent_baseline():
    """Applying `baseline` by default would change what existing commands collect
    without saying so in the results."""
    assert P.resolve(None) is None
    discovered = {"a": object(), "b": object()}
    kept, missing = P.select(discovered, None)
    assert len(kept) == 2 and missing == []


def test_an_unknown_profile_name_is_refused():
    with pytest.raises(ValueError, match="unknown profile"):
        P.resolve("no-such-profile")


def test_a_requested_but_uninstalled_layer_is_reported_not_fatal():
    """"requested and absent" and "never requested" are different facts."""
    prof = P.Profile(name="x", measurements=("l1_subspan", "emon"))
    kept, missing = P.select({"l1_subspan": object()}, prof)
    assert len(kept) == 1
    assert missing == ["emon"]


def test_an_empty_measurement_list_is_not_the_same_as_none():
    kept, _ = P.select({"a": object()}, P.Profile(name="x", measurements=()))
    assert kept == []


def test_the_profile_metadata_shape_is_stored_with_the_run():
    md = P.resolve(P.BASELINE).as_metadata()
    assert md["name"] == "baseline"
    assert "l3_perf" in md["measurements"]
    assert md["llm"] == "replay"


# ── Profile requirements are enforced, not advisory ─────────────────────────

class _Cfg:
    def __init__(self, replay_mode="off"):
        self.replay_mode = replay_mode


def test_the_baseline_profile_refuses_a_live_llm():
    """Live-LLM variance (~15%) exceeds the hardware effect being measured, so a
    number taken that way is not comparable however carefully it is read."""
    unmet = P.unmet_requirements(P.resolve(P.BASELINE), _Cfg("off"))
    assert len(unmet) == 1
    assert "requires llm=replay" in unmet[0]
    assert "not comparable" in unmet[0]


def test_the_baseline_profile_accepts_replay():
    assert P.unmet_requirements(P.resolve(P.BASELINE), _Cfg("replay")) == []


def test_record_mode_is_not_replay():
    """--record talks to the real model; only --replay serves the fixture."""
    assert P.unmet_requirements(P.resolve(P.BASELINE), _Cfg("record")) != []


def test_a_profile_with_no_llm_requirement_never_blocks():
    for mode in ("off", "record", "replay"):
        assert P.unmet_requirements(P.resolve("density"), _Cfg(mode)) == []


def test_a_live_requiring_profile_refuses_replay():
    """Symmetric: replaying a fixture measures the fixture's latency, not a model's."""
    prof = P.Profile(name="x", llm="live")
    assert P.unmet_requirements(prof, _Cfg("replay")) != []
    assert P.unmet_requirements(prof, _Cfg("off")) == []


def test_no_profile_means_no_requirements():
    assert P.unmet_requirements(None, _Cfg("off")) == []


def test_the_run_refuses_before_doing_any_work(store):
    """Refusing is only cheap at the start; afterwards the compute is spent."""
    from agentsysperf.run_driver import RunConfig, run_benchmark

    cfg = RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="r",
                    profile=P.BASELINE)
    with pytest.raises(ValueError, match="requires llm=replay"):
        run_benchmark(cfg, store=store, stamp=1)
    # Nothing persisted: the refusal happened before the run row was written.
    assert store.get_run("r") is None


def test_the_override_runs_and_marks_the_row(store):
    """An exploratory number may be taken; it may never look comparable."""
    from agentsysperf.run_driver import RunConfig, run_benchmark

    cfg = RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="r2",
                    profile=P.BASELINE, allow_profile_mismatch=True)
    run_benchmark(cfg, store=store, stamp=1)
    md = store.get_run("r2")["metadata"]
    assert md["measurement_profile_satisfied"] is False
    assert any("requires llm=replay" in u for u in md["measurement_profile_unmet"])


def test_a_satisfied_run_records_that_too(store, store_factory):
    """True and None are different: None means no profile was requested."""
    from agentsysperf.run_driver import RunConfig, run_benchmark

    run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="r3",
                            profile="density"), store=store, stamp=1)
    md = store.get_run("r3")["metadata"]
    assert md["measurement_profile_satisfied"] is True
    assert md["measurement_profile_unmet"] is None

    store2 = store_factory()
    run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="r4"),
                  store=store2, stamp=1)
    assert store2.get_run("r4")["metadata"]["measurement_profile_satisfied"] is None


# ── Environment fingerprint ─────────────────────────────────────────────────

def test_the_fingerprint_records_what_a_skeptical_reader_asks_for():
    from agentsysperf.run_driver import _env_fingerprint

    env = _env_fingerprint()
    # Every one of these can change a measured number, and a comparison that
    # cannot prove they matched is not a comparison.
    for key in ("cpu_governor_all", "kernel_release", "cpuset_allowed"):
        assert key in env, f"{key} missing from the fingerprint"
    assert isinstance(env["cpu_governor_all"], dict)


def test_the_governor_is_read_across_every_policy_not_just_cpu0():
    """A partial switch looks identical to a clean one in a single-CPU check."""
    from agentsysperf.run_driver import _governor_histogram

    hist = _governor_histogram()
    if hist:                      # skipped on a host without cpufreq
        assert sum(hist.values()) > 1, "only one policy was read"


def test_turbo_is_recorded_with_the_path_it_came_from():
    """intel_pstate/no_turbo exists only on Intel; cpufreq/boost is the generic
    one. A benchmark that records turbo only on Intel leaves the field blank in
    exactly the comparison where it matters."""
    from agentsysperf.run_driver import _env_fingerprint

    env = _env_fingerprint()
    if "turbo_enabled" in env:
        assert env["turbo_source"] in (
            "intel_pstate/no_turbo", "cpufreq/boost",
        )


def test_the_cpuset_is_rendered_as_ranges():
    from agentsysperf.run_driver import _self_cpuset

    got = _self_cpuset()
    assert got is None or all(
        p.isdigit() or ("-" in p and all(x.isdigit() for x in p.split("-", 1)))
        for p in got.split(",")
    )


# ── Electing a PMU layer that can collect ───────────────────────────────────

class _UnablePmu(_Pmu):
    def pmu_available(self) -> bool:
        return False


class _BrokenCheckPmu(_Pmu):
    def pmu_available(self) -> bool:
        raise OSError("probe check crashed")


@pytest.mark.parametrize("unable_cls", [_UnablePmu, _BrokenCheckPmu])
def test_a_pmu_probe_that_cannot_collect_does_not_win(tmp_path, unable_cls):
    """On a host with no perf, l3_perf won by rank alone, stood down at start, and
    the election had already dropped perfspect: no PMU layer ran at all."""
    l3, perfspect = unable_cls("l3_perf"), _Pmu("perfspect")
    with RunContext(measurements=[l3, perfspect], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert {r.layer for r in ctx.records} == {"perfspect"}
    assert l3.started is False
    assert "cannot collect on this host" in l3._pmu_election_denied
    assert "perfspect owns the PMU" in l3._pmu_election_denied


def test_when_none_can_collect_the_ranking_still_decides(tmp_path):
    l3, perfspect = _UnablePmu("l3_perf"), _UnablePmu("perfspect")
    with RunContext(measurements=[perfspect, l3], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert l3.started is True and perfspect.started is False


def test_l3_perf_reports_a_missing_perf_before_it_starts(monkeypatch):
    from agentsysperf.measurements.l3_perf import probe as l3_probe

    monkeypatch.setattr(l3_probe, "perf_available", lambda: False)
    assert l3_probe.L3PerfMeasurement(host="").pmu_available() is False
    monkeypatch.setattr(l3_probe, "perf_available", lambda: True)
    assert l3_probe.L3PerfMeasurement(host="").pmu_available() is True


def test_l3_perf_asks_a_remote_host_once_for_election_and_start(tmp_path, monkeypatch):
    from agentsysperf.measurements.l3_perf import probe as l3_probe

    calls = []
    probe = l3_probe.L3PerfMeasurement(host="worker1", target="system")
    monkeypatch.setattr(probe, "_check_remote_available", lambda: calls.append(1) or False)

    assert probe.pmu_available() is False
    probe.start(run_id="r", output_dir=tmp_path)
    assert calls == [1]
