#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`agentsysperf run` resolves benchmarks through entry points, and runs under
a profile only when the profile is checked and verified.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentsysperf import run_driver
from agentsysperf.cli import _parse_adapter_args, app
from agentsysperf.optimization_profiles import BaseProfile, TunedHostProfile
from agentsysperf.optimization_profiles.host_state import check_host_state, read_host_state
from agentsysperf.protocols import TaskResult, TaskSpec
from agentsysperf.run_driver import ProfileNotSatisfied, RunConfig, run_benchmark
from agentsysperf.storage.sqlite_store import SQLiteResultStore


class PluginAdapter:
    """A third-party adapter the run driver has never heard of."""

    name = "plugin_bench"
    uses_llm = False
    built_with: dict = {}

    def __init__(self, **kwargs):
        PluginAdapter.built_with = kwargs

    def list_tasks(self, *, include=None, exclude=None, limit=None):
        ids = ["plugin/a", "plugin/b", "plugin/c"]
        if include:
            ids = [i for i in ids if any(n in i for n in include)]
        for i in ids[:limit] if limit else ids:
            yield TaskSpec(id=i, instruction="x")

    def run_task(self, task, *, agent_invoker):
        scored = task.id != "plugin/c"
        return TaskResult(task_id=task.id, passed=scored, reward=float(scored),
                          extra={"scored": scored})

    def teardown(self):
        return None


@pytest.fixture
def plugin_installed(monkeypatch):
    ep = SimpleNamespace(name="plugin_bench", load=lambda: PluginAdapter)
    real = run_driver._benchmark_entry_points
    monkeypatch.setattr(run_driver, "_benchmark_entry_points",
                        lambda: {**real(), "plugin_bench": ep})


def test_plugin_benchmark_runs_end_to_end(tmp_path, plugin_installed):
    store = SQLiteResultStore(tmp_path)
    cfg = RunConfig(benchmark="plugin-bench", full=True, run_id="plug",
                    adapter_kwargs={"subset": "verified"})
    s = run_benchmark(cfg, store=store, stamp=1)
    assert PluginAdapter.built_with == {"subset": "verified"}
    assert (s.total, s.passed, s.unscored) == (3, 2, 1)
    run = store.get_run("plug")
    assert run["status"] == "complete"
    assert run["model"] is None, "uses_llm=False must not stamp a model"


def test_plugin_tasks_must_all_resolve(plugin_installed):
    with pytest.raises(ValueError, match="not found"):
        run_driver._build_adapter_and_tasks(
            RunConfig(benchmark="plugin_bench", tasks=["a", "zzz"]))


def test_unknown_benchmark_lists_installed():
    with pytest.raises(ValueError, match="installed: .*synthetic_cpu"):
        run_driver._load_benchmark_class("no_such_bench")


def test_builtin_names_still_resolve():
    assert run_driver._benchmark_key("terminal-bench") == "terminal_bench"
    assert run_driver._load_benchmark_class("swe-bench").__name__ == "SweBenchVerifiedAdapter"


def test_parse_adapter_args():
    assert _parse_adapter_args(["subset=verified", "workers=2", "evaluate=false"]) == {
        "subset": "verified", "workers": 2, "evaluate": False}
    with pytest.raises(ValueError):
        _parse_adapter_args(["novalue"])


# ── profiles ─────────────────────────────────────────────────────────────


def test_unprofiled_run_is_recorded_as_uncontrolled(tmp_path):
    store = SQLiteResultStore(tmp_path)
    run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="u"),
                  store=store, stamp=1)
    run = store.get_run("u")
    meta = run["metadata"] if isinstance(run["metadata"], dict) else json.loads(run["metadata"])
    assert run["optimization_profile"] is None
    assert meta["tuning_control"]["mode"] == "uncontrolled"
    assert "host_state" in meta["tuning_control"]


def test_base_profile_run_is_controlled(tmp_path):
    store = SQLiteResultStore(tmp_path)
    s = run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="b",
                                optimization_profile="base"), store=store, stamp=1)
    assert s.valid
    assert store.get_run("b")["optimization_profile"] == "base"


def test_host_state_mismatch_aborts_before_any_task(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agentsysperf.optimization_profiles.host_state.read_host_state",
        lambda: {"cpu_governor": "powersave", "thp_enabled": "madvise",
                 "numa_balancing": "1"},
    )
    called = []
    monkeypatch.setattr(run_driver, "_build_adapter_and_tasks",
                        lambda cfg: called.append(1))
    with pytest.raises(ProfileNotSatisfied, match="cpu_governor='powersave'"):
        run_benchmark(RunConfig(benchmark="synthetic_cpu", optimization_profile="tuned_host"),
                      store=SQLiteResultStore(tmp_path), stamp=1)
    assert not called, "an unsatisfiable profile must abort before building tasks"


def test_unverifiable_counters_abort(tmp_path, monkeypatch):
    class Prof(BaseProfile):
        SPEC = BaseProfile.SPEC.__class__(
            name="needs_counter", is_baseline=False, axes={},
            verify_counters={"made_up_ratio": 0.5})

    monkeypatch.setattr("agentsysperf.protocols.discover_optimization_profiles",
                        lambda: {"needs_counter": Prof()})
    with pytest.raises(ProfileNotSatisfied, match="no installed HardwareTelemetryPlugin"):
        run_benchmark(RunConfig(benchmark="synthetic_cpu", optimization_profile="needs_counter"),
                      store=SQLiteResultStore(tmp_path), stamp=1)


def test_not_engaged_profile_marks_run_invalid(tmp_path, monkeypatch):
    class Prof(BaseProfile):
        SPEC = BaseProfile.SPEC.__class__(
            name="claims", is_baseline=False, axes={},
            verify_counters={"widget_ratio": 0.5})

    class Tel:
        available_events = ("widget_ratio",)

        def read_counters(self, names, window_s=1.0):
            return SimpleNamespace(values={"widget_ratio": 0.0})

    monkeypatch.setattr("agentsysperf.protocols.discover_optimization_profiles",
                        lambda: {"claims": Prof()})
    monkeypatch.setattr("agentsysperf.protocols.discover_hardware_telemetry",
                        lambda: {"tel": Tel()})
    real_probe = run_driver._EngagementProbe
    monkeypatch.setattr(run_driver, "_EngagementProbe",
                        lambda *a, **k: real_probe(*a, warmup_s=0.0))
    store = SQLiteResultStore(tmp_path)
    s = run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="inv",
                                optimization_profile="claims"), store=store, stamp=1)
    assert not s.valid
    assert "did not verify as engaged" in s.invalid_reasons[0]
    assert store.get_run("inv")["status"] == "invalid"


def test_check_host_state_semantics():
    assert check_host_state({"hugepages_2m": ">=8"}, {"hugepages_2m": "16"}) == []
    assert check_host_state({"hugepages_2m": ">=8"}, {"hugepages_2m": "0"})
    assert "not exposed" in check_host_state({"smt_active": "0"}, {})[0]


def test_read_host_state_normalises_boost_and_thp():
    files = {
        "/sys/kernel/mm/transparent_hugepage/enabled": "always [madvise] never",
        "/sys/devices/system/cpu/intel_pstate/no_turbo": "1",
        "/c0": "performance", "/c1": "performance",
    }
    st = read_host_state(read=files.get, cpu_glob=lambda: ["/c0", "/c1"])
    assert st == {"thp_enabled": "madvise", "boost": "0", "cpu_governor": "performance"}


def test_profiles_are_vendor_tagged_and_portable_ones_exist():
    from agentsysperf.protocols import discover_optimization_profiles

    profs = discover_optimization_profiles()
    neutral = {n for n, p in profs.items() if getattr(p, "vendor", None) is None}
    assert {"base", "tuned_host"} <= neutral
    assert all(p.vendor == "intel" for n, p in profs.items() if "amx" in p.requires)
    assert BaseProfile.SPEC.axes["isa"] == "platform_default"
    assert TunedHostProfile.SPEC.requires == ()


def test_cli_invalid_run_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(run_driver, "run_benchmark", lambda cfg: run_driver.RunSummary(
        run_id="r", total=1, passed=1, records=0, db_path=str(tmp_path),
        valid=False, invalid_reasons=["profile 'x' did not verify"]))
    res = CliRunner().invoke(app, ["run", "-b", "synthetic_cpu", "-n", "1"])
    assert res.exit_code == 2
    assert "INVALID" in res.output
