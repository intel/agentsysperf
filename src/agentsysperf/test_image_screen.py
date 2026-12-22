#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The shipped image screen where a task's own image boots its Sandbox.

Under image provisioning the default task set drops what the screen did not pass, a
named task the screen failed is refused before any backend or Sandbox call, a task the
screen does not know runs with a warning, and AGENTSYSPERF_SANDBOX_SCREEN_OK lets a
rebuilt image through and is recorded. Every expectation is read from the shipped files,
so a re-screen or a new default set moves the tests with it.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentsysperf import image_screen, streams
from agentsysperf.cli import app
from agentsysperf.default_tasks import load_default_task_text

SCREEN = image_screen.load_screen().results
DEFAULT = load_default_task_text().strip().split(",")
NOT_OK = {t: SCREEN[t] for t in DEFAULT if SCREEN[t] != "OK"}
OK_TASK = next(t for t in DEFAULT if SCREEN[t] == "OK")


def _flat(text: str) -> str:
    """The output without rich's wrapping, which depends on the terminal width."""
    return " ".join(text.split())


@pytest.fixture
def cluster(monkeypatch):
    """The k8s-sandbox engine with no cluster: every call that would reach one is
    recorded, so a test can say none was made."""
    from agentsysperf.benchmarks.terminal_bench import sandbox_factory
    from agentsysperf.streams import backends

    calls: dict = {"pool": 0, "factory": 0, "runs": []}

    def pool(self):
        calls["pool"] += 1
        return "p"

    def factory(**kw):
        calls["factory"] += 1
        return lambda *a, **k: None

    def fake_run(cfg, task_names, **kwargs):
        calls["runs"].append((cfg, list(task_names), kwargs.get("slots")))
        return [{"task": t, "stream_id": 0, "passed": 1, "total": 1, "error": None}
                for t in task_names]

    for var in ("AGENTSYSPERF_ENGINE", "AGENTSYSPERF_STREAM_BACKEND", image_screen.SCREEN_OK_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "off")
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")
    monkeypatch.setattr(backends.SandboxStreamBackend, "pool", pool)
    monkeypatch.setattr(sandbox_factory, "make_sandbox_environment_factory", factory)
    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    return calls


def _streams(*argv: str):
    return CliRunner().invoke(app, ["run-streams", "--engine", "k8s-sandbox", *argv])


def test_the_default_task_set_still_holds_tasks_the_screen_did_not_pass():
    """Otherwise the tests below would pass without exercising anything."""
    assert NOT_OK and len(NOT_OK) < len(DEFAULT)
    assert set(DEFAULT) <= set(SCREEN)


def test_image_mode_runs_the_default_set_minus_every_task_the_screen_did_not_pass(cluster):
    result = _streams("--slots", "1")

    assert result.exit_code == 0, result.output
    ((cfg, names, _),) = cluster["runs"]
    assert names == [t for t in DEFAULT if t not in NOT_OK]
    out = _flat(result.output)
    assert f"dropped {len(NOT_OK)} task(s) from the default set" in out
    for task, screen in NOT_OK.items():
        assert f"{task} ({screen})" in out
    assert f"Running task-sized streams ({len(names)} tasks, 1 slots" in out
    assert cfg.task_selection == {
        "source": "default", "tasks": names,
        "image_screen": {"resource": "agentsysperf/data/tb2_screen.json",
                         "dataset": "terminal-bench/terminal-bench-2", "covers_dataset": True,
                         "dropped": NOT_OK, "unscreened": []}}


def test_a_ladder_drops_the_same_tasks_at_every_rung_and_says_so_at_each(cluster):
    result = _streams("--rungs", "1,2", "--run-id", "lad")

    assert result.exit_code == 0, result.output
    assert [(names, slots) for _, names, slots in cluster["runs"]] == [
        ([t for t in DEFAULT if t not in NOT_OK], n) for n in (1, 2)]
    assert all(cfg.task_selection["source"] == "default" for cfg, _, _ in cluster["runs"])
    assert _flat(result.output).count("from the default set") == 2


@pytest.mark.parametrize("screen", sorted({r for r in SCREEN.values() if r != "OK"}))
def test_a_named_task_the_screen_failed_is_refused_before_any_backend_call(cluster, screen):
    task = next(t for t, r in sorted(SCREEN.items()) if r == screen)

    result = _streams("--slots", "1", "--tasks", f"{OK_TASK},{task}")

    assert result.exit_code == 2, result.output
    out = _flat(result.output)
    assert f"{task}: {screen}" in out and OK_TASK not in out
    assert "scripts/screen_task_images.sh" in out and image_screen.SCREEN_OK_ENV in out
    assert (cluster["pool"], cluster["factory"], cluster["runs"]) == (0, 0, [])


def test_a_ladder_naming_a_task_the_screen_failed_runs_no_rung(cluster):
    task = next(iter(NOT_OK))

    result = _streams("--rungs", "1,8", "--tasks", task)

    assert result.exit_code == 2, result.output
    assert "== rung" not in result.output and _flat(result.output).count(f"{task}: ") == 1
    assert (cluster["pool"], cluster["factory"], cluster["runs"]) == (0, 0, [])


def test_a_named_task_with_its_org_prefix_is_screened_as_the_bare_name(cluster):
    """The loaders accept `terminal-bench/<task>` (the stored task id) as the task itself,
    so the screen must too, or a failed image is not refused and waits out --timeout."""
    task, screen = next(iter(NOT_OK.items()))

    result = _streams("--slots", "1", "--tasks", f"terminal-bench/{task}")

    assert result.exit_code == 2, result.output
    out = _flat(result.output)
    assert f"{task}: {screen}" in out and "unscreened" not in out
    assert (cluster["pool"], cluster["factory"], cluster["runs"]) == (0, 0, [])


def test_a_prefixed_task_the_screen_passed_runs_as_screened_and_keeps_its_spelling(cluster):
    result = _streams("--slots", "1", "--tasks", f"terminal-bench/{OK_TASK}")

    assert result.exit_code == 0, result.output
    ((cfg, names, _),) = cluster["runs"]
    assert names == [f"terminal-bench/{OK_TASK}"]
    assert "unscreened" not in result.output
    assert cfg.task_selection["image_screen"]["unscreened"] == []


@pytest.mark.parametrize("named,trusted", [("terminal-bench/{t}", "{t}"), ("{t}", "terminal-bench/{t}")])
def test_the_screen_ok_variable_matches_a_task_with_or_without_its_prefix(cluster, monkeypatch,
                                                                           named, trusted):
    rebuilt, shipped = next(iter(NOT_OK.items()))
    monkeypatch.setenv(image_screen.SCREEN_OK_ENV, trusted.format(t=rebuilt))

    result = _streams("--slots", "1", "--tasks", named.format(t=rebuilt))

    assert result.exit_code == 0, result.output
    ((cfg, names, _),) = cluster["runs"]
    assert names == [named.format(t=rebuilt)]
    assert cfg.task_selection["image_screen"]["operator_ok"]["tasks"] == {rebuilt: shipped}


def test_a_task_the_screen_does_not_know_runs_with_a_warning(cluster):
    result = _streams("--slots", "1", "--tasks", f"{OK_TASK},not-a-screened-task")

    assert result.exit_code == 0, result.output
    ((cfg, names, _),) = cluster["runs"]
    assert names == [OK_TASK, "not-a-screened-task"]
    assert "cannot speak for them, so they run unscreened: not-a-screened-task" in _flat(result.output)
    assert cfg.task_selection["image_screen"]["unscreened"] == ["not-a-screened-task"]


def test_the_screen_ok_variable_lets_a_rebuilt_image_run_and_the_run_records_it(cluster, monkeypatch):
    rebuilt, shipped = next(iter(NOT_OK.items()))
    monkeypatch.setenv(image_screen.SCREEN_OK_ENV, f" {rebuilt} ,{OK_TASK}")

    named = _streams("--slots", "1", "--tasks", rebuilt)
    default = _streams("--slots", "1")

    assert named.exit_code == 0 and default.exit_code == 0, named.output + default.output
    (cfg, names, _), (dcfg, dnames, _) = cluster["runs"]
    assert names == [rebuilt] and rebuilt in dnames
    assert set(dcfg.task_selection["image_screen"]["dropped"]) == set(NOT_OK) - {rebuilt}
    for c in (cfg, dcfg):
        assert c.task_selection["image_screen"]["operator_ok"] == {
            "env": image_screen.SCREEN_OK_ENV, "tasks": {rebuilt: shipped}}
    assert f"{image_screen.SCREEN_OK_ENV} runs task(s) the shipped image screen did not pass: " \
           f"{rebuilt} ({shipped})" in _flat(named.output)


def test_the_screen_ok_variable_is_not_recorded_when_it_changed_nothing(cluster, monkeypatch):
    monkeypatch.setenv(image_screen.SCREEN_OK_ENV, OK_TASK)
    assert _streams("--slots", "1", "--tasks", OK_TASK).exit_code == 0
    ((cfg, _, _),) = cluster["runs"]
    assert "operator_ok" not in cfg.task_selection["image_screen"]


@pytest.mark.parametrize("argv,env", [
    (["--engine", "docker"], {}),
    (["--engine", "k8s-sandbox"], {"AGENTSYSPERF_STREAM_PROVISION": "pool"}),
])
def test_without_image_provisioning_the_full_default_set_runs(cluster, monkeypatch, argv, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    result = CliRunner().invoke(app, ["run-streams", *argv, "--slots", "1"])
    named = CliRunner().invoke(app, ["run-streams", *argv, "--slots", "1", "--tasks",
                                     next(iter(NOT_OK))])

    assert result.exit_code == 0 and named.exit_code == 0, result.output + named.output
    (cfg, names, _), (_, named_names, _) = cluster["runs"]
    assert names == DEFAULT and named_names == [next(iter(NOT_OK))]
    assert cfg.task_selection == {"source": "default", "tasks": DEFAULT, "image_screen": None}
    assert "screen" not in result.output


@pytest.mark.parametrize("env, flag, refused", [("pool", "image", True), ("image", "pool", False)])
def test_the_provision_flag_not_the_variable_decides_whether_the_screen_applies(
        cluster, monkeypatch, env, flag, refused):
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", env)
    task = next(iter(NOT_OK))

    result = _streams("--slots", "1", "--tasks", task, "--sandbox-provision", flag)

    if refused:
        assert result.exit_code == 2, result.output
        assert f"{task}: {NOT_OK[task]}" in _flat(result.output)
        assert (cluster["pool"], cluster["factory"], cluster["runs"]) == (0, 0, [])
    else:
        assert result.exit_code == 0, result.output
        ((cfg, names, _),) = cluster["runs"]
        assert names == [task] and cfg.task_selection["image_screen"] is None


def test_another_dataset_is_not_screened_and_the_run_says_why(cluster):
    task = next(iter(NOT_OK))
    result = _streams("--slots", "1", "--tasks", task, "--dataset", "other/dataset")

    assert result.exit_code == 0, result.output
    assert cluster["runs"][0][1] == [task]
    out = _flat(result.output)
    assert "covers terminal-bench/terminal-bench-2, not other/dataset, so these tasks run unscreened" in out
    # The screen script assumes Terminal-Bench 2's image names, so it is not offered here.
    assert image_screen.SCREEN_SCRIPT not in out
    screen = cluster["runs"][0][0].task_selection["image_screen"]
    assert (screen["covers_dataset"], screen["unscreened"], screen["dropped"]) == (False, [task], {})


# ── agentsysperf run: auto (the default) and image boot from the task's image ─────────


def _run(monkeypatch, *argv: str):
    import agentsysperf.run_driver as rd
    from agentsysperf.benchmarks.terminal_bench import sandbox_factory

    seen: dict = {}
    monkeypatch.delenv(image_screen.SCREEN_OK_ENV, raising=False)
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "off")
    monkeypatch.setattr(sandbox_factory, "make_sandbox_environment_factory",
                        lambda **kw: (lambda *a, **k: None))

    def fake_run_benchmark(cfg):
        seen["cfg"] = cfg
        raise RuntimeError("stop")

    monkeypatch.setattr(rd, "run_benchmark", fake_run_benchmark)
    return CliRunner().invoke(app, ["run", "-b", "terminal-bench", *argv]), seen


@pytest.mark.parametrize("provision", [[], ["--sandbox-provision", "image"]])
def test_run_refuses_a_named_task_the_screen_failed(monkeypatch, provision):
    task, screen = next(iter(NOT_OK.items()))
    result, seen = _run(monkeypatch, "--engine", "k8s-sandbox", *provision, "--tasks", task)

    assert result.exit_code == 2, result.output
    assert f"{task}: {screen}" in _flat(result.output) and "cfg" not in seen


@pytest.mark.parametrize("provision", [[], ["--sandbox-provision", "image"]])
def test_run_refuses_a_task_the_screen_failed_named_with_its_org_prefix(monkeypatch, provision):
    task, screen = next(iter(NOT_OK.items()))
    result, seen = _run(monkeypatch, "--engine", "k8s-sandbox", *provision,
                        "--tasks", f"terminal-bench/{task}")

    assert result.exit_code == 2, result.output
    out = _flat(result.output)
    assert f"{task}: {screen}" in out and "unscreened" not in out and "cfg" not in seen


@pytest.mark.parametrize("argv", [["--engine", "k8s-sandbox", "--sandbox-provision", "pool"],
                                  ["--engine", "docker"]])
def test_run_does_not_screen_where_no_task_image_boots_a_sandbox(monkeypatch, argv):
    result, seen = _run(monkeypatch, *argv, "--tasks", next(iter(NOT_OK)))
    assert "cfg" in seen, result.output
    assert seen["cfg"].task_selection is None and seen["cfg"].image_screen is False


def test_run_records_the_screen_it_applied_to_named_tasks(monkeypatch):
    _, seen = _run(monkeypatch, "--engine", "k8s-sandbox", "--tasks", OK_TASK)
    assert seen["cfg"].task_selection["source"] == "--tasks"
    assert seen["cfg"].task_selection["image_screen"]["dropped"] == {}
    assert seen["cfg"].image_screen is False


def test_run_without_tasks_has_the_driver_trim_its_dataset_slice(monkeypatch):
    _, seen = _run(monkeypatch, "--engine", "k8s-sandbox", "-n", "5")
    assert seen["cfg"].image_screen is True and seen["cfg"].task_selection is None


def _specs(names):
    return [SimpleNamespace(id=f"terminal-bench/{n}") for n in names]


def test_a_dataset_slice_drops_the_tasks_the_screen_did_not_pass_and_records_them(caplog):
    from agentsysperf.run_driver import RunConfig, _screen_dataset_slice

    names = [OK_TASK, *NOT_OK]
    with caplog.at_level(logging.WARNING, logger="agentsysperf.run_driver"):
        specs, cfg = _screen_dataset_slice(RunConfig(benchmark="terminal-bench", image_screen=True),
                                           _specs(names))

    assert [s.id for s in specs] == [f"terminal-bench/{OK_TASK}"]
    assert cfg.task_selection["source"] == "dataset" and cfg.task_selection["tasks"] == [OK_TASK]
    assert cfg.task_selection["image_screen"]["dropped"] == NOT_OK
    assert f"dropped {len(NOT_OK)} task(s) from the selection" in caplog.text


def test_a_dataset_slice_the_screen_empties_is_refused():
    from agentsysperf.run_driver import RunConfig, _screen_dataset_slice

    with pytest.raises(ValueError, match="every task of the selection failed"):
        _screen_dataset_slice(RunConfig(benchmark="terminal-bench"), _specs(NOT_OK))


def test_run_benchmark_trims_the_slice_before_the_agent_or_any_environment(monkeypatch):
    import agentsysperf.run_driver as rd

    seen: dict = {}
    monkeypatch.setattr(rd, "_build_adapter_and_tasks",
                        lambda cfg: (None, _specs([OK_TASK, *NOT_OK])))

    def stop(cfg):
        seen["cfg"] = cfg
        raise RuntimeError("stop")

    monkeypatch.setattr(rd, "_build_invoker", stop)
    with pytest.raises(RuntimeError, match="stop"):
        rd.run_benchmark(rd.RunConfig(benchmark="terminal-bench", image_screen=True, num_tasks=5),
                         store=SimpleNamespace(get_run=lambda run_id: None))
    assert seen["cfg"].task_selection["tasks"] == [OK_TASK]


def test_the_run_metadata_carries_the_task_selection():
    from agentsysperf.run_driver import RunConfig, _run_metadata

    selection = {"source": "--tasks", "tasks": [OK_TASK], "image_screen": None}
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu", task_selection=selection), 0)[
        "task_selection"] == selection
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu"), 0)["task_selection"] is None


@pytest.mark.parametrize("command", ["run", "run-streams"])
def test_the_help_says_a_named_task_the_screen_failed_is_refused_with_exit_2(command):
    out = _flat(CliRunner().invoke(app, [command, "--help"], env={"COLUMNS": "200"}).output)
    assert "data/tb2_screen.json" in out and "refused with exit 2" in out
