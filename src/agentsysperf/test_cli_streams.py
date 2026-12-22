#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from agentsysperf import streams
from agentsysperf.cli import app


def test_run_streams_help_exposes_only_task_sized_controls():
    result = CliRunner().invoke(
        app,
        ["run-streams", "--help"],
        env={"COLUMNS": "200"},
    )
    assert result.exit_code == 0, result.output
    for option in (
        "--tasks",
        "--model",
        "--timeout",
        "--max-turns",
        "--run-id",
        "--output",
        "--replay",
        "--verbose",
        "--dataset",
        "--ref",
        "--launch-stagger",
    ):
        assert option in result.output
    assert "--slots" in result.output
    assert "--total-cores" in result.output
    assert "--pin-cores" in result.output
    assert "--max-slots" in result.output
    assert "--stream-multiple" in result.output
    assert "4096" in result.output
    assert "2.0" in result.output
    assert "3600" in result.output
    assert "1000000" in result.output
    assert "0.0" in result.output
    assert "[default: 1]" in result.output
    assert "clean_tasks_23.txt" in result.output
    assert "terminal-bench/terminal-bench-2" in result.output
    assert "openai/agentsysperf-proxy" in result.output
    assert "Compatibility alias for --slots" in result.output
    assert "required CPU budget when --pin-cores is selected" in result.output
    assert "--streams" not in result.output
    assert "--cores-per-stream" not in result.output
    assert "--pool" not in result.output
    assert "--benchmark" not in result.output
    assert "--num-tasks" not in result.output
    assert "--full" not in result.output
    assert "--record" not in result.output
    assert "--upstream" not in result.output


def test_run_streams_without_tasks_uses_the_default_task_file(monkeypatch):
    captured = {}

    def fake_run(_cfg, task_names, **_kwargs):
        captured["task_names"] = task_names
        return [
            {
                "task": task_names[0],
                "stream_id": 0,
                "passed": 1,
                "total": 1,
                "error": None,
            }
        ]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    result = CliRunner().invoke(app, ["run-streams", "--slots", "1"])

    assert result.exit_code == 0, result.output
    assert captured["task_names"] == [
        "cancel-async-tasks",
        "chess-best-move",
        "circuit-fibsqrt",
        "custom-memory-heap-crash",
        "distribution-search",
        "dna-insert",
        "extract-moves-from-video",
        "fix-git",
        "gcode-to-text",
        "git-leak-recovery",
        "headless-terminal",
        "install-windows-3-11",
        "overfull-hbox",
        "polyglot-rust-c",
        "pytorch-model-recovery",
        "regex-chess",
        "video-processing",
        "vulnerable-secret",
        "write-compressor",
    ]


def test_run_streams_rejects_conflicting_slot_options():
    result = CliRunner().invoke(
        app,
        [
            "run-streams",
            "--tasks",
            "example",
            "--slots",
            "2",
            "--total-cores",
            "2",
        ],
    )
    assert result.exit_code == 1
    assert "mutually exclusive" in result.output


def test_run_streams_rejects_slots_with_pin_cores():
    result = CliRunner().invoke(
        app,
        [
            "run-streams",
            "--tasks",
            "example",
            "--slots",
            "2",
            "--pin-cores",
        ],
    )
    assert result.exit_code == 1
    assert "cannot be combined" in result.output


def test_run_streams_rejects_pin_cores_without_cpu_budget():
    result = CliRunner().invoke(
        app,
        ["run-streams", "--tasks", "example", "--pin-cores"],
    )
    assert result.exit_code == 1
    assert "requires --total-cores" in result.output


def test_run_streams_announces_itself_and_its_workers_stay_silent(monkeypatch):
    """The start line says what is about to happen before the first image pull;
    the base cfg the workers copy carries progress=False, so a 2-slot run
    produces no per-task progress text from its workers."""
    captured = {}

    def fake_run(cfg, task_names, **kwargs):
        captured["cfg"] = cfg
        captured["slots"] = kwargs.get("slots")
        return [{"task": t, "stream_id": 0, "passed": 1, "total": 1, "error": None}
                for t in task_names]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    result = CliRunner().invoke(
        app, ["run-streams", "--tasks", "example,other", "--slots", "2"], env={"COLUMNS": "200"},
    )
    assert result.exit_code == 0, result.output
    assert "Running task-sized streams (2 tasks, 2 slots, engine=docker, mode=live)" in result.output
    assert "Docker build on first run is slowest" in result.output
    assert captured["slots"] == 2
    assert captured["cfg"].progress is False
    assert "[1/2]" not in result.output


def test_run_streams_all_passing_results_exit_zero(monkeypatch):
    monkeypatch.setattr(
        streams,
        "run_task_sized_streams",
        lambda *_args, **_kwargs: [
            {"task": "example", "stream_id": 0, "passed": 1, "total": 1, "error": None}
        ],
    )
    result = CliRunner().invoke(
        app,
        ["run-streams", "--tasks", "example", "--slots", "1"],
    )
    assert result.exit_code == 0, result.output
    assert "1/1 passed" in result.output


def test_run_streams_oracle_failure_is_non_fatal(monkeypatch):
    monkeypatch.setattr(
        streams,
        "run_task_sized_streams",
        lambda *_args, **_kwargs: [
            {
                "task": "example",
                "stream_id": 0,
                "passed": 0,
                "total": 1,
                "oracle_failures": 1,
                "error": None,
            }
        ],
    )
    result = CliRunner().invoke(
        app,
        ["run-streams", "--tasks", "example", "--slots", "1"],
    )
    assert result.exit_code == 0, result.output
    assert "example: 0/1 oracle checks passed" in result.output


def test_run_streams_task_execution_failure_exits_one(monkeypatch):
    monkeypatch.setattr(
        streams,
        "run_task_sized_streams",
        lambda *_args, **_kwargs: [
            {
                "task": "example",
                "stream_id": 0,
                "passed": 0,
                "total": 1,
                "execution_failures": 1,
                "error": None,
            }
        ],
    )
    result = CliRunner().invoke(
        app,
        ["run-streams", "--tasks", "example", "--slots", "1"],
    )
    assert result.exit_code == 1
    assert "example: 1 task execution failure(s)" in result.output


def test_run_streams_explicit_error_exits_one(monkeypatch):
    monkeypatch.setattr(
        streams,
        "run_task_sized_streams",
        lambda *_args, **_kwargs: [
            {
                "task": "example",
                "stream_id": 0,
                "passed": 1,
                "total": 1,
                "error": "task failed",
            }
        ],
    )
    result = CliRunner().invoke(
        app,
        ["run-streams", "--tasks", "example", "--slots", "1"],
    )
    assert result.exit_code == 1
    assert "example: task failed" in result.output


def _stub_sandbox_path(monkeypatch, captured):
    """Sandbox stream backend with no cluster: pool lookup and factory stubbed."""
    from agentsysperf.benchmarks.terminal_bench import sandbox_factory
    from agentsysperf.streams import backends

    monkeypatch.setenv("AGENTSYSPERF_STREAM_BACKEND", "sandbox")
    monkeypatch.setattr(backends.SandboxStreamBackend, "pool", lambda self: "p")
    monkeypatch.setattr(
        sandbox_factory, "make_sandbox_environment_factory",
        lambda **kw: captured.setdefault("factory", kw) and (lambda *a, **k: None))

    def fake_run(cfg, task_names, **_kwargs):
        captured["cfg"] = cfg
        return [{"task": task_names[0], "stream_id": 0, "passed": 1, "total": 1,
                 "error": None}]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)


def test_the_sandbox_backend_refuses_to_guess_the_provisioning_mode(monkeypatch):
    """It used to default to `pool`, where no Terminal-Bench task can execute (the
    pool image has no bash): an unset variable produced a run that measured
    nothing and still looked like one."""
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)
    monkeypatch.delenv("AGENTSYSPERF_STREAM_PROVISION", raising=False)

    result = CliRunner().invoke(app, ["run-streams", "--tasks", "fix-git", "--slots", "1"])

    assert result.exit_code == 2, result.output
    assert "AGENTSYSPERF_STREAM_PROVISION" in result.output
    assert "cfg" not in captured, "the run started anyway"


def test_without_run_id_the_run_group_label_is_the_base_id(monkeypatch):
    """The final sweep selects on the run-group label with the base id; minted
    after the factory, the label was empty and the sweep matched nothing."""
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")

    result = CliRunner().invoke(app, ["run-streams", "--tasks", "fix-git", "--slots", "1"])

    assert result.exit_code == 0, result.output
    group = captured["factory"]["run_group"]
    assert group.startswith("task_sized_streams_")
    assert captured["cfg"].run_id == group


def _fake_ladder(monkeypatch, *, fail_at=()):
    seen = []

    def fake_run(cfg, task_names, *, slots, **_kwargs):
        seen.append((cfg.run_id, slots))
        return [{"task": task_names[0], "stream_id": 0, "passed": 1, "total": 1,
                 "error": "boom" if slots in fail_at else None}]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    return seen


def test_rungs_run_in_order_under_one_ladder_base(monkeypatch):
    seen = _fake_ladder(monkeypatch)
    result = CliRunner().invoke(
        app, ["run-streams", "--tasks", "example", "--rungs", "1,8,16", "--run-id", "lad"])
    assert result.exit_code == 0, result.output
    assert seen == [("lad_n1", 1), ("lad_n8", 8), ("lad_n16", 16)]
    # the ladder key the dashboard groups on is everything before _n<N>
    from agentsysperf.streams.summary import _ladder_key
    assert {_ladder_key(run_id) for run_id, _ in seen} == {"lad"}


def test_a_failed_rung_does_not_stop_the_ladder_but_fails_it(monkeypatch):
    seen = _fake_ladder(monkeypatch, fail_at={8})
    result = CliRunner().invoke(
        app, ["run-streams", "--tasks", "example", "--rungs", "1,8,16", "--run-id", "lad"])
    assert result.exit_code == 1, result.output
    assert [n for _, n in seen] == [1, 8, 16]
    assert "rung(s) [8] failed" in result.output


@pytest.mark.parametrize("raised, code, line", [
    (lambda L: L.Busy("other_1", None), 75, "Refused: another experiment is running: other_1"),
    (lambda L: L.Contended("lease kept changing"), 1, "run-streams failed: lease kept changing"),
], ids=["busy", "contended"])
def test_a_ladder_the_lease_does_not_admit_runs_no_rung_and_says_why_in_a_line(
        monkeypatch, raised, code, line):
    """The ladder caught only Busy, so a Contended from the Lease (a write that conflicted
    16 times in a row) escaped as a traceback, where a single run-streams prints a line."""
    from agentsysperf.launch import lease

    seen = _fake_ladder(monkeypatch)
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "on")
    monkeypatch.setattr(lease, "_api", lambda: object())

    def acquire(*_args, **_kwargs):
        raise raised(lease)

    monkeypatch.setattr(lease, "acquire", acquire)
    result = CliRunner().invoke(
        app, ["run-streams", "--tasks", "example", "--rungs", "1,8", "--run-id", "lad"])
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == code, result.output
    assert seen == [] and line in result.output


def test_rungs_replace_slots(monkeypatch):
    _fake_ladder(monkeypatch)
    result = CliRunner().invoke(
        app, ["run-streams", "--tasks", "example", "--rungs", "1,2", "--slots", "1"])
    assert result.exit_code == 1
    assert "--rungs replaces" in result.output


def test_sigterm_becomes_an_exception_the_cleanup_can_run_under():
    import os
    import signal

    import pytest

    from agentsysperf.cli import _install_sigterm, _Terminated

    previous = signal.getsignal(signal.SIGTERM)
    try:
        _install_sigterm()
        with pytest.raises(_Terminated):
            os.kill(os.getpid(), signal.SIGTERM)
        # one shot: a second SIGTERM must not interrupt the cleanup itself
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_a_terminated_run_streams_exits_143(monkeypatch):
    from agentsysperf.cli import _Terminated

    def fake_run(*_args, **_kwargs):
        raise _Terminated()

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    monkeypatch.setattr("agentsysperf.cli._install_sigterm", lambda: None)
    result = CliRunner().invoke(app, ["run-streams", "--tasks", "example", "--slots", "1"])
    assert result.exit_code == 143, result.output


# ── engines: one name for both halves, refused before anything starts ────────


def test_one_engine_hands_the_orchestrator_both_halves(monkeypatch):
    """The stream backend is passed in, not re-read from the env by the orchestrator."""
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)
    monkeypatch.delenv("AGENTSYSPERF_STREAM_BACKEND", raising=False)
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")

    def fake_run(cfg, task_names, **kwargs):
        captured["cfg"], captured["backend"] = cfg, kwargs.get("backend")
        return [{"task": task_names[0], "stream_id": 0, "passed": 1, "total": 1, "error": None}]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    result = CliRunner().invoke(app, ["run-streams", "--engine", "k8s-sandbox", "--tasks", "fix-git",
                                      "--slots", "1"])
    assert result.exit_code == 0, result.output
    assert captured["backend"].name == "sandbox" and captured["backend"]._provision == "image"
    assert "environment_factory" in captured["cfg"].adapter_kwargs
    assert captured["cfg"].engine == {"schema": "engine/v1", "name": "k8s-sandbox", "selected_by": "--engine"}
    assert captured["factory"]["router_token"] == ""      # read per worker, not pickled


def test_the_pre_2_0_stream_variable_still_selects_the_pair_silently(monkeypatch):
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)              # AGENTSYSPERF_STREAM_BACKEND=sandbox
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")
    result = CliRunner().invoke(app, ["run-streams", "--tasks", "fix-git", "--slots", "1"])
    assert result.exit_code == 0, result.output
    assert "eprecat" not in result.output
    assert captured["cfg"].engine["selected_by"] == "AGENTSYSPERF_STREAM_BACKEND"


def test_an_unknown_engine_stops_run_streams_before_anything_starts(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(streams, "run_task_sized_streams", lambda *a, **k: captured.setdefault("ran", 1))
    monkeypatch.setenv("AGENTSYSPERF_STREAM_BACKEND", "actor")
    result = CliRunner().invoke(app, ["run-streams", "--tasks", "fix-git", "--slots", "1"])
    assert result.exit_code == 2, result.output
    assert "unknown AGENTSYSPERF_STREAM_BACKEND='actor'" in result.output and "ran" not in captured


def test_a_ladder_with_an_unknown_engine_runs_no_rung(monkeypatch):
    seen = _fake_ladder(monkeypatch)
    result = CliRunner().invoke(app, ["run-streams", "--engine", "kata", "--tasks", "x", "--rungs", "1,8"])
    assert result.exit_code == 2, result.output
    assert seen == [] and result.output.count("unknown --engine") == 1


def test_a_ladder_whose_engine_is_misconfigured_stops_at_the_first_rung(monkeypatch):
    seen = _fake_ladder(monkeypatch)
    monkeypatch.delenv("AGENTSYSPERF_STREAM_PROVISION", raising=False)
    result = CliRunner().invoke(app, ["run-streams", "--engine", "k8s-sandbox", "--tasks", "x",
                                      "--rungs", "1,8"])
    assert result.exit_code == 2, result.output
    assert seen == [] and result.output.count("AGENTSYSPERF_STREAM_PROVISION set to") == 1


# ── run-streams --sandbox-provision: the flag run has, over the variable ───────────


@pytest.mark.parametrize("env, flag, want", [
    (None, "image", "image"),
    (None, "pool", "pool"),
    ("pool", "image", "image"),
    ("image", "pool", "pool"),
    ("image", None, "image"),                # no flag: the variable, as before
])
def test_the_provision_flag_beats_the_variable_for_the_pods_and_the_screen(
        monkeypatch, env, flag, want):
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)

    def fake_run(cfg, task_names, **kwargs):
        captured["cfg"], captured["backend"] = cfg, kwargs.get("backend")
        return [{"task": task_names[0], "stream_id": 0, "passed": 1, "total": 1, "error": None}]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    if env is None:
        monkeypatch.delenv("AGENTSYSPERF_STREAM_PROVISION", raising=False)
    else:
        monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", env)
    result = CliRunner().invoke(app, ["run-streams", "--engine", "k8s-sandbox", "--tasks", "fix-git",
                                      "--slots", "1",
                                      *(["--sandbox-provision", flag] if flag else [])])

    assert result.exit_code == 0, result.output
    # The task pods, the backend's gates and the banner all use the resolved mode...
    assert captured["factory"]["provision"] == want and captured["backend"]._provision == want
    assert f"provision={want}" in result.output
    # ...and so does the image screen: it applies under image provisioning only.
    screened = captured["cfg"].task_selection["image_screen"]
    assert (screened is not None) == (want == "image"), captured["cfg"].task_selection


@pytest.mark.parametrize("argv, match", [
    (["--engine", "k8s-sandbox", "--sandbox-provision", "auto"],
     "needs --sandbox-provision or AGENTSYSPERF_STREAM_PROVISION set to `image` or `pool` "
     "(got 'auto')"),
    (["--engine", "k8s-sandbox", "--sandbox-provision", "bogus"], "(got 'bogus')"),
    (["--engine", "docker", "--sandbox-provision", "image"],
     "--sandbox-provision does not apply to engine 'docker'"),
])
def test_run_streams_refuses_a_provision_flag_it_cannot_use(monkeypatch, argv, match):
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")      # the flag is not ignored
    result = CliRunner().invoke(app, ["run-streams", "--tasks", "fix-git", "--slots", "1", *argv])
    assert result.exit_code == 2, result.output
    assert match in " ".join(result.output.split()) and "cfg" not in captured


def test_every_rung_of_a_ladder_gets_the_provision_flag(monkeypatch):
    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)
    monkeypatch.delenv("AGENTSYSPERF_STREAM_PROVISION", raising=False)
    modes = []

    def fake_run(cfg, task_names, *, slots, **kwargs):
        modes.append((slots, kwargs["backend"]._provision))
        return [{"task": task_names[0], "stream_id": 0, "passed": 1, "total": 1, "error": None}]

    monkeypatch.setattr(streams, "run_task_sized_streams", fake_run)
    result = CliRunner().invoke(app, ["run-streams", "--engine", "k8s-sandbox", "--tasks", "fix-git",
                                      "--rungs", "1,2", "--sandbox-provision", "image"])
    assert result.exit_code == 0, result.output
    assert modes == [(1, "image"), (2, "image")]


def test_run_streams_help_shows_the_provision_flag_and_its_variable():
    out = " ".join(CliRunner().invoke(app, ["run-streams", "--help"],
                                      env={"COLUMNS": "200"}).output.split())
    assert "--sandbox-provision" in out and "$AGENTSYSPERF_STREAM_PROVISION" in out


def _help(command: str) -> str:
    """``command --help`` as one line: rich's wrapping and box drawing taken out."""
    import re

    out = CliRunner().invoke(app, [command, "--help"], env={"COLUMNS": "200"}).output
    return " ".join(re.sub(r"[\u2500-\u257f]", " ", out).split())


def test_run_streams_pins_the_dataset_revision_and_says_why(monkeypatch):
    from agentsysperf.run_driver import _run_metadata

    captured: dict = {}
    monkeypatch.setattr(streams, "run_task_sized_streams",
                        lambda cfg, names, **kw: captured.setdefault("cfg", cfg) and [
                            {"task": names[0], "stream_id": 0, "passed": 1, "total": 1,
                             "error": None}])
    result = CliRunner().invoke(app, ["run-streams", "--tasks", "example", "--slots", "1"])

    assert result.exit_code == 0, result.output
    # The pin with no --ref, and what every task run stores of it.
    assert captured["cfg"].dataset_ref == "1"
    assert _run_metadata(captured["cfg"], 0)["dataset_ref"] == "1"
    assert ("so every rung and repeat of a ladder runs one dataset revision; stored on every "
            "task run as dataset_ref, and what it resolved to as dataset_resolved_ref"
            ) in _help("run-streams")
    assert "(default: the registry's latest)" in _help("run")


def test_a_backend_that_cannot_name_its_pool_is_a_clean_exit_2(monkeypatch):
    """SandboxStreamBackend.pool() raises RuntimeError with no cluster or no warm pool
    with ready pods; it used to escape _bind_engine as a traceback."""
    from agentsysperf.streams import backends

    captured: dict = {}
    _stub_sandbox_path(monkeypatch, captured)
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")

    def no_pool(self):
        raise RuntimeError("no warm pool has ready pods; scale a SandboxWarmPool or pass "
                           "$AGENTSYSPERF_STREAM_POOL")

    monkeypatch.setattr(backends.SandboxStreamBackend, "pool", no_pool)
    result = CliRunner().invoke(app, ["run-streams", "--engine", "k8s-sandbox", "--tasks", "fix-git",
                                      "--slots", "1"])
    assert result.exit_code == 2, result.output
    assert "engine k8s-sandbox: no warm pool has ready pods" in result.output
    assert "Traceback" not in result.output and "cfg" not in captured


def _stub_run(monkeypatch, captured):
    import agentsysperf.run_driver as rd

    def fake_run_benchmark(cfg):
        captured["cfg"] = cfg
        raise RuntimeError("stop")

    monkeypatch.setattr(rd, "run_benchmark", fake_run_benchmark)


def test_a_single_node_run_never_opens_the_kubernetes_api(monkeypatch):
    """A host run with a stale ~/.kube/config used to retry an unreachable API server
    for the experiment Lease before the first task; only the k8s-sandbox engine shares
    the cluster's nodes, so only it asks."""
    from agentsysperf.launch import lease

    captured: dict = {}
    _stub_run(monkeypatch, captured)
    monkeypatch.delenv("AGENTSYSPERF_EXPERIMENT_LEASE", raising=False)
    monkeypatch.setattr(lease, "_api", lambda: (_ for _ in ()).throw(AssertionError("kube API opened")))
    result = CliRunner().invoke(app, ["run", "-b", "synthetic_cpu", "-n", "1"])
    assert "kube API opened" not in result.output and "cfg" in captured, result.output
    assert captured["cfg"].engine["name"] == "host"


def test_run_refuses_an_unknown_engine_instead_of_running_docker(monkeypatch):
    captured: dict = {}
    _stub_run(monkeypatch, captured)
    result = CliRunner().invoke(app, ["run", "-b", "terminal-bench", "-e", "kata", "--tasks", "fix-git"])
    assert result.exit_code == 2, result.output
    assert "unknown --engine='kata'" in result.output and "cfg" not in captured


def test_run_old_spelling_still_selects_the_sandbox_factory_silently(monkeypatch):
    from agentsysperf.benchmarks.terminal_bench import sandbox_factory

    captured: dict = {}
    _stub_run(monkeypatch, captured)
    monkeypatch.setattr(sandbox_factory, "make_sandbox_environment_factory",
                        lambda **kw: captured.setdefault("kw", kw) and (lambda *a, **k: None))
    result = CliRunner().invoke(app, ["run", "-b", "terminal-bench", "--environment", "sandbox",
                                      "--sandbox-node", "n1", "--tasks", "fix-git"])
    assert "eprecat" not in result.output
    assert captured["kw"]["node"] == "n1" and captured["kw"]["provision"] == "auto"
    assert captured["kw"]["router_token"] == ""
    assert captured["cfg"].engine == {"schema": "engine/v1", "name": "k8s-sandbox", "selected_by": "--environment"}


@pytest.mark.parametrize("argv,match", [
    (["--engine", "docker", "--environment", "sandbox"], "conflicting engine selection"),
    (["--sandbox-node", "n1"], "--sandbox-node does not apply to engine 'docker'"),
    (["--engine", "host"], "runs each task in its own container"),
])
def test_run_refuses_what_it_would_otherwise_ignore(monkeypatch, argv, match):
    captured: dict = {}
    _stub_run(monkeypatch, captured)
    result = CliRunner().invoke(app, ["run", "-b", "terminal-bench", "--tasks", "fix-git", *argv])
    assert result.exit_code == 2, result.output
    assert match in result.output and "cfg" not in captured


def test_an_in_process_benchmark_refuses_a_named_engine_and_records_host(monkeypatch):
    captured: dict = {}
    _stub_run(monkeypatch, captured)
    result = CliRunner().invoke(app, ["run", "-b", "synthetic_cpu", "--engine", "k8s-sandbox"])
    assert result.exit_code == 2, result.output
    assert "does not apply to benchmark 'synthetic_cpu'" in result.output and "cfg" not in captured
    monkeypatch.setenv("AGENTSYSPERF_ENGINE", "k8s-sandbox")      # exported, not a request for this run
    CliRunner().invoke(app, ["run", "-b", "synthetic_cpu", "-n", "1"])
    assert captured["cfg"].engine == {"schema": "engine/v1", "name": "host", "selected_by": "adapter"}


def test_run_help_shows_engine_and_hides_the_old_name():
    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "--engine" in result.output and "--environment" not in result.output


def test_a_failed_ladder_names_the_errors_inside_its_task_group():
    """Measured: a rung that failed printed only "unhandled errors in a TaskGroup
    (1 sub-exception)"."""
    from agentsysperf.cli import _failure_text

    group = BaseExceptionGroup("unhandled errors in a TaskGroup", [
        FileNotFoundError("fixture /work/results/fixture.jsonl"),
        ExceptionGroup("inner", [PermissionError("results.db")])])
    text = _failure_text(group)
    assert "TaskGroup" not in text
    assert text == ("FileNotFoundError: fixture /work/results/fixture.jsonl; "
                    "PermissionError: results.db")
    assert _failure_text(ValueError("plain")) == "ValueError: plain"


def test_the_console_script_leaves_at_once_after_sigterm(monkeypatch):
    """After a 143 the console script runs the atexit handlers and exits without joining
    the run's worker thread, which may still be waiting on a sandbox pod."""
    import atexit
    import os

    from agentsysperf import cli

    calls = []
    monkeypatch.setattr(atexit, "_run_exitfuncs", lambda: calls.append("atexit"))
    monkeypatch.setattr(os, "_exit", lambda code: calls.append(("_exit", code)))

    def _stopped():
        raise SystemExit(cli._SIGTERM_EXIT)

    monkeypatch.setattr(cli, "app", _stopped)
    with pytest.raises(SystemExit):  # the stand-in _exit returns; the real one does not
        cli.main()
    assert calls == ["atexit", ("_exit", 143)]

    def _done():
        raise SystemExit(0)

    monkeypatch.setattr(cli, "app", _done)
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 0 and calls == ["atexit", ("_exit", 143)]
