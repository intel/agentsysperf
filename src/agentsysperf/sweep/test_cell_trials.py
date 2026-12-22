#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep cell has enough trials to reach its concurrency.

Harbor builds a job's trials as attempts x tasks and runs at most ``-n`` of them at
once through one semaphore, so a cell never has more agents running than it has
trials. The sweep passed ``-k 1`` over 10 tasks, so every cell above 10 agents ran
the same 10 trials while its point stored the concurrency it asked for. Unset
attempts are now sized per cell; a fixed number that cannot fill a cell is refused
before anything runs or is stored.

Run: pytest src/agentsysperf/sweep/test_cell_trials.py -q
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsysperf.sweep import harbor_sweep as hs
from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import DEFAULT_TB2_TASKS, SweepRefused, SweepSpec


def _spec(**kw) -> SweepSpec:
    kw.setdefault("tasks", list(DEFAULT_TB2_TASKS))
    kw.setdefault("llm_mode", "off")
    return SweepSpec(**kw)


# ── sizing ───────────────────────────────────────────────────────────


def test_unset_attempts_give_each_slot_two_rounds_of_trials():
    """The documented example: density 2 on 192 cores is 384 agents over 10 tasks."""
    spec = _spec(vcpu_basis=192, densities=[2.0])
    assert spec.attempts is None and spec.waves == 2.0
    assert spec.concurrency_for(2.0) == 384
    assert spec.attempts_for(384) == 77          # ceil(2 x 384 / 10)
    assert spec.trials_for(384) == 770


def test_a_small_cell_still_runs_every_task_once():
    assert _spec().attempts_for(1) == 1          # ceil(0.2) and never below 1


def test_attempts_are_not_rounded_up_by_float_error():
    # 0.1 x 30 / 3 is 1.0000000000000002 in floating point.
    assert _spec(tasks=["a", "b", "c"], waves=0.1).attempts_for(30) == 1


def test_waves_scale_the_attempts():
    assert _spec(waves=1.0).attempts_for(384) == 39   # ceil(38.4)
    assert _spec(waves=3.5).attempts_for(40) == 14


def test_explicit_attempts_are_used_for_every_cell():
    spec = _spec(attempts=3, vcpu_basis=4, densities=[0.5, 2.0])
    assert [spec.attempts_for(c) for _, c, _ in spec.cells()] == [3, 3]
    assert spec.trials_for(8) == 30


@pytest.mark.parametrize("kw", [{"waves": 0.0}, {"waves": -1.0}, {"waves": float("nan")},
                                {"waves": float("inf")}, {"attempts": 0}])
def test_the_spec_refuses_values_that_size_nothing(kw):
    with pytest.raises(ValueError, match=r"^(waves must be a finite number > 0|attempts must)"):
        _spec(**kw)


# ── refusing a cell that cannot fill ─────────────────────────────────


def test_explicit_attempts_that_cannot_fill_a_cell_are_refused_with_the_remedy():
    spec = _spec(attempts=1, vcpu_basis=8, densities=[0.5, 2.0, 3.0], replicates=2)
    with pytest.raises(SweepRefused) as err:
        spec.check_cells_fill()
    msg = str(err.value)
    # Names each short cell once (replicates are the same cell), not the one that fills.
    assert ("density 2 (concurrency 16, 10 trials), density 3 (concurrency 24, 10 trials)"
            in msg)
    assert "density 0.5" not in msg
    assert "--attempts 3 or more" in msg                       # ceil(24 / 10)
    assert "at least 24 tasks at --attempts 1" in msg
    assert "leave --attempts unset" in msg


@pytest.mark.parametrize("attempts", [None, 2])
def test_a_sweep_with_no_tasks_is_refused_rather_than_sized(attempts):
    with pytest.raises(SweepRefused, match="at least one task"):
        _spec(tasks=[], attempts=attempts, vcpu_basis=4).check_cells_fill()


def test_explicit_attempts_that_fill_every_cell_pass():
    _spec(attempts=3, vcpu_basis=8, densities=[0.5, 2.0, 3.0]).check_cells_fill()


def test_unset_attempts_fill_every_cell_at_one_round_or_more():
    _spec(vcpu_basis=192, densities=[0.25, 1.0, 3.0], waves=1.0).check_cells_fill()


def test_waves_below_one_that_cannot_fill_a_cell_are_refused():
    spec = _spec(vcpu_basis=192, densities=[2.0], waves=0.5)
    assert spec.trials_for(384) == 200
    with pytest.raises(SweepRefused, match=r"--waves 0.5 with 10 task\(s\).*"
                                           r"density 2 \(concurrency 384, 200 trials\)"
                                           r".*Use --waves 1 or more"):
        spec.check_cells_fill()


# ── the engine ───────────────────────────────────────────────────────


class _StubProxy:
    env = {"OPENAI_API_BASE": "http://127.0.0.1:4001/v1"}

    def __init__(self, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _sweep(tmp_path: Path, store, **kw) -> HarborSweep:
    return HarborSweep(_spec(output_dir=tmp_path, vcpu_basis=8, **kw), store=store)


def test_harbor_gets_the_cells_own_attempts(tmp_path, monkeypatch, store):
    sweep = _sweep(tmp_path, store)
    seen = {}

    def fake_run(argv, **_kwargs):
        seen["argv"] = argv
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hs.subprocess, "run", fake_run)
    jobs = tmp_path / "cell" / "jobs"
    jobs.mkdir(parents=True)
    sweep._harbor_run(jobs, 384, _StubProxy.env)
    argv = seen["argv"]
    assert argv[argv.index("-n") + 1] == "384"
    assert argv[argv.index("-k") + 1] == "77"


@pytest.mark.parametrize(("concurrency", "rounds"), [(384, 3), (10, 2), (1, 10)])
def test_harbor_gets_two_hours_for_each_round_of_the_cells_trials(
    tmp_path, monkeypatch, store, concurrency, rounds,
):
    """A cell runs ceil(trials / concurrency) rounds; the guard was 2 h for any cell."""
    sweep = _sweep(tmp_path, store)
    seen = {}

    def fake_run(argv, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hs.subprocess, "run", fake_run)
    jobs = tmp_path / "cell" / "jobs"
    jobs.mkdir(parents=True)
    sweep._harbor_run(jobs, concurrency, _StubProxy.env)
    # 384: 770 trials (77 attempts x 10 tasks) through 384 slots; 10: 20 through 10;
    # 1: 10 through 1.
    assert seen["timeout"] == rounds * 7200


def test_a_harbor_run_past_its_time_limit_stops_the_sweep_with_a_message(
    tmp_path, monkeypatch, store,
):
    sweep = _sweep(tmp_path, store)

    def fake_run(argv, **kwargs):
        # subprocess.run kills the child, then raises with what it had read, as bytes.
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=b"partial out",
                                        stderr=b"partial err")

    monkeypatch.setattr(hs.subprocess, "run", fake_run)
    jobs = tmp_path / "d1_r0" / "jobs"
    jobs.mkdir(parents=True)
    with pytest.raises(RuntimeError) as raised:
        sweep._harbor_run(jobs, 10, _StubProxy.env)
    message = str(raised.value)
    assert "harbor run did not finish within 14400 s" in message
    assert "2 round(s) of trials, 7200 s each" in message
    assert "concurrency 10" in message and str(jobs) in message
    assert "may still be running" in message
    assert (tmp_path / "d1_r0" / "harbor_stdout.txt").read_text() == "partial out"
    assert (tmp_path / "d1_r0" / "harbor_stderr.txt").read_text() == "partial err"


def test_a_measured_point_records_its_attempts_and_planned_trials(tmp_path, monkeypatch, store):
    monkeypatch.setattr(hs, "ReplayProxy", _StubProxy)
    sweep = _sweep(tmp_path, store)

    def one_trial(jobs_dir: Path, concurrency, proxy_env) -> int:
        trial = jobs_dir / "job-0" / "path-tracing__1"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(json.dumps({
            "task_name": "terminal-bench/path-tracing",
            "verifier_result": {"rewards": {"reward": 1.0}},
        }))
        return 0

    monkeypatch.setattr(sweep, "_harbor_run", one_trial)
    point, _ = sweep._run_cell("sweep-x", 2.0, 16, 0)
    assert point["attempts"] == 4                # ceil(2 x 16 / 10)
    assert point["trials_planned"] == 40


def test_a_dry_run_point_records_the_plan_too(tmp_path, store):
    sweep = _sweep(tmp_path, store, densities=[0.5, 2.0])
    sweep_id = sweep.run(dry_run=True)
    points = {p["concurrency"]: p for p in store.query_sweep_points(sweep_id)}
    assert points[4]["metadata"]["attempts"] == 1 and points[4]["metadata"]["trials_planned"] == 10
    assert points[16]["metadata"]["attempts"] == 4 and points[16]["metadata"]["trials_planned"] == 40
    assert points[16]["completed_trials"] == 40
    meta = store.query_sweeps()[0]["metadata"]
    assert meta["attempts"] is None and meta["waves"] == 2.0


def test_the_engine_refuses_a_cell_that_cannot_fill_before_writing_anything(tmp_path, store):
    sweep = _sweep(tmp_path, store, attempts=1, densities=[2.0])
    with pytest.raises(SweepRefused, match="density 2 \\(concurrency 16, 10 trials\\)"):
        sweep.run(dry_run=True)
    assert store.query_sweeps() == []
    conn = store._get_connection()
    assert conn.execute("SELECT count(*) AS n FROM runs").fetchone()["n"] == 0
