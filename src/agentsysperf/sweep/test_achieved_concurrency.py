#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep point stores the concurrency its cell achieved, next to the one it asked for.

Harbor's ``-n`` is a ceiling: per-task image builds, slow environment setup or too few
trials keep a cell below it, and the point used to store only the requested number.
The achieved figures come from the trials' own TrialResult windows (``started_at`` /
``finished_at``, ``environment_setup``, ``agent_execution``); a trial without them is
counted, not guessed.

Run: pytest src/agentsysperf/sweep/test_achieved_concurrency.py -q
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentsysperf.sweep import harbor_sweep as hs
from agentsysperf.sweep.harbor_sweep import HarborSweep, _cell_concurrency
from agentsysperf.sweep.spec import SweepSpec

T0 = datetime(2026, 10, 28, tzinfo=timezone.utc)


def _trial(jobs_dir: Path, name: str, *, start: float, end: float,
           setup: float = 0.0, agent=None, timestamps: bool = True) -> None:
    """One trial's result.json, written with Harbor's own model.

    The trial runs [start, end] seconds after T0, its environment setup takes the
    first *setup* seconds and the agent runs *agent* (default: setup to end).
    """
    from harbor.models.task.id import LocalTaskId
    from harbor.models.trial.config import TaskConfig, TrialConfig
    from harbor.models.trial.result import AgentInfo, TimingInfo, TrialResult
    from harbor.models.verifier.result import VerifierResult

    at = lambda s: T0 + timedelta(seconds=s)  # noqa: E731
    a0, a1 = agent if agent is not None else (start + setup, end)
    task = Path("/tasks") / name.split("__")[0]
    result = TrialResult(
        task_name=f"terminal-bench/{task.name}", trial_name=name, trial_uri=task.as_uri(),
        task_id=LocalTaskId(path=task), task_checksum="0",
        config=TrialConfig(task=TaskConfig(path=task)),
        agent_info=AgentInfo(name="terminus-2", version="2.0.0"),
        verifier_result=VerifierResult(rewards={"reward": 1.0}),
    )
    if timestamps:
        result.started_at, result.finished_at = at(start), at(end)
        result.environment_setup = TimingInfo(started_at=at(start), finished_at=at(start + setup))
        result.agent_execution = TimingInfo(started_at=at(a0), finished_at=at(a1))
    trial = jobs_dir / "job-0" / name
    trial.mkdir(parents=True)
    (trial / "result.json").write_text(result.model_dump_json(indent=4))


# ── the arithmetic ───────────────────────────────────────────────────


def test_four_trials_that_overlap_fully_peak_at_four(tmp_path):
    jobs = tmp_path / "jobs"
    for i in range(4):
        _trial(jobs, f"fix-git__{i}", start=0, end=10, setup=2)
    got = _cell_concurrency(HarborSweep._collect_task_phases(jobs))
    assert got == {
        "achieved_concurrency_peak": 4, "achieved_concurrency_mean": 4.0,
        "agent_concurrency_peak": 4, "env_setup_s_mean": 2.0, "env_setup_s_max": 2.0,
        "trials_missing_timestamps": 0,
    }


def test_trials_that_queue_behind_a_build_lower_the_mean_and_the_agent_peak(tmp_path):
    """Attempts of one task waiting one build apart: whole trials overlap, agents less."""
    jobs = tmp_path / "jobs"
    # Trial windows [0,30] [0,30] [0,30]; setup 5, 15, 25 s; agents [5,30] [15,30] [25,30].
    for i, setup in enumerate((5, 15, 25)):
        _trial(jobs, f"fix-git__{i}", start=0, end=30, setup=setup)
    _trial(jobs, "path-tracing__0", start=30, end=40, setup=1)   # starts as they end
    got = _cell_concurrency(HarborSweep._collect_task_phases(jobs))
    assert got["achieved_concurrency_peak"] == 3          # the touching window adds none
    assert got["achieved_concurrency_mean"] == round((3 * 30 + 10) / 40, 2)
    assert got["agent_concurrency_peak"] == 3             # all three agents in [25,30]
    assert got["env_setup_s_mean"] == round((5 + 15 + 25 + 1) / 4, 2)
    assert got["env_setup_s_max"] == 25.0


def test_staggered_agents_peak_below_the_trials(tmp_path):
    jobs = tmp_path / "jobs"
    _trial(jobs, "a__0", start=0, end=20, agent=(1, 9))
    _trial(jobs, "b__0", start=0, end=20, agent=(10, 19))
    got = _cell_concurrency(HarborSweep._collect_task_phases(jobs))
    assert got["achieved_concurrency_peak"] == 2
    assert got["agent_concurrency_peak"] == 1


def test_trials_without_timestamps_are_counted_not_guessed(tmp_path):
    jobs = tmp_path / "jobs"
    _trial(jobs, "a__0", start=0, end=10, setup=1)
    _trial(jobs, "b__0", start=0, end=10, timestamps=False)
    got = _cell_concurrency(HarborSweep._collect_task_phases(jobs))
    assert got["trials_missing_timestamps"] == 1
    assert got["achieved_concurrency_peak"] == 1          # from the trial that has them
    assert got["env_setup_s_max"] == 1.0


def test_a_cell_with_no_timestamps_measures_nothing_rather_than_zero(tmp_path):
    jobs = tmp_path / "jobs"
    _trial(jobs, "a__0", start=0, end=10, timestamps=False)
    got = _cell_concurrency(HarborSweep._collect_task_phases(jobs))
    assert got == {
        "achieved_concurrency_peak": None, "achieved_concurrency_mean": None,
        "agent_concurrency_peak": None, "env_setup_s_mean": None, "env_setup_s_max": None,
        "trials_missing_timestamps": 1,
    }


# ── the stored point ─────────────────────────────────────────────────


class _StubProxy:
    env = {"OPENAI_API_BASE": "http://127.0.0.1:4001/v1"}

    def __init__(self, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


@pytest.fixture
def sweep(tmp_path, monkeypatch, store):
    monkeypatch.setattr(hs, "ReplayProxy", _StubProxy)
    spec = SweepSpec(output_dir=tmp_path, densities=[1.0], vcpu_basis=4,
                     tasks=["terminal-bench/fix-git"], llm_mode="off")
    return HarborSweep(spec, store=store)


def _cell_of(n_parallel: int):
    def _run(jobs_dir: Path, concurrency, proxy_env) -> int:
        for i in range(8):
            wave = i // n_parallel
            _trial(jobs_dir, f"fix-git__{i}", start=10 * wave, end=10 * wave + 10, setup=1)
        return 0
    return _run


def test_a_cell_below_its_concurrency_is_kept_with_a_warning_and_the_shortfall(
        sweep, monkeypatch, caplog):
    monkeypatch.setattr(sweep, "_harbor_run", _cell_of(2))
    with caplog.at_level(logging.INFO, logger=hs.logger.name):
        point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["concurrency"] == 4
    assert point["achieved_concurrency_peak"] == 2
    assert point["achieved_concurrency_mean"] == 2.0
    assert point["concurrency_shortfall"] == 2
    assert point["completed_trials"] == 8
    assert "requested 4, trials open at most 2 (mean 2.0), agents running at most 2" \
        in caplog.text
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("ran at most 2 agent(s) at once, 2 below the requested concurrency 4" in m
               and "The cell is kept" in m for m in warned), warned


def test_trials_open_at_the_request_with_fewer_agents_running_is_a_shortfall(
        sweep, monkeypatch, caplog):
    """All four trials open at once, but their agents start one after another.

    Trials count as open while they wait for their environment, so the trial peak
    reached the request while two agents at most ever ran together. The shortfall
    used to come from the trial peak alone and read 0 here.
    """
    def _run(jobs_dir: Path, concurrency, proxy_env) -> int:
        for i, agent in enumerate(((1, 5), (4, 8), (7, 11), (10, 14))):
            _trial(jobs_dir, f"fix-git__{i}", start=0, end=15, agent=agent)
        return 0

    monkeypatch.setattr(sweep, "_harbor_run", _run)
    with caplog.at_level(logging.WARNING, logger=hs.logger.name):
        point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["achieved_concurrency_peak"] == 4
    assert point["agent_concurrency_peak"] == 2
    assert point["concurrency_shortfall"] == 2
    assert "ran at most 2 agent(s) at once, 2 below the requested concurrency 4 " \
           "(trials open at most 4" in caplog.text


def test_a_cell_that_reaches_its_concurrency_does_not_warn(sweep, monkeypatch, caplog):
    monkeypatch.setattr(sweep, "_harbor_run", _cell_of(4))
    with caplog.at_level(logging.WARNING, logger=hs.logger.name):
        point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["achieved_concurrency_peak"] == 4 and point["concurrency_shortfall"] == 0
    assert not [r for r in caplog.records if "requested concurrency" in r.getMessage()]


def test_a_cell_with_no_timestamps_says_its_concurrency_was_not_measured(
        sweep, monkeypatch, caplog):
    def _run(jobs_dir: Path, concurrency, proxy_env) -> int:
        _trial(jobs_dir, "fix-git__0", start=0, end=1, timestamps=False)
        return 0

    monkeypatch.setattr(sweep, "_harbor_run", _run)
    with caplog.at_level(logging.WARNING, logger=hs.logger.name):
        point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["achieved_concurrency_peak"] is None
    assert point["concurrency_shortfall"] is None
    assert "achieved concurrency not measured" in caplog.text


def test_the_achieved_figures_land_in_the_points_metadata(sweep, monkeypatch, store):
    monkeypatch.setattr(sweep, "_harbor_run", _cell_of(2))
    point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    store.store_sweep_metadata(sweep_id="sweep-x", metadata={"created_at": 1})
    store.store_sweep_point(sweep_id="sweep-x", point=point)
    (row,) = store.query_sweep_points("sweep-x")
    assert row["concurrency"] == 4
    md = row["metadata"]
    for key in ("achieved_concurrency_peak", "achieved_concurrency_mean",
                "agent_concurrency_peak", "env_setup_s_mean", "env_setup_s_max",
                "trials_missing_timestamps", "concurrency_shortfall"):
        assert md[key] == point[key], key
