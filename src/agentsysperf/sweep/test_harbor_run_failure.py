#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep cell where `harbor run` produced nothing must abort, not score 0.

``_harbor_run`` shells out to the Harbor CLI and, before this, discarded the
exit code entirely: a bad flag, an unreachable dataset or a dead Docker daemon
left an empty jobs/ dir, and the cell was still stored — with
throughput_per_min=0 and p95=0, which bends the scaling knee toward a run that
measured nothing. The exit code alone is not the test, because `harbor run` also
exits non-zero when individual trials legitimately fail; the trial count is the
tie-breaker.

Run: pytest src/agentsysperf/sweep/test_harbor_run_failure.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsysperf.sweep import harbor_sweep as hs
from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import SweepSpec


class _StubProxy:
    """Stands in for ReplayProxy: no subprocess, same env contract."""

    env = {
        "OPENAI_API_KEY": "sk-not-needed-local-only",
        "OPENAI_API_BASE": "http://127.0.0.1:4001/v1",
        "OPENAI_BASE_URL": "http://127.0.0.1:4001/v1",
    }

    def __init__(self, **kwargs) -> None:
        pass

    def __enter__(self) -> "_StubProxy":
        return self

    def __exit__(self, *exc) -> bool:
        return False


@pytest.fixture
def sweep(tmp_path, monkeypatch, store):
    monkeypatch.setattr(hs, "ReplayProxy", _StubProxy)
    spec = SweepSpec(
        output_dir=tmp_path,
        densities=[1.0],
        replicates=1,
        benchmark="terminal-bench",
        tasks=["terminal-bench/hello-world"],
        attempts=1,
        llm_mode="off",
    )
    return HarborSweep(spec, store=store)


def _write_trial(jobs_dir: Path, *, reward: float = 1.0) -> None:
    trial = jobs_dir / "job-0" / "hello-world.1"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({
        "task_name": "terminal-bench/hello-world",
        "agent_execution": {"duration_s": 12.5, "total_turns": 3},
        "verifier_result": {"rewards": {"reward": reward}},
    }))


def test_cell_with_no_trials_aborts(sweep, monkeypatch):
    def _fail(jobs_dir: Path, concurrency, proxy_env):
        jobs_dir.parent.mkdir(parents=True, exist_ok=True)
        (jobs_dir.parent / "harbor_stderr.txt").write_text("Error: unknown flag\n")
        return 2

    monkeypatch.setattr(sweep, "_harbor_run", _fail)
    with pytest.raises(RuntimeError, match="produced no trials"):
        sweep._run_cell("sweep-x", 1.0, 4, 0)


def test_cell_with_no_trials_aborts_even_on_exit_zero(sweep, monkeypatch):
    """`harbor run -i <name-that-matches-nothing>` exits 0 having run nothing."""
    monkeypatch.setattr(sweep, "_harbor_run", lambda *a, **k: 0)
    with pytest.raises(RuntimeError, match="produced no trials"):
        sweep._run_cell("sweep-x", 1.0, 4, 0)


def test_partial_failure_keeps_the_cell(sweep, monkeypatch, caplog):
    """A non-zero exit with completed trials is real data — keep it, say so."""
    def _partial(jobs_dir: Path, concurrency, proxy_env):
        _write_trial(jobs_dir, reward=0.0)
        return 1

    monkeypatch.setattr(sweep, "_harbor_run", _partial)
    with caplog.at_level("WARNING"):
        point, task_rows = sweep._run_cell("sweep-x", 1.0, 4, 0)

    assert point["completed_trials"] == 1
    assert len(task_rows) == 1
    assert any("exited 1 but 1 trial" in r.getMessage() for r in caplog.records)


def test_harbor_run_returns_exit_code_and_records_stderr(sweep, tmp_path, monkeypatch, caplog):
    class _Proc:
        returncode = 3
        stdout = "…\n"
        stderr = "harbor: dataset terminal-bench/nope not found\n"

    monkeypatch.setattr(hs.subprocess, "run", lambda *a, **k: _Proc())
    jobs_dir = tmp_path / "cell" / "jobs"
    jobs_dir.parent.mkdir(parents=True)

    with caplog.at_level("ERROR"):
        rc = sweep._harbor_run(jobs_dir, 4, _StubProxy.env)

    assert rc == 3
    assert "not found" in (jobs_dir.parent / "harbor_stderr.txt").read_text()
    assert any("exited 3" in r.getMessage() for r in caplog.records
               if r.levelname == "ERROR")


# ── a trial Harbor recorded an exception for ───────────────────────────────────
#
# Written with Harbor's own models, so the file has the shape `harbor run` writes: a
# trial whose agent raised has exception_info set and no verifier_result, because
# Harbor's trial runner skips the verifier once the agent raises.


def _harbor_trial(jobs_dir: Path, name: str, *, died_of=None, reward=None) -> None:
    from datetime import datetime, timedelta, timezone

    from harbor.models.task.id import LocalTaskId
    from harbor.models.trial.config import TaskConfig, TrialConfig
    from harbor.models.trial.result import AgentInfo, ExceptionInfo, TimingInfo, TrialResult
    from harbor.models.verifier.result import VerifierResult

    t0 = datetime(2026, 10, 26, tzinfo=timezone.utc)
    task = Path("/tasks") / name
    result = TrialResult(
        task_name=f"terminal-bench/{name}", trial_name=f"{name}__1", trial_uri=task.as_uri(),
        task_id=LocalTaskId(path=task), task_checksum="0",
        config=TrialConfig(task=TaskConfig(path=task)),
        agent_info=AgentInfo(name="terminus-2", version="2.0.0"),
        agent_execution=TimingInfo(started_at=t0, finished_at=t0 + timedelta(seconds=9)),
        verifier_result=None if reward is None else VerifierResult(rewards={"reward": reward}),
    )
    if died_of is not None:
        try:
            raise died_of
        except Exception as exc:  # what Trial._record_exception does
            result.exception_info = ExceptionInfo.from_exception(exc)
    trial = jobs_dir / "job-0" / f"{name}__1"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text(result.model_dump_json(indent=4))


def _outage():
    import litellm

    # What Terminus-2 dies of once Harbor's client and its own retries give up.
    return litellm.InternalServerError("upstream down",
                                       llm_provider="openai", model="agentsysperf-proxy")


def test_a_trial_whose_agent_died_of_a_failed_model_call_makes_the_cell_unusable(
        sweep, monkeypatch):
    # It completed nothing, but its wall time is in the cell's: counted as a completed
    # trial, the outage read as throughput.
    def _cell(jobs_dir: Path, concurrency, proxy_env):
        _harbor_trial(jobs_dir, "fix-git", reward=1.0)
        _harbor_trial(jobs_dir, "hello-world", died_of=_outage())
        return 1

    monkeypatch.setattr(sweep, "_harbor_run", _cell)
    with pytest.raises(RuntimeError) as err:
        sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert "1 of 2 trial(s) in cell density=1 concurrency=4 replicate=0 ended in an " \
           "exception, so the cell measures no operating point" in str(err.value)
    assert "terminal-bench/hello-world: InternalServerError: litellm.InternalServerError: " \
           "upstream down" in str(err.value)


def test_harbors_exception_and_missing_verdict_are_read_not_defaulted(tmp_path):
    jobs = tmp_path / "jobs"
    _harbor_trial(jobs, "fix-git", reward=1.0)
    _harbor_trial(jobs, "hello-world", died_of=_outage())
    rows = {r["task"]: r for r in HarborSweep._collect_task_phases(jobs)}
    assert rows["terminal-bench/fix-git"]["exception"] is None
    assert rows["terminal-bench/fix-git"]["reward"] == 1.0
    assert rows["terminal-bench/hello-world"]["exception"].startswith("InternalServerError: ")
    assert rows["terminal-bench/hello-world"]["reward"] is None, "not scored, so not a 0"


def test_a_cell_whose_trials_all_completed_is_kept(sweep, monkeypatch):
    def _cell(jobs_dir: Path, concurrency, proxy_env):
        _harbor_trial(jobs_dir, "fix-git", reward=1.0)
        _harbor_trial(jobs_dir, "hello-world", reward=0.0)
        return 1

    monkeypatch.setattr(sweep, "_harbor_run", _cell)
    point, task_rows = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["completed_trials"] == 2 and len(task_rows) == 2


def test_the_sweep_binds_its_proxy_to_loopback(tmp_path, monkeypatch, store):
    """In record mode the proxy forwards with the upstream key; the agent dials
    127.0.0.1, so nothing else may reach it."""
    seen = {}

    class _Capture(_StubProxy):
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(hs, "ReplayProxy", _Capture)
    spec = SweepSpec(output_dir=tmp_path, densities=[1.0], replicates=1,
                     benchmark="terminal-bench", tasks=["terminal-bench/hello-world"],
                     attempts=1, llm_mode="off")
    sweep = HarborSweep(spec, store=store)
    monkeypatch.setattr(sweep, "_harbor_run", lambda *a, **k: 0)
    with pytest.raises(RuntimeError, match="produced no trials"):
        sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert seen["host"] == "127.0.0.1" and seen["advertise_host"] == "127.0.0.1"

