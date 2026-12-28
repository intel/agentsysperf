#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Regression tests for Terminal-Bench oracle scoring.

These pin the two halves of a defect that made every Harbor-backed task score
0.0 no matter what the agent did:

1. ``tests/`` was never uploaded, so ``bash /tests/test.sh`` exited 127.
2. ``_run_oracle`` read 127 as "the agent failed" and ``_score`` treats the
   oracle as authoritative, so a *correct* solution was recorded as failed.

The Docker end-to-end proof (run the task's own ``solution/solve.sh``, then the
oracle, and require reward 1.0) is opt-in via ``AGENTSYSPERF_ORACLE_E2E=1``
because it builds a container and takes ~2 minutes.

Run: pytest src/agentsysperf/benchmarks/terminal_bench/test_oracle_scoring.py -q
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

import pytest

from agentsysperf.benchmarks.terminal_bench.adapter import TerminalBenchAdapter
from agentsysperf.benchmarks.environments.base import EnvironmentResult
from agentsysperf.protocols import TaskSpec


# ── fixtures ────────────────────────────────────────────────────────────────

class _FakeHarborHandle:
    def __init__(self, task_path: Path) -> None:
        self.task_path = task_path
        self.task_id_str = "terminal-bench/fake@latest"


class _FakeRaw:
    """Stands in for TerminalBenchTask (the object list_tasks stashes)."""

    def __init__(self, task_path: Path) -> None:
        self.extra = {"harbor": _FakeHarborHandle(task_path)}
        self.setup_commands: List[str] = []
        self.oracle_command = ""


class _FakeEnv:
    """Records exec calls and replays a scripted return code.

    Every verdict file read fails (``cat`` of a missing file exits 1): no
    reward file and no CTRF report, so a Harbor task scored here has only the
    exit code, which is not a verdict.
    """

    def __init__(self, return_code: int) -> None:
        self._rc = return_code
        self.commands: List[str] = []

    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        self.commands.append(command)
        if any(f in command for f in ("reward.json", "reward.txt", "ctrf.json")):
            return EnvironmentResult(return_code=1)  # cat: no such file
        return EnvironmentResult(stdout="", stderr="", return_code=self._rc)


class _ScriptedEnv:
    """Replays a different result for the test script and the verdict reads.

    Harbor's ``test.sh`` reports its verdict in ``/logs/verifier/reward.{json,txt}``
    and exits 0 regardless, so the two have to be scriptable independently.
    ``reward``/``reward_json``/``ctrf`` of None means the file does not exist.
    """

    def __init__(self, script_rc: int, reward: Optional[str],
                 reward_json: Optional[str] = None,
                 ctrf: Optional[str] = None) -> None:
        self._script_rc = script_rc
        self._reward = reward
        self._reward_json = reward_json
        self._ctrf = ctrf
        self.commands: List[str] = []
        #: The ``env`` mapping each exec was given, in call order.
        self.envs: List[Optional[Mapping[str, str]]] = []

    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        self.commands.append(command)
        self.envs.append(env)
        if "reward.json" in command:
            if self._reward_json is None:
                return EnvironmentResult(return_code=1)  # cat: no such file
            return EnvironmentResult(stdout=self._reward_json + "\n", return_code=0)
        if "reward.txt" in command:
            if self._reward is None:
                return EnvironmentResult(return_code=1)
            return EnvironmentResult(stdout=self._reward + "\n", return_code=0)
        if "ctrf.json" in command:
            if self._ctrf is None:
                return EnvironmentResult(return_code=1)
            return EnvironmentResult(stdout=self._ctrf, return_code=0)
        return EnvironmentResult(return_code=self._script_rc)


def _ctrf(*, tests: int, failed: int) -> str:
    """A CTRF report the way pytest-json-ctrf writes it."""
    import json
    return json.dumps({"results": {"summary": {"tests": tests, "failed": failed}}})


def _harbor_task(tmp_path: Path) -> TaskSpec:
    return TaskSpec(
        id="terminal-bench/fake",
        instruction="do the thing",
        extra={"raw": _FakeRaw(tmp_path)},
    )


def _inline_task(command: str) -> TaskSpec:
    """A sample task: no Harbor handle, scored by its inline oracle command."""
    raw = _FakeRaw(Path("/nonexistent"))
    raw.extra = {}
    raw.oracle_command = command
    return TaskSpec(id="sample/inline", instruction="do it", extra={"raw": raw})


# ── inline oracle: the exit code IS the contract ────────────────────────────

def test_oracle_exit_zero_passes():
    adapter = TerminalBenchAdapter()
    env = _FakeEnv(0)
    verdict = adapter._run_oracle(_inline_task("test -f /app/out"), env)
    assert verdict.reward == 1.0 and verdict.source == "exit_code"
    assert env.commands == ["test -f /app/out"], "an inline oracle reads no file"


def test_oracle_exit_one_is_a_real_failure():
    adapter = TerminalBenchAdapter()
    verdict = adapter._run_oracle(_inline_task("test -f /app/out"), _FakeEnv(1))
    assert verdict.reward == 0.0 and verdict.source == "exit_code"


# ── Harbor oracle: the exit code is NOT the verdict ─────────────────────────


def test_oracle_exit_127_is_unscored_not_failed(tmp_path):
    """127 means /tests/test.sh is absent — a harness fault, not a task failure.

    It must NOT come back as 0.0, because _score would then overwrite a
    correct agent result with passed=False and report a legitimate-looking 0.
    """
    adapter = TerminalBenchAdapter()
    verdict = adapter._run_oracle(_harbor_task(tmp_path), _FakeEnv(127))
    assert verdict.reward is None
    assert verdict.source == "missing_test_script"


def test_unscored_oracle_does_not_pass_on_the_agents_word(tmp_path):
    """A broken oracle leaves the task unscored; the agent's claim is kept
    for inspection but never counted as a pass."""
    adapter = TerminalBenchAdapter()
    task = _harbor_task(tmp_path)
    unscored = adapter._run_oracle(task, _FakeEnv(127))
    result = adapter._score(
        task,
        {"passed": True, "reward": 1.0},
        elapsed_s=1.0,
        measured_s=1.0,
        verdict=unscored,
    )
    assert result.passed is False
    assert result.reward == 0.0
    assert result.extra["oracle_run"] is False, "must be visible as unscored"
    assert result.extra["scored"] is False
    assert result.extra["agent_self_reported_passed"] is True


def test_reward_zero_is_a_failure_even_though_the_script_exits_zero(tmp_path):
    """The defect this pins: test.sh exits 0 whether its pytest passed or not.

    Its last statement is ``if [ $? -eq 0 ]; then echo 1 > reward.txt; else echo
    0 > reward.txt; fi`` — and that ``if`` always succeeds. Measured against an
    untouched fix-git repo in a staged pod: ``2 failed``, reward.txt ``0``, exit
    code ``0``. Reading the exit code reported a PASS for a task the agent had
    not touched.
    """
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(script_rc=0, reward="0")
    assert adapter._run_oracle(_harbor_task(tmp_path), env).reward == 0.0
    assert any("reward.txt" in c for c in env.commands), "must consult reward.txt"


def test_reward_one_is_a_pass(tmp_path):
    adapter = TerminalBenchAdapter()
    verdict = adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(0, "1"))
    assert verdict.reward == 1.0 and verdict.source == "reward.txt"


def test_reward_is_authoritative_over_a_nonzero_script_exit(tmp_path):
    """Harbor's contract is the reward file; the exit code is not a verdict."""
    adapter = TerminalBenchAdapter()
    assert adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(1, "1")).reward == 1.0


def test_missing_reward_file_is_unscored_not_the_exit_code(tmp_path):
    """A script that died before writing a reward: we do not know the verdict.

    The exit code cannot stand in for it. test.sh exits 0 whether its tests
    passed or failed, so falling back to it could only ever invent a pass.
    """
    adapter = TerminalBenchAdapter()
    for rc in (0, 1):
        verdict = adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(rc, None))
        assert verdict == (None, "no_reward_file"), rc


def test_missing_script_stays_unscored_without_consulting_reward(tmp_path):
    """127 is a harness fault; a stale reward file must not paper over it."""
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(script_rc=127, reward="1")
    assert adapter._run_oracle(_harbor_task(tmp_path), env).reward is None
    assert not any("reward.txt" in c for c in env.commands)


def test_failed_oracle_still_overrides_an_optimistic_agent(tmp_path):
    """Guardrail: a reward of 0 beats an agent that claims success."""
    adapter = TerminalBenchAdapter()
    task = _harbor_task(tmp_path)
    result = adapter._score(
        task,
        {"passed": True, "reward": 1.0},
        elapsed_s=1.0,
        measured_s=1.0,
        verdict=adapter._run_oracle(task, _ScriptedEnv(0, "0")),
    )
    assert result.passed is False and result.reward == 0.0
    assert result.extra["agent_self_reported_passed"] is True


# ── CTRF: the one fallback, only when no reward file exists ─────────────────

def test_ctrf_recovers_a_verdict_when_no_reward_file(tmp_path):
    """test.sh can die between pytest and its ``echo N > reward.txt``.

    The CTRF report still holds the per-test outcome, so recovering from it
    beats reporting UNSCORED.
    """
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(0, None, ctrf=_ctrf(tests=4, failed=0))
    assert adapter._run_oracle(_harbor_task(tmp_path), env) == (1.0, "ctrf.json")

    env = _ScriptedEnv(0, None, ctrf=_ctrf(tests=4, failed=1))
    assert adapter._run_oracle(_harbor_task(tmp_path), env) == (0.0, "ctrf.json")


def test_reward_file_wins_over_ctrf(tmp_path):
    """Reward files are Harbor's declared contract; CTRF is pytest's."""
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(0, "0", ctrf=_ctrf(tests=4, failed=0))
    assert adapter._run_oracle(_harbor_task(tmp_path), env) == (0.0, "reward.txt")
    assert not any("ctrf" in c for c in env.commands), \
        "a readable reward file must short-circuit before CTRF is read"


def test_ctrf_with_zero_tests_is_unscored_not_passed(tmp_path):
    """0 tests + 0 failures is a collection error, not a clean pass."""
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(0, None, ctrf=_ctrf(tests=0, failed=0))
    assert adapter._run_oracle(_harbor_task(tmp_path), env) == (None, "ctrf.json")


def test_unparseable_ctrf_is_unscored(tmp_path):
    adapter = TerminalBenchAdapter()
    for blob in ("not json", '{"results": {}}', "{}", "[]"):
        env = _ScriptedEnv(0, None, ctrf=blob)
        verdict = adapter._run_oracle(_harbor_task(tmp_path), env)
        assert verdict == (None, "ctrf.json"), blob


def test_ctrf_is_not_consulted_when_the_test_script_is_missing(tmp_path):
    """Exit 127 is a harness fault — short-circuit before reading any verdict."""
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(127, None, ctrf=_ctrf(tests=4, failed=0))
    assert adapter._run_oracle(_harbor_task(tmp_path), env).reward is None
    assert not any("ctrf" in c or "reward" in c for c in env.commands)


def test_ctrf_does_not_rescue_an_unusable_reward_file(tmp_path):
    """A reward file that exists but cannot be reduced stays UNSCORED.

    A multi-metric reward.json needs the dataset's metric; a pass/fail from
    pytest would be a guess about a task we know we cannot reduce.
    """
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(0, None, reward_json='{"accuracy": 1.0, "latency": 0.2}',
                       ctrf=_ctrf(tests=4, failed=0))
    assert adapter._run_oracle(_harbor_task(tmp_path), env) == (None, "reward.json")
    assert not any("ctrf" in c for c in env.commands)


# ── fractional rewards and reward.json ──────────────────────────────────────

def test_fractional_reward_is_recorded_and_is_not_a_pass(tmp_path):
    """The false-pass bug: a float reward used to fall through to the exit code.

    Harbor's own ``_parse_reward_text`` is ``float(...)``, so ``0.5`` is a legal
    verdict meaning half credit. The old ``"1"``/``"0"``-only parse returned None
    for it and the caller then trusted the exit code — which is 0 for any script
    that merely ran. Reproduced: reward.txt ``"0.0"`` + exit 0 → passed=True.
    """
    adapter = TerminalBenchAdapter()
    task = _harbor_task(tmp_path)
    verdict = adapter._run_oracle(task, _ScriptedEnv(0, "0.5"))
    assert verdict.reward == 0.5
    result = adapter._score(
        task, {"passed": True}, elapsed_s=1.0, measured_s=1.0, verdict=verdict,
    )
    assert result.passed is False, "partial credit is not a pass"
    assert result.reward == 0.5, "the fraction must survive into the record"
    assert result.extra["oracle_reward"] == 0.5


def test_float_zero_reward_is_a_failure_not_a_pass(tmp_path):
    adapter = TerminalBenchAdapter()
    assert adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(0, "0.0")).reward == 0.0


def test_reward_json_wins_over_reward_txt(tmp_path):
    """Harbor's Verifier checks reward.json first; we must agree with it."""
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(script_rc=0, reward="1", reward_json='{"reward": 0.25}')
    verdict = adapter._run_oracle(_harbor_task(tmp_path), env)
    assert verdict.reward == 0.25 and verdict.source == "reward.json"


def test_reward_json_single_key_is_taken(tmp_path):
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(script_rc=0, reward=None, reward_json='{"accuracy": 1.0}')
    assert adapter._run_oracle(_harbor_task(tmp_path), env).reward == 1.0


def test_reward_json_multi_key_is_unscored_not_guessed(tmp_path):
    """A multi-metric reward needs a dataset metric to reduce it; we refuse."""
    adapter = TerminalBenchAdapter()
    env = _ScriptedEnv(script_rc=0, reward=None,
                       reward_json='{"accuracy": 1.0, "latency": 0.2}')
    verdict = adapter._run_oracle(_harbor_task(tmp_path), env)
    assert verdict.reward is None
    assert verdict.source == "reward.json"


def test_unparseable_reward_is_unscored_not_the_exit_code(tmp_path):
    """A reward file we cannot read must not silently become the exit code."""
    adapter = TerminalBenchAdapter()
    assert adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(0, "yes")).reward is None
    assert adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(1, "yes")).reward is None


def test_empty_reward_file_is_unscored(tmp_path):
    """Harbor raises RewardFileEmptyError here; UNSCORED is the same refusal."""
    adapter = TerminalBenchAdapter()
    verdict = adapter._run_oracle(_harbor_task(tmp_path), _ScriptedEnv(0, ""))
    assert verdict.reward is None and verdict.source == "reward.txt"


# ── the verifier's own time budget ──────────────────────────────────────────

class _TimeoutRecordingEnv:
    """Records the timeout every exec was given."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, float]] = []

    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        self.calls.append((command, timeout_sec))
        return EnvironmentResult(return_code=1)  # no reward file either

    def _test_script_timeout(self) -> float:
        return next(t for c, t in self.calls if "test.sh" in c)


def test_the_oracle_gets_the_time_the_task_asked_for(tmp_path):
    """SWE-bench declares 3000 s; a 300 s cap would time it out mid-pytest.

    Its ``test.sh`` reinstalls the repo (``pip install -e .[test]``) and runs the
    suite before it can grade, and the timeout path returns rc 124 — which is not
    127, so it reads as a *failed* task rather than a harness fault. The task's
    declared budget has to reach the exec.
    """
    raw = _FakeRaw(tmp_path)
    raw.verifier_timeout_sec = 3000.0
    task = TaskSpec(id="swe/inst", instruction="fix", extra={"raw": raw})
    env = _TimeoutRecordingEnv()
    TerminalBenchAdapter()._run_oracle(task, env)
    assert env._test_script_timeout() == 3000.0


def test_a_task_that_declares_no_verifier_budget_keeps_the_default(tmp_path):
    env = _TimeoutRecordingEnv()
    TerminalBenchAdapter()._run_oracle(_harbor_task(tmp_path), env)
    assert env._test_script_timeout() == 300.0


# ── the verifier's declared environment ─────────────────────────────────────
#
# A task's ``[verifier.env]`` is not decoration: tau3-bench's LLM-judged tasks
# call an OpenAI-compatible endpoint from inside test.sh, so without those
# variables the script cannot reach a verdict at all. Dropping them does not
# produce a bad score, it produces a fabricated one.

def _task_with_verifier_env(tmp_path: Path, declared: dict) -> TaskSpec:
    raw = _FakeRaw(tmp_path)
    raw.verifier_env = declared
    return TaskSpec(id="tau3-bench/retail-12", instruction="judge me",
                    extra={"raw": raw})


def test_the_declared_verifier_env_reaches_the_oracle_exec(tmp_path, monkeypatch):
    monkeypatch.setenv("ASP_JUDGE_KEY", "sk-test")
    monkeypatch.setenv("AGENTSYSPERF_TASK_ENV_ALLOW", "ASP_JUDGE_KEY")
    task = _task_with_verifier_env(
        tmp_path,
        {"OPENAI_API_KEY": "${ASP_JUDGE_KEY}", "TAU2_NL_ASSERTIONS_MODEL": "gpt-4o"},
    )
    env = _ScriptedEnv(script_rc=0, reward="1")
    TerminalBenchAdapter()._run_oracle(task, env)

    script_env = next(e for c, e in zip(env.commands, env.envs) if "test.sh" in c)
    assert script_env == {
        "OPENAI_API_KEY": "sk-test",          # ${...} resolved from the host
        "TAU2_NL_ASSERTIONS_MODEL": "gpt-4o",  # literals pass through
    }


def test_a_default_in_the_template_needs_no_host_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("ASP_JUDGE_MODEL", raising=False)
    task = _task_with_verifier_env(tmp_path, {"MODEL": "${ASP_JUDGE_MODEL:-gpt-4o}"})
    env = _ScriptedEnv(script_rc=0, reward="1")
    TerminalBenchAdapter()._run_oracle(task, env)
    assert env.envs[0] == {"MODEL": "gpt-4o"}


def test_a_task_declaring_nothing_passes_no_env(tmp_path):
    """The common case — most TB2 tasks have an empty [verifier.env]."""
    env = _ScriptedEnv(script_rc=0, reward="1")
    TerminalBenchAdapter()._run_oracle(_harbor_task(tmp_path), env)
    assert env.envs and all(e is None for e in env.envs)


def test_an_unsatisfiable_verifier_env_aborts_before_scoring(tmp_path, monkeypatch):
    """Abort, don't degrade: grading without the judge's key invents a verdict."""
    monkeypatch.delenv("ASP_MISSING_JUDGE_KEY", raising=False)
    task = _task_with_verifier_env(tmp_path, {"OPENAI_API_KEY": "${ASP_MISSING_JUDGE_KEY}"})
    env = _ScriptedEnv(script_rc=0, reward="1")
    with pytest.raises(RuntimeError, match="cannot satisfy"):
        TerminalBenchAdapter()._run_oracle(task, env)
    assert not env.commands, "must not run the test script it cannot grade with"


# ── tests/ upload wiring (no Docker) ────────────────────────────────────────
#
# The oracle has to reach the environment (or every task scores 0) but must not
# reach it while the agent is running (or the agent can read the answer:
# SWE-bench's tests/config.json carries the gold patch). So `start()` creates the
# log tree only, and the adapter stages tests/ in the commit phase.

class _RecordingHarborEnv:
    """Minimal stand-in for Harbor's DockerEnvironment."""

    def __init__(self) -> None:
        self.uploads: List[Tuple[Any, str]] = []
        self.commands: List[str] = []

    async def start(self, force_build: bool = False) -> None:
        return None

    async def upload_dir(self, source_dir: Any, target_dir: str) -> None:
        self.uploads.append((source_dir, target_dir))

    async def exec(self, command: str, **kw: Any) -> EnvironmentResult:
        self.commands.append(command)
        return EnvironmentResult(return_code=0)

    async def stop(self, delete: bool = False) -> None:
        return None


def _minimal_task_dir(root: Path, *, with_tests: bool) -> Path:
    """Build the smallest tree harbor's Task() will load.

    ``with_tests=False`` also flips the verifier to SEPARATE mode: harbor's own
    ``Task._validate_tests`` refuses to load a shared-verifier task that has no
    ``tests/test.sh``, so a task legitimately lacking one is always a
    separate-verifier task.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "task.toml").write_text(
        'version = "1.0"\n'
        "[task]\n"
        'name = "terminal-bench/fake"\n'
        'description = "fake"\n'
        "[environment]\n"
        'docker_image = "example/fake:latest"\n'
        "cpus = 1\n"
        "memory_mb = 1024\n"
        + ("" if with_tests else '[verifier]\nenvironment_mode = "separate"\n')
    )
    (root / "instruction.md").write_text("do the thing\n")
    (root / "environment").mkdir(exist_ok=True)
    (root / "environment" / "Dockerfile").write_text("FROM example/fake:latest\n")
    if with_tests:
        (root / "tests").mkdir(exist_ok=True)
        (root / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    return root


def _start_with_recording_env(monkeypatch, task_dir: Path) -> _RecordingHarborEnv:
    from harbor.environments.factory import EnvironmentFactory
    from agentsysperf.benchmarks.environments.harbor import (
        create_harbor_environment,
    )

    recorder = _RecordingHarborEnv()
    monkeypatch.setattr(
        EnvironmentFactory, "create_environment",
        staticmethod(lambda **kw: recorder), raising=True,
    )
    env = create_harbor_environment(task_path=task_dir, session_id="t")
    asyncio.run(env.start())
    return recorder


def test_start_does_not_upload_tests_where_the_agent_could_read_them(
    monkeypatch, tmp_path
):
    """The answer key must not be in the environment while the agent runs."""
    task_dir = _minimal_task_dir(tmp_path / "task", with_tests=True)
    rec = _start_with_recording_env(monkeypatch, task_dir)
    assert rec.uploads == []


def test_start_creates_the_logs_tree(monkeypatch, tmp_path):
    """Harbor test scripts redirect into /logs/verifier; it must exist."""
    task_dir = _minimal_task_dir(tmp_path / "task", with_tests=True)
    rec = _start_with_recording_env(monkeypatch, task_dir)
    assert any("/logs/verifier" in c for c in rec.commands)


class _StagingEnv:
    """Records the staging plans an adapter hands the environment."""

    def __init__(self) -> None:
        self.plans: List[Any] = []

    async def stage(self, plan: Any) -> None:
        self.plans.append(plan)


def test_the_adapter_stages_tests_to_slash_tests_at_verify_time(tmp_path):
    task_dir = _minimal_task_dir(tmp_path / "task", with_tests=True)
    env = _StagingEnv()
    TerminalBenchAdapter()._stage_oracle(_harbor_task(task_dir), env)

    (plan,) = env.plans
    assert [t for _, t in plan.uploads] == ["/tests"], (
        "tests/ must be uploaded — the adapter's oracle runs /tests/test.sh and "
        "Harbor does not mount it for us"
    )
    src = next(s for s, t in plan.uploads if t == "/tests")
    assert Path(src).name == "tests"


def test_verify_staging_warns_but_survives_a_task_with_no_tests(tmp_path, caplog):
    task_dir = _minimal_task_dir(tmp_path / "task", with_tests=False)
    env = _StagingEnv()
    with caplog.at_level("WARNING"):
        TerminalBenchAdapter()._stage_oracle(_harbor_task(task_dir), env)
    assert not env.plans
    assert any("cannot score" in r.getMessage() for r in caplog.records), \
        "a missing tests/ must be loud, not silent"


def test_verify_staging_aborts_on_an_environment_that_cannot_stage(tmp_path):
    """A silent skip here is a guaranteed 0 on every task in the run."""
    task_dir = _minimal_task_dir(tmp_path / "task", with_tests=True)
    with pytest.raises(RuntimeError, match="cannot stage the oracle"):
        TerminalBenchAdapter()._stage_oracle(_harbor_task(task_dir), _FakeEnv(0))


# ── Docker end-to-end: a correct solution must score 1.0 ────────────────────

_E2E = os.environ.get("AGENTSYSPERF_ORACLE_E2E") == "1"
_CACHE = Path.home() / ".cache/harbor/tasks/packages/terminal-bench/overfull-hbox"


def _cached_overfull_hbox() -> Optional[Path]:
    if not _CACHE.is_dir():
        return None
    for d in sorted(_CACHE.iterdir()):
        if (d / "task.toml").is_file() and (d / "solution" / "solve.sh").is_file():
            return d
    return None


@pytest.mark.skipif(not _E2E, reason="set AGENTSYSPERF_ORACLE_E2E=1 (builds a container, ~2 min)")
@pytest.mark.skipif(_cached_overfull_hbox() is None, reason="overfull-hbox not in the harbor cache")
def test_oracle_scores_the_tasks_own_solution_as_pass():
    """Ground truth: the task's own solve.sh is a perfect agent; oracle → reward 1."""
    from agentsysperf.benchmarks.environments.harbor import (
        create_harbor_environment,
    )

    task_dir = _cached_overfull_hbox()
    assert task_dir is not None

    async def _run() -> Tuple[int, str]:
        env = create_harbor_environment(task_path=task_dir, session_id="oracle_e2e")
        try:
            await env.start()
            solve = (task_dir / "solution" / "solve.sh").read_text()
            await env.exec(
                "mkdir -p /solution && cat > /solution/solve.sh <<'ASP_EOF'\n"
                + solve + "\nASP_EOF",
                timeout_sec=30,
            )
            s = await env.exec("bash /solution/solve.sh", timeout_sec=900)
            assert s.return_code == 0, f"solve.sh failed: {s.stderr[-800:]}"
            o = await env.exec("bash /tests/test.sh", timeout_sec=600)
            r = await env.exec("cat /logs/verifier/reward.txt", timeout_sec=15)
            return o.return_code, (r.stdout or "").strip()
        finally:
            await env.stop()

    rc, reward = asyncio.run(_run())
    assert rc == 0, f"oracle rejected a known-correct solution (exit {rc})"
    assert reward == "1", f"reward.txt = {reward!r}, expected '1'"
