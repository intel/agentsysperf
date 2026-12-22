#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What the control agent must do, and must not claim.

The control agent exists to tell "the agent failed" apart from "the harness
cannot pass anything". That only works if it (a) really puts the task's solution
in the environment and runs it, and (b) never reports a verdict of its own — the
adapter's oracle does that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Mapping, Optional

import pytest

from agentsysperf.benchmarks.environments.base import EnvironmentResult
from agentsysperf.testing.oracle_invoker import (
    REMOTE_SOLUTION,
    OracleAgentInvoker,
    solution_script,
)


class _Env:
    def __init__(self, rc: int = 0) -> None:
        self.rc = rc
        self.plans: List[Any] = []
        self.commands: List[str] = []

    async def stage(self, plan: Any) -> None:
        self.plans.append(plan)

    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        self.commands.append(command)
        return EnvironmentResult(stdout="patching\n", return_code=self.rc)


def _task_with_solution(tmp_path: Path, name: str = "solve.sh") -> Path:
    (tmp_path / "solution").mkdir()
    script = tmp_path / "solution" / name
    script.write_text("#!/bin/bash\npatch -p1 < /dev/null\n")
    return script


def _invoke(env: _Env, script: Optional[Path], task_id: str = "swe/inst"):
    invoker = OracleAgentInvoker(solution_for=lambda _id: script)
    return invoker.invoke("fix it", environment=env, metadata={"task_id": task_id})


def test_it_stages_the_solution_and_runs_it(tmp_path):
    script = _task_with_solution(tmp_path)
    env = _Env()
    result = _invoke(env, script)
    assert env.plans[0].uploads == ((script, REMOTE_SOLUTION),)
    assert f"bash {REMOTE_SOLUTION}" in env.commands
    assert result.passed is True and result.extra["solve_rc"] == 0


def test_a_failing_solution_is_reported_as_a_failure(tmp_path):
    """A solve.sh that cannot apply is a harness/dataset problem, not a pass."""
    env = _Env(rc=1)
    result = _invoke(env, _task_with_solution(tmp_path))
    assert result.passed is False and result.reward == 0.0
    assert result.error and "exited 1" in result.error


def test_a_task_with_no_solution_runs_nothing(tmp_path):
    """Some datasets ship unsolved tasks; the run must still happen, visibly."""
    env = _Env()
    result = _invoke(env, None)
    assert result.passed is False
    assert env.commands == [] and env.plans == []
    assert result.error and "no solution script" in result.error


def test_an_environment_that_cannot_stage_aborts(tmp_path):
    class _NoStage:
        async def exec(self, command: str, **kw: Any) -> EnvironmentResult:
            return EnvironmentResult(return_code=0)

    with pytest.raises(RuntimeError, match="cannot stage a solution"):
        OracleAgentInvoker(solution_for=lambda _id: _task_with_solution(tmp_path)).invoke(
            "fix it", environment=_NoStage(), metadata={"task_id": "t"}
        )


def test_solution_script_finds_either_harbor_name(tmp_path):
    assert solution_script(tmp_path) is None
    script = _task_with_solution(tmp_path, name="solution.sh")
    assert solution_script(tmp_path) == script
