#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""AgentInvoker that runs a Harbor task's own solution — the control agent.

Every benchmark number this repo produces needs a control that separates "the
agent failed" from "the harness never gave any agent a chance to pass". Harbor
tasks ship one: ``solution/solve.sh``, a known-correct patch. Driving it through
the *same* adapter, environment and oracle as a real agent turns the whole path
into a testable claim — reward 1.0 means provisioning, staging, workdir handling
and scoring all work, and anything less is a harness bug, not a model result.

Two things it is deliberately not:

* **not an agent** — no LLM, no turns, so a control run's ``reason`` phase is
  empty by construction and its latency is not comparable to a trial's;
* **not a scorer** — it reports what ``solve.sh`` exited with, and the adapter's
  oracle still decides the verdict. A solution script that "succeeds" while the
  tests fail must show up as reward 0, not as a pass.

The solution script is supplied by the caller (``solution_for``) because the
adapter hands an invoker only ``metadata["task_id"]``; the task's directory is
known to whoever loaded the dataset.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from agentsysperf.benchmarks.phase_spans import phase_span
from agentsysperf.benchmarks.staging import StagingPlan

logger = logging.getLogger(__name__)

#: Where the solution lands in the environment. Not under the task's workdir:
#: a stray file in the repo would show up in ``git status`` and some tasks'
#: tests notice.
REMOTE_SOLUTION = "/solution/solve.sh"

#: Harbor tasks name the script one of these, under ``solution/``.
SOLUTION_NAMES = ("solve.sh", "solution.sh")


def solution_script(task_path: Path) -> Optional[Path]:
    """The task's solution script, or None if it ships no solution."""
    for name in SOLUTION_NAMES:
        candidate = Path(task_path) / "solution" / name
        if candidate.is_file():
            return candidate
    return None


@dataclass
class OracleTrial:
    """What the control agent did. Never a verdict — see the module docstring."""

    passed: bool = False
    reward: float = 0.0
    error: Optional[str] = None
    num_commands: int = 1
    num_turns: int = 1
    submitted: bool = True
    stdout_tail: str = ""
    extra: dict = field(default_factory=dict)


class OracleAgentInvoker:
    """Stages a task's ``solve.sh`` into the environment and runs it.

    Parameters
    ----------
    solution_for:
        ``task_id -> Path | None``. Usually ``{id: path}.get`` built from the
        same tasks the adapter was given.
    timeout_sec:
        Ceiling on the solution script. SWE-bench solutions patch and rebuild,
        so this is minutes, not seconds.
    """

    def __init__(
        self,
        *,
        solution_for: Callable[[str], Optional[Path]],
        timeout_sec: float = 900.0,
    ) -> None:
        self._solution_for = solution_for
        self._timeout_sec = timeout_sec

    def invoke(
        self,
        instruction: str,
        *,
        environment: Any = None,
        metadata: Optional[Mapping[str, Any]] = None,
        session_hint: Optional[str] = None,
        run_context: Any = None,
    ) -> OracleTrial:
        """Run the control agent for one task."""
        task_id = str((metadata or {}).get("task_id") or session_hint or "")
        script = self._solution_for(task_id)
        if script is None:
            # Not an exception: a dataset with some unsolved tasks should still
            # produce a run, with those rows visibly unattempted.
            logger.error(
                "OracleAgentInvoker: no solution script for %s — nothing to run, "
                "so this task cannot demonstrate a passing path", task_id,
            )
            return OracleTrial(error=f"no solution script for {task_id}")

        _stage(environment, StagingPlan(uploads=((Path(script), REMOTE_SOLUTION),)))

        # Tagged ``act``: the solution is tool execution in the environment, and
        # a control run has no ``reason`` phase at all. Skipping the tag would
        # leave the whole trial outside the phase breakdown.
        with phase_span(run_context, task_id, "act", kind="execution"):
            result = _exec(environment, f"bash {REMOTE_SOLUTION}", self._timeout_sec)

        rc = getattr(result, "return_code", 1)
        tail = (getattr(result, "stdout", "") or getattr(result, "stderr", ""))[-2000:]
        if rc != 0:
            logger.error(
                "OracleAgentInvoker: %s exited %s for %s: %s",
                REMOTE_SOLUTION, rc, task_id, tail[-600:],
            )
        return OracleTrial(
            passed=rc == 0,
            reward=1.0 if rc == 0 else 0.0,
            error=None if rc == 0 else f"solve.sh exited {rc}",
            stdout_tail=tail,
            extra={"solution_script": str(script), "solve_rc": rc},
        )


def _stage(env: Any, plan: StagingPlan) -> None:
    """Apply *plan* to *env*, whichever calling convention it has."""
    stage = getattr(env, "stage", None)
    if stage is None:
        raise RuntimeError(
            f"{type(env).__name__} cannot stage a solution script: no stage() "
            "method, so the control agent would run nothing and the run would "
            "look like a total failure"
        )
    if inspect.iscoroutinefunction(stage):
        import asyncio

        asyncio.run(stage(plan))
    else:
        stage(plan)


def _exec(env: Any, command: str, timeout_sec: float) -> Any:
    """Run *command* in *env*, sync or async."""
    from agentsysperf.benchmarks.environments.base import SyncEnvironmentWrapper

    # polled: past AGENTSYSPERF_EXEC_POLL_ABOVE_S the solution waits in the pod
    # (k8s sandbox), so no request outlives the router's wait for an answer.
    return SyncEnvironmentWrapper(env).exec(command, timeout_sec=timeout_sec, polled=True)


__all__ = [
    "REMOTE_SOLUTION",
    "SOLUTION_NAMES",
    "OracleAgentInvoker",
    "OracleTrial",
    "solution_script",
]
