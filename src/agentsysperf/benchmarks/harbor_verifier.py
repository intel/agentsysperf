#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Score a Harbor task by delegating to ``harbor.verifier.Verifier``.

:mod:`agentsysperf.benchmarks.harbor_scoring` reimplements the Harbor verifier
contract with two execs (``bash /tests/test.sh``, then ``cat reward.txt``). It
works, and it is still the path for environments that are not Harbor
environments. But a reimplementation of somebody else's contract drifts, and
this project has already paid for that twice: once when ``tests/`` was never
uploaded (every task scored 0 on exit 127) and once when the exit code was read
as the verdict (every task that merely ran scored 1: Terminal-Bench's reward
file, not the test script's exit code, is the verdict). Both bugs are *upstream
behaviours we had not copied*.

So this module hands the job to Harbor. What comes back for free:

* **Tests upload semantics** — per-OS ``test.{sh,bat}`` discovery, multi-step
  ``tests/`` merging, and the ``chmod +x`` Harbor does as root.
* **Verifier env** — the ``task.config.verifier.env | verifier_env |
  override_env`` merge and ``resolve_env_vars`` template handling.
* **The whole ``/logs/verifier`` tree on the host.** Harbor sees
  ``capabilities.mounted is False`` for a pod and downloads the directory to
  ``trial_paths.verifier_dir``, so a run keeps the CTRF results and
  ``test-stdout.txt`` as artifacts. The hand-rolled path kept one number.
* **Reward file precedence and refusal** — ``reward.json`` over ``reward.txt``,
  and an exception rather than a guess when neither is readable.

Both paths share the same fallback order. With no reward file, Harbor raises
``RewardFileNotFoundError``; the downloaded tree's CTRF report then supplies the
verdict, as ``run_harbor_oracle`` does in the environment, and without one the
task is UNSCORED. Neither path falls back to the test script's exit status: a
Harbor ``test.sh`` exits 0 whether its assertions passed or not, so that
fallback could only ever manufacture a pass.

One deliberate difference from the legacy path: **verdict sources are
prefixed** ``harbor:`` (``harbor:reward.txt``, ``harbor:reward.json``,
``harbor:ctrf.json``), so a stored result says which scorer produced it and an
A/B between the two paths is readable after the fact.

The delegation seam is :class:`SupportsHarborVerifier`: an environment backend
that can expose itself to Harbor returns the environment *and* the
``TrialPaths`` those artifacts belong to, because the two have to agree. The
Kubernetes pod backend implements it (see
``SandboxPodEnvironment.harbor_verifier_target``). The Docker backend
deliberately does not yet: ``DockerEnvironment.capabilities.mounted is True``,
but ``create_harbor_environment`` passes no ``mounts``, so Harbor would skip the
download and then find no ``reward.txt`` on the host — every Docker task would
come back unscored. Wiring it needs the three ``ServiceVolumeConfig`` binds
Harbor's own ``trial.py::_agent_env_mounts`` supplies.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, runtime_checkable

from agentsysperf.benchmarks.harbor_scoring import (
    OracleVerdict,
    parse_ctrf,
    reduce_rewards,
)

logger = logging.getLogger(__name__)

#: How much of a failing test script's output to log. Same budget as
#: ``harbor_scoring._log_failing_output`` — enough for a traceback.
_TAIL_CHARS = 1500


@dataclass(frozen=True)
class HarborVerifierTarget:
    """What an environment must hand over to be verified by Harbor.

    ``environment`` is a ``harbor.environments.base.BaseEnvironment`` and
    ``trial_paths`` a ``harbor.models.trial.paths.TrialPaths``. They travel
    together because the reward files are read from the second after being
    downloaded out of the first: a mismatched pair reads a stale verdict, or
    none.
    """

    environment: Any
    trial_paths: Any


@runtime_checkable
class SupportsHarborVerifier(Protocol):
    """Environment backends that can be driven by ``harbor.verifier.Verifier``."""

    def harbor_verifier_target(
        self,
        *,
        task: Any,
        trial_dir: Path,
        session_id: str,
        timeout_sec: Optional[float] = None,
        polled_exec: bool = False,
    ) -> HarborVerifierTarget:
        """Expose this environment to Harbor. *task* is a ``harbor`` ``Task``.

        ``polled_exec`` lets a backend run long commands detached; the verifier
        and Terminus-2 set it.
        """
        ...


def verify_with_harbor(
    env: SupportsHarborVerifier,
    *,
    task_path: Path,
    task_id: str,
    trial_dir: Path,
    session_id: str,
    verifier_env: Optional[Dict[str, str]] = None,
    timeout_sec: Optional[float] = None,
) -> OracleVerdict:
    """Run Harbor's own verifier against *env* and reduce its result.

    Parameters
    ----------
    task_path:
        The Harbor task directory (what ``list_tasks`` recorded as the handle).
    trial_dir:
        Host directory for this task's trial artifacts. The verifier's
        downloaded ``/logs/verifier`` lands in ``trial_dir/verifier``.
    timeout_sec:
        Overall bound on verification. Defaults to the task's
        ``[verifier].timeout_sec`` — Harbor's ``verify()`` applies no timeout of
        its own, and its own trial wraps the call the same way.

    Never raises for a task-level failure: every failure mode returns UNSCORED
    with a source naming it, so a harness fault is distinguishable from a
    reward of 0 after the run. Configuration faults that no verdict could
    survive (a separate verifier container, a non-root verifier user) do raise —
    scoring those anyway would report a verdict the verifier never reached.
    """
    from harbor.models.task.task import Task
    from harbor.verifier.verifier import (
        AddTestsDirError,
        DownloadVerifierDirError,
        RewardFileEmptyError,
        RewardFileNotFoundError,
        Verifier,
        VerifierOutputParseError,
    )

    from agentsysperf.benchmarks import task_env
    from agentsysperf.benchmarks.environments.base import environment_cancelled

    # Harbor's Verifier resolves the task's own env templates from this process's
    # environment; resolve them under our policy first, so nothing is left for it.
    task = task_env.sanitize(Task(Path(task_path)))
    _require_shared_verifier(task, task_id)
    _require_root_verifier(task, task_id)

    timeout = float(timeout_sec or task.config.verifier.timeout_sec)
    target = env.harbor_verifier_target(
        task=task,
        trial_dir=Path(trial_dir),
        session_id=session_id,
        timeout_sec=timeout,
        polled_exec=True,
    )
    verifier = Verifier(
        task=task,
        trial_paths=target.trial_paths,
        environment=target.environment,
        verifier_env=verifier_env,
    )
    logger.info(
        "Delegating verification of %s to harbor.verifier.Verifier "
        "(timeout %.0fs, artifacts -> %s)",
        task_id, timeout, target.trial_paths.verifier_dir,
    )

    try:
        result = asyncio.run(
            _verify(verifier, target.environment, timeout_sec=timeout)
        )
    except asyncio.TimeoutError:
        logger.error(
            "harbor verifier for %s exceeded %.0fs — UNSCORED, and this is a "
            "harness/timeout fault, not a task failure",
            task_id, timeout,
        )
        return OracleVerdict(None, "harbor_verifier_timeout")
    except AddTestsDirError:
        logger.error("harbor verifier could not upload tests/ for %s — UNSCORED",
                     task_id, exc_info=True)
        return OracleVerdict(None, "harbor_tests_upload_failed")
    except DownloadVerifierDirError:
        if environment_cancelled(env):
            # The task's cap or cancel_task let the pod go under the download: the
            # task's status already says so, and the traceback is that teardown's.
            logger.warning(
                "harbor verifier for %s was cut by the task's cancel before "
                "/logs/verifier was downloaded — UNSCORED", task_id,
            )
        else:
            logger.error(
                "harbor verifier ran for %s but its /logs/verifier could not be "
                "downloaded — UNSCORED (the reward is in the pod, unreachable)",
                task_id, exc_info=True,
            )
        return OracleVerdict(None, "harbor_verifier_download_failed")
    except RewardFileNotFoundError:
        ctrf = _ctrf_verdict(task_id, target.trial_paths)
        if ctrf is not None:
            return ctrf
        logger.error(
            "harbor verifier for %s wrote no reward file — UNSCORED. The test "
            "script died before grading; see %s",
            task_id, target.trial_paths.verifier_dir, exc_info=True,
        )
        _log_verifier_output(task_id, target.trial_paths)
        return OracleVerdict(None, "harbor_no_reward_file")
    except (RewardFileEmptyError, VerifierOutputParseError):
        logger.error(
            "harbor verifier for %s wrote a reward file we cannot read — UNSCORED",
            task_id, exc_info=True,
        )
        return OracleVerdict(None, "harbor_reward_unparseable")
    except Exception:  # noqa: BLE001 — a harness fault must not read as a 0
        logger.error("harbor verifier failed for %s — UNSCORED", task_id,
                     exc_info=True)
        return OracleVerdict(None, "harbor_verifier_failed")

    source = (
        "harbor:reward.json"
        if target.trial_paths.reward_json_path.exists()
        else "harbor:reward.txt"
    )
    reward = reduce_rewards(result.rewards) if result.rewards is not None else None
    if reward is None:
        logger.error(
            "harbor verifier for %s returned rewards we cannot reduce to one "
            "number (%r) — UNSCORED",
            task_id, result.rewards,
        )
        return OracleVerdict(None, source)
    if reward != 1.0:
        _log_verifier_output(task_id, target.trial_paths)
    return OracleVerdict(reward, source)


async def _verify(verifier: Any, environment: Any, *, timeout_sec: float) -> Any:
    """Create the log tree, then run the verifier under one overall bound.

    ``ensure_dirs`` is Harbor's own primitive and is needed because nothing else
    creates ``/logs/verifier`` on this path: Harbor's trial creates it as a
    mount target, and the legacy oracle staging plan created it with ``mkdirs``.
    A Terminal-Bench ``test.sh`` redirects into that directory and dies on the
    redirect, not the assertion, when it is absent.
    """
    from harbor.models.trial.paths import EnvironmentPaths

    env_paths = EnvironmentPaths.for_os(environment.os)
    await environment.ensure_dirs(
        [env_paths.verifier_dir, env_paths.agent_dir, env_paths.artifacts_dir]
    )
    return await asyncio.wait_for(verifier.verify(), timeout=timeout_sec)


def _require_shared_verifier(task: Any, task_id: str) -> None:
    """Refuse a task whose verifier wants its own container.

    ``environment_mode = "separate"`` means Harbor's trial provisions a second
    environment for grading. This path verifies inside the agent's environment,
    which for such a task is the wrong filesystem — the verdict would be about
    a container the task never asked for.
    """
    from harbor.models.task.config import VerifierEnvironmentMode

    verifier = task.config.verifier
    separate = verifier.environment_mode == VerifierEnvironmentMode.SEPARATE or (
        verifier.environment_mode is None and verifier.environment is not None
    )
    if separate:
        raise RuntimeError(
            f"{task_id} declares a separate verifier environment, which this "
            "path cannot provision: it verifies inside the agent's environment. "
            "Run this task through Harbor's own trial, or add separate-verifier "
            "support to the delegation seam."
        )


def _require_root_verifier(task: Any, task_id: str) -> None:
    """Refuse a ``[verifier].user`` the sandbox runtime cannot honour.

    Harbor's own ``hf_sandbox`` provider logs a debug line and runs as the
    container user anyway. Abort instead: a verifier that was told to drop
    privileges and silently kept root may pass on files the task's user could
    not have written.
    """
    user = task.config.verifier.user
    if user is not None and str(user).strip() not in ("root", "0"):
        raise RuntimeError(
            f"{task_id} declares [verifier].user = {user!r}, which the sandbox "
            "runtime cannot honour — its /execute API takes a command and no "
            "user. Scoring it as root would report a verdict for a run that "
            "never happened as specified."
        )


def _ctrf_verdict(task_id: str, trial_paths: Any) -> Optional[OracleVerdict]:
    """The verdict in the downloaded CTRF report, or None if there is no report.

    Called only when Harbor found no reward file. A report that exists but
    yields no verdict (0 tests, unparseable) is UNSCORED under its own source,
    the same as ``run_harbor_oracle``'s ``(None, "ctrf.json")``.
    """
    path = Path(trial_paths.verifier_dir) / "ctrf.json"
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    if not text.strip():
        return None
    reward = parse_ctrf(text)
    if reward is None:
        logger.error(
            "harbor verifier for %s wrote no reward file and %s yields no "
            "verdict — UNSCORED", task_id, path,
        )
        return OracleVerdict(None, "harbor:ctrf.json")
    logger.info(
        "harbor verifier for %s wrote no reward file; verdict from %s: reward=%s",
        task_id, path, reward,
    )
    if reward != 1.0:
        _log_verifier_output(task_id, trial_paths)
    return OracleVerdict(reward, "harbor:ctrf.json")


def _log_verifier_output(task_id: str, trial_paths: Any) -> None:
    """Log the tail of a non-passing verifier's captured stdout.

    Harbor's ``build_execution_command`` redirects the test script's output into
    the environment (``(… ) > /logs/verifier/test-stdout.txt 2>&1``), so the
    exec's own stdout is empty and the script's account of *why* it failed is in
    the downloaded file. Reading it here is what makes a 0 diagnosable — the
    tail is what named the PYTHONPATH leak that had cost three runs.
    """
    path = trial_paths.test_stdout_path
    try:
        tail = path.read_text(errors="replace")[-_TAIL_CHARS:].strip()
    except OSError:
        logger.debug("no verifier stdout at %s", path)
        return
    if tail:
        logger.warning(
            "harbor verifier for %s did not pass; %s tail:\n%s", task_id, path, tail
        )


__all__ = [
    "HarborVerifierTarget",
    "SupportsHarborVerifier",
    "verify_with_harbor",
]
