#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Scoring against the Harbor task contract.

Harbor tasks — *all* of them, whichever benchmark packaged them — declare their
verdict the same way: a test script at ``/tests/test.sh`` writes a reward into
``/logs/verifier/reward.json`` or ``/logs/verifier/reward.txt``, and
``harbor.verifier.Verifier`` reads that file. Nothing in that contract is
Terminal-Bench-specific, so this module is benchmark-neutral and a second
Harbor-packaged benchmark (SWE-bench, tau3) needs no copy of it.

Two properties of the contract are load-bearing and easy to get wrong:

1. **The exit code is not the verdict.** A Harbor ``test.sh`` typically ends
   ``if [ $? -eq 0 ]; then echo 1 > reward.txt; else echo 0 > reward.txt; fi``,
   and that ``if`` always succeeds — so the script exits 0 even when its pytest
   failed. Measured against an untouched fix-git repo: ``2 failed``,
   ``reward.txt == "0"``, exit code ``0``. Trusting the exit code reports a
   PASS for any script that merely ran.
2. **Rewards are floats, not flags.** Harbor's own ``_parse_reward_text`` is
   ``float(...)``, and ``reward.json`` is an arbitrary ``{key: number}`` map
   reduced by a dataset ``metric``. A parse that accepts only ``"1"``/``"0"``
   silently returns "no verdict" for partial credit, and a caller that then
   falls back to the exit code turns half credit into a pass.

When a reward cannot be reduced to one number, the answer here is UNSCORED
(``reward is None``) rather than a guess — same refusal Harbor makes by raising
``RewardFileEmptyError`` / ``RewardFileNotFoundError``.

When no reward file exists at all, the one fallback is pytest's CTRF report,
which the stock ``test.sh`` writes to ``/logs/verifier/ctrf.json`` before its
reward branch: a script that died between pytest and ``echo N > reward.txt``
still leaves the per-test outcome. With neither, the task is UNSCORED. The exit
code is never the fallback, for the reason in (1).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping, NamedTuple, Optional, Protocol, Tuple

logger = logging.getLogger(__name__)

#: Where :meth:`HarborEnvironmentAdapter._stage_tests` puts the task's tests/.
HARBOR_TEST_SCRIPT = "/tests/test.sh"
HARBOR_REWARD_JSON = "/logs/verifier/reward.json"
HARBOR_REWARD_TXT = "/logs/verifier/reward.txt"
#: pytest's CTRF report. Read only when neither reward file exists.
HARBOR_CTRF_JSON = "/logs/verifier/ctrf.json"

#: Exit 127 is the shell's "command not found" — the test script itself is
#: absent, which is a harness fault and not a task failure.
_EXIT_COMMAND_NOT_FOUND = 127

#: How much of a failing test script's output to log. Enough for a traceback.
_TAIL_CHARS = 1500


class OracleVerdict(NamedTuple):
    """What the oracle concluded, and where the conclusion came from.

    ``reward is None`` means UNSCORED — the harness could not obtain a verdict.
    ``source`` names the evidence (``reward.json``, ``reward.txt``,
    ``ctrf.json``, or ``exit_code`` for an inline oracle command) or the
    failure mode (``missing_test_script``, ``exec_failed``,
    ``no_reward_file``); it is None only when the task declares no oracle at
    all.
    Returned rather than stashed on the adapter because one adapter instance
    scores many tasks concurrently across threads.
    """

    reward: Optional[float]
    source: Optional[str]


UNSCORED = OracleVerdict(None, None)


class ExecFn(Protocol):
    """Runs one command in the task environment.

    Returns an object with ``return_code``/``stdout``/``stderr``, or None if the
    environment exposes no exec at all (the standalone/no-op backends).
    """

    def __call__(self, command: str, *, timeout_sec: float) -> Any: ...


def run_harbor_oracle(
    exec_fn: ExecFn,
    *,
    task_id: str,
    test_script: str = HARBOR_TEST_SCRIPT,
    timeout_sec: float = 300.0,
) -> OracleVerdict:
    """Run a Harbor task's test script and read its reward file."""
    logger.info("Running Harbor oracle for %s: %s", task_id, test_script)
    res = exec_fn(f"bash {test_script}", timeout_sec=timeout_sec)
    if res is None:
        logger.warning("harbor oracle exec failed for %s", task_id)
        return OracleVerdict(None, "exec_failed")

    if res.return_code == _EXIT_COMMAND_NOT_FOUND:
        # Returning 0.0 here is what turned every task into a confident 0
        # before the tests/ upload landed. Return None so the caller falls back
        # to the agent's verdict and the cell reads as UNSCORED.
        logger.error(
            "%s is missing in the container for %s (exit 127) — harness fault, "
            "NOT a task failure. Scoring falls back to the agent's own verdict "
            "and this task is UNSCORED.",
            test_script, task_id,
        )
        return OracleVerdict(None, "missing_test_script")

    reward, source = read_reward_value(exec_fn)
    if source is None:
        # No reward file at all: the script died before writing one. Its CTRF
        # report is the same evidence a human would read next. A reward file
        # that exists but is unusable does not get here: that is a task we
        # cannot reduce, and a pass/fail from pytest would be a guess about it.
        reward, source = read_ctrf_verdict(exec_fn)
        if reward is not None:
            logger.info(
                "Oracle verdict for %s from %s (no reward file): reward=%s",
                task_id, source, reward,
            )
    if reward is not None:
        if reward != 1.0:
            _log_failing_output(task_id, res)
        return OracleVerdict(reward, source)
    if source is not None:
        # A reward file (or, with none, a CTRF report) exists but we cannot
        # reduce it to one verdict: empty, non-numeric, a multi-key
        # reward.json, or a CTRF report with no tests. Falling back to the
        # exit code here would report a pass for a script that ran and failed —
        # UNSCORED is the only honest answer.
        logger.error(
            "%s for %s is present but unusable — task is UNSCORED", source, task_id,
        )
        return OracleVerdict(None, source)
    # Nothing readable. The test script ran (we have its exit code) but left no
    # verdict anywhere, so we genuinely do not know. Do NOT fall back to the
    # exit code: it is 0 even when the tests fail.
    logger.error(
        "no readable verdict for %s (%s / %s / %s); %s exited %d, but its exit "
        "code is NOT the verdict. Marking this task UNSCORED rather than "
        "guessing.",
        task_id, HARBOR_REWARD_JSON, HARBOR_REWARD_TXT, HARBOR_CTRF_JSON,
        test_script, res.return_code,
    )
    return OracleVerdict(None, "no_reward_file")


def _log_failing_output(task_id: str, res: Any) -> None:
    """Log the end of a test script that reported a non-passing reward.

    Without this, a 0 is a bare number: the script's own account of why is thrown
    away, and the only way to recover it is to rebuild the environment by hand.
    That cost three runs to diagnose a harness bug (the pod exported PYTHONPATH
    into the task, so pytest could not start) which the tail named immediately.
    Bounded and at WARNING because on a real benchmark most tasks fail.
    """
    tail = ((res.stdout or "") + (res.stderr or ""))[-_TAIL_CHARS:].strip()
    if tail:
        logger.warning("oracle for %s did not pass; test output tail:\n%s",
                       task_id, tail)


def run_inline_oracle(
    exec_fn: ExecFn,
    *,
    task_id: str,
    command: str,
    timeout_sec: float = 60.0,
) -> OracleVerdict:
    """Score a task whose oracle is a single shell command (exit 0 = pass).

    Sample/synthetic tasks use this; Harbor-packaged tasks never do.
    """
    if not command:
        return UNSCORED
    res = exec_fn(command, timeout_sec=timeout_sec)
    if res is None:
        logger.warning("oracle skipped for %s (no exec on env)", task_id)
        return OracleVerdict(None, "exec_failed")
    return OracleVerdict(1.0 if res.return_code == 0 else 0.0, "exit_code")


def read_reward_value(
    exec_fn: ExecFn, *, timeout_sec: float = 30.0
) -> Tuple[Optional[float], Optional[str]]:
    """Read Harbor's reward file. Returns ``(value, source)``.

    Mirrors ``harbor.verifier.Verifier``: ``reward.json`` wins over
    ``reward.txt``, and both hold *floats*, not flags.

    ``source`` is None only when no reward file exists; when a file exists but
    cannot be reduced to a single number, ``value`` is None and ``source`` names
    the file, so the caller can distinguish "no verdict available" from "verdict
    unreadable".
    """
    res = exec_fn(f"cat {HARBOR_REWARD_JSON} 2>/dev/null", timeout_sec=timeout_sec)
    if res is not None and res.return_code == 0 and (res.stdout or "").strip():
        return parse_reward_json(res.stdout), "reward.json"

    res = exec_fn(f"cat {HARBOR_REWARD_TXT} 2>/dev/null", timeout_sec=timeout_sec)
    if res is None or res.return_code != 0:
        return None, None
    raw = (res.stdout or "").strip()
    if not raw:
        return None, "reward.txt"
    try:
        return float(raw), "reward.txt"
    except ValueError:
        logger.warning("reward.txt is not a number: %r", raw[:40])
        return None, "reward.txt"


def read_ctrf_verdict(
    exec_fn: ExecFn, *, timeout_sec: float = 30.0
) -> Tuple[Optional[float], Optional[str]]:
    """Read pytest's CTRF report. Returns ``(value, source)``.

    Same shape as :func:`read_reward_value`: ``source`` is None only when no
    report exists, and a report that exists but yields no verdict returns
    ``(None, "ctrf.json")``. Reward files win whenever they exist — they are
    Harbor's declared contract (``harbor.models.trial.paths``); CTRF is pytest's.
    """
    res = exec_fn(f"cat {HARBOR_CTRF_JSON} 2>/dev/null", timeout_sec=timeout_sec)
    if res is None or res.return_code != 0 or not (res.stdout or "").strip():
        return None, None
    return parse_ctrf(res.stdout), "ctrf.json"


def parse_ctrf(text: str) -> Optional[float]:
    """Reduce a CTRF report to 1.0 (no test failed) or 0.0, or None.

    Passes only when the run reported at least one test AND zero failures.
    ``tests > 0`` is load-bearing: a report with 0 tests and 0 failures is a
    collection error, which would otherwise read as a clean pass.
    """
    try:
        summary = json.loads(text)["results"]["summary"]
        total = int(summary.get("tests", 0))
        failed = int(summary.get("failed", 0))
    except (ValueError, KeyError, TypeError, AttributeError):
        logger.warning("ctrf.json is not a readable CTRF report")
        return None
    if total <= 0:
        logger.warning(
            "ctrf.json reports 0 tests — a collection error, not a pass"
        )
        return None
    return 1.0 if failed == 0 else 0.0


def parse_reward_json(text: str) -> Optional[float]:
    """Reduce a Harbor ``reward.json`` body to one reward, or None."""
    try:
        data = json.loads(text)
    except ValueError:
        logger.warning("reward.json is not valid JSON")
        return None
    return reduce_rewards(data)


def reduce_rewards(data: Any) -> Optional[float]:
    """Reduce a Harbor reward payload to one reward, or None.

    Harbor allows an arbitrary ``{key: number}`` map and leaves reduction to a
    dataset ``metric``. We only reduce the unambiguous shapes: a bare number, a
    map with a ``reward`` key, or a single-key map. Anything else is a
    multi-metric task we would be guessing about.

    Both scoring paths reduce here — the hand-rolled ``cat reward.json`` above
    and the delegated ``Verifier``, whose ``VerifierResult.rewards`` arrives
    already parsed (see :mod:`agentsysperf.benchmarks.harbor_verifier`). A
    partial-credit task must not reduce differently depending on which path
    scored it, or an A/B between them measures the reducer.
    """
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return float(data)
    if isinstance(data, Mapping):
        if "reward" in data:
            value = data["reward"]
        elif len(data) == 1:
            value = next(iter(data.values()))
        else:
            logger.warning(
                "reward.json has %d keys (%s) and no 'reward' key — no single "
                "verdict to take",
                len(data), ",".join(sorted(map(str, data))[:6]),
            )
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            logger.warning("reward.json value is not a number: %r", value)
            return None
    logger.warning(
        "reward payload is a %s, expected a number or an object",
        type(data).__name__,
    )
    return None


__all__ = [
    "HARBOR_CTRF_JSON",
    "HARBOR_REWARD_JSON",
    "HARBOR_REWARD_TXT",
    "HARBOR_TEST_SCRIPT",
    "UNSCORED",
    "ExecFn",
    "OracleVerdict",
    "parse_ctrf",
    "parse_reward_json",
    "read_ctrf_verdict",
    "read_reward_value",
    "reduce_rewards",
    "run_harbor_oracle",
    "run_inline_oracle",
]
