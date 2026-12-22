#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins TauBenchAdapter as UNSCORED on both of its paths.

The defect these guard against is a *fabricated* number, not a wrong one. Two
distinct fabrications lived here:

* the fallback path (the only one that runs on a host without tau2 installed)
  returned ``passed=True, reward=0.5`` for any LLM reply that did not raise. So
  the EMON tau-bench driver's ``--persist`` (now in the agentsysperf-emon plugin)
  computed ``passed_tasks = count(reward > 0)`` and wrote a **100% pass rate**
  into the store for a run that scored nothing.
* the tau2 path scored ``passed = exit_status == "ok"``, the exit status of a
  ``sys.argv``-hijacked ``tau2.cli.main()``. That is the process exiting
  cleanly, not the agent solving the scenario — the same exit-code trap
  Terminal-Bench's ``test.sh`` sets.

tau2's real per-task reward is in its ``--save-to`` results file, which this
adapter never opens. Until it does, both paths report UNSCORED.
"""

from __future__ import annotations

import logging

from agentsysperf.benchmarks.tau_bench import adapter as tau_adapter
from agentsysperf.benchmarks.tau_bench import TauBenchAdapter
from agentsysperf.protocols import TaskSpec


class _AnsweringInvoker:
    """An agent that answers, as far as this adapter can ever tell."""

    def invoke(self, instruction, environment=None, metadata=None, session_hint=None,
               run_context=None):
        return {"text": "I have fully resolved the customer's issue."}


def _spec() -> TaskSpec:
    return TaskSpec(id="retail_0", instruction="handle the return",
                    extra={"task_id": "retail_0"})


def test_a_confident_answer_in_fallback_mode_is_still_unscored():
    result = TauBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_AnsweringInvoker())
    assert result.reward == 0.0
    assert result.passed is False
    assert result.extra["unscored"] is True
    assert result.extra["mode"] == "fallback"
    # The signal the old code scored on is kept — as a self-report, labelled.
    assert result.extra["agent_responded"] is True


def test_the_fallback_result_says_unscored_in_its_error_field():
    """A run of these rows must read as "no result", not "failed every task"."""
    result = TauBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_AnsweringInvoker())
    assert result.error and "unscored" in result.error
    assert "tau2" in result.error


def test_no_fallback_reward_is_ever_positive_whatever_the_agent_returns():
    """The old 0.5 made a positive reward the *default* outcome without tau2."""

    class _Weird:
        def invoke(self, instruction, environment=None, metadata=None,
                   session_hint=None, run_context=None):
            return None

    for invoker in (_AnsweringInvoker(), _Weird()):
        result = TauBenchAdapter()._run_task_fallback(_spec(), agent_invoker=invoker)
        assert result.reward == 0.0
        assert result.passed is False


def test_a_raising_agent_is_reported_as_an_error_not_as_unscored():
    """Execution failure and "no score available" must stay distinguishable."""

    class _Boom:
        def invoke(self, instruction, environment=None, metadata=None,
                   session_hint=None, run_context=None):
            raise RuntimeError("connection reset")

    result = TauBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_Boom())
    assert result.reward == 0.0
    assert result.passed is False
    assert result.error == "connection reset"
    assert "unscored" not in (result.extra or {})


def test_the_unscored_warning_is_at_error_level_and_fires_once(caplog):
    """A DEBUG line would not stop a fabricated pass rate reaching a slide."""
    tau_adapter._UNSCORED_WARNED = False
    with caplog.at_level(logging.ERROR, logger=tau_adapter.__name__):
        TauBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_AnsweringInvoker())
        TauBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_AnsweringInvoker())
    unscored = [r for r in caplog.records if "UNSCORED" in r.message]
    assert len(unscored) == 1
    assert unscored[0].levelno == logging.ERROR


def test_the_adapter_is_not_a_discoverable_benchmark():
    """An adapter that cannot score must not be offered by `agentsysperf list`.

    Same rule pyproject.toml already applies to the unscored SWEBenchAdapter.
    """
    from agentsysperf.protocols import discover_benchmarks

    assert "tau_bench" not in discover_benchmarks()
