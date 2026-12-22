#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins the split between the scored and unscored SWE-bench paths.

The defect these guard against is not a wrong number, it is a *fabricated* one:
``SWEBenchAdapter`` runs no SWE-bench test, and it used to turn "the agent said
it submitted a >10-character diff" into reward 0.5/1.0. Numbers like that reach
slides. So the contract is now explicit and tested: that adapter reports
UNSCORED, and it cannot be confused with the Harbor-backed one that does score.
"""

from __future__ import annotations

from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
from agentsysperf.benchmarks.swe_bench import SWEBenchAdapter, SweBenchVerifiedAdapter
from agentsysperf.benchmarks.swe_bench.harbor import SWEBENCH_VERIFIED
from agentsysperf.protocols import TaskSpec


class _PatchInvoker:
    """An agent that "solves" the task, as far as this adapter can ever tell."""

    def invoke(self, instruction, environment=None, metadata=None, session_hint=None,
               run_context=None):
        return {"patch": "diff --git a/x b/x\n+++ a real looking patch\n"}


def _spec() -> TaskSpec:
    return TaskSpec(id="django__django-11583", instruction="fix it",
                    extra={"repo": "django/django"})


def test_a_perfect_looking_submission_is_still_unscored():
    result = SWEBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_PatchInvoker())
    assert result.reward == 0.0
    assert result.passed is False
    assert result.extra["unscored"] is True
    # The signal the old code scored on is kept — as a self-report, labelled.
    assert result.extra["agent_self_report_has_patch"] is True


def test_the_unscored_result_says_so_in_its_error_field():
    """A run of these rows must read as "no result", not "failed every task"."""
    result = SWEBenchAdapter()._run_task_fallback(_spec(), agent_invoker=_PatchInvoker())
    assert result.error and "unscored" in result.error
    assert "FAIL_TO_PASS" in result.error


def test_the_two_adapters_cannot_be_conflated_in_the_store():
    # benchmark_id comes from `name`; one shared id would mix a latency-only
    # trial into a verified pass rate.
    assert SWEBenchAdapter.name != SweBenchVerifiedAdapter.name
    assert SweBenchVerifiedAdapter.name == "swe_bench"


def test_the_scored_adapter_inherits_harbor_scoring_and_defaults_to_verified():
    assert issubclass(SweBenchVerifiedAdapter, HarborAdapter)
    # No override of _run_oracle/_score: scoring is the shared reward-file path.
    assert SweBenchVerifiedAdapter._run_oracle is HarborAdapter._run_oracle
    assert SweBenchVerifiedAdapter._score is HarborAdapter._score
    assert SWEBENCH_VERIFIED == "swebench-verified"
    # Flat name, not org/name: swebench-verified is a legacy-registry dataset and
    # the registry client is chosen by the name's shape.
    assert "/" not in SWEBENCH_VERIFIED
