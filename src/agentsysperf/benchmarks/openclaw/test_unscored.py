#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins OpenClawAdapter as UNSCORED.

The grader here never executed anything: it scored the agent's prose with a
bag-of-words overlap against a gold string (40%) plus keyword checks for
reasoning structure (30%), citations (20%) and criteria coverage (10%), and
called ``score >= 0.7`` a pass. Two independent reasons that cannot be a reward:

* it grades self-authored text, the same defect neutralized in
  ``swe_bench.adapter``;
* there is no upstream dataset — the module's reference URL is a placeholder and
  ``_load_tasks`` falls through to ``_generate_sample_tasks()``, so the gold
  answers are ones we wrote. ``_check_correctness`` returns 0.5 outright when
  the gold answer is empty, so a task with no gold answer scored *above zero*.

The heuristic is still computed and kept in ``extra`` — labelled as a heuristic.
"""

from __future__ import annotations

import logging

from agentsysperf.benchmarks.openclaw import adapter as openclaw_adapter
from agentsysperf.benchmarks.openclaw import OpenClawAdapter
from agentsysperf.protocols import TaskSpec


class _EloquentInvoker:
    """An agent whose answer echoes the gold text, maximising the old score."""

    def __init__(self, text: str) -> None:
        self._text = text

    def invoke(self, instruction, environment=None, metadata=None, session_hint=None,
               run_context=None):
        return {"text": self._text}


def _spec() -> TaskSpec:
    """The adapter's own default task — i.e. ``_generate_sample_tasks()``.

    Built through ``list_tasks`` on purpose: with no upstream dataset, this is
    the only task source a user of this adapter ever gets.
    """
    return next(iter(OpenClawAdapter().list_tasks(limit=1)))


def _run(text: str):
    return OpenClawAdapter().run_task(_spec(), agent_invoker=_EloquentInvoker(text))


def _gold_echo() -> str:
    """The strongest possible answer under the old grader: the gold text itself."""
    spec = _spec()
    return " ".join([
        spec.extra["gold_answer"],
        *spec.extra.get("case_citations", []),
        *spec.extra.get("evaluation_criteria", []),
        "Therefore, in conclusion, because the statute so provides, it is void.",
    ])


def test_an_answer_that_echoes_the_gold_text_is_still_unscored():
    result = _run(_gold_echo())
    assert result.error != "'jurisdiction'"      # the scorer really ran
    assert result.reward == 0.0
    assert result.passed is False
    assert result.extra["unscored"] is True


def test_the_prose_heuristic_is_kept_but_labelled_as_a_heuristic():
    """Losing the signal is not the goal — publishing it as a reward is."""
    result = _run(_gold_echo())
    assert result.extra["heuristic_score"] > 0.0
    assert "heuristic_passed" in result.extra
    assert result.extra["evaluation"]["score"] == result.extra["heuristic_score"]


def test_the_heuristic_would_have_passed_this_answer():
    """Pins that the neutralization changes a real outcome, not a hypothetical."""
    result = _run(_gold_echo())
    assert result.extra["heuristic_passed"] is True   # old: passed=True
    assert result.passed is False                     # new


def test_the_unscored_result_says_so_in_its_error_field():
    result = _run("It depends.")
    assert result.error and "unscored" in result.error


def test_an_empty_gold_answer_no_longer_earns_a_positive_reward():
    """``_check_correctness`` still returns 0.5 with no gold answer; reward is 0."""
    spec = _spec()
    spec.extra["gold_answer"] = ""
    result = OpenClawAdapter().run_task(spec, agent_invoker=_EloquentInvoker("anything"))
    assert result.reward == 0.0
    assert result.passed is False
    assert result.extra["heuristic_score"] > 0.0  # the fabrication it replaces


def test_the_unscored_warning_is_at_error_level_and_fires_once(caplog):
    openclaw_adapter._UNSCORED_WARNED = False
    with caplog.at_level(logging.ERROR, logger=openclaw_adapter.__name__):
        _run("one")
        _run("two")
    unscored = [r for r in caplog.records if "UNSCORED" in r.message]
    assert len(unscored) == 1
    assert unscored[0].levelno == logging.ERROR


def test_the_adapter_is_not_a_discoverable_benchmark():
    """An adapter that cannot score must not be offered by `agentsysperf list`."""
    from agentsysperf.protocols import discover_benchmarks

    assert "openclaw" not in discover_benchmarks()
