#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""SWE-bench passes only on a harness-resolved verdict; no silent fallbacks."""
from __future__ import annotations

import pytest

from agentsysperf.benchmarks.swe_bench import adapter as swe
from agentsysperf.benchmarks.swe_bench import SWEBenchAdapter
from agentsysperf.protocols import TaskSpec


def _task(iid="astropy__astropy-12907"):
    return TaskSpec(id=iid, instruction="fix it", extra={"instance_id": iid})


def _adapter(evaluator=None, **kw):
    a = SWEBenchAdapter(evaluator=evaluator, **kw)
    return a


def test_patch_alone_is_not_a_pass():
    a = _adapter(evaluator=lambda inst, patch, out: {"resolved": False})
    r = a._score_submission(_task(), "diff --git a/x b/x\n+fix\n", agent_error=None, extra={})
    assert r.passed is False and r.reward == 0.0
    assert r.extra["scored"] is True and r.extra["resolved"] is False


def test_resolved_by_harness_passes():
    seen = {}

    def ev(inst, patch, out):
        seen.update(inst)
        return {"resolved": True, "tests_status": {"FAIL_TO_PASS": {"success": ["t"]}}}

    r = _adapter(evaluator=ev)._score_submission(_task(), "diff", agent_error=None, extra={})
    assert r.passed is True and r.reward == 1.0
    assert seen["instance_id"] == "astropy__astropy-12907"


def test_harness_failure_is_unscored_not_passed():
    def ev(inst, patch, out):
        raise RuntimeError("docker unavailable")

    r = _adapter(evaluator=ev)._score_submission(_task(), "diff", agent_error=None, extra={})
    assert r.passed is False
    assert r.extra["scored"] is False
    assert "docker unavailable" in r.extra["unscored_reason"]


def test_evaluation_disabled_is_unscored():
    r = _adapter(evaluate=False)._score_submission(_task(), "diff", agent_error=None, extra={})
    assert r.passed is False and r.extra["scored"] is False


def test_empty_patch_is_a_scored_fail_without_calling_harness():
    def ev(*a):
        raise AssertionError("harness must not run on an empty patch")

    r = _adapter(evaluator=ev)._score_submission(_task(), "", agent_error=None, extra={})
    assert r.passed is False and r.extra["scored"] is True


def test_sample_instances_require_opt_in_and_are_never_scored():
    a = _adapter(use_sample_instances=True,
                 evaluator=lambda *x: {"resolved": True})
    tasks = list(a.list_tasks())
    assert tasks, "opt-in must yield the sample instances"
    r = a._score_submission(tasks[0], "diff", agent_error=None, extra={})
    assert r.passed is False and r.extra["scored"] is False


def test_unloadable_dataset_raises_instead_of_substituting_samples(monkeypatch):
    a = _adapter()
    a._datasets_available = False
    with pytest.raises(RuntimeError, match="datasets"):
        list(a.list_tasks())


def test_missing_agent_raises_instead_of_one_shot_fallback():
    a = _adapter()
    a._mswa_available = False
    with pytest.raises(RuntimeError, match="mini-swe-agent"):
        a.run_task(_task(), agent_invoker=object())


def test_default_evaluator_without_harness_raises(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "swebench":
            raise ImportError("no swebench")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="harness is not installed"):
        swe._swebench_harness_evaluate(
            {"instance_id": "x", "model_name": "m", "dataset_name": "d", "split": "test"},
            "diff", tmp_path,
        )
