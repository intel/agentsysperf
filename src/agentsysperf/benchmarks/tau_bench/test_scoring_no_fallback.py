#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""tau-bench passes on tau2's reward, not on "did not crash"; no fallbacks."""
from __future__ import annotations

import json
import sys
import types

import pytest

from agentsysperf.benchmarks.tau_bench import TauBenchAdapter
from agentsysperf.benchmarks.tau_bench import adapter as tau
from agentsysperf.protocols import TaskSpec


def _task(tid="7"):
    return TaskSpec(id=f"tau_bench/retail/{tid}", instruction="x",
                    extra={"task_id": tid, "domain": "retail"})


@pytest.fixture
def fake_tau2_cli(monkeypatch):
    """A tau2 CLI that exits cleanly without doing anything."""
    cli = types.ModuleType("tau2.cli")
    cli.main = lambda: None
    pkg = types.ModuleType("tau2")
    pkg.cli = cli
    monkeypatch.setitem(sys.modules, "tau2", pkg)
    monkeypatch.setitem(sys.modules, "tau2.cli", cli)
    monkeypatch.setattr(tau, "_rebind_generate_everywhere", lambda: None)


def _run(rewards_or_exc):
    def reader(save_to, task_id):
        if isinstance(rewards_or_exc, Exception):
            raise rewards_or_exc
        return rewards_or_exc
    a = TauBenchAdapter(results_reader=reader)
    return a._run_tau2_task(_task())


def test_clean_exit_with_zero_reward_fails(fake_tau2_cli):
    r = _run([0.0])
    assert r.passed is False and r.reward == 0.0 and r.extra["scored"] is True


def test_full_reward_on_every_trial_passes(fake_tau2_cli):
    r = _run([1.0, 1.0])
    assert r.passed is True and r.reward == 1.0


def test_partial_trials_do_not_pass(fake_tau2_cli):
    r = _run([1.0, 0.0])
    assert r.passed is False and r.reward == 0.5


def test_unreadable_results_are_unscored(fake_tau2_cli):
    r = _run(FileNotFoundError("no results"))
    assert r.passed is False and r.extra["scored"] is False
    assert "unreadable" in r.extra["unscored_reason"]


def test_missing_tau2_raises_instead_of_fallback():
    a = TauBenchAdapter()
    a._tau2_available = False
    with pytest.raises(RuntimeError, match="tau2"):
        a.run_task(_task(), agent_invoker=object())
    with pytest.raises(RuntimeError, match="tau2"):
        list(a.list_tasks())


def test_sample_tasks_need_opt_in_and_cannot_run():
    a = TauBenchAdapter(use_sample_tasks=True)
    tasks = list(a.list_tasks())
    assert tasks
    with pytest.raises(RuntimeError, match="sample"):
        a.run_task(tasks[0], agent_invoker=object())


def test_results_reader_parses_tau2_file(tmp_path, monkeypatch):
    utils = types.ModuleType("tau2.utils.utils")
    utils.DATA_DIR = tmp_path
    monkeypatch.setitem(sys.modules, "tau2.utils", types.ModuleType("tau2.utils"))
    monkeypatch.setitem(sys.modules, "tau2.utils.utils", utils)
    (tmp_path / "simulations").mkdir()
    (tmp_path / "simulations" / "run.json").write_text(json.dumps({"simulations": [
        {"task_id": "7", "reward_info": {"reward": 1.0}},
        {"task_id": "8", "reward_info": {"reward": 0.0}},
    ]}))
    assert tau._read_tau2_rewards("run", "7") == [1.0]


def test_the_adapter_is_a_discoverable_benchmark():
    """2.0.0 left it unregistered because it could not score; it reads tau2's reward now."""
    from agentsysperf.protocols import discover_benchmarks

    assert "tau_bench" in discover_benchmarks()
