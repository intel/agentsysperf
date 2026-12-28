#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A task with no sandbox must never run on the host unless that was asked for.

The agent's shell commands are model-generated. Before this guard, a task whose
Harbor handle was missing quietly ran them through ``subprocess`` on the
benchmark host (docs/INCIDENT_host_exec_venv_pollution.md).
"""
from __future__ import annotations

import pytest

from agentsysperf.benchmarks.terminal_bench import HostExecutionRefused, TerminalBenchAdapter
from agentsysperf.benchmarks.terminal_bench.dataset import generate_sample_tasks


def _first_task(adapter):
    return next(iter(adapter.list_tasks(limit=1)))


def test_task_without_sandbox_is_refused_by_default(monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_ALLOW_HOST_EXEC", raising=False)
    adapter = TerminalBenchAdapter(dataset_loader=lambda: generate_sample_tasks(1))
    with pytest.raises(HostExecutionRefused, match="no sandbox"):
        adapter._make_environment(_first_task(adapter))


def test_refusal_surfaces_from_run_task_before_any_command(monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_ALLOW_HOST_EXEC", raising=False)
    adapter = TerminalBenchAdapter(dataset_loader=lambda: generate_sample_tasks(1))

    class _Invoker:
        called = False

        def invoke(self, *a, **k):
            _Invoker.called = True

    with pytest.raises(HostExecutionRefused):
        adapter.run_task(_first_task(adapter), agent_invoker=_Invoker())
    assert not _Invoker.called


def test_explicit_opt_in_runs_on_host_and_says_so(monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_ALLOW_HOST_EXEC", raising=False)
    adapter = TerminalBenchAdapter(
        dataset_loader=lambda: generate_sample_tasks(1), allow_host_exec=True,
    )
    env = adapter._make_environment(_first_task(adapter))
    try:
        assert getattr(env, "execution_target", None) == "host"
    finally:
        env.cleanup()


def test_env_var_opt_in(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_ALLOW_HOST_EXEC", "1")
    adapter = TerminalBenchAdapter(dataset_loader=lambda: generate_sample_tasks(1))
    env = adapter._make_environment(_first_task(adapter))
    env.cleanup()


def test_setup_on_an_env_without_exec_is_fatal_not_skipped():
    adapter = TerminalBenchAdapter(dataset_loader=lambda: generate_sample_tasks(1))
    task = _first_task(adapter)
    with pytest.raises(RuntimeError, match="exposes no exec"):
        adapter._run_setup(task, object())
