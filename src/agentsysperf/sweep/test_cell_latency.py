#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep point's agent latency comes from the agent window Harbor recorded.

``p95_trial_latency_s`` read an ``agent_execution.duration_s`` that Harbor 0.21's
TimingInfo does not have, so every cell stored 0 and the ScalingAnalyzer's p95
cross-check on the knee never fired. It is now the agent window's finish minus its
start, and None when no trial has that window.

Run: pytest src/agentsysperf/sweep/test_cell_latency.py -q
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.sweep import harbor_sweep as hs
from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import SweepSpec
from agentsysperf.sweep.test_achieved_concurrency import _StubProxy, _trial


@pytest.fixture
def sweep(tmp_path, monkeypatch, store):
    monkeypatch.setattr(hs, "ReplayProxy", _StubProxy)
    spec = SweepSpec(output_dir=tmp_path, densities=[1.0], vcpu_basis=4,
                     tasks=["terminal-bench/fix-git"], llm_mode="off")
    return HarborSweep(spec, store=store)


def test_the_agent_latency_is_the_agent_windows_length(sweep, monkeypatch):
    def _run(jobs_dir: Path, concurrency, proxy_env) -> int:
        for i, length in enumerate((10, 20, 30, 40)):
            _trial(jobs_dir, f"fix-git__{i}", start=0, end=50, agent=(5, 5 + length))
        return 0

    monkeypatch.setattr(sweep, "_harbor_run", _run)
    point, task_rows = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["p95_trial_latency_s"] == 40.0
    assert sorted(r["p95_trial_latency_s"] for r in task_rows) == [10.0, 20.0, 30.0, 40.0]


def test_no_agent_window_stores_no_latency_rather_than_zero(sweep, monkeypatch):
    def _run(jobs_dir: Path, concurrency, proxy_env) -> int:
        _trial(jobs_dir, "fix-git__0", start=0, end=1, timestamps=False)
        return 0

    monkeypatch.setattr(sweep, "_harbor_run", _run)
    point, task_rows = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["p95_trial_latency_s"] is None
    assert task_rows[0]["p95_trial_latency_s"] is None


def test_the_task_row_carries_the_agent_window_length(tmp_path):
    jobs = tmp_path / "jobs"
    _trial(jobs, "fix-git__0", start=0, end=30, agent=(4, 16.5))
    (row,) = HarborSweep._collect_task_phases(jobs)
    assert row["duration_s"] == 12.5
