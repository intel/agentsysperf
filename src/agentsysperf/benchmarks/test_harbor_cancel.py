#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Cancelling a task the driver has given up on.

A thread cannot be killed. Before cancel_task the driver just stopped waiting on a
timed-out task: it ran on with its pod, its CPU was charged to the next task's
rows, and the next task queued behind it in the one-worker pool. What has to hold:

* cancel_task tears the environment down, from the driver's thread;
* the agent loop cannot swallow the cancellation as one more observation;
* an environment that finishes starting after the cancel still comes back down.
"""

from __future__ import annotations

import threading

import pytest

from agentsysperf.benchmarks.environments.base import (
    EnvironmentResult,
    SyncEnvironmentWrapper,
    TaskCancelled,
    cancel_environment,
)
from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
from agentsysperf.protocols import TaskSpec


class FakeEnv:
    def __init__(self, start_gate: threading.Event | None = None):
        self.start_gate = start_gate
        self.started = threading.Event()
        self.stops = 0

    def start(self):
        self.started.set()
        if self.start_gate is not None:
            self.start_gate.wait(10)

    async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
        return EnvironmentResult(stdout="", stderr="", return_code=0)

    def stop(self):
        self.stops += 1


def _adapter(env) -> HarborAdapter:
    adapter = HarborAdapter.__new__(HarborAdapter)
    adapter._make_environment = lambda task, run_context=None: env
    adapter._run_setup_measured = lambda task, env, run_context: None
    return adapter


def test_a_cancelled_environment_raises_past_an_except_exception():
    env = FakeEnv()
    wrapper = SyncEnvironmentWrapper(env)
    assert wrapper.exec("true").return_code == 0

    cancel_environment(env)

    try:
        wrapper.exec("true")
    except Exception:  # what the agent loops catch
        pytest.fail("a cancellation was catchable as an ordinary error")
    except TaskCancelled:
        pass


def test_cancel_task_tears_down_a_running_task_and_it_does_not_score():
    gate = threading.Event()
    env = FakeEnv(start_gate=gate)
    adapter = _adapter(env)
    outcome: dict = {}

    def run():
        try:
            adapter.run_task(TaskSpec(id="t", instruction=""), agent_invoker=None)
            outcome["result"] = "returned"
        except TaskCancelled:
            outcome["result"] = "cancelled"

    th = threading.Thread(target=run)
    th.start()
    assert env.started.wait(5)

    assert adapter.cancel_task("t") is True
    assert env.stops == 1  # torn down from the canceller's thread

    gate.set()  # the start completes after the cancel
    th.join(5)
    assert outcome["result"] == "cancelled"
    # ...and what that late start brought up is torn down again.
    assert env.stops == 2
    assert adapter.cancel_task("t") is False


def test_cancel_of_an_unknown_task_is_false():
    assert _adapter(FakeEnv()).cancel_task("nope") is False
