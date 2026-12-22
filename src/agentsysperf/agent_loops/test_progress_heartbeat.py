#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The loop's turn heartbeat prints only when asked, and every 5 turns.

run-streams workers and Kubernetes driver pods build their loops with
``progress=False`` (the default), so their stdout stays clean; `agentsysperf run`
asks for it and gets `` ...`` at turn 1 then `` t5``, `` t10``, ...
"""
from __future__ import annotations

import pytest

from agentsysperf.agent_loops import litellm_terminal_loop as loop_mod


def _loop(monkeypatch, *, progress: bool, turns: int):
    def fake_run_turn(self, turn_idx, conversation, parent_span_id=None):
        rec = loop_mod.TurnRecord(turn=turn_idx, action="ls", command="ls")
        if turn_idx == turns - 1:
            rec.action = "submit"
        return rec

    monkeypatch.setattr(loop_mod.LiteLLMTerminalAgentLoop, "_run_turn", fake_run_turn)
    loop = loop_mod.LiteLLMTerminalAgentLoop.__new__(loop_mod.LiteLLMTerminalAgentLoop)
    loop.max_turns = 200
    loop.model = "test-model"
    loop._use_native_tools = True
    loop._run_context = None
    loop._progress = progress
    loop.command_metrics = loop_mod.CommandMetrics()
    monkeypatch.setattr(loop, "_build_initial_conversation", lambda instruction: [], raising=False)
    return loop


def test_heartbeat_prints_at_turn_one_and_every_five_turns(monkeypatch, capsys):
    result = _loop(monkeypatch, progress=True, turns=12).solve("t", "do it")
    out = capsys.readouterr().out
    assert result.num_turns == 12
    assert out == " ... t5 t10"


def test_no_heartbeat_by_default(monkeypatch, capsys):
    result = _loop(monkeypatch, progress=False, turns=12).solve("t", "do it")
    assert result.num_turns == 12
    assert capsys.readouterr().out == ""


def test_invoker_passes_progress_through_to_the_loop(monkeypatch):
    from agentsysperf.agent_loops.litellm_invoker import LiteLLMAgentInvoker

    seen = {}

    class _Loop:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def solve(self, *, task_id, instruction):
            return loop_mod.TrialResult(task_id=task_id)

    monkeypatch.setattr("agentsysperf.agent_loops.litellm_invoker.LiteLLMTerminalAgentLoop", _Loop)
    LiteLLMAgentInvoker(progress=True).invoke("x", environment=object(), metadata={"task_id": "a"})
    assert seen["progress"] is True
    LiteLLMAgentInvoker().invoke("x", environment=object(), metadata={"task_id": "a"})
    assert seen["progress"] is False


@pytest.mark.parametrize("name", ["noop", "terminus-2"])
def test_only_litellm_declares_progress(name):
    """The signature filter in run_driver hands `progress` only to invokers that
    declare it; the no-op and Terminus-2 (turns run in the pod) must not."""
    import inspect

    from agentsysperf.protocols import discover_agent_invokers

    cls = discover_agent_invokers()[name]
    assert "progress" not in inspect.signature(cls).parameters
