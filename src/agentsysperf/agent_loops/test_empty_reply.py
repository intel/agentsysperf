#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The LiteLLM terminal loop against a scripted model: when an empty reply ends a
trial, whether it is then an error, and where the output budget comes from."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentsysperf.agent_loops import litellm_terminal_loop as L
from agentsysperf.agent_loops.litellm_invoker import LiteLLMAgentInvoker
from agentsysperf.benchmarks.environments.base import EnvironmentResult


def _reply(content="", tool_calls=None, finish="stop", completion_tokens=10):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=completion_tokens))


_SUBMIT = SimpleNamespace(function=SimpleNamespace(name="submit", arguments="{}"))


class _Env:
    async def exec(self, command, timeout_sec=None, cwd=None, env=None):
        return EnvironmentResult(stdout="ok", stderr="", return_code=0)


def _loop(monkeypatch, replies, **kw):
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return replies[min(len(calls), len(replies)) - 1]

    monkeypatch.setattr(L.litellm, "completion", fake_completion)
    loop = L.LiteLLMTerminalAgentLoop(model="openai/x", env=_Env(), max_turns=50, **kw)
    return loop, calls


def test_two_empty_replies_in_a_row_stop_the_task_with_a_named_error(monkeypatch):
    # 2026-10-15: a hosted thinking model spent max_tokens=4096 on reasoning, replied
    # with nothing, and the loop re-sent the identical request until the task's
    # timeout (99 paid turns).
    empty = _reply(content="", finish="length", completion_tokens=4096)
    loop, calls = _loop(monkeypatch, [empty])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 2
    assert result.num_turns == 2 and not result.submitted
    assert result.error.startswith(L.EMPTY_REPLY + " twice in a row (finish_reason=length)")
    assert "AGENTSYSPERF_LLM_MAX_TOKENS" in result.error


_SHELL = SimpleNamespace(function=SimpleNamespace(name="shell", arguments='{"command": "ls"}'))


def test_after_a_command_two_empty_replies_end_the_loop_but_not_as_an_error(monkeypatch):
    # The agent has acted on the task, and an empty reply is the model's own doing, as a
    # model-limit failure after a command is: the verifier's verdict is a result. An
    # error here would drop a solved task from the pass rate.
    empty = _reply(content="", finish="length", completion_tokens=4096)
    loop, calls = _loop(monkeypatch, [_reply(tool_calls=[_SHELL]), empty])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 3, "the loop still stops: its next request would be the same"
    assert result.error is None and not result.submitted and result.num_commands == 1
    assert result.stopped_early.startswith(
        "after turn 2 and 1 command(s): " + L.EMPTY_REPLY + " twice in a row (finish_reason=length)")
    assert "AGENTSYSPERF_LLM_MAX_TOKENS" in result.stopped_early
    assert result.to_dict()["stopped_early"] == result.stopped_early


def test_before_any_command_two_empty_replies_are_not_stopped_early(monkeypatch):
    loop, _ = _loop(monkeypatch, [_reply(content="", finish="length")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.error and result.stopped_early is None


def test_a_single_empty_reply_is_retried_and_the_task_goes_on(monkeypatch):
    loop, calls = _loop(monkeypatch, [_reply(content="", finish="length"), _reply(tool_calls=[_SUBMIT])])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.submitted and result.error is None and len(calls) == 2


def test_the_output_budget_comes_from_the_environment_when_not_given(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_TOKENS", "16384")
    assert LiteLLMAgentInvoker(model="m").max_tokens == 16384
    assert LiteLLMAgentInvoker(model="m", max_tokens=2048).max_tokens == 2048   # explicit wins
    assert LiteLLMAgentInvoker(model="m", max_tokens=4096).max_tokens == 4096   # even the default's value
    monkeypatch.delenv("AGENTSYSPERF_LLM_MAX_TOKENS")
    assert LiteLLMAgentInvoker(model="m").max_tokens == 4096


@pytest.mark.parametrize("value", ["0", "-1", "lots", "16k"])
def test_a_budget_that_is_not_a_positive_number_is_refused(monkeypatch, value):
    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_TOKENS", value)
    with pytest.raises(ValueError, match="AGENTSYSPERF_LLM_MAX_TOKENS"):
        LiteLLMAgentInvoker(model="m")


def test_the_budget_reaches_the_model_call(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_TOKENS", "16384")
    _, calls = _loop(monkeypatch, [_reply(tool_calls=[_SUBMIT])])
    inv = LiteLLMAgentInvoker(model="openai/x")
    loop = L.LiteLLMTerminalAgentLoop(model="openai/x", env=_Env(), max_turns=3, max_tokens=inv.max_tokens)
    loop.solve(task_id="t", instruction="do it")
    assert calls[-1]["max_tokens"] == 16384


def test_the_run_records_the_budget_its_agent_used(monkeypatch):
    from agentsysperf.run_driver import RunConfig, _build_invoker, _run_metadata

    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_TOKENS", "16384")
    invoker, name, _locus = _build_invoker(RunConfig(benchmark="terminal_bench", agent="litellm"))
    assert name == "litellm" and invoker.max_tokens == 16384
    meta = _run_metadata(RunConfig(benchmark="terminal_bench"), 0, agent=name,
                         agent_max_tokens=invoker.max_tokens)
    assert meta["agent_max_tokens"] == 16384
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu"), 0)["agent_max_tokens"] is None
