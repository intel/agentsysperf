#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The litellm loop when its model calls fail: what ends the trial, what also ends the
run, and what lets the agent go on.

The loop used to catch every failed call into the turn, count it as a reply it could not
parse, switch to ReACT text parsing after two, and hand back a trial with no error, so a
broken litellm install or a dead endpoint was stored as the agent scoring 0. Here a
scripted ``litellm.completion`` raises the failures; test_litellm_unmocked.py does the
same through a real endpoint.
"""
from __future__ import annotations

import json
import socket
from types import SimpleNamespace

import httpx
import litellm
import pytest

from agentsysperf.agent_loops import litellm_terminal_loop as L
from agentsysperf.agent_loops.litellm_invoker import LiteLLMAgentInvoker
from agentsysperf.benchmarks.environments.base import EnvironmentResult


def _tool(name, **arguments):
    call = SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    msg = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def _text(content):
    msg = SimpleNamespace(content=content, tool_calls=[])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def _server_error():
    return litellm.InternalServerError("gateway answered HTTP 500", llm_provider="openai",
                                       model="x")


def _response(status):
    return httpx.Response(status, request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions"))


class _Env:
    def __init__(self):
        self.commands = []

    async def exec(self, command, timeout_sec=None, cwd=None, env=None):
        self.commands.append(command)
        return EnvironmentResult(stdout="ok", stderr="", return_code=0)


def _loop(monkeypatch, script, *, max_turns=50, **kw):
    """A loop whose n-th model call returns (or raises) script[n], the last one repeating."""
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        item = script[min(len(calls), len(script)) - 1]
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(L.litellm, "completion", fake_completion)
    env = _Env()
    loop = L.LiteLLMTerminalAgentLoop(model="openai/x", env=env, max_turns=max_turns, **kw)
    return loop, calls, env


# ── configuration errors: the trial ends and asks the run to stop ──────────────

def test_a_module_litellm_cannot_import_ends_the_trial_and_the_run(monkeypatch):
    # litellm 1.106 without `mcp`: every call that passes tools raises this.
    missing = ModuleNotFoundError("No module named 'mcp'", name="mcp")
    loop, calls, _ = _loop(monkeypatch, [missing])
    result = loop.solve(task_id="t", instruction="do it")

    assert len(calls) == 1, "a broken client is not retried"
    assert result.error and result.abort_run == result.error
    assert "ModuleNotFoundError" in result.error and "'mcp'" in result.error
    # It names the fix: the declared litellm range and how to install it.
    assert "litellm<1.104" in result.error or "litellm>=1.103.10,<1.104" in result.error
    assert "pip install -c requirements.txt litellm" in result.error
    assert result.turns[0].config_error == result.error
    assert loop._use_native_tools is True, "a failed call is no reason to drop the tools"


def test_an_import_error_wrapped_by_litellm_is_still_found(monkeypatch):
    try:
        try:
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        except ImportError as inner:
            raise litellm.APIConnectionError("handler failed", llm_provider="openai",
                                             model="x") from inner
    except litellm.APIConnectionError as wrapped:
        exc = wrapped
    loop, calls, _ = _loop(monkeypatch, [exc])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 1 and result.abort_run and "'mcp'" in result.abort_run


def test_an_import_error_the_library_replaced_on_purpose_is_not_a_configuration_error():
    try:
        try:
            raise ImportError("optional speedup missing")
        except ImportError:
            raise litellm.APIConnectionError("connection refused", llm_provider="openai",
                                             model="x") from None
    except litellm.APIConnectionError as replaced:
        assert L._configuration_error(replaced) is None
    assert L._configuration_error(_server_error()) is None


@pytest.mark.parametrize("exc, status", [
    (litellm.AuthenticationError("bad key", llm_provider="openai", model="x"), 401),
    (litellm.PermissionDeniedError("no access", llm_provider="openai", model="x",
                                   response=_response(403)), 403),
    (litellm.NotFoundError("no such model", model="x", llm_provider="openai"), 404),
])
def test_an_endpoint_that_refuses_the_key_or_the_model_stops_the_run(monkeypatch, exc, status):
    loop, calls, _ = _loop(monkeypatch, [exc])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 1
    assert result.abort_run == result.error
    assert type(exc).__name__ in result.error and f"HTTP {status}" in result.error
    assert "--llm-api-key" in result.error


# ── endpoint errors: counted per trial ─────────────────────────────────────────

def test_three_failed_calls_before_any_command_make_the_trial_an_error(monkeypatch):
    loop, calls, env = _loop(monkeypatch, [_server_error()])
    result = loop.solve(task_id="t", instruction="do it")

    assert len(calls) == 3 and env.commands == []
    assert result.error.startswith("model generation failed 3 times: ")
    assert "gateway answered HTTP 500" in result.error
    assert result.abort_run is None, "an endpoint error ends this trial, not the run"
    # No ReACT fallback: every call still carried the tools.
    assert all("tools" in c for c in calls) and loop._use_native_tools is True


def test_the_limit_is_a_setting(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_server_error()], max_failed_generations=5)
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 5 and result.error.startswith("model generation failed 5 times: ")


def test_the_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS", "5")
    assert LiteLLMAgentInvoker(model="m").max_failed_generations == 5
    assert LiteLLMAgentInvoker(model="m", max_failed_generations=2).max_failed_generations == 2
    monkeypatch.delenv("AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS")
    assert LiteLLMAgentInvoker(model="m").max_failed_generations == 3


@pytest.mark.parametrize("value", ["0", "-1", "three"])
def test_a_limit_that_is_not_a_positive_number_is_refused(monkeypatch, value):
    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS", value)
    with pytest.raises(ValueError, match="AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS"):
        LiteLLMAgentInvoker(model="m")


def test_the_invoker_hands_its_limit_to_the_loop(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS", "4")
    _, calls, _ = _loop(monkeypatch, [_server_error()])
    result = LiteLLMAgentInvoker(model="openai/x", max_turns=50).invoke(
        "do it", environment=_Env(), metadata={"task_id": "t"})
    assert len(calls) == 4 and result.error.startswith("model generation failed 4 times: ")


def test_a_trial_whose_every_call_failed_is_an_error_below_the_limit(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_server_error()], max_turns=2)
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 2
    assert result.error.startswith("model generation failed 2 times: ")


def _empty():
    """A reply with neither text nor a tool call: the output budget went to reasoning."""
    msg = SimpleNamespace(content="", tool_calls=[])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4096))


@pytest.mark.parametrize("pattern", ["FFE", "FEF", "EFF"])
def test_failed_calls_and_empty_replies_count_together(monkeypatch, pattern):
    # Counted apart, each reset the other: an endpoint answering 500, 500, empty, 500,
    # 500, empty ... reached neither limit, so the trial used up its turns and the
    # untouched task was scored 0.
    turn = {"F": _server_error(), "E": _empty()}
    loop, calls, env = _loop(monkeypatch, [turn[c] for c in pattern * 20])
    result = loop.solve(task_id="t", instruction="do it")

    assert len(calls) == 3 and env.commands == []
    assert result.error.startswith(
        "no usable model reply 3 times in a row: 2 failed calls (the last: ")
    assert "gateway answered HTTP 500" in result.error
    assert "and 1 empty reply (finish_reason=length)" in result.error
    assert "AGENTSYSPERF_LLM_MAX_TOKENS" in result.error
    assert result.abort_run is None and result.stopped_early is None


def test_a_reply_that_names_no_action_starts_the_count_again(monkeypatch):
    # The model answered, so the endpoint is up: what follows is the agent's to fail.
    err = _server_error()
    loop, calls, _ = _loop(monkeypatch, [err, _empty(), _text("thinking"), err, _empty(),
                                         _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.submitted and result.error is None and len(calls) == 6


@pytest.mark.parametrize("script, max_turns, expected", [
    ([_empty()], 1, "no usable model reply 1 time: 1 empty reply (finish_reason=length)"),
    ([_server_error(), _empty()], 2,
     "no usable model reply 2 times in a row: 1 failed call (the last: "),
])
def test_a_trial_with_no_usable_reply_on_any_turn_is_an_error_below_the_limit(
        monkeypatch, script, max_turns, expected):
    loop, calls, env = _loop(monkeypatch, script, max_turns=max_turns)
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == max_turns and env.commands == []
    assert result.error.startswith(expected)


# ── after a command: the failure's cause decides ───────────────────────────────


def _rate_limited():
    return litellm.RateLimitError("slow down", llm_provider="openai", model="x")


def _timed_out():
    return litellm.Timeout("request timed out", model="x", llm_provider="openai")


def _refused():
    # What litellm raises for a refused connection: its status says 500, the cause says why.
    try:
        try:
            raise httpx.ConnectError("[Errno 111] Connection refused")
        except httpx.ConnectError:
            raise litellm.InternalServerError("Connection error.", llm_provider="openai",
                                              model="x")
    except litellm.InternalServerError as e:
        return e


def _context_window():
    return litellm.ContextWindowExceededError(
        "This model's maximum context length is 8192 tokens", model="x", llm_provider="openai")


def _content_policy():
    return litellm.ContentPolicyViolationError("the request was flagged", model="x",
                                               llm_provider="openai")


def _bad_request(status=400):
    return _with_status(litellm.BadRequestError("bad request", model="x", llm_provider="openai"),
                        status)


def _with_status(exc, status):
    exc.status_code = status
    return exc


_CMD = _tool("shell", command="ls")


@pytest.mark.parametrize("failure", [_server_error, _rate_limited, _timed_out, _refused])
def test_endpoint_failures_after_a_command_end_the_trial_as_an_error(monkeypatch, failure):
    loop, calls, env = _loop(monkeypatch, [_CMD, failure(), failure(), failure(),
                                           _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")

    assert env.commands == ["ls"] and len(calls) == 4, "it stops at the third failed call"
    assert result.error.startswith("model generation failed 3 times after the agent ran "
                                   "1 command(s), with no usable reply in between: ")
    assert str(failure()) in result.error, "it names the last error"
    assert result.abort_run is None and result.stopped_early is None and not result.submitted
    assert [t.failure_kind for t in result.turns] == [None] + [L.INFRASTRUCTURE] * 3


def test_endpoint_failures_of_different_kinds_count_together(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_CMD, _server_error(), _rate_limited(), _refused()])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 4 and result.error.startswith("model generation failed 3 times")


@pytest.mark.parametrize("failure", [_context_window, _content_policy, _bad_request])
def test_model_limit_failures_after_a_command_leave_the_trial_scored(monkeypatch, failure):
    # The model's own limit: what the agent did up to it is its attempt.
    loop, calls, env = _loop(monkeypatch, [_CMD, failure(), failure(), failure()], max_turns=4)
    result = loop.solve(task_id="t", instruction="do it")

    assert env.commands == ["ls"] and len(calls) == 4
    assert result.error is None and result.stopped_early is None and result.abort_run is None
    assert [t.failure_kind for t in result.turns] == [None] + [L.MODEL_LIMIT] * 3


@pytest.mark.parametrize("between", [
    pytest.param(_text("thinking"), id="a reply that names no action"),
    pytest.param(_CMD, id="a command"),
    pytest.param(_context_window(), id="a model-limit failure"),
])
def test_a_usable_reply_or_a_model_limit_failure_starts_the_count_again(monkeypatch, between):
    err = _server_error()
    loop, calls, _ = _loop(monkeypatch, [_CMD, err, err, between, err, err, _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.submitted and result.error is None and len(calls) == 7


def test_empty_replies_between_endpoint_failures_neither_count_nor_start_the_count_again(
        monkeypatch):
    err = _server_error()
    loop, calls, env = _loop(monkeypatch, [_CMD, err, _empty(), err, _empty(), err,
                                           _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert env.commands == ["ls"] and len(calls) == 6
    assert result.error.startswith("model generation failed 3 times after the agent ran "
                                   "1 command(s), with no usable reply in between: ")
    assert result.stopped_early is None


def test_two_empty_replies_after_a_command_still_stop_the_trial_scored(monkeypatch):
    err = _server_error()
    loop, calls, _ = _loop(monkeypatch, [_CMD, err, err, _empty(), _empty(), err])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 5 and result.error is None
    assert result.stopped_early.startswith("after turn 4 and 1 command(s): Empty model reply "
                                           "twice in a row")


def test_a_failure_nothing_identifies_counts_as_the_endpoints(monkeypatch):
    odd = ValueError("the client broke")
    loop, calls, _ = _loop(monkeypatch, [_CMD, odd, odd, odd])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 4 and result.error.endswith("the client broke")
    assert result.turns[-1].failure_kind == L.UNIDENTIFIED


def test_out_of_turns_on_endpoint_failures_at_the_limit_is_an_error(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_CMD, _server_error()], max_turns=4)
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 4
    assert result.error.startswith("model generation failed 3 times after the agent ran")


def test_out_of_turns_on_fewer_endpoint_failures_than_the_limit_is_scored(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_CMD, _server_error()], max_turns=3)
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 3 and result.error is None and result.stopped_early is None


def test_the_limit_after_a_command_is_the_same_setting(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_CMD, _server_error()], max_failed_generations=5)
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 6 and result.error.startswith("model generation failed 5 times after")


# ── what a failed call's cause is ──────────────────────────────────────────────


@pytest.mark.parametrize("make, kind", [
    (_server_error, L.INFRASTRUCTURE),
    (lambda: _bad_request(500), L.INFRASTRUCTURE),   # litellm's class for some 500s
    (lambda: _bad_request(503), L.INFRASTRUCTURE),
    (_rate_limited, L.INFRASTRUCTURE),
    (_timed_out, L.INFRASTRUCTURE),
    (lambda: _bad_request(408), L.INFRASTRUCTURE),
    (_refused, L.INFRASTRUCTURE),
    (lambda: ConnectionResetError("reset by peer"), L.INFRASTRUCTURE),
    (lambda: socket.gaierror(-2, "Name or service not known"), L.INFRASTRUCTURE),
    (_context_window, L.MODEL_LIMIT),
    (_content_policy, L.MODEL_LIMIT),
    # litellm names these classes from the error body, which says it was the model's
    # limit whatever status a gateway in front of the model answered with.
    (lambda: _with_status(_context_window(), 500), L.MODEL_LIMIT),
    (lambda: _with_status(_content_policy(), 503), L.MODEL_LIMIT),
    (_bad_request, L.MODEL_LIMIT),
    (lambda: _bad_request(413), L.MODEL_LIMIT),
    (lambda: litellm.UnprocessableEntityError("no", model="x", llm_provider="openai",
                                              response=_response(422)), L.MODEL_LIMIT),
    (lambda: ValueError("no status"), L.UNIDENTIFIED),
])
def test_a_failed_call_is_classified_from_its_exception(make, kind):
    assert L._failure_kind(make()) == kind


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refusal_is_a_configuration_error_whatever_class_litellm_gave_it(monkeypatch, status):
    # A 401 whose body says "invalid_request_error" arrives as a BadRequestError.
    loop, calls, _ = _loop(monkeypatch, [_CMD, _bad_request(status)])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 2 and result.abort_run == result.error
    assert f"HTTP {status}" in result.error
    assert result.turns[-1].failure_kind == L.CONFIGURATION


def test_a_call_that_fails_and_then_answers_carries_on_with_the_tools(monkeypatch):
    err = _server_error()
    loop, calls, env = _loop(monkeypatch, [err, err, _tool("shell", command="ls"),
                                           _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.submitted and result.error is None and env.commands == ["ls"]
    assert all("tools" in c for c in calls), "two failed calls must not switch to ReACT"


def test_replies_that_name_no_action_still_switch_to_react_text(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_text("thinking"), _text("still thinking"),
                                         _text("Thought: done\nAction: submit\nAction Input: {}")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.submitted and len(calls) == 3
    assert ["tools" in c for c in calls] == [True, True, False]


def test_the_switch_is_a_warning_and_is_recorded_on_the_trial(monkeypatch, caplog):
    loop, _, _ = _loop(monkeypatch, [_text("thinking"), _text("still thinking"),
                                     _text("Thought: done\nAction: submit\nAction Input: {}")])
    with caplog.at_level("WARNING", logger=L.__name__):
        result = loop.solve(task_id="terminal-bench/t", instruction="do it")
    assert result.react_fallback == "after turn 1, 2 replies in a row named no action"
    assert [t.react_fallback for t in result.turns] == [None, result.react_fallback, None]
    assert result.to_dict()["react_fallback"] == result.react_fallback
    assert result.error is None, "a degraded trial is still a trial"
    warned = [r for r in caplog.records if "ReACT" in r.getMessage()]
    assert warned and warned[0].levelname == "WARNING"
    assert "terminal-bench/t" in warned[0].getMessage()


def test_a_trial_that_kept_its_tools_records_no_switch(monkeypatch):
    loop, _, _ = _loop(monkeypatch, [_tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.react_fallback is None and result.to_dict()["react_fallback"] is None


def test_an_empty_reply_does_not_count_towards_the_switch(monkeypatch):
    loop, calls, _ = _loop(monkeypatch, [_text(""), _text("thinking"), _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.submitted and all("tools" in c for c in calls)


def test_the_run_records_the_limit_its_agent_used(monkeypatch):
    from agentsysperf.run_driver import RunConfig, _build_invoker, _run_metadata

    monkeypatch.setenv("AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS", "6")
    invoker, name, _locus = _build_invoker(RunConfig(benchmark="terminal_bench", agent="litellm"))
    assert invoker.max_failed_generations == 6
    meta = _run_metadata(RunConfig(benchmark="terminal_bench"), 0, agent=name,
                         agent_max_failed_generations=invoker.max_failed_generations)
    assert meta["agent_max_failed_generations"] == 6
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu"), 0)["agent_max_failed_generations"] is None


def test_the_adapter_passes_the_request_to_stop_the_run_on():
    from agentsysperf.benchmarks.terminal_bench.adapter import TerminalBenchAdapter
    from agentsysperf.protocols import TaskSpec

    trial = L.TrialResult(task_id="t", error="the model client cannot run: x", abort_run="the model client cannot run: x")
    scored = TerminalBenchAdapter.__new__(TerminalBenchAdapter)._score(
        TaskSpec(id="t", instruction=""), trial, elapsed_s=1.0, measured_s=1.0)
    assert scored.error == "the model client cannot run: x"
    assert scored.extra["abort_run"] == "the model client cannot run: x"
    ordinary = TerminalBenchAdapter.__new__(TerminalBenchAdapter)._score(
        TaskSpec(id="t", instruction=""), L.TrialResult(task_id="t"), elapsed_s=1.0, measured_s=1.0)
    assert ordinary.extra["abort_run"] is None and ordinary.extra["react_fallback"] is None


def test_the_adapter_passes_the_switch_on():
    from agentsysperf.benchmarks.terminal_bench.adapter import TerminalBenchAdapter
    from agentsysperf.protocols import TaskSpec

    trial = L.TrialResult(task_id="t", react_fallback="after turn 1, 2 replies in a row named no action")
    scored = TerminalBenchAdapter.__new__(TerminalBenchAdapter)._score(
        TaskSpec(id="t", instruction=""), trial, elapsed_s=1.0, measured_s=1.0)
    assert scored.extra["react_fallback"] == trial.react_fallback and scored.error is None


def test_the_switch_reaches_the_turn_and_task_spans():
    from agentsysperf.trace.builder import turns_to_steptraces

    reason = "after turn 1, 2 replies in a row named no action"
    turns = [L.TurnRecord(turn=0, error=L.NO_ACTION),
             L.TurnRecord(turn=1, error=L.NO_ACTION, react_fallback=reason),
             L.TurnRecord(turn=2, action="submit")]
    rows = {r.span_id: r for r in turns_to_steptraces(run_id="r", task_id="tb/t", turns=turns,
                                                      model="m")}
    assert rows["tb/t/turn_1_llm"].extra["react_fallback"] == reason
    assert "react_fallback" not in rows["tb/t/turn_0_llm"].extra
    assert rows["tb/t"].extra["react_fallback"] == reason
    plain = turns_to_steptraces(run_id="r", task_id="tb/u", turns=[L.TurnRecord(turn=0)], model="m")
    assert all("react_fallback" not in r.extra for r in plain)


def test_a_failed_calls_cause_reaches_its_llm_span():
    """The cause decides whether a trial after a command is scored or an error, so a reader
    of the stored run can check how each failed call was read."""
    from agentsysperf.trace.builder import turns_to_steptraces

    turns = [L.TurnRecord(turn=0, action="shell", command="ls"),
             L.TurnRecord(turn=1, error=f"{L.GENERATION_FAILED}: 400", failure_kind=L.MODEL_LIMIT),
             L.TurnRecord(turn=2, error=f"{L.GENERATION_FAILED}: 503",
                          failure_kind=L.INFRASTRUCTURE)]
    rows = {r.span_id: r for r in turns_to_steptraces(run_id="r", task_id="tb/t", turns=turns,
                                                      model="m")}
    assert "failure_kind" not in rows["tb/t/turn_0_llm"].extra
    assert rows["tb/t/turn_1_llm"].extra["failure_kind"] == L.MODEL_LIMIT
    assert rows["tb/t/turn_2_llm"].extra["failure_kind"] == L.INFRASTRUCTURE


# ── a replay fixture miss ───────────────────────────────────────────────────────
#
# The replay proxy answers a miss with HTTP 400 and says it is one in its
# X-AgentSysPerf-Fixture-Miss header. Read as a 400, the miss was the model's own limit
# (model_limit), which after a command leaves a trial scored; and it was found by
# looking for "fixture miss" in the message litellm composed.

_MISS = {"fixture": "/fixtures/rec.jsonl", "trial": "b7967a2bc8065710", "turn": 1}


def _fixture_miss(layer):
    """A miss as litellm raises it, the header kept on one of the layers it is kept on:
    litellm's exception, litellm's provider error under it, or the openai SDK's."""
    import openai

    from agentsysperf.replay.fixture import FIXTURE_MISS_HEADER

    headers = httpx.Headers({FIXTURE_MISS_HEADER: json.dumps(_MISS)})
    exc = litellm.BadRequestError("OpenAIException - Error code: 400", model="x",
                                  llm_provider="openai")
    if layer == "litellm":
        exc.litellm_response_headers = headers
    elif layer == "provider":
        exc.__cause__ = RuntimeError("provider error")
        exc.__cause__.headers = headers
    else:
        request = httpx.Request("POST", "http://127.0.0.1:4001/v1/chat/completions")
        exc.__cause__ = openai.BadRequestError(
            "Error code: 400", body=None,
            response=httpx.Response(400, headers=headers, request=request))
    return exc


@pytest.mark.parametrize("layer", ["litellm", "provider", "sdk"])
def test_a_fixture_miss_before_a_command_ends_the_trial_naming_the_fixture(monkeypatch, layer):
    loop, calls, env = _loop(monkeypatch, [_fixture_miss(layer)])
    result = loop.solve(task_id="t", instruction="do it")
    assert len(calls) == 1 and env.commands == []
    assert result.turns[0].failure_kind == L.REPLAY_MISS
    assert result.error == result.turns[0].error
    assert "fixture miss" in result.error and "/fixtures/rec.jsonl" in result.error
    assert "trial=b7967a2bc8065710 turn=1" in result.error
    assert result.abort_run is None, "another task may be in the fixture"


def test_a_fixture_miss_after_a_command_is_an_execution_error_not_a_scored_trial(monkeypatch):
    loop, calls, env = _loop(monkeypatch, [_CMD, _fixture_miss("litellm"), _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert env.commands == ["ls"] and len(calls) == 2, "the trial ends at the first miss"
    assert result.turns[-1].failure_kind == L.REPLAY_MISS
    assert result.error and "/fixtures/rec.jsonl" in result.error
    assert result.stopped_early is None


def test_a_400_that_only_says_fixture_miss_is_the_models_limit(monkeypatch):
    # Not the proxy's header: a gateway's 400 whose text happens to say it.
    said = _with_status(litellm.BadRequestError("fixture miss: trial=x turn=1", model="x",
                                                llm_provider="openai"), 400)
    loop, calls, env = _loop(monkeypatch, [_CMD, said, _tool("submit")])
    result = loop.solve(task_id="t", instruction="do it")
    assert result.turns[1].failure_kind == L.MODEL_LIMIT
    assert result.submitted and result.error is None
