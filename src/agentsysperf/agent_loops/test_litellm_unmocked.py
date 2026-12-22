#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The litellm agent loop against a real HTTP endpoint, with litellm NOT mocked.

Every other agent-loop test replaces ``litellm.completion``, so none of them runs the
code litellm executes when tools are passed. litellm 1.106.0 made that code import
``mcp``, which nothing installs: every native tool call raised ModuleNotFoundError, the
loop swallowed it, fell back to ReACT text parsing after two turns, and the suite stayed
green. Here a stdlib HTTP server on 127.0.0.1 plays an OpenAI-compatible endpoint that
answers with tool calls, and the loop drives it through its own ``litellm.completion``
call site, so a litellm that cannot make a tools= call fails this test.

Run: pytest src/agentsysperf/agent_loops/test_litellm_unmocked.py -q
"""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Mapping, Optional

import pytest

from agentsysperf.agent_loops.litellm_terminal_loop import LiteLLMTerminalAgentLoop
from agentsysperf.benchmarks.environments.base import EnvironmentResult


def _tool_reply(n: int, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """A chat.completion whose only content is one tool call."""
    return {
        "id": f"chatcmpl-{n}", "object": "chat.completion", "created": 0,
        "model": "test-model",
        "choices": [{
            "index": 0, "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{n}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}]},
        }],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
    }


def _empty_reply(n: int) -> Dict[str, Any]:
    """A chat.completion with no text and no tool call: a thinking model that spent its
    whole output budget on reasoning."""
    return {
        "id": f"chatcmpl-{n}", "object": "chat.completion", "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "finish_reason": "length",
                     "message": {"role": "assistant", "content": ""}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 4096, "total_tokens": 4116},
    }


class _Endpoint:
    """An OpenAI-compatible /v1/chat/completions on an ephemeral loopback port.

    With ``status`` 200 the first request gets a ``shell`` tool call and every later
    one ``submit``, unless ``reply(n, body)`` says otherwise (a reply, or a ``(status,
    reply)`` pair); with any other status every request gets that HTTP error, the way
    a gateway in trouble answers. Each request body is kept, so a test can see whether
    tools were still being sent.
    """

    def __init__(self, status: int = 200, message: str = "", reply=None) -> None:
        self.requests: List[Dict[str, Any]] = []
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 — the stdlib's name
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                endpoint.requests.append({"path": self.path, "body": body})
                n = len(endpoint.requests) - 1
                code = status
                if status != 200:
                    answer: Dict[str, Any] = {"error": {"message": message, "code": status}}
                elif reply is not None:
                    answer = reply(n, body)
                    if isinstance(answer, tuple):
                        code, answer = answer
                else:
                    answer = (_tool_reply(n, "shell", {"command": "echo hi"}) if n == 0
                              else _tool_reply(n, "submit", {}))
                data = json.dumps(answer).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                # The client's own retries of a 5xx wait this long, not seconds.
                self.send_header("Retry-After-Ms", "1")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_Endpoint":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


class _Env:
    """Records the commands the agent sends; every one succeeds."""

    def __init__(self) -> None:
        self.commands: List[str] = []

    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        self.commands.append(command)
        return EnvironmentResult(stdout="hi", stderr="", return_code=0)


@pytest.fixture
def open_endpoint(monkeypatch):
    """Start endpoints for one test; all are shut down after it."""
    # A corporate HTTP(S)_PROXY would otherwise carry the loopback request off the host.
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    started: List[_Endpoint] = []

    def start(status: int = 200, message: str = "", reply=None) -> _Endpoint:
        started.append(_Endpoint(status, message, reply).__enter__())
        return started[-1]

    yield start
    for ep in started:
        ep.__exit__(None, None, None)


@pytest.fixture
def endpoint(open_endpoint):
    return open_endpoint()


def test_a_native_tool_call_goes_through_the_real_litellm(endpoint):
    env = _Env()
    loop = LiteLLMTerminalAgentLoop(
        model="openai/test-model", env=env, max_turns=4,
        api_base=endpoint.base_url, api_key="test-key",
    )
    result = loop.solve(task_id="terminal-bench/probe", instruction="say hi")

    # A litellm that cannot make a tools= call (1.106.x without `mcp`) fails here, with
    # its "Generation failed: No module named 'mcp'" in the diff.
    assert [t.error for t in result.turns] == [None, None]
    assert result.error is None
    # The tool call was parsed: turn 0 ran the shell command it named, turn 1 submitted.
    assert [t.action for t in result.turns] == ["shell", "submit"]
    assert env.commands == ["echo hi"]
    assert result.submitted and result.num_commands == 1, "submit runs no command"
    assert result.total_prompt_tokens == 40 and result.total_completion_tokens == 10
    # No ReACT fallback: tools were sent on every request, and still would be.
    assert [r["path"] for r in endpoint.requests] == ["/v1/chat/completions"] * 2
    assert all([t["function"]["name"] for t in r["body"].get("tools", [])] == ["shell", "submit"]
               for r in endpoint.requests)
    assert loop._use_native_tools is True and result.react_fallback is None


# ── a whole run against an endpoint that fails ────────────────────────────────
#
# `agentsysperf run -b terminal-bench` needs Docker or a cluster for its task
# environments, so these drive run_benchmark with the real Terminal-Bench adapter's
# agent and scoring path, the real litellm agent and litellm itself, and fake only the
# environment and the oracle (the untouched task fails its tests: reward 0).


def _fake_terminal_bench(monkeypatch, tasks=("a", "b"), reward=0.0):
    """Make run_driver's Terminal-Bench adapter one whose environment and oracle are fakes."""
    from agentsysperf import run_driver as rd
    from agentsysperf.benchmarks.terminal_bench.adapter import (
        OracleVerdict,
        TerminalBenchAdapter,
    )
    from agentsysperf.protocols import TaskSpec

    env = _Env()
    adapter = TerminalBenchAdapter.__new__(TerminalBenchAdapter)
    adapter._make_environment = lambda task, *, run_context=None: env
    adapter._start_environment = lambda e: None
    adapter._run_setup = lambda task, e: None
    adapter._run_oracle = lambda task, e: OracleVerdict(reward, "reward.txt")
    adapter._teardown_environment = lambda e: None
    specs = [TaskSpec(id=f"terminal-bench/{t}", instruction=f"do {t}", category="t")
             for t in tasks]
    monkeypatch.setattr(rd, "_build_adapter_and_tasks", lambda _cfg: (adapter, specs))
    return env


def _terminal_bench_run(monkeypatch, store, endpoint, run_id, tasks=("a", "b"), reward=0.0,
                        max_turns=10):
    from agentsysperf import run_driver as rd

    env = _fake_terminal_bench(monkeypatch, tasks, reward)
    cfg = rd.RunConfig(benchmark="terminal_bench", agent="litellm", model="openai/test-model",
                       api_base=endpoint.base_url, api_key="test-key", run_id=run_id,
                       max_turns=max_turns, profile="minimal")
    return env, (lambda: rd.run_benchmark(cfg, store=store, stamp=1))


def _rows(store, run_id):
    return {r["task_id"]: r for r in store.query_tasks(run_id)}


def test_a_run_against_a_failing_endpoint_stores_errors_not_scores(
        monkeypatch, store, open_endpoint):
    endpoint = open_endpoint(500, "upstream authentication failed")
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "dead-endpoint")
    summary = run()

    assert env.commands == [], "the agent never got a reply, so it never ran anything"
    assert summary.execution_failures == 2 and summary.passed == 0
    rows = _rows(store, "dead-endpoint")
    assert {r["status"] for r in rows.values()} == {"error"}, "not two scored zeros"
    for r in rows.values():
        # The oracle judged the untouched task 0; an error row stores no reward.
        assert r["reward"] is None and not r["passed"]
        assert r["error"].startswith("model generation failed 3 times: ")
        assert "upstream authentication failed" in r["error"]
    assert store.get_run("dead-endpoint")["metadata"]["execution_failures"] == 2
    assert all("tools" in r["body"] for r in endpoint.requests), "no ReACT fallback"


def _command_then_empty(n: int, body: Dict[str, Any]) -> Dict[str, Any]:
    """A command on a conversation's first turn, then nothing but empty replies."""
    acted = any(m.get("role") == "assistant" for m in body["messages"])
    return _empty_reply(n) if acted else _tool_reply(n, "shell", {"command": "echo hi"})


def test_empty_replies_after_a_command_leave_the_trial_scored(monkeypatch, store, open_endpoint):
    # The agent ran a command, then the model spent its output budget on reasoning
    # twice. The oracle says the task is solved: it stays in the pass rate, as it does
    # when the calls after a command hit the model's own limit, instead of leaving as an
    # execution error.
    endpoint = open_endpoint(reply=_command_then_empty)
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "late-empty", reward=1.0)
    summary = run()

    assert env.commands == ["echo hi", "echo hi"], "each task ran its command"
    assert len(endpoint.requests) == 6, "each loop stopped after two empty replies"
    assert summary.execution_failures == 0 and summary.passed == 2
    rows = _rows(store, "late-empty")
    assert {(r["status"], r["reward"], r["passed"], r["error"]) for r in rows.values()} == {
        ("scored", 1.0, True, None)}
    stopped = store.get_run("late-empty")["metadata"]["stopped_early_tasks"]
    assert set(stopped) == {"terminal-bench/a", "terminal-bench/b"}
    assert all(v.startswith("after turn 2 and 1 command(s): Empty model reply twice in a row "
                            "(finish_reason=length)") for v in stopped.values())


def test_empty_replies_before_any_command_are_an_execution_error(
        monkeypatch, store, open_endpoint):
    endpoint = open_endpoint(reply=lambda n, body: _empty_reply(n))
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "early-empty", reward=1.0)
    summary = run()

    assert env.commands == [] and len(endpoint.requests) == 4
    assert summary.execution_failures == 2 and summary.passed == 0
    for r in _rows(store, "early-empty").values():
        assert (r["status"], r["reward"], r["passed"]) == ("error", None, False)
        assert r["error"].startswith("Empty model reply twice in a row (finish_reason=length)")
    assert store.get_run("early-empty")["metadata"]["stopped_early_tasks"] is None


def _failed_failed_empty(n: int, body: Dict[str, Any]):
    """Per HTTP request: HTTP 500 six times, then an empty reply, over and over. The client
    sends a call that gets a 500 three times (two retries), so per model call this is two
    failed calls and an empty reply, repeating."""
    if n % 7 == 6:
        return _empty_reply(n)
    return 500, {"error": {"message": "flaky upstream", "code": 500}}


def test_failed_calls_between_empty_replies_are_an_execution_error(
        monkeypatch, store, open_endpoint):
    # Counted apart, the 500s reset the empty replies' count and each empty reply the
    # 500s', so this endpoint used up every turn and both tasks were stored scored 0.
    endpoint = open_endpoint(reply=_failed_failed_empty)
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "alt-gap", reward=1.0)
    summary = run()

    assert env.commands == []
    assert len(endpoint.requests) == 14, "each task stopped at its third model call"
    assert summary.execution_failures == 2 and summary.passed == 0
    for r in _rows(store, "alt-gap").values():
        assert (r["status"], r["reward"], r["passed"]) == ("error", None, False)
        assert r["error"].startswith("no usable model reply 3 times in a row: 2 failed calls")
        assert "flaky upstream" in r["error"]
        assert "and 1 empty reply (finish_reason=length)" in r["error"]
    assert store.get_run("alt-gap")["metadata"]["execution_failures"] == 2


def test_a_one_turn_trial_whose_reply_was_empty_is_an_execution_error(
        monkeypatch, store, open_endpoint):
    endpoint = open_endpoint(reply=lambda n, body: _empty_reply(n))
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "one-turn-empty", reward=1.0,
                                   max_turns=1)
    summary = run()

    assert env.commands == [] and len(endpoint.requests) == 2
    assert summary.execution_failures == 2 and summary.passed == 0
    for r in _rows(store, "one-turn-empty").values():
        assert (r["status"], r["reward"], r["passed"]) == ("error", None, False)
        assert r["error"].startswith(
            "no usable model reply 1 time: 1 empty reply (finish_reason=length)")


def _command_then(status: int, message: str, kind: str = ""):
    """A command on a conversation's first turn, then HTTP *status* on every later call."""
    error = {"message": message, "code": status, **({"type": kind} if kind else {})}

    def reply(n: int, body: Dict[str, Any]):
        if any(m.get("role") == "assistant" for m in body["messages"]):
            return status, {"error": error}
        return _tool_reply(n, "shell", {"command": "echo hi"})
    return reply


def test_context_window_failures_after_a_command_leave_the_task_scored(
        monkeypatch, store, open_endpoint):
    # The model's own limit: the oracle judges what the agent did before it.
    endpoint = open_endpoint(reply=_command_then(
        400, "This model's maximum context length is 8192 tokens. However, your messages "
             "resulted in 9000 tokens.", "invalid_request_error"))
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "late-400", reward=1.0,
                                   max_turns=4)
    summary = run()

    assert env.commands == ["echo hi", "echo hi"]
    assert len(endpoint.requests) == 8, "a 400 is not retried: 1 + 3 calls per task"
    assert summary.execution_failures == 0 and summary.passed == 2
    assert {(r["status"], r["reward"], r["error"]) for r in _rows(store, "late-400").values()} \
        == {("scored", 1.0, None)}
    # The stored run says how each failed call was read.
    kinds = [s["extra"].get("failure_kind")
             for s in store.query_spans("late-400", span_kind="llm_call")]
    assert (kinds.count(None), kinds.count("model_limit"), len(kinds)) == (2, 6, 8)


def test_a_context_window_failure_a_gateway_answers_with_a_500_leaves_the_task_scored(
        monkeypatch, store, open_endpoint):
    # litellm reads the body and raises ContextWindowExceededError, with status 500.
    endpoint = open_endpoint(reply=_command_then(
        500, "This model's maximum context length is 8192 tokens. However, your messages "
             "resulted in 9000 tokens.", "invalid_request_error"))
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "late-500-ctx", reward=1.0,
                                   max_turns=4)
    summary = run()

    assert env.commands == ["echo hi", "echo hi"]
    assert summary.execution_failures == 0 and summary.passed == 2
    assert {(r["status"], r["reward"], r["error"])
            for r in _rows(store, "late-500-ctx").values()} == {("scored", 1.0, None)}


def test_a_refusal_whose_body_names_a_bad_request_still_stops_the_run(
        monkeypatch, store, open_endpoint):
    # litellm names the class from the body's text: this 401 arrives as a BadRequestError.
    endpoint = open_endpoint(reply=lambda n, body: (401, {"error": {
        "message": "the key was refused", "code": 401, "type": "invalid_request_error"}}))
    from agentsysperf.run_driver import RunAbortedError

    _env, run = _terminal_bench_run(monkeypatch, store, endpoint, "refused-400ish")
    with pytest.raises(RunAbortedError, match="BadRequestError, HTTP 401"):
        run()
    assert len(endpoint.requests) == 1
    assert store.get_run("refused-400ish")["status"] == "aborted"


def test_a_refused_key_stops_the_run_at_its_first_task(monkeypatch, store, open_endpoint):
    from agentsysperf.run_driver import RunAbortedError

    endpoint = open_endpoint(401, "invalid api key")
    _env, run = _terminal_bench_run(monkeypatch, store, endpoint, "bad-key")
    with pytest.raises(RunAbortedError, match="AuthenticationError"):
        run()

    assert len(endpoint.requests) == 1, "one refused call is enough to know"
    run_row = store.get_run("bad-key")
    assert run_row["status"] == "aborted" and "HTTP 401" in run_row["metadata"]["abort_reason"]
    rows = _rows(store, "bad-key")
    assert rows["terminal-bench/a"]["status"] == "error"
    assert rows["terminal-bench/b"]["error"].startswith("not run: ")


# ── what `agentsysperf run` says and returns ───────────────────────────────────


def _cli_run(monkeypatch, store, endpoint, run_id):
    """`agentsysperf run` over tasks a and b; returns the result and the fake environment."""
    from typer.testing import CliRunner

    from agentsysperf.cli import app

    env = _fake_terminal_bench(monkeypatch)
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    return CliRunner().invoke(app, [
        "run", "-b", "terminal-bench", "--tasks", "a,b", "--agent", "litellm",
        "--model", "openai/test-model", "--llm-base-url", endpoint.base_url,
        "--llm-api-key", "test-key", "--max-turns", "10", "--run-id", run_id,
        "--measurement-profile", "minimal"], env={"COLUMNS": "200"}), env


def test_run_exits_1_and_reports_no_throughput_when_no_task_reached_the_model(
        monkeypatch, store, open_endpoint):
    res, _env = _cli_run(monkeypatch, store, open_endpoint(500, "upstream down"), "cli-dead")
    assert res.exit_code == 1, res.output
    out = " ".join(res.output.split())  # rich wraps the table caption
    assert "Run cli-dead: 2 of 2 task(s) ended in an execution error" in out
    assert "of the rest" not in out, "nothing is left to have passed"
    assert "No throughput: every task ended in an execution error." in out
    assert "tasks/min" not in out
    assert {r["status"] for r in store.query_tasks("cli-dead")} == {"error"}


def test_run_exits_0_when_the_agent_ran_and_failed(monkeypatch, store, open_endpoint):
    # The endpoint answers (a command, then submit) and the oracle scores the task 0:
    # a wrong answer is a result, not an error.
    res, _env = _cli_run(monkeypatch, store, open_endpoint(), "cli-scored")
    assert res.exit_code == 0, res.output
    out = " ".join(res.output.split())
    assert "Run cli-scored: 0/2 passed" in out and "execution error" not in out
    assert "Throughput: " in out and "tasks/min" in out
    assert {r["status"] for r in store.query_tasks("cli-scored")} == {"scored"}


def test_an_outage_after_a_command_is_an_execution_error_and_run_exits_1(
        monkeypatch, store, open_endpoint):
    # The agent ran a command, then the endpoint answered 500 on every call: the
    # verifier would score work the outage cut short, so the task is not scored.
    endpoint = open_endpoint(reply=_command_then(500, "upstream down"))
    res, env = _cli_run(monkeypatch, store, endpoint, "cli-late-500")

    assert res.exit_code == 1, res.output
    assert env.commands == ["echo hi", "echo hi"], "each task ran its command first"
    # Per task: the command's call, then three failed calls the client sent three times each.
    assert len(endpoint.requests) == 2 * (1 + 3 * 3)
    out = " ".join(res.output.split())
    assert "Run cli-late-500: 2 of 2 task(s) ended in an execution error" in out
    for r in store.query_tasks("cli-late-500"):
        assert (r["status"], r["reward"], r["passed"], r["num_commands"]) == (
            "error", None, False, 1)
        assert r["error"].startswith("model generation failed 3 times after the agent ran "
                                     "1 command(s), with no usable reply in between: ")
        assert "upstream down" in r["error"]
    assert store.get_run("cli-late-500")["metadata"]["agent_max_failed_generations"] == 3


# ── the same endpoints through the record proxy (`agentsysperf run --record`) ────
#
# The proxy forwards each call to the endpoint and journals the reply. Whether a failed
# call ends the trial is read from the status the agent sees, so the proxy must answer
# with the endpoint's own status: a record run is judged as the live run is.


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _recorded_run(monkeypatch, store, endpoint, run_id, fixture, reward=0.0, max_turns=10,
                  **cfg_kw):
    from agentsysperf import run_driver as rd

    env = _fake_terminal_bench(monkeypatch, ("a", "b"), reward)
    # run_benchmark points the agent at the proxy through these; put them back after.
    for var in ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL",
                "AGENTSYSPERF_UPSTREAM_KEY"):
        monkeypatch.delenv(var, raising=False)
    cfg = rd.RunConfig(benchmark="terminal_bench", agent="litellm", model="openai/test-model",
                       run_id=run_id, max_turns=max_turns, profile="minimal",
                       replay_mode="record", fixture=fixture, upstream=endpoint.base_url,
                       proxy_port=_free_port(), output_dir=fixture.parent / "out", **cfg_kw)
    return env, (lambda: rd.run_benchmark(cfg, store=store, stamp=1))


def test_under_record_a_context_window_failure_after_a_command_leaves_the_task_scored(
        monkeypatch, store, open_endpoint, tmp_path):
    endpoint = open_endpoint(reply=_command_then(
        400, "This model's maximum context length is 8192 tokens. However, your messages "
             "resulted in 9000 tokens.", "invalid_request_error"))
    fixture = tmp_path / "rec.jsonl"
    env, run = _recorded_run(monkeypatch, store, endpoint, "rec-400", fixture, reward=1.0,
                             max_turns=4)
    summary = run()

    assert env.commands == ["echo hi", "echo hi"]
    assert len(endpoint.requests) == 8, "a 400 is not retried: 1 + 3 calls per task"
    assert summary.execution_failures == 0 and summary.passed == 2
    assert {(r["status"], r["reward"], r["error"]) for r in _rows(store, "rec-400").values()} \
        == {("scored", 1.0, None)}
    # The journal holds the replies; a refused call is not one.
    entries = [json.loads(line) for line in fixture.read_text().splitlines()]
    assert [e["turn"] for e in entries] == [0, 0]
    assert all("choices" in e["response"] for e in entries)
    # The proxy's own log is kept with the run, a line per call, the refused ones too.
    log = (fixture.parent / "out" / "replay_proxy.log").read_text()
    assert (log.count("RECORD trial="), log.count("UPSTREAM 400 trial=")) == (2, 6)
    # A new fixture is one being recorded, not one every replayed call will miss.
    assert f"Recording to a new fixture {fixture}." in log and "will miss" not in log


def test_under_record_the_proxy_logs_where_the_run_config_says(
        monkeypatch, store, open_endpoint, tmp_path):
    # run-streams sets proxy_log for each task run: the task runs of a rung share --output.
    endpoint = open_endpoint(reply=_command_then_empty)
    fixture = tmp_path / "rec.jsonl"
    proxy_log = tmp_path / "out" / "rec-own" / "replay_proxy.log"
    _env, run = _recorded_run(monkeypatch, store, endpoint, "rec-own", fixture,
                              proxy_log=proxy_log)
    run()

    assert proxy_log.read_text().count("RECORD trial=") == len(endpoint.requests) == 6
    assert not (tmp_path / "out" / "replay_proxy.log").exists()


def test_under_record_a_refused_key_stops_the_run_at_its_first_task(
        monkeypatch, store, open_endpoint, tmp_path):
    from agentsysperf.run_driver import RunAbortedError

    endpoint = open_endpoint(401, "invalid api key")
    _env, run = _recorded_run(monkeypatch, store, endpoint, "rec-401", tmp_path / "rec.jsonl")
    with pytest.raises(RunAbortedError, match="AuthenticationError"):
        run()

    assert len(endpoint.requests) == 1, "one refused call is enough to know"
    run_row = store.get_run("rec-401")
    assert run_row["status"] == "aborted" and "HTTP 401" in run_row["metadata"]["abort_reason"]
    assert "invalid api key" in run_row["metadata"]["abort_reason"]


# ── a fixture miss through the real replay proxy (`agentsysperf run --replay`) ────
#
# Recorded where the model refused every call after the first command (a context-window
# 400, which --record scores and does not journal), each trial's fixture holds turn 0
# only. Replayed, turn 1 misses after the agent has acted. The proxy answered the miss
# with a 400 that the agent read as the model's own limit (model_limit).


def _replayed_run(monkeypatch, store, run_id, fixture, tasks, reward=1.0):
    from agentsysperf import run_driver as rd

    env = _fake_terminal_bench(monkeypatch, tasks, reward)
    cfg = rd.RunConfig(benchmark="terminal_bench", agent="litellm", model="openai/test-model",
                       run_id=run_id, max_turns=4, profile="minimal", replay_mode="replay",
                       fixture=fixture, proxy_port=_free_port(),
                       output_dir=fixture.parent / run_id)
    return env, rd.run_benchmark(cfg, store=store, stamp=2)


@pytest.fixture
def turn_0_fixture(monkeypatch, store, open_endpoint, tmp_path):
    endpoint = open_endpoint(reply=_command_then(
        400, "This model's maximum context length is 8192 tokens.", "invalid_request_error"))
    fixture = tmp_path / "rec.jsonl"
    _env, run = _recorded_run(monkeypatch, store, endpoint, "rec-turn0", fixture, reward=1.0,
                              max_turns=4)
    run()
    assert [json.loads(line)["turn"] for line in fixture.read_text().splitlines()] == [0, 0]
    return fixture


def test_a_replay_miss_after_a_command_is_an_execution_error_naming_the_fixture(
        monkeypatch, store, turn_0_fixture):
    env, summary = _replayed_run(monkeypatch, store, "rep-miss", turn_0_fixture, ("a", "b"))

    assert env.commands == ["echo hi", "echo hi"], "turn 0 replayed, then the miss"
    assert summary.execution_failures == 2 and summary.passed == 0
    for r in _rows(store, "rep-miss").values():
        assert (r["status"], r["reward"], r["passed"]) == ("error", None, False)
        assert r["error"].startswith(f"fixture miss: replay fixture {turn_0_fixture} has no "
                                     f"reply for request key trial=")
        assert re.search(r"trial=[0-9a-f]{16} turn=1;", r["error"]), r["error"]
    kinds = [s["extra"].get("failure_kind")
             for s in store.query_spans("rep-miss", span_kind="llm_call")]
    assert kinds == [None, "replay_miss"] * 2, "one call after the miss would be one too many"


def test_a_replay_miss_before_any_command_is_an_execution_error_at_once(
        monkeypatch, store, turn_0_fixture):
    env, summary = _replayed_run(monkeypatch, store, "rep-absent", turn_0_fixture, ("c",))

    assert env.commands == [] and summary.execution_failures == 1
    (r,) = _rows(store, "rep-absent").values()
    assert r["status"] == "error" and str(turn_0_fixture) in r["error"]
    assert re.search(r"trial=[0-9a-f]{16} turn=0;", r["error"]), r["error"]
    kinds = [s["extra"].get("failure_kind")
             for s in store.query_spans("rep-absent", span_kind="llm_call")]
    assert kinds == ["replay_miss"]


# ── litellm's own banners ────────────────────────────────────────────────────────
#
# litellm printed a red "Give Feedback / Get Help" block for every failed call and a
# "Provider List" block whenever it could not name a model's provider, several per call
# for a replayed reply whose model is a gateway's name: 288 of them in one 48-call
# replay ladder's log. Run in a fresh interpreter, where nothing but the agent loop's own
# import can have set litellm.suppress_debug_info (a litellm Router, built elsewhere in
# this suite, sets it too).

_BANNER_SCRIPT = """
import sys
from agentsysperf.agent_loops.litellm_terminal_loop import LiteLLMTerminalAgentLoop

class Env:
    async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
        from agentsysperf.benchmarks.environments.base import EnvironmentResult
        return EnvironmentResult(stdout="hi", stderr="", return_code=0)

loop = LiteLLMTerminalAgentLoop(model="openai/test-model", env=Env(), max_turns=3,
                                api_base=sys.argv[1], api_key="test-key")
result = loop.solve(task_id="terminal-bench/probe", instruction="say hi")
print("TURN ERRORS", [t.error is not None for t in result.turns])
"""


def _loop_output(endpoint):
    import subprocess
    import sys

    import os

    # Offline, litellm would fetch its model-cost map from GitHub first (the chart sets
    # the same variable for the driver).
    res = subprocess.run([sys.executable, "-c", _BANNER_SCRIPT, endpoint.base_url],
                         capture_output=True, text=True, timeout=120,
                         env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    assert res.returncode == 0, res.stderr
    return res.stdout + res.stderr


def _gateway_model(n: int, body: Dict[str, Any]) -> Dict[str, Any]:
    reply = _tool_reply(n, "shell" if n == 0 else "submit", {"command": "echo hi"})
    reply["model"] = "openai.gpt-5.4"           # as a gateway recorded it; litellm cannot map it
    return reply


@pytest.mark.parametrize("make", [lambda open_endpoint: open_endpoint(500, "upstream down"),
                                  lambda open_endpoint: open_endpoint(reply=_gateway_model)],
                         ids=["failed-calls", "unmappable-model"])
def test_the_agent_loop_prints_none_of_litellms_banners(open_endpoint, make):
    out = _loop_output(make(open_endpoint))
    assert "TURN ERRORS" in out
    for banner in ("Give Feedback", "Provider List", "_turn_on_debug"):
        assert banner not in out, f"litellm printed its {banner!r} block:\n{out}"


def test_terminus_2_keeps_litellms_banners_off_too():
    import os
    import subprocess
    import sys

    res = subprocess.run([sys.executable, "-c",
                          "import litellm\n"
                          "from agentsysperf.agent_loops import terminus2_invoker as T\n"
                          "T._ensure_phase_logger_registered()\n"
                          "print(litellm.suppress_debug_info)"],
                         capture_output=True, text=True, timeout=120,
                         env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == "True"


# ── a failed call's span ─────────────────────────────────────────────────────────


def test_a_failed_model_calls_span_ends_when_the_call_did(monkeypatch, store, open_endpoint):
    """The loop returned from a failed call before it took the end time, so its llm_call
    span was stored with end_ts_us 0 and duration_us 0 (it ended before it started), while
    the l1 record for the same span held the real 1.4 s of client retries."""
    import time

    def slow_500(n: int, body: Dict[str, Any]):
        time.sleep(0.2)
        return 500, {"error": {"message": "upstream down", "code": 500}}

    endpoint = open_endpoint(reply=slow_500)
    _env, run = _terminal_bench_run(monkeypatch, store, endpoint, "slow-500", tasks=("a",))
    run()

    spans = store.query_spans("slow-500", span_kind="llm_call")
    assert len(spans) == 3 and {s["status"] for s in spans} == {"error"}
    for s in spans:
        assert s["end_ts_us"] > s["start_ts_us"] > 0, s
        assert s["duration_us"] >= 200_000, "the endpoint took 0.2 s to refuse each attempt"
        assert abs((s["end_ts_us"] - s["start_ts_us"]) - s["duration_us"]) < 50_000
        (l1,) = store.query_measurements("slow-500", layer="l1", span_id=s["span_id"])
        assert abs(l1["payload"]["duration_us"] - s["duration_us"]) < 50_000, l1["payload"]


def test_num_commands_counts_the_commands_the_agent_ran_not_its_submit(
        monkeypatch, store, open_endpoint):
    """task_results.num_commands was one more than the run's tool_call spans on every
    litellm row: the submit action counted as a command."""
    def two_commands_then_submit(n: int, body: Dict[str, Any]) -> Dict[str, Any]:
        acted = sum(m.get("role") == "assistant" for m in body["messages"])
        return (_tool_reply(n, "submit", {}) if acted >= 2
                else _tool_reply(n, "shell", {"command": f"echo {acted}"}))

    endpoint = open_endpoint(reply=two_commands_then_submit)
    env, run = _terminal_bench_run(monkeypatch, store, endpoint, "two-cmds", tasks=("a",),
                                   reward=1.0)
    run()

    assert env.commands == ["echo 0", "echo 1"]
    (row,) = store.query_tasks("two-cmds")
    tool_calls = store.query_spans("two-cmds", span_kind="tool_call")
    assert row["num_commands"] == len(tool_calls) == 2
