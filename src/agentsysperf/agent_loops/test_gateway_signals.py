#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The litellm loop on a LiteLLM gateway: the cache bypass, a cache hit, a guardrail block.

The Intel Agent Toolkit's LiteLLM proxy answers from a Redis response cache and screens
every request with a content-safety guardrail. Both change what a turn measures. Here a
stdlib HTTP server on 127.0.0.1 answers the way that proxy does, as LiteLLM's source has
it, and the loop drives it through its own ``litellm.completion`` call, litellm not
mocked (as in test_litellm_unmocked.py):

* a cache hit: HTTP 200 with ``x-litellm-cache-key`` (set only on a hit; 1.84.0
  ``proxy/common_request_processing.py`` get_custom_headers, ``caching_handler.py``);
* a guardrail block on 1.84.0: HTTP 500, ``Custom code guardrail execution failed:
  Blocked by the content-safety guardrail: ...`` (the custom-code guardrail wraps its own
  ModifyResponseException as an execution error);
* a guardrail block on 1.105.1: HTTP 200, the block's text as the reply and
  ``finish_reason`` ``content_filter`` (the passthrough answer);
* a key that may not set the bypass: HTTP 403 ``Not allowed to set no-cache as a cache
  control`` (``proxy/hooks/cache_control_check.py``).

Run: pytest src/agentsysperf/agent_loops/test_gateway_signals.py -q
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import pytest

from agentsysperf.agent_loops import litellm_terminal_loop as L
from agentsysperf.agent_loops.litellm_invoker import LiteLLMAgentInvoker
from agentsysperf.agent_loops.test_litellm_unmocked import _Env, _fake_terminal_bench, _tool_reply
from agentsysperf.trace.builder import turns_to_steptraces

VERSION = {"x-litellm-version": "1.84.0"}
HIT = {**VERSION, "x-litellm-cache-key": "6f1c0a9e"}
BLOCK = "Blocked by the content-safety guardrail: unsafe content (categories: Violent)."
#: LiteLLM 1.84.0's error body for a pre-call custom-code guardrail block.
BLOCK_500 = {"error": {"message": f"Custom code guardrail execution failed: {BLOCK}",
                       "type": "None", "param": "None", "code": "500"}}

Reply = Tuple[int, Dict[str, Any], Mapping[str, str]]


def _blocked_200(n: int) -> Dict[str, Any]:
    """LiteLLM 1.105.1's answer to a pre-call guardrail block."""
    return {"id": f"chatcmpl-{n}", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "content_filter",
                         "message": {"role": "assistant", "content": BLOCK}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def _acted(body: Mapping[str, Any]) -> bool:
    return any(m.get("role") == "assistant" for m in body["messages"])


def _solve(n: int, body: Mapping[str, Any], headers: Mapping[str, str] = VERSION) -> Reply:
    """A command, then submit."""
    acted = _acted(body)
    return 200, _tool_reply(n, "submit" if acted else "shell",
                            {} if acted else {"command": "echo hi"}), headers


class _Gateway:
    """An OpenAI-compatible endpoint answering ``reply(n, body)`` = (status, body, headers)."""

    def __init__(self, reply: Callable[[int, Mapping[str, Any]], Reply]) -> None:
        self.requests: List[Dict[str, Any]] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 — the stdlib's name
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                gateway.requests.append(body)
                status, answer, headers = reply(len(gateway.requests) - 1, body)
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Retry-After-Ms", "1")   # the client's own 5xx retries
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def gateway(monkeypatch):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    started: List[_Gateway] = []

    def start(reply=_solve) -> _Gateway:
        started.append(_Gateway(reply))
        return started[-1]

    yield start
    for g in started:
        g.close()


def _solve_with(gw: _Gateway, *, max_turns: int = 6, **kw) -> Tuple[L.TrialResult, _Env]:
    env = _Env()
    loop = L.LiteLLMTerminalAgentLoop(model="openai/test-model", env=env, max_turns=max_turns,
                                      api_base=gw.base_url, api_key="test-key", **kw)
    return loop.solve(task_id="terminal-bench/t", instruction="do t"), env


# ── the cache bypass ──────────────────────────────────────────────────────────

def test_on_a_litellm_path_every_call_carries_the_cache_bypass_in_its_body(gateway):
    gw = gateway()
    result, _ = _solve_with(gw, bypass_gateway_cache=True)
    assert result.error is None and len(gw.requests) == 2
    assert all(body["cache"] == {"no-cache": True} for body in gw.requests)


def test_off_a_litellm_path_no_call_carries_a_cache_field(gateway):
    """A model server or another gateway may refuse a field it does not know."""
    gw = gateway()
    result, _ = _solve_with(gw)
    assert result.error is None and len(gw.requests) == 2
    assert not any("cache" in body for body in gw.requests)


def test_the_invoker_hands_the_bypass_to_each_trials_loop(gateway):
    gw = gateway()
    invoker = LiteLLMAgentInvoker(model="openai/test-model", max_turns=6, api_base=gw.base_url,
                                  api_key="test-key", bypass_gateway_cache=True)
    invoker.invoke("do t", environment=_Env(), metadata={"task_id": "terminal-bench/t"})
    assert gw.requests and all(body["cache"] == {"no-cache": True} for body in gw.requests)
    assert LiteLLMAgentInvoker().bypass_gateway_cache is False


def test_a_key_that_may_not_set_the_bypass_stops_the_run_and_says_how_to_mint_one(gateway):
    gw = gateway(lambda n, body: (403, {"error": {
        "message": "Not allowed to set no-cache as a cache control. Contact admin to change "
                   "permissions.", "code": "403"}}, {}))
    result, _ = _solve_with(gw, bypass_gateway_cache=True)
    assert len(gw.requests) == 1, "every call would be refused the same way"
    assert result.abort_run and result.abort_run == result.error
    assert "allowed_cache_controls" in result.abort_run and "no-cache" in result.abort_run


# ── a cache hit ───────────────────────────────────────────────────────────────

def test_a_call_a_response_cache_answered_keeps_its_reply_and_loses_its_timing(gateway):
    gw = gateway(lambda n, body: _solve(n, body, HIT if n == 0 else VERSION))
    result, env = _solve_with(gw, bypass_gateway_cache=True)

    # The reply was used: the agent ran the command it named, then submitted.
    assert env.commands == ["echo hi"] and result.submitted and result.error is None
    assert [t.timing_invalid for t in result.turns] == [L.GATEWAY_CACHE_HIT, None]
    assert result.gateway_cache_hits.startswith("turn 0 of 2: answered from a response cache")
    assert result.litellm_versions == ["1.84.0"]
    assert result.to_dict()["gateway_cache_hits"] == result.gateway_cache_hits
    # The stored trace says which call's duration is a cache read.
    rows = turns_to_steptraces(run_id="r", task_id="terminal-bench/t", turns=result.turns,
                               model="openai/test-model")
    llm = {r.span_id: r for r in rows if r.span_id.endswith("_llm")}
    assert llm["terminal-bench/t/turn_0_llm"].extra["timing_invalid"] == L.GATEWAY_CACHE_HIT
    assert "timing_invalid" not in llm["terminal-bench/t/turn_1_llm"].extra
    assert llm["terminal-bench/t/turn_0_llm"].status == "ok"


def test_without_a_cache_key_no_call_is_marked(gateway):
    result, _ = _solve_with(gateway())
    assert [t.timing_invalid for t in result.turns] == [None, None]
    assert result.gateway_cache_hits is None


# ── a guardrail block ─────────────────────────────────────────────────────────

def test_a_guardrail_block_as_http_500_is_its_own_failure_and_says_so(gateway):
    """LiteLLM 1.84.0 (what Toolkit Manager v1.2.0 installs): not an endpoint outage, the
    gateway's policy. Before any command three in a row end the trial as an error, not a
    score."""
    gw = gateway(lambda n, body: (500, BLOCK_500, VERSION))
    result, env = _solve_with(gw)

    assert env.commands == []
    assert [t.failure_kind for t in result.turns] == [L.GUARDRAIL_BLOCK] * 3
    assert all(t.config_error is None for t in result.turns), "a block is not a configuration"
    assert result.abort_run is None, "one task's prompt, not every task's"
    assert result.error == (f"model generation failed 3 times: blocked by the gateway's "
                            f"content-safety guardrail: unsafe content (categories: Violent).")
    assert result.guardrail_blocked == ("turn 2: blocked by the gateway's content-safety "
                                        "guardrail: unsafe content (categories: Violent).")
    assert result.litellm_versions == ["1.84.0"], "read from the error's headers too"


def test_a_guardrail_block_as_http_200_is_not_taken_as_the_models_reply(gateway):
    """LiteLLM 1.105.1 answers a block with HTTP 200 and the block's text as the reply.
    Taken as a reply, it entered the conversation as the model's words and the agent was
    told it named no action. After a command, three end the trial as an error."""
    gw = gateway(lambda n, body: ((200, _blocked_200(n), VERSION) if _acted(body)
                                  else _solve(n, body)))
    result, env = _solve_with(gw)

    assert env.commands == ["echo hi"]
    assert [t.failure_kind for t in result.turns] == [None] + [L.GUARDRAIL_BLOCK] * 3
    assert all(t.stop_reason == "content_filter" for t in result.turns[1:])
    assert result.error.startswith("model generation failed 3 times after the agent ran 1 "
                                   "command(s), with no usable reply in between: blocked by "
                                   "the gateway's content-safety guardrail: unsafe content")
    # The conversation never carried the block: each retry sent the same messages.
    assert not any(L.llm_path.GUARDRAIL_BLOCK_PREFIX in str(m.get("content"))
                   for body in gw.requests for m in body["messages"])
    assert gw.requests[1]["messages"] == gw.requests[3]["messages"]
    assert result.guardrail_blocked.startswith("turn 3: blocked by the gateway's")


def test_content_filter_text_that_is_not_the_toolkits_block_is_a_reply(gateway):
    """Only the toolkit's own prefix is a block: another filter's partial text is the
    model's reply and goes through the parser as any reply does."""
    def reply(n, body):
        answer = _blocked_200(n)
        answer["choices"][0]["message"]["content"] = (
            'Thought: done\nAction: submit\nAction Input: {}')
        return 200, answer, VERSION

    result, _ = _solve_with(gateway(reply))
    assert [t.failure_kind for t in result.turns] == [None]
    assert result.submitted and result.guardrail_blocked is None


# ── a run: what the run records ───────────────────────────────────────────────

def test_a_run_records_the_path_the_gateways_facts_and_leaves_cached_tasks_unanalyzed(
        monkeypatch, store, gateway, tmp_path):
    """Task a's first call is a cache hit, task b's calls are all guardrail blocks, task c
    runs clean. The run names the path by class and never by URL, says the bypass was
    sent and which LiteLLM answered, lists a and b, and the analyzers see c only."""
    from agentsysperf import run_driver as rd

    def reply(n, body):
        task = next(t for t in "abc" if f"do {t}" in json.dumps(body["messages"]))
        if task == "b":
            return 500, BLOCK_500, VERSION
        return _solve(n, body, HIT if task == "a" and not _acted(body) else VERSION)

    gw = gateway(reply)
    monkeypatch.setenv("AGENTSYSPERF_LLM_PATH", "litellm")
    monkeypatch.setenv("AGENTSYSPERF_GATEWAY_GUARDRAILS", "true")
    monkeypatch.setenv("AGENTSYSPERF_GATEWAY_CACHE", "true")
    _fake_terminal_bench(monkeypatch, ("a", "b", "c"), reward=1.0)
    cfg = rd.RunConfig(benchmark="terminal_bench", agent="litellm", model="openai/test-model",
                       api_base=gw.base_url, api_key="sk-not-a-real-key", run_id="gw",
                       max_turns=6, profile="minimal")
    summary = rd.run_benchmark(cfg, store=store, stamp=1)

    assert all(body["cache"] == {"no-cache": True} for body in gw.requests)
    meta = store.get_run("gw")["metadata"]
    assert meta["llm_path"] == {"class": "litellm", "class_source": "contract",
                                "gateway": {"guardrails": True, "cache": True},
                                "cache_bypass": True, "litellm_version": "1.84.0"}
    assert list(meta["gateway_cache_hit_tasks"]) == ["terminal-bench/a"]
    assert meta["guardrail_blocked_tasks"]["terminal-bench/b"].startswith(
        "turn 2: blocked by the gateway's content-safety guardrail: unsafe content")
    rows = {r["task_id"]: r for r in store.query_tasks("gw")}
    assert rows["terminal-bench/a"]["status"] == "scored" and rows["terminal-bench/a"]["passed"]
    assert rows["terminal-bench/b"]["status"] == "error"
    assert "blocked by the gateway's content-safety guardrail" in rows["terminal-bench/b"]["error"]
    assert summary.passed == 2 and summary.execution_failures == 1
    assert meta["analysis_excluded_tasks"] == ["terminal-bench/a", "terminal-bench/b"]
    assert not [v for v in store.query_verdicts("gw")
                if str(v.get("task_id")).startswith(("terminal-bench/a", "terminal-bench/b"))]
    # No URL and no key anywhere in what the run stored about itself.
    stored = json.dumps(meta)
    assert gw.base_url not in stored and "127.0.0.1" not in stored
    assert "sk-not-a-real-key" not in stored
    # The report says why task a is missing from the verdicts, beside the errored b.
    from agentsysperf.reporting import MarkdownReportGenerator

    out = tmp_path / "gw.md"
    MarkdownReportGenerator().generate_report(run_id="gw", store=store, output_path=out)
    report = out.read_text()
    assert "_Left out of the analysis: the 1 task(s) in status error._" in report
    assert ("_Left out of the analysis: the 1 task(s) with model calls a response cache "
            "answered, whose timings are cache reads, not inference._") in report


def test_a_run_on_an_unknown_path_sends_no_bypass_and_records_that(monkeypatch, store, gateway):
    """The classic cluster: a base URL that names none of the toolkit's services and no
    contract key. Requests are what they were; the run says the class is unknown."""
    from agentsysperf import run_driver as rd

    for key in ("AGENTSYSPERF_LLM_PATH", "AGENTSYSPERF_GATEWAY_GUARDRAILS",
                "AGENTSYSPERF_GATEWAY_CACHE", "AGENTSYSPERF_GATEWAY_HYBRID_ROUTER"):
        monkeypatch.delenv(key, raising=False)
    gw = gateway()
    _fake_terminal_bench(monkeypatch, ("a",), reward=1.0)
    cfg = rd.RunConfig(benchmark="terminal_bench", agent="litellm", model="openai/test-model",
                       api_base=gw.base_url, api_key="test-key", run_id="classic",
                       max_turns=6, profile="minimal")
    rd.run_benchmark(cfg, store=store, stamp=1)

    assert gw.requests and not any("cache" in body for body in gw.requests)
    meta = store.get_run("classic")["metadata"]
    assert meta["llm_path"] == {"class": None, "class_source": None, "gateway": None,
                                "cache_bypass": False, "litellm_version": "1.84.0"}
    assert meta["gateway_cache_hit_tasks"] is None and meta["guardrail_blocked_tasks"] is None
    assert meta["analysis_excluded_tasks"] is None
