#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A fixture miss must be permanent, non-retryable, and fatal to the trial.

These cover the two halves of the same defect: the proxy advertised a miss as a
transient 503 so clients retried it, and the agent loop then swallowed the error
and walked to max_turns (observed: turns 0..199 on a single miss), burying the
cause and wasting the run.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from agentsysperf.replay import proxy
from agentsysperf.replay.fixture import FIXTURE_MISS_MARKER, FIXTURE_MISS_STATUS


def _write_fixture(tmp_path: Path, entries: list[dict]) -> Path:
    p = tmp_path / "fixture.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return p


def _entry(trial_key: str, turn: int) -> dict:
    return {
        "trial_key": trial_key, "turn": turn, "latency_ms": 5,
        "wants_stream": False, "recorded_at": 0,
        "response": {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                                  "finish_reason": "stop"}]},
    }


@pytest.fixture(autouse=True)
def _reset_proxy_state():
    """proxy state is module-global; restore it so tests do not leak into each other."""
    saved = (proxy._MODE, proxy._FIXTURE_PATH, proxy._STRICT_MISS,
             proxy._REPLAY_TRIAL, dict(proxy._fixture))
    yield
    (proxy._MODE, proxy._FIXTURE_PATH, proxy._STRICT_MISS,
     proxy._REPLAY_TRIAL, restored) = saved
    proxy._fixture.clear()
    proxy._fixture.update(restored)


def test_miss_status_is_not_retryable():
    """503 is defined as transient, so clients retry it. A miss never resolves."""
    assert FIXTURE_MISS_STATUS == 400
    assert 500 > FIXTURE_MISS_STATUS >= 400, "must be a client error, not a server error"


def test_strict_miss_raises_non_retryable_and_names_the_trial(tmp_path):
    proxy._fixture.clear()
    proxy._FIXTURE_PATH = _write_fixture(tmp_path, [_entry("aaaa1111bbbb2222", 0)])
    proxy._load_fixture(proxy._FIXTURE_PATH)
    proxy._STRICT_MISS = True
    proxy._REPLAY_TRIAL = None

    # A prompt that hashes to something not in the fixture.
    body = {"messages": [{"role": "user", "content": "a task that was never recorded"}]}
    with pytest.raises(HTTPException) as ei:
        asyncio.run(proxy._handle_replay(body))

    assert ei.value.status_code == FIXTURE_MISS_STATUS
    detail = ei.value.detail
    assert FIXTURE_MISS_MARKER in detail
    # The trial_key is the only handle on the missing entry, so it must be named.
    assert f"trial={proxy._trial_key(body['messages'])}" in detail
    # ...and the message must say retrying is pointless, since 400 alone does not.
    assert "permanent" in detail
    # The absent-trial case should list what IS loaded, so "wrong task" is
    # distinguishable from "ran off the end of a recorded trajectory".
    assert "aaaa1111bbbb2222" in detail


def test_miss_past_last_recorded_turn_reports_the_range(tmp_path):
    proxy._fixture.clear()
    key = "cccc3333dddd4444"
    proxy._FIXTURE_PATH = _write_fixture(tmp_path, [_entry(key, 0), _entry(key, 1)])
    proxy._load_fixture(proxy._FIXTURE_PATH)
    proxy._STRICT_MISS = True
    proxy._REPLAY_TRIAL = key  # flexible mode: serve this trial regardless of hash

    body = {"messages": [
        {"role": "user", "content": "anything"},
        {"role": "assistant", "content": "1"},
        {"role": "assistant", "content": "2"},  # turn_index == 2, fixture has 0..1
    ]}
    with pytest.raises(HTTPException) as ei:
        asyncio.run(proxy._handle_replay(body))

    assert ei.value.status_code == FIXTURE_MISS_STATUS
    assert "turns 0..1" in ei.value.detail
    assert "asked for 2" in ei.value.detail


def test_non_strict_miss_still_serves_empty(tmp_path):
    """--no-strict is an explicit opt-out and must keep working."""
    proxy._fixture.clear()
    proxy._FIXTURE_PATH = _write_fixture(tmp_path, [_entry("eeee5555ffff6666", 0)])
    proxy._load_fixture(proxy._FIXTURE_PATH)
    proxy._STRICT_MISS = False
    proxy._REPLAY_TRIAL = None

    resp = asyncio.run(proxy._handle_replay({"messages": [{"role": "user", "content": "unrecorded"}]}))
    assert resp["choices"][0]["message"]["content"] == ""


def test_agent_loop_aborts_on_first_miss_instead_of_walking_max_turns(monkeypatch):
    """One miss must end the trial, not repeat for every remaining turn."""
    from agentsysperf.agent_loops import litellm_terminal_loop as loop_mod

    calls = {"n": 0}

    def fake_run_turn(self, turn_idx, conversation, parent_span_id="unknown"):
        # What _run_turn makes of a call the proxy answered with its miss header.
        calls["n"] += 1
        rec = loop_mod.TurnRecord(turn=turn_idx)
        rec.failure_kind = loop_mod.REPLAY_MISS
        rec.error = loop_mod._replay_miss_error(
            {"fixture": "/fixtures/x.jsonl", "trial": "deadbeefdeadbeef", "turn": turn_idx})
        return rec

    monkeypatch.setattr(loop_mod.LiteLLMTerminalAgentLoop, "_run_turn", fake_run_turn)

    loop = loop_mod.LiteLLMTerminalAgentLoop.__new__(loop_mod.LiteLLMTerminalAgentLoop)
    loop.max_turns = 200
    loop.model = "test-model"
    loop._use_native_tools = True
    loop._run_context = None
    loop._progress = False
    loop.command_metrics = loop_mod.CommandMetrics()
    monkeypatch.setattr(loop, "_build_initial_conversation", lambda instruction: [], raising=False)

    result = loop.solve("some-task", "do the thing")

    assert calls["n"] == 1, f"expected abort after the first miss, made {calls['n']} calls"
    assert result.num_turns == 1
    assert result.error is not None and FIXTURE_MISS_MARKER in result.error
    assert "deadbeefdeadbeef" in result.error, "the trial_key must reach the caller"
    assert "/fixtures/x.jsonl" in result.error, "so must the fixture that cannot answer"


def test_a_miss_says_so_in_a_header_naming_the_fixture_and_the_request_key(tmp_path):
    """The agent loop tells a miss from the model's own 400 by this header, not by the
    message, whose text the client library composes."""
    from agentsysperf.replay.fixture import FIXTURE_MISS_HEADER

    proxy._fixture.clear()
    proxy._FIXTURE_PATH = _write_fixture(tmp_path, [_entry("aaaa1111bbbb2222", 0)])
    proxy._load_fixture(proxy._FIXTURE_PATH)
    proxy._STRICT_MISS = True
    proxy._REPLAY_TRIAL = None
    body = {"messages": [{"role": "user", "content": "a task that was never recorded"}]}
    with pytest.raises(HTTPException) as ei:
        asyncio.run(proxy._handle_replay(body))
    said = json.loads(ei.value.headers[FIXTURE_MISS_HEADER])
    assert said == {"fixture": str(proxy._FIXTURE_PATH),
                    "trial": proxy._trial_key(body["messages"]), "turn": 0}
    ei.value.headers[FIXTURE_MISS_HEADER].encode("ascii")   # a header value must be ASCII
