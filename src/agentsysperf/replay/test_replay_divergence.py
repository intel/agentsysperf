#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A replay is valid only if every turn saw the output that was recorded.

Keying on (first prompt, turn index) alone serves "turn N's response" even
when this host's command failed or had not finished — the run completes, and
may even look faster. These tests pin the observation check that closes that.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import HTTPException

from agentsysperf.replay import proxy
from agentsysperf.replay.fixture import (
    REPLAY_DIVERGENCE_HEADER,
    REPLAY_DIVERGENCE_MARKER,
    REPLAY_DIVERGENCE_STATUS,
    validate_fixture,
)

PROMPT = "Solve the task. Current terminal state: root@abc12345:/app#"


def _msgs(*observations):
    """Conversation: prompt, then (assistant, user-observation) pairs."""
    m = [{"role": "user", "content": PROMPT}]
    for obs in observations:
        m.append({"role": "assistant", "content": '{"commands": []}'})
        m.append({"role": "user", "content": obs})
    return m


def _resp(text='{"commands": [{"keystrokes": "make\\n", "duration": 15}]}'):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}]}


def _entry(messages, turn):
    obs = proxy._observation(messages)
    return {"trial_key": proxy._trial_key(messages), "turn": turn, "latency_ms": 1,
            "wants_stream": False, "recorded_at": 0, "response": _resp(),
            "observation": obs, "observation_sha": proxy._sha(obs),
            "command_wait": "fixed", "scripted_wait_s": 15.0}


@pytest.fixture(autouse=True)
def _reset():
    saved = (proxy._MODE, proxy._ON_DIVERGENCE, proxy._DIVERGENCE_THRESHOLD,
             proxy._ALLOW_UNVERIFIED, proxy._COMMAND_WAIT, proxy._REPLAY_TRIAL,
             dict(proxy._fixture))
    proxy._stats.clear()
    proxy._diverged_seen.clear()
    proxy._MODE, proxy._REPLAY_TRIAL = "replay", None
    proxy._STRICT_MISS = True
    yield
    (proxy._MODE, proxy._ON_DIVERGENCE, proxy._DIVERGENCE_THRESHOLD,
     proxy._ALLOW_UNVERIFIED, proxy._COMMAND_WAIT, proxy._REPLAY_TRIAL, fx) = saved
    proxy._fixture.clear()
    proxy._fixture.update(fx)
    proxy._stats.clear()
    proxy._diverged_seen.clear()
    proxy._STRICT_MISS = True


def _load(*entries):
    proxy._fixture.clear()
    for e in entries:
        proxy._fixture[e["trial_key"]][e["turn"]] = e


def _replay(messages):
    return asyncio.run(proxy._handle_replay({"messages": messages}))


RECORDED_OBS = "make: building\nOK 42 tests passed in 3.21s\nroot@abc12345:/app# "


def test_identical_observation_is_served_and_counted():
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    assert _replay(rec)["choices"]
    rep = proxy.replay_report()
    assert rep["valid"] and rep["trials"][proxy._trial_key(rec)]["turns_checked"] == 1


def test_timing_differences_are_not_divergence():
    """A faster host prints different durations; that is the measurement."""
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    fast = _msgs("make: building\nOK 42 tests passed in 0.87s\nroot@abc12345:/app# ")
    _replay(fast)
    assert proxy.replay_report()["valid"]


def test_unfinished_command_diverges_and_aborts_by_default():
    """Slow host: the fixed wait elapsed before `make` printed anything."""
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    slow = _msgs("make: building\n")
    with pytest.raises(HTTPException) as ei:
        _replay(slow)
    assert ei.value.status_code == REPLAY_DIVERGENCE_STATUS
    assert REPLAY_DIVERGENCE_MARKER in ei.value.detail
    # The agent loop reads the refusal from the header, never from the message.
    said = json.loads(ei.value.headers[REPLAY_DIVERGENCE_HEADER])
    assert (said["trial"], said["turn"]) == (proxy._trial_key(rec), 1)
    assert "similarity" in said["detail"]
    rep = proxy.replay_report()
    assert not rep["valid"]
    t = rep["trials"][proxy._trial_key(rec)]
    assert t["first_diverged_turn"] == 1 and t["aborted"]


def test_failed_command_diverges():
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    with pytest.raises(HTTPException):
        _replay(_msgs("make: *** No rule to make target 'all'.  Stop.\nroot@abc12345:/app# "))


def test_flag_mode_serves_but_reports_invalid():
    proxy._ON_DIVERGENCE = "flag"
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    assert _replay(_msgs("segmentation fault (core dumped)"))["choices"]
    rep = proxy.replay_report()
    assert not rep["valid"] and rep["diverged_trials"]


def test_legacy_entry_is_unverified_and_invalid():
    proxy._ALLOW_UNVERIFIED = True
    rec = _msgs(RECORDED_OBS)
    e = _entry(rec, 1)
    del e["observation"], e["observation_sha"]
    _load(e)
    _replay(rec)
    rep = proxy.replay_report()
    assert rep["unverified_trials"] and not rep["valid"]


def test_replay_gate_refuses_legacy_and_mode_mismatch():
    rec = _msgs(RECORDED_OBS)
    e = _entry(rec, 1)
    _load(e)
    proxy._COMMAND_WAIT, proxy._ALLOW_UNVERIFIED = "completion", False
    assert "command_wait" in proxy._replay_gate()
    proxy._COMMAND_WAIT = "fixed"
    assert proxy._replay_gate() is None
    del e["observation_sha"]
    assert "observation fingerprint" in proxy._replay_gate()


def test_scripted_wait_is_parsed_and_capped():
    assert proxy._scripted_wait_s(_resp(json.dumps({"commands": [
        {"keystrokes": "ls\n", "duration": 0.5}, {"keystrokes": "make\n", "duration": 600}]}))) == 60.5
    assert proxy._scripted_wait_s(_resp("not json")) == 0.0


def test_scripted_wait_accumulates_in_report():
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    _replay(rec)
    assert proxy.replay_report()["scripted_wait_s_total"] == 15.0


def test_observation_is_messages_since_last_assistant_turn():
    m = _msgs("first output", "second output")
    assert proxy._observation(m) == "second output"
    assert "Current terminal state" in proxy._observation(_msgs()), \
        "turn 0 observation is the prompt itself, terminal state included"


def test_record_stores_observation(tmp_path, monkeypatch):
    import httpx

    class _R:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return _resp()

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **k):
            return _R()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.setattr(proxy, "_FIXTURE_PATH", tmp_path / "f.jsonl")
    proxy._MODE, proxy._COMMAND_WAIT = "record", "completion"
    asyncio.run(proxy._handle_record({"messages": _msgs(RECORDED_OBS)}, {}))
    entry = json.loads((tmp_path / "f.jsonl").read_text())
    assert entry["observation_sha"] == proxy._sha(entry["observation"])
    assert entry["command_wait"] == "completion"
    assert entry["scripted_wait_s"] == 15.0
    ok, issues, stats = validate_fixture(tmp_path / "f.jsonl", command_wait="completion")
    assert ok, issues
    assert stats.verifiable


# ── Review fixes: flexible replay, retries, misses, empty runs ───────────


def test_flexible_replay_serves_other_prompts_but_is_never_valid():
    """--replay-trial serves one recording to a different task by design, so
    its first observation (the other task's prompt) cannot match. It must be
    served, not aborted, and reported as unverified."""
    rec = _msgs(RECORDED_OBS)
    e0 = _entry([{"role": "user", "content": PROMPT}], 0)
    _load(e0, _entry(rec, 1))
    proxy._REPLAY_TRIAL = e0["trial_key"]
    other = [{"role": "user", "content": "A completely different task prompt."}]
    assert _replay(other)["choices"]
    rep = proxy.replay_report()
    assert not rep["valid"]
    assert rep["unverified_trials"] == [e0["trial_key"]]
    assert rep["flexible_trial"] == e0["trial_key"]


def test_retried_divergence_is_counted_once_and_serves_no_wait():
    """Terminus-2 retries any exception 3x; a permanent divergence must not be
    re-counted, and an aborted turn's scripted wait was never served."""
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    slow = _msgs("make: building\n")
    for _ in range(3):
        with pytest.raises(HTTPException):
            _replay(slow)
    t = proxy.replay_report()["trials"][proxy._trial_key(rec)]
    assert t["diverged_turns"] == [1]
    assert t["turns_checked"] == 1
    assert t["scripted_wait_s"] == 0.0


def test_divergence_status_is_not_one_the_openai_sdk_retries():
    assert REPLAY_DIVERGENCE_STATUS not in (408, 409, 429)
    assert REPLAY_DIVERGENCE_STATUS < 500


def test_served_turn_counts_its_scripted_wait_except_in_completion_mode():
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    _replay(rec)
    assert proxy.replay_report()["scripted_wait_s_total"] == 15.0
    proxy._stats.clear()
    proxy._COMMAND_WAIT = "completion"
    _replay(rec)
    rep = proxy.replay_report()
    assert rep["scripted_wait_s_total"] == 0.0 and not rep["scripted_wait_counted"]


def test_non_strict_miss_makes_the_run_invalid():
    proxy._STRICT_MISS = False
    rec = _msgs(RECORDED_OBS)
    _load(_entry(rec, 1))
    _replay(rec)
    _replay(_msgs(RECORDED_OBS, "more output"))  # turn 2: not in the fixture
    rep = proxy.replay_report()
    assert not rep["valid"] and rep["missed_trials"]


def test_replay_that_served_nothing_is_invalid():
    """E.g. an adapter that talks to its model directly, bypassing the proxy."""
    rep = proxy.replay_report()
    assert rep["turns_served"] == 0 and not rep["valid"]
    from agentsysperf.run_driver import _replay_invalid_reasons
    reasons = _replay_invalid_reasons(rep)
    assert any("served no recorded turns" in r for r in reasons)


def test_long_observations_compare_head_and_tail():
    """The compare is capped, but a changed outcome at the end still diverges."""
    body = "x" * 50_000
    rec = _msgs(body + " 12 passed")
    _load(_entry(rec, 1))
    with pytest.raises(HTTPException):
        _replay(_msgs("y" * 50_000 + " 11 passed, 1 failed"))


def test_a_sandbox_pods_prompt_is_not_divergence():
    """A pod's prompt carries its name, which is new every trial; on a short screen
    that alone was under the threshold."""
    rec = _msgs("root@asp-fix-git-7c9f4-x2k8p:/app# ls\nmain.c\nroot@asp-fix-git-7c9f4-x2k8p:/app# ")
    _load(_entry(rec, 1))
    _replay(_msgs("root@asp-fix-git-59d8b-qq7zn:/app# ls\nmain.c\nroot@asp-fix-git-59d8b-qq7zn:/app# "))
    assert proxy.replay_report()["valid"]


def test_a_fixture_recorded_with_fewer_masks_still_matches():
    rec = _msgs("root@pod-a:/app# ls\nmain.c")
    entry = _entry(rec, 1)
    entry["observation"] = "root@pod-a:/app# ls main.c"      # as 1.0.1 stored it
    entry["observation_sha"] = proxy._sha(entry["observation"])
    _load(entry)
    _replay(_msgs("root@pod-b:/app# ls\nmain.c"))
    assert proxy.replay_report()["valid"]


def test_the_agent_loop_aborts_the_trial_on_a_divergence(monkeypatch):
    """Through litellm's exception, as the loop sees it: a 4xx is otherwise the model's
    own limit, and the trial would be scored."""
    import httpx
    import litellm

    from agentsysperf.agent_loops import litellm_terminal_loop as loop

    said = {"fixture": "f.jsonl", "trial": "k", "turn": 3, "detail": "similarity 0.4"}
    calls = []

    def refuse(**kw):
        calls.append(1)
        raise litellm.UnprocessableEntityError(
            message="replay divergence", model="m", llm_provider="openai",
            response=httpx.Response(422, headers={REPLAY_DIVERGENCE_HEADER: json.dumps(said)},
                                    request=httpx.Request("POST", "http://proxy/v1")))

    monkeypatch.setattr(loop.litellm, "completion", refuse)
    result = loop.LiteLLMTerminalAgentLoop("openai/m", env=object(), max_turns=5).solve("t", "do it")
    assert len(calls) == 1
    assert result.turns[0].failure_kind == loop.REPLAY_DIVERGED
    assert REPLAY_DIVERGENCE_MARKER in result.error and "turn=3" in result.error
