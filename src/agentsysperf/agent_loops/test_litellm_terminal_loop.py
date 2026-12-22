#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Cached-token capture in :class:`LiteLLMTerminalAgentLoop`.

``TurnRecord.cached_tokens`` is the server-reported cached prompt count, read
from ``usage.prompt_tokens_details.cached_tokens`` and else
``usage.cache_read_input_tokens``. When neither is reported it is None, never 0.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from litellm.types.utils import Usage

import agentsysperf.agent_loops.litellm_terminal_loop as L


def _response(usage):
    msg = SimpleNamespace(content="Thought: done\nAction: submit\nAction Input: {}",
                          tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                           usage=usage)


def _turn(monkeypatch, usage) -> L.TurnRecord:
    monkeypatch.setattr(L.litellm, "completion", lambda **kw: _response(usage))
    loop = L.LiteLLMTerminalAgentLoop(model="openai/m", env=object(),
                                      use_native_tools=False)
    record = loop._run_turn(0, [])
    assert record.action == "submit" and record.error is None
    return record


def test_cached_tokens_from_prompt_tokens_details(monkeypatch):
    usage = Usage(prompt_tokens=1000, completion_tokens=10, total_tokens=1010,
                  prompt_tokens_details={"cached_tokens": 896})
    r = _turn(monkeypatch, usage)
    assert (r.prompt_tokens, r.completion_tokens, r.cached_tokens) == (1000, 10, 896)


def test_cached_tokens_from_cache_read_input_tokens(monkeypatch):
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=5,
                            cache_read_input_tokens=32)
    assert _turn(monkeypatch, usage).cached_tokens == 32


def test_unreported_cached_tokens_are_none_not_zero(monkeypatch):
    usage = Usage(prompt_tokens=50, completion_tokens=5, total_tokens=55)
    r = _turn(monkeypatch, usage)
    assert r.prompt_tokens == 50
    assert r.cached_tokens is None


def test_a_reported_zero_stays_zero(monkeypatch):
    usage = Usage(prompt_tokens=50, completion_tokens=5, total_tokens=55,
                  prompt_tokens_details={"cached_tokens": 0})
    assert _turn(monkeypatch, usage).cached_tokens == 0


def test_no_usage_at_all_is_none(monkeypatch):
    assert _turn(monkeypatch, None).cached_tokens is None


def test_turn_record_default_is_none():
    assert L.TurnRecord(turn=0).cached_tokens is None


@pytest.mark.parametrize("usage, expected", [
    (None, None),
    ({}, None),
    ({"prompt_tokens_details": {"cached_tokens": 7}}, 7),
    ({"prompt_tokens_details": None, "cache_read_input_tokens": 3}, 3),
    ({"prompt_tokens_details": {"cached_tokens": None}}, None),
    (SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=5),
                     cache_read_input_tokens=9), 5),   # OpenAI shape wins
])
def test_cached_prompt_tokens_precedence(usage, expected):
    from agentsysperf.trace.builder import cached_prompt_tokens
    assert cached_prompt_tokens(usage) == expected
