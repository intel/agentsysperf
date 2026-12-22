#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for turns_to_steptraces + store span persistence round-trip."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from agentsysperf.trace.builder import turns_to_steptraces
from agentsysperf.trace.schema import SpanKind


@dataclass
class _Turn:
    turn: int
    action: str = "shell"
    command: str = ""
    command_tier: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_ms: float = 0.0
    command_ms: float = 0.0
    exit_code: Optional[int] = None
    stop_reason: str = ""
    error: Optional[str] = None
    llm_start_ns: int = 0
    llm_end_ns: int = 0
    cmd_start_ns: int = 0
    cmd_end_ns: int = 0


def _sample_turns():
    # Epoch-ns timestamps in order: turn0 llm -> turn0 cmd -> turn1 llm.
    base = 1_700_000_000_000_000_000
    return [
        _Turn(turn=0, command="ls -la", command_tier="cpu_light",
              prompt_tokens=100, completion_tokens=40, generation_ms=800,
              command_ms=12, exit_code=0, stop_reason="tool_calls",
              llm_start_ns=base, llm_end_ns=base + 800_000_000,
              cmd_start_ns=base + 800_000_000, cmd_end_ns=base + 812_000_000),
        _Turn(turn=1, action="submit", command="",  # submit turn: LLM only
              prompt_tokens=120, completion_tokens=10, generation_ms=600,
              stop_reason="stop",
              llm_start_ns=base + 812_000_000, llm_end_ns=base + 1_412_000_000),
    ]


def test_builder_shapes():
    rows = turns_to_steptraces(
        run_id="r1", task_id="tb/foo", turns=_sample_turns(),
        model="gpt-4o-mini", task_duration_s=2.5,
    )
    kinds = [r.span_kind for r in rows]
    # 1 agent_step + 2 llm_call + 1 tool_call (only turn 0 ran a command)
    assert kinds.count(SpanKind.AGENT_STEP) == 1
    assert kinds.count(SpanKind.LLM_CALL) == 2
    assert kinds.count(SpanKind.TOOL_CALL) == 1

    parent = next(r for r in rows if r.span_kind == SpanKind.AGENT_STEP)
    assert parent.span_id == "tb/foo" and parent.parent_span_id is None

    llm0 = next(r for r in rows if r.span_id == "tb/foo/turn_0_llm")
    assert llm0.parent_span_id == "tb/foo"
    assert llm0.tokens_in == 100 and llm0.tokens_out == 40
    assert llm0.cost_usd > 0.0   # gpt-4o-mini is in LiteLLM's price table

    tool0 = next(r for r in rows if r.span_id == "tb/foo/turn_0_cmd")
    assert tool0.span_kind == SpanKind.TOOL_CALL
    assert tool0.tool_name == "shell" and tool0.resource_tier == "cpu_light"
    assert tool0.status == "ok"


def test_absolute_timestamps_flow_through():
    rows = turns_to_steptraces(
        run_id="r1", task_id="tb/foo", turns=_sample_turns(),
        model="gpt-4o-mini", task_duration_s=2.5,
    )
    base_us = 1_700_000_000_000_000  # base ns / 1000

    llm0 = next(r for r in rows if r.span_id == "tb/foo/turn_0_llm")
    assert llm0.start_ts_us == base_us
    assert llm0.end_ts_us == base_us + 800_000          # 800ms in us

    tool0 = next(r for r in rows if r.span_id == "tb/foo/turn_0_cmd")
    assert tool0.start_ts_us == base_us + 800_000
    assert tool0.end_ts_us == base_us + 812_000

    # Parent span envelopes all children: earliest start, latest end.
    parent = next(r for r in rows if r.span_kind == SpanKind.AGENT_STEP)
    assert parent.start_ts_us == base_us
    assert parent.end_ts_us == base_us + 1_412_000

    # Spans are time-ordered turn 0 llm -> turn 0 cmd -> turn 1 llm.
    spans = sorted([r for r in rows if r.span_kind != SpanKind.AGENT_STEP],
                   key=lambda r: r.start_ts_us)
    assert [s.span_id for s in spans] == [
        "tb/foo/turn_0_llm", "tb/foo/turn_0_cmd", "tb/foo/turn_1_llm",
    ]


def test_missing_timestamps_default_zero():
    # Turns without ns timestamps (e.g. older runs) -> 0, no crash.
    rows = turns_to_steptraces(
        run_id="r1", task_id="t", model="gpt-4o-mini",
        turns=[_Turn(turn=0, command="ls", exit_code=0, generation_ms=10)],
    )
    for r in rows:
        assert r.start_ts_us == 0 and r.end_ts_us == 0


def test_tool_error_status():
    rows = turns_to_steptraces(
        run_id="r1", task_id="t", model="gpt-4o-mini",
        turns=[_Turn(turn=0, command="false", exit_code=1)],
    )
    tool = next(r for r in rows if r.span_kind == SpanKind.TOOL_CALL)
    assert tool.status == "error" and "exit_code=1" in (tool.error or "")


def test_store_and_query_round_trip(store):
    store.store_run_metadata(run_id="r1", metadata={"start_time": 0, "model": "gpt-4o-mini"})
    rows = turns_to_steptraces(
        run_id="r1", task_id="tb/foo", turns=_sample_turns(),
        model="gpt-4o-mini", task_duration_s=2.5,
    )
    store.store_spans(run_id="r1", spans=rows)

    all_spans = store.query_spans("r1")
    assert len(all_spans) == 4

    llm = store.query_spans("r1", span_kind="llm_call")
    assert len(llm) == 2
    assert sum(s["tokens_in"] for s in llm) == 220

    by_task = store.query_spans("r1", task_id="tb/foo")
    assert len(by_task) == 4
    # extra decoded from JSON
    cmd = [s for s in by_task if s["span_kind"] == "tool_call"][0]
    assert cmd["extra"]["command"] == "ls -la"

    # idempotent: storing again does not duplicate
    store.store_spans(run_id="r1", spans=rows)
    assert len(store.query_spans("r1")) == 4


def test_query_spans_returns_spans_in_the_order_they_started(store):
    """`ORDER BY span_id` was lexicographic, so it was not turn order.

    Two independent ways it shuffled real runs: ``turn_10_llm`` sorted before
    ``turn_2_llm``, and inside one turn ``turn_0_cmd`` sorted before
    ``turn_0_llm`` even though the model call started first. Anything reading
    these rows as a sequence — a timeline, a gap between consecutive spans, a
    first or last turn — read a shuffled one.
    """
    base = 1_700_000_000_000_000_000
    turns = [
        _Turn(turn=i, command="true", command_tier="cpu_light",
              generation_ms=100, command_ms=50, exit_code=0,
              stop_reason="tool_calls",
              llm_start_ns=base + i * 200_000_000,
              llm_end_ns=base + i * 200_000_000 + 100_000_000,
              cmd_start_ns=base + i * 200_000_000 + 100_000_000,
              cmd_end_ns=base + i * 200_000_000 + 150_000_000)
        for i in range(12)
    ]
    rows = turns_to_steptraces(
        run_id="r1", task_id="tb/foo", turns=turns,
        model="gpt-4o-mini", task_duration_s=2.5,
    )
    store.store_run_metadata(run_id="r1", metadata={"start_time": 0})
    store.store_spans(run_id="r1", spans=rows)

    got = store.query_spans("r1")
    starts = [s["start_ts_us"] for s in got]
    assert starts == sorted(starts), "rows are not in start-time order"

    # The two specific inversions, named so a regression is unambiguous.
    ids = [s["span_id"] for s in got]
    assert ids.index("tb/foo/turn_2_llm") < ids.index("tb/foo/turn_10_llm")
    assert ids.index("tb/foo/turn_0_llm") < ids.index("tb/foo/turn_0_cmd")


# ── Cached tokens ────────────────────────────────────────────────────────────

@dataclass
class _CachedTurn(_Turn):
    cached_tokens: Optional[int] = None


def _llm_rows(rows):
    return [r for r in rows if r.span_kind == SpanKind.LLM_CALL]


def test_tokens_cached_is_written_only_when_reported():
    rows = turns_to_steptraces(
        run_id="r1", task_id="t", model="m",
        turns=[_CachedTurn(turn=0, prompt_tokens=100, cached_tokens=64),
               _CachedTurn(turn=1, prompt_tokens=120, cached_tokens=0),
               _CachedTurn(turn=2, prompt_tokens=140, cached_tokens=None)],
    )
    llm = _llm_rows(rows)
    assert llm[0].extra["tokens_cached"] == 64
    assert llm[1].extra["tokens_cached"] == 0      # a reported 0 is a measurement
    assert "tokens_cached" not in llm[2].extra     # missing is never 0
    task = next(r for r in rows if r.span_kind == SpanKind.AGENT_STEP)
    assert "tokens_cached_total" not in task.extra  # one turn unreported


def test_task_total_only_when_every_turn_reported():
    rows = turns_to_steptraces(
        run_id="r1", task_id="t", model="m",
        turns=[_CachedTurn(turn=0, cached_tokens=64), _CachedTurn(turn=1, cached_tokens=32)],
    )
    task = next(r for r in rows if r.span_kind == SpanKind.AGENT_STEP)
    assert task.extra == {"tokens_cached_total": 96}


def test_turns_without_the_field_are_unchanged():
    """Turn objects that predate the field (any agent loop) produce the old extra."""
    rows = turns_to_steptraces(run_id="r1", task_id="t", model="m",
                               turns=_sample_turns())
    for r in _llm_rows(rows):
        assert set(r.extra) == {"turn", "action"}
    task = next(r for r in rows if r.span_kind == SpanKind.AGENT_STEP)
    assert task.extra == {}


def test_tokens_cached_round_trips_through_the_store(store):
    store.store_run_metadata(run_id="r1", metadata={"start_time": 0})
    rows = turns_to_steptraces(
        run_id="r1", task_id="tb/foo", model="m",
        turns=[_CachedTurn(turn=0, prompt_tokens=1000, cached_tokens=896),
               _CachedTurn(turn=1, prompt_tokens=1100, cached_tokens=None)],
    )
    store.store_spans(run_id="r1", spans=rows)
    llm = {s["span_id"]: s for s in store.query_spans("r1", span_kind="llm_call")}
    assert llm["tb/foo/turn_0_llm"]["extra"]["tokens_cached"] == 896
    assert "tokens_cached" not in llm["tb/foo/turn_1_llm"]["extra"]
    assert llm["tb/foo/turn_0_llm"]["tokens_in"] == 1000
    task = store.query_spans("r1", span_kind="agent_step")[0]
    assert "tokens_cached_total" not in (task["extra"] or {})
