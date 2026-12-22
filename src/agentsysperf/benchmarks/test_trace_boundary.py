#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Trace emission at the AgentInvoker boundary, not inside one agent loop."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, List
import pytest
from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
from agentsysperf.protocols import TaskSpec
from agentsysperf.runner import RunContext


@dataclass
class _Turn:
    turn: int = 0
    prompt_tokens: int = 10
    completion_tokens: int = 5
    generation_ms: float = 12.0
    llm_start_ns: int = 1_000_000_000
    error: Any = None


@dataclass
class _Result:
    turns: List[_Turn] = field(default_factory=list)
    wall_clock_ms: float = 500.0


class _Invoker:
    model = "some/model"


def _task():
    return TaskSpec(id="t/one", instruction="do it")


def test_a_result_with_turns_gets_a_trace(tmp_path):
    """The whole point: this used to happen only inside the LiteLLM loop."""
    with RunContext(measurements=[], output_dir=tmp_path) as ctx:
        HarborAdapter._emit_step_traces(
            _Result(turns=[_Turn(0), _Turn(1)]), _task(), ctx, _Invoker())
        assert len(ctx.step_traces) >= 2


def test_the_model_comes_from_the_invoker_not_the_config(tmp_path):
    """With a pluggable agent the two can differ; the trace says which produced
    the tokens."""
    with RunContext(measurements=[], output_dir=tmp_path) as ctx:
        HarborAdapter._emit_step_traces(
            _Result(turns=[_Turn(0)]), _task(), ctx, _Invoker())
        models = {getattr(s, "model_id", None) for s in ctx.step_traces}
        assert "some/model" in models


def test_an_agent_with_no_turns_emits_nothing_and_does_not_raise(tmp_path):
    """An opaque in-pod CLI exec legitimately has no turn concept."""
    with RunContext(measurements=[], output_dir=tmp_path) as ctx:
        HarborAdapter._emit_step_traces(_Result(turns=[]), _task(), ctx, _Invoker())
        HarborAdapter._emit_step_traces(object(), _task(), ctx, _Invoker())
        assert ctx.step_traces == []


def test_an_unmeasured_run_is_a_no_op():
    HarborAdapter._emit_step_traces(_Result(turns=[_Turn(0)]), _task(), None, _Invoker())


def test_a_broken_builder_does_not_break_the_benchmark(tmp_path, monkeypatch):
    """Tracing must never take the run down with it."""
    import agentsysperf.trace.builder as B
    monkeypatch.setattr(B, "turns_to_steptraces",
                        lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with RunContext(measurements=[], output_dir=tmp_path) as ctx:
        HarborAdapter._emit_step_traces(
            _Result(turns=[_Turn(0)]), _task(), ctx, _Invoker())
        assert ctx.step_traces == []


def test_the_litellm_loop_no_longer_emits_its_own(tmp_path):
    """Emitting in both places would double every span (add_step_traces appends)."""
    import inspect
    from agentsysperf.agent_loops import litellm_terminal_loop as L
    src = inspect.getsource(L)
    assert "turns_to_steptraces" not in src.replace("`turns_to_steptraces`", "")
