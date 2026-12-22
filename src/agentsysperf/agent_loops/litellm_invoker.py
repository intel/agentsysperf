#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""LiteLLM-backed AgentInvoker for the BenchmarkAdapter protocol.

Wires :class:`LiteLLMTerminalAgentLoop` into AgentSysPerf's
:class:`AgentInvoker` Protocol. Each invoke() call spawns a fresh
loop bound to the per-task environment passed by the adapter.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional

from agentsysperf.agent_loops.litellm_terminal_loop import (
    DEFAULT_MAX_FAILED_GENERATIONS,
    LiteLLMTerminalAgentLoop,
    TrialResult,
)
from agentsysperf.runner import RunContext

logger = logging.getLogger(__name__)

#: Output budget per model turn when neither the caller nor
#: ``AGENTSYSPERF_LLM_MAX_TOKENS`` sets one.
DEFAULT_MAX_TOKENS = 4096


def _positive_int_from_env(name: str, default: int, unit: str) -> int:
    """``$name`` as a positive whole number, else *default*; anything else is refused."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"{name}={raw!r}: expected a positive whole number of {unit}")
    return value


def _max_tokens_from_env() -> int:
    """``AGENTSYSPERF_LLM_MAX_TOKENS``, else :data:`DEFAULT_MAX_TOKENS`.

    A thinking model whose reasoning cannot be turned off can spend a 4096-token
    budget on reasoning alone and return an empty reply with finish_reason=length;
    this raises the budget per run without a flag on every invoker. A value that is
    not a positive whole number is refused rather than ignored.
    """
    return _positive_int_from_env("AGENTSYSPERF_LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS, "tokens")


def _max_failed_generations_from_env() -> int:
    """``AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS``, else 3.

    Before the agent has run a command, how many turns in a row with no usable reply (a
    failed model call or an empty reply) end a trial as an error rather than letting the
    verifier score the untouched task; after that, how many failed calls that are not the
    model's own limit (HTTP 5xx, 429, a timeout, a lost connection), with no usable reply
    between them, do, rather than letting it score work an outage cut short.
    """
    return _positive_int_from_env("AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS",
                                  DEFAULT_MAX_FAILED_GENERATIONS, "turns")


class LiteLLMAgentInvoker:
    """AgentInvoker that drives terminal tasks with a LiteLLM model.

    Parameters
    ----------
    model:
        LiteLLM model string (e.g. ``"gpt-4o-mini"``).
    max_turns:
        Maximum agent turns per task.
    temperature:
        LLM sampling temperature.
    max_tokens:
        Max completion tokens per turn. ``None`` (the default) takes
        ``AGENTSYSPERF_LLM_MAX_TOKENS`` when set, else 4096; an explicit value wins.
    command_timeout:
        Per-shell-command timeout in seconds.
    use_native_tools:
        Use OpenAI-style native tool calling.
    api_base:
        LLM base URL (e.g. a genai-gateway endpoint). ``None`` lets LiteLLM
        resolve it from the environment (OPENAI_BASE_URL/OPENAI_API_BASE).
    api_key:
        LLM API key. ``None`` lets LiteLLM read it from OPENAI_API_KEY.
    progress:
        Print a turn heartbeat to stdout (`` ...`` at turn 1, then `` t<n>``
        every 5 turns). ``agentsysperf run`` sets it; run-streams workers and
        Kubernetes driver pods leave it off so their output does not interleave.
    max_failed_generations:
        Before the agent has run a command, turns in a row with no usable reply
        (a failed model call or an empty reply); after that, failed calls that are
        not the model's own limit, with no usable reply between them. Either ends a
        trial as an error. ``None`` (the default) takes
        ``AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS`` when set, else 3.
    bypass_gateway_cache:
        Send the bypass of a LiteLLM proxy's response cache with every call. Only for a
        LiteLLM path: ``run_benchmark`` sets it from the run's path class
        (:mod:`agentsysperf.agent_loops.llm_path`), and recorded as
        ``runs.metadata.llm_path.cache_bypass``. Off by default.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        max_turns: int = 200,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        command_timeout: int = 120,
        use_native_tools: bool = True,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        progress: bool = False,
        max_failed_generations: Optional[int] = None,
        bypass_gateway_cache: bool = False,
    ) -> None:
        self.model = model
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_tokens = max_tokens if max_tokens is not None else _max_tokens_from_env()
        self.command_timeout = command_timeout
        self.use_native_tools = use_native_tools
        self.api_base = api_base
        self.api_key = api_key
        self.progress = progress
        self.max_failed_generations = (max_failed_generations
                                       if max_failed_generations is not None
                                       else _max_failed_generations_from_env())
        self.bypass_gateway_cache = bypass_gateway_cache

    def invoke(
        self,
        instruction: str,
        *,
        environment: Any = None,
        metadata: Optional[Mapping[str, Any]] = None,
        session_hint: Optional[str] = None,
        run_context: Optional[RunContext] = None,
    ) -> TrialResult:
        """Run one task end-to-end. Returns a :class:`TrialResult`."""
        if environment is None:
            raise ValueError(
                "LiteLLMAgentInvoker requires an environment to be passed by the adapter."
            )

        task_id = (metadata or {}).get("task_id", "unknown")

        loop = LiteLLMTerminalAgentLoop(
            model=self.model,
            env=environment,
            max_turns=self.max_turns,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            command_timeout=self.command_timeout,
            use_native_tools=self.use_native_tools,
            api_base=self.api_base,
            api_key=self.api_key,
            run_context=run_context,
            progress=self.progress,
            max_failed_generations=self.max_failed_generations,
            bypass_gateway_cache=self.bypass_gateway_cache,
        )
        return loop.solve(task_id=task_id, instruction=instruction)


__all__ = ["LiteLLMAgentInvoker"]
