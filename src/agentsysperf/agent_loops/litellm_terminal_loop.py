#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""ReACT agent loop for Terminal-Bench, backed by LiteLLM.

Ported from an external agent runtime's ReAct terminal loop. Differences:

- ``litellm.completion()`` replaces that runtime's execution engine
- No ``KVCacheSessionManager`` (LiteLLM exposes no KV-cache hooks for
  hosted endpoints; cache reuse is provider-internal)
- No budget enforcement (kept simple; add later if needed)
- Synchronous: hosted LLM latency dominates; async buys little here
"""

from __future__ import annotations

import json
import logging
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional

import httpx
import litellm
import openai

# Drop per-model-unsupported params instead of erroring: model families differ
# on what they accept (e.g. gpt-5 rejects temperature=0.0 and tool_choice; Qwen
# accepts both). drop_params lets one agent loop drive any of them — litellm
# silently omits params a given model can't take.
litellm.drop_params = True
# litellm prints a red "Give Feedback / Get Help" block for every exception it maps, and a
# "Provider List" block every time it cannot name a model's provider: a replayed reply
# whose model is a gateway's name (openai.gpt-5.4) gets several per call, for the cost
# lookup. On stdout they bury the run's own warnings and read as failed calls. These two
# blocks are all this flag hides; the failure itself is still raised, logged and stored.
litellm.suppress_debug_info = True

from agentsysperf.agent_loops import llm_path
from agentsysperf.agent_loops.react_parser import (
    _HARMONY_MARKER,
    _strip_harmony_markers,
    parse_model_response,
)
from agentsysperf.trace.langfuse_setup import completion_metadata, enable_langfuse
from agentsysperf.trace.builder import cached_prompt_tokens
from agentsysperf.benchmarks.terminal_bench.commands import (
    CommandCallRecord,
    CommandMetrics,
    classify_command,
)
from agentsysperf.benchmarks.terminal_bench.retrieval import retrieval_signals
from agentsysperf.benchmarks.environments.base import (
    EnvironmentBackend,
    SyncEnvironmentWrapper,
)
from agentsysperf.replay.fixture import (
    FIXTURE_MISS_HEADER,
    FIXTURE_MISS_MARKER,
    REPLAY_DIVERGENCE_HEADER,
    REPLAY_DIVERGENCE_MARKER,
)
from agentsysperf.runner import RunContext, track_span

logger = logging.getLogger(__name__)


#: Prefix of a turn's error when the model returned neither text nor a tool call.
EMPTY_REPLY = "Empty model reply"

#: Prefix of a turn's error when the model call itself raised.
GENERATION_FAILED = "Generation failed"

#: A turn's error when the model replied in text that names no action.
NO_ACTION = "No action parsed from model response"

#: The limit on model calls that end a trial as an error: before the agent has run a
#: command, turns in a row with no usable reply (a failed call or an empty reply); after
#: that, failed calls that are not the model's own limit, with no usable reply between
#: them. ``AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS`` sets it per run.
DEFAULT_MAX_FAILED_GENERATIONS = 3

# What caused a failed model call (TurnRecord.failure_kind), read from the exception.
#: HTTP 5xx, 429 or 408, a timeout, a refused or reset connection, a failed DNS lookup:
#: the endpoint or the network failed, not the model.
INFRASTRUCTURE = "infrastructure"
#: Any other HTTP 4xx (a bad request, the context window, content policy), or a context
#: window or content-policy error whatever its status: the model's own limit, so once the
#: agent has acted the trial is still its attempt.
MODEL_LIMIT = "model_limit"
#: 401, 403 or 404, or a module the model client cannot import (see
#: ``_configuration_error``): every call of the run would fail the same way.
CONFIGURATION = "configuration"
#: No HTTP status, and neither a timeout nor a connection error: nothing says it was the
#: model's limit, so it counts as an infrastructure failure does.
UNIDENTIFIED = "unidentified"
#: The replay proxy's fixture holds no reply for this request (it says so in
#: ``FIXTURE_MISS_HEADER``): the fixture cannot answer, so the trial is no measurement,
#: before or after a command.
REPLAY_MISS = "replay_miss"
#: The proxy refused to go on (``REPLAY_DIVERGENCE_HEADER``): the command output this
#: request carries is not the one the recorded reply answers, so the trial is no
#: measurement either.
REPLAY_DIVERGED = "replay_diverged"
#: The gateway's content-safety guardrail refused the request (``llm_path.
#: GUARDRAIL_BLOCK_PREFIX``), as an error or as a reply: a policy of the gateway, not the
#: model's answer and not the agent's doing, so it counts as an endpoint failure does.
GUARDRAIL_BLOCK = "guardrail_block"

#: How a turn's error says the guardrail refused it.
GUARDRAIL_BLOCKED = "blocked by the gateway's content-safety guardrail"

#: TurnRecord.timing_invalid when a response cache answered the model call: the reply is
#: the model's, an earlier one, but the time is a cache read, not inference.
GATEWAY_CACHE_HIT = "gateway_cache_hit"

# A connection that could not be made or was lost, or a timeout, wherever it sits in the
# chain: litellm wraps each as APIConnectionError (or Timeout, a subclass).
_TRANSPORT_ERRORS = (ConnectionError, TimeoutError, socket.gaierror, httpx.TransportError,
                     openai.APIConnectionError, litellm.APIConnectionError)
# What litellm raises when the error body names the context window or the content policy.
# Such a body is the model's limit whatever status came with it: a gateway in front of the
# model can answer one with a 500.
_MODEL_LIMIT_ERRORS = (litellm.ContextWindowExceededError, litellm.ContentPolicyViolationError)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """*exc*, then what caused it, as a traceback prints them: litellm re-raises inside its
    except blocks, and ``raise ... from None`` ends the chain."""
    seen = set()
    cause: Optional[BaseException] = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        yield cause
        cause = (cause.__cause__ if cause.__cause__ is not None
                 else None if cause.__suppress_context__ else cause.__context__)


def _status_code(exc: BaseException) -> Optional[int]:
    """The HTTP status of the first exception in *exc*'s chain that carries one.

    The status, not litellm's class: litellm picks the class from the error body's text,
    so an HTTP 500 whose body says ``invalid_request_error`` arrives as a BadRequestError
    with ``status_code`` 500. It is the status litellm reports, which litellm itself sets
    from the body for some errors: a 400 whose body names a rate limit arrives as a
    RateLimitError with 429, one that names a timeout as a Timeout with 408.
    """
    for e in _exception_chain(exc):
        status = getattr(e, "status_code", None)
        if isinstance(status, int) and 400 <= status <= 599:
            return status
    return None


def _replay_refusal(exc: BaseException, header: str) -> Optional[Dict[str, Any]]:
    """What the replay proxy said in *header* (``{"fixture", "trial", "turn", ...}``) if
    *exc* carries it, else None. Read from the response headers each layer keeps
    (litellm's exception, litellm's provider error, the openai SDK's), not from the
    message."""
    for e in _exception_chain(exc):
        for headers in (getattr(e, "litellm_response_headers", None), getattr(e, "headers", None),
                        getattr(getattr(e, "response", None), "headers", None)):
            if not hasattr(headers, "get"):
                continue
            said = headers.get(header) or headers.get(header.lower())
            if said:
                try:
                    miss = json.loads(said)
                except ValueError:
                    miss = None
                return miss if isinstance(miss, dict) else {"fixture": None, "trial": said}
    return None


def _replay_miss(exc: BaseException) -> Optional[Dict[str, Any]]:
    """The proxy's fixture-miss header, parsed, if *exc* is a fixture miss."""
    return _replay_refusal(exc, FIXTURE_MISS_HEADER)


def _exception_headers(exc: BaseException) -> Dict[str, str]:
    """The response headers *exc* or what caused it carries (``llm_path.normalized_headers``)."""
    for e in _exception_chain(exc):
        for headers in (getattr(e, "litellm_response_headers", None), getattr(e, "headers", None),
                        getattr(getattr(e, "response", None), "headers", None)):
            found = llm_path.normalized_headers(headers)
            if found:
                return found
    return {}


def _guardrail_block(exc: BaseException) -> Optional[str]:
    """The guardrail's reason when *exc*, or what caused it, is the gateway's content-safety
    block (LiteLLM 1.84.0 answers one with HTTP 500), else None."""
    for e in _exception_chain(exc):
        for text in (getattr(e, "message", None), str(e)):
            reason = llm_path.guardrail_block(text)
            if reason:
                return reason
    return None


def _replay_miss_error(miss: Mapping[str, Any]) -> str:
    """A trial's error for a fixture miss: which fixture, and the request key it lacks."""
    return (f"{FIXTURE_MISS_MARKER}: replay fixture {miss.get('fixture') or '(unnamed)'} has no "
            f"reply for request key trial={miss.get('trial')} turn={miss.get('turn')}; the "
            f"fixture cannot answer this trial, so it measured nothing")


def _replay_divergence_error(said: Mapping[str, Any]) -> str:
    """A trial's error for a diverged replay: which fixture, where, and how it differed."""
    return (f"{REPLAY_DIVERGENCE_MARKER}: replay fixture {said.get('fixture') or '(unnamed)'} "
            f"trial={said.get('trial')} turn={said.get('turn')}: this host's command output "
            f"is not the recorded one ({said.get('detail') or 'no detail'}), so the recorded "
            f"reply does not apply")


def _failure_kind(exc: BaseException) -> str:
    """What caused a failed model call: INFRASTRUCTURE, MODEL_LIMIT or UNIDENTIFIED.

    Configuration errors are found first, by ``_configuration_error``.
    """
    if any(isinstance(e, _TRANSPORT_ERRORS) for e in _exception_chain(exc)):
        return INFRASTRUCTURE
    if any(isinstance(e, _MODEL_LIMIT_ERRORS) for e in _exception_chain(exc)):
        return MODEL_LIMIT
    status = _status_code(exc)
    if status is None:
        return UNIDENTIFIED
    if status >= 500 or status in (408, 429):
        return INFRASTRUCTURE
    return MODEL_LIMIT


def _failed(turn: TurnRecord) -> bool:
    """Whether *turn*'s model call raised."""
    return turn.failure_kind is not None


def _empty(turn: TurnRecord) -> bool:
    """Whether *turn*'s model call returned neither text nor a tool call."""
    return (turn.error or "").startswith(EMPTY_REPLY)


def _no_reply(turn: TurnRecord) -> bool:
    """Whether *turn* got nothing from the model: its call failed, or the reply was empty."""
    return _failed(turn) or _empty(turn)


def _no_reply_error(turns: List[TurnRecord]) -> str:
    """The error of a trial that ended on *turns*, none of which got a usable reply."""
    failed = [t.error for t in turns if _failed(t)]
    empty = [t.error for t in turns if _empty(t)]
    times = f"{len(turns)} time{'s' if len(turns) > 1 else ''}"
    if not empty:
        return f"model generation failed {times}: {failed[-1][len(GENERATION_FAILED) + 2:]}"
    parts = [f"{len(empty)} empty repl{'ies' if len(empty) > 1 else 'y'} "
             f"{empty[-1][len(EMPTY_REPLY) + 1:]}"]
    if failed:
        parts.insert(0, f"{len(failed)} failed call{'s' if len(failed) > 1 else ''} "
                        f"(the last: {failed[-1][len(GENERATION_FAILED) + 2:]})")
    why = (f"no usable model reply {times}{' in a row' if len(turns) > 1 else ''}: "
           f"{' and '.join(parts)}")
    if any("finish_reason=length" in e for e in empty):
        why += ("; with finish_reason=length the output budget went to reasoning: "
                "raise AGENTSYSPERF_LLM_MAX_TOKENS")
    return why


def _endpoint_failure_error(failed: List[TurnRecord], num_commands: int) -> str:
    """The error of a trial the agent had acted on, ended by *failed*: calls that failed
    for a reason other than the model's own limit, with no usable reply between them."""
    last = failed[-1].error[len(GENERATION_FAILED) + 2:]
    return (f"model generation failed {len(failed)} times after the agent ran "
            f"{num_commands} command(s), with no usable reply in between: {last}")


def _declared_litellm() -> str:
    """The litellm requirement this package declares, as its metadata states it."""
    try:
        from importlib.metadata import requires

        for req in requires("agentsysperf") or []:
            if req.lower().startswith("litellm") and "extra" not in req:
                return req.replace(" ", "")
    except Exception:  # noqa: BLE001 — only a hint in an error message  # nosec B110
        pass
    return "litellm"


def _configuration_error(exc: BaseException) -> Optional[str]:
    """Why *exc* will recur on every model call of the run; None if it may not.

    An ImportError (anywhere in the exception's chain) means the installed litellm
    needs a module that is not installed: from 1.106.0 on it imports ``mcp`` for
    every call that passes tools. A 401, 403 or 404 means the endpoint refused the
    key, what the key may use, or the model name. None of these changes between
    turns or between trials, so retrying, or going on to the next task, only
    repeats it. Every other failure (a refused connection, a 5xx, a timeout, a 429,
    a 400) can belong to one request or one moment and is counted per trial.
    """
    for cause in _exception_chain(exc):
        if isinstance(cause, ImportError):
            try:
                from importlib.metadata import version

                installed = f"litellm {version('litellm')}"
            except Exception:  # noqa: BLE001
                installed = "litellm"
            missing = getattr(cause, "name", None) or str(cause)
            return (f"the model client cannot run: {installed} raised "
                    f"{type(cause).__name__}: {cause}. Module {missing!r} is not installed, "
                    f"so every model call of this run would fail the same way. Fix: install "
                    f"the litellm this package declares ({_declared_litellm()}), e.g. "
                    f"`pip install -c requirements.txt litellm` in a checkout, or rebuild "
                    f"the image; litellm 1.106 and later need `mcp` for every call that "
                    f"passes tools")
    # By status as well as by class: litellm names the class from the error body's text,
    # so a 401 whose body says "invalid_request_error" arrives as a BadRequestError.
    status = _status_code(exc)
    if status == 403 and "as a cache control" in str(exc):
        # LiteLLM's answer to a cache control the key may not set: the bypass of the
        # gateway's response cache (llm_path.CACHE_BYPASS_BODY) is refused on every call.
        return (f"the gateway refused the response-cache bypass this run sends on a LiteLLM "
                f"path (HTTP 403): {exc}. The key's allowed_cache_controls does not include "
                f"no-cache. Fix: mint the key with allowed_cache_controls empty or listing "
                f"no-cache; see AGENTSYSPERF_LLM_PATH in docs/CONFIGURATION.md")
    if status in (401, 403, 404) or isinstance(
            exc, (litellm.AuthenticationError, litellm.PermissionDeniedError,
                  litellm.NotFoundError)):
        return (f"the model endpoint refused the request ({type(exc).__name__}"
                f"{f', HTTP {status}' if status else ''}): {exc}. That is a property of "
                f"the key, its access or the model name, so every trial of this run would "
                f"get it. Fix: check --model, --llm-base-url and the API key "
                f"(--llm-api-key or OPENAI_API_KEY)")
    return None


@dataclass
class TurnRecord:
    turn: int
    action: str = "__thinking__"
    command: str = ""
    command_tier: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_ms: float = 0.0
    command_ms: float = 0.0
    exit_code: Optional[int] = None
    stop_reason: str = ""
    error: Optional[str] = None
    # Server-reported cached prompt tokens (usage.prompt_tokens_details.cached_tokens,
    # else usage.cache_read_input_tokens). None = not reported, never 0.
    cached_tokens: Optional[int] = None
    # Absolute wall-clock timestamps (epoch nanoseconds) for the LLM call and
    # the shell command, so StepTrace can carry real start/end times and the
    # report can render a per-turn timeline. 0 = not recorded.
    llm_start_ns: int = 0
    llm_end_ns: int = 0
    cmd_start_ns: int = 0
    cmd_end_ns: int = 0
    # Pipeline phase this turn's command was tagged as: "act" for ordinary shell
    # work, "retrieve" for semantic / index-backed retrieval. retrieval_signals
    # records WHY (e.g. ["vector_index"]) so the attribution is auditable rather
    # than taken on faith — an unexplainable phase label is not evidence.
    phase: str = ""
    retrieval_signals: List[str] = field(default_factory=list)
    # Set beside `error` when the model call failed in a way no retry can fix (see
    # `_configuration_error`); the trial and the run both stop on it.
    config_error: Optional[str] = None
    # Set when the model call raised: what caused it (INFRASTRUCTURE, MODEL_LIMIT,
    # CONFIGURATION, UNIDENTIFIED, REPLAY_MISS or REPLAY_DIVERGED), read from the exception when it was caught.
    # GUARDRAIL_BLOCK when the gateway's guardrail refused it, as an error or as a reply.
    failure_kind: Optional[str] = None
    # Set on the turn after which the loop stopped sending tools and parsed ReACT text
    # instead (TrialResult.react_fallback says the same for the trial).
    react_fallback: Optional[str] = None
    # Why this turn's model-call time is not a measurement (GATEWAY_CACHE_HIT), or None.
    # The reply is still used: only the time is not inference.
    timing_invalid: Optional[str] = None
    # The LiteLLM proxy's version, from the response's x-litellm-version header.
    litellm_version: Optional[str] = None


@dataclass
class TrialResult:
    task_id: str
    passed: bool = False
    reward: float = 0.0
    submitted: bool = False

    num_turns: int = 0
    num_commands: int = 0
    total_generation_ms: float = 0.0
    total_command_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    wall_clock_ms: float = 0.0

    turns: List[TurnRecord] = field(default_factory=list)
    command_metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    # Why the RUN must stop, not only this trial: every later trial would fail the
    # same way. The adapter passes it on as TaskResult.extra["abort_run"].
    abort_run: Optional[str] = None
    # Set when the trial stopped using native tool calls part-way and parsed ReACT
    # text for the rest: the agent's mode changed, so its turns and timings are not
    # those of a native-tools trial. Says after which turn, and why.
    react_fallback: Optional[str] = None
    # Set when the loop ended a trial the agent had already acted on, for a reason that
    # is not an error: the oracle still scores it. Says after which turn, and why.
    stopped_early: Optional[str] = None
    # Set when a response cache answered any of the trial's model calls: which turns. The
    # trial's verdict stands, but its timings are not a measurement of inference.
    gateway_cache_hits: Optional[str] = None
    # Set when the gateway's content-safety guardrail refused any of the trial's model
    # calls: the turn and the guardrail's reason, of the last one.
    guardrail_blocked: Optional[str] = None
    # The LiteLLM proxy versions the responses named (x-litellm-version), sorted.
    litellm_versions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "reward": self.reward,
            "submitted": self.submitted,
            "num_turns": self.num_turns,
            "num_commands": self.num_commands,
            "total_generation_ms": round(self.total_generation_ms, 1),
            "total_command_ms": round(self.total_command_ms, 1),
            "wall_clock_ms": round(self.wall_clock_ms, 1),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "command_metrics": self.command_metrics,
            "error": self.error,
            "abort_run": self.abort_run,
            "react_fallback": self.react_fallback,
            "stopped_early": self.stopped_early,
            "gateway_cache_hits": self.gateway_cache_hits,
            "guardrail_blocked": self.guardrail_blocked,
            "litellm_versions": list(self.litellm_versions),
        }


_SYSTEM_PROMPT = """\
You are an expert system administrator and software engineer.
You have full shell access to a Linux environment.
Your goal is to complete the given task by executing shell commands.

## Available Tools

- shell: Execute a shell command. Usage: Action Input: {"command": "..."}
- submit: Signal that the task is complete. Usage: Action Input: {}

## Response Format

On every turn respond with exactly:

Thought: <your reasoning>
Action: <tool_name>
Action Input: <json object>

Example:
Thought: I need to check what files are in the workspace.
Action: shell
Action Input: {"command": "ls -la /workspace"}

When done:
Thought: The task is complete because ...
Action: submit
Action Input: {}

## Rules

- Always Thought, then Action, then Action Input.
- Action Input MUST be valid JSON on a single line.
- One tool per turn.
- Inspect before modifying.
- Use non-interactive flags (-y, --yes).
"""

_USER_FIRST_TURN = """\
## Task

{instruction}

Begin by understanding what needs to be done, then execute the necessary commands.
"""

_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Execute a shell command and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Signal that the task is complete.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class LiteLLMTerminalAgentLoop:
    """ReACT agent loop driving Terminal-Bench tasks via LiteLLM.

    A trial ends as an error, never as a scored attempt, when the model could not be
    reached: a configuration error (see ``_configuration_error``) on any turn, which
    also stops the run; ``max_failed_generations`` turns in a row with no usable reply
    (a failed call or an empty reply, in any mix) before the agent has run anything;
    no usable reply on every turn it had; or, after the agent has run a command,
    ``max_failed_generations`` failed calls that are not the model's own limit
    (``TurnRecord.failure_kind`` INFRASTRUCTURE, UNIDENTIFIED or GUARDRAIL_BLOCK: the
    gateway's guardrail refusing the request is not the agent's doing) with no usable reply
    between them, empty replies neither counted nor starting the count again. A
    model-limit failure (MODEL_LIMIT) after a command leaves the trial scored. Two empty
    replies in a row end it too: as an error before the agent has run anything, and
    after that as a scored trial with ``TrialResult.stopped_early`` saying why.

    Parameters
    ----------
    model:
        LiteLLM model identifier (e.g. ``"gpt-4o-mini"``,
        ``"openai/gpt-4o-mini"``, ``"bedrock/<model id>"``).
    env:
        Environment backend the agent operates in.
    max_turns:
        Maximum number of agent turns before forced stop.
    temperature:
        Sampling temperature for the LLM.
    max_tokens:
        Max completion tokens per LLM call.
    command_timeout:
        Default timeout in seconds for shell commands.
    use_native_tools:
        Use OpenAI-style tool calling (vs ReACT text). Falls back to text
        after two replies in a row that name no action; a failed model call
        is not such a reply.
    max_failed_generations:
        Before the agent has run a command, turns in a row with no usable reply
        (a failed model call or an empty reply); after that, failed calls that
        are not the model's own limit, with no usable reply between them. Either
        ends the trial as an error (default 3).
    progress:
        Print a turn heartbeat to stdout: `` ...`` at turn 1, then `` t<n>``
        every 5 turns, continuing the ``[i/n] task ...`` line the driver
        printed. Off by default so workers and pods stay silent.
    bypass_gateway_cache:
        Send ``llm_path.CACHE_BYPASS_BODY`` with every call, so a LiteLLM proxy's
        response cache does not answer. Only for a LiteLLM path (the run driver sets it
        from ``llm_path.resolve``): another endpoint may refuse the unknown field. Off by
        default. Whatever it is, a call a response cache answered is still found by its
        headers, and its time is marked ``TurnRecord.timing_invalid``.
    """

    max_failed_generations: int = DEFAULT_MAX_FAILED_GENERATIONS

    def __init__(
        self,
        model: str,
        env: EnvironmentBackend,
        *,
        max_turns: int = 200,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        command_timeout: int = 120,
        use_native_tools: bool = True,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        run_context: Optional[RunContext] = None,
        progress: bool = False,
        max_failed_generations: int = DEFAULT_MAX_FAILED_GENERATIONS,
        bypass_gateway_cache: bool = False,
    ) -> None:
        self.model = model
        self.env = env
        self._sync_env = SyncEnvironmentWrapper(env)
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.command_timeout = command_timeout
        self._use_native_tools = use_native_tools
        self.api_base = api_base
        self.api_key = api_key
        self.command_metrics = CommandMetrics()
        self._run_context = run_context
        self._progress = progress
        self.max_failed_generations = max_failed_generations
        self.bypass_gateway_cache = bypass_gateway_cache
        # Opt-in Langfuse tracing (config-only; no-op unless AGENTSYSPERF_LANGFUSE=1
        # and creds are set). Registered once here, instruments every completion.
        enable_langfuse()

    def solve(self, task_id: str, instruction: str) -> TrialResult:
        result = TrialResult(task_id=task_id)
        t0 = time.time()
        self.command_metrics = CommandMetrics()
        conversation = self._build_initial_conversation(instruction)
        consecutive_parse_fails = 0
        consecutive_empty = 0
        no_reply = 0  # turns in a row whose call failed or whose reply was empty
        # Failed calls that are not the model's own limit, since the last usable reply or
        # model-limit failure: what ends a trial the agent has acted on.
        endpoint_failures: List[TurnRecord] = []

        try:
            for turn_idx in range(self.max_turns):
                record = self._run_turn(turn_idx, conversation, parent_span_id=task_id)
                result.turns.append(record)
                if self._progress:
                    # A heartbeat, not a log: it continues the driver's "[i/n] task ..."
                    # line so a 200-turn task is visibly alive. Every 5 turns.
                    if turn_idx == 1:
                        print(" ...", end="", flush=True)
                    elif turn_idx > 0 and turn_idx % 5 == 0:
                        print(f" t{turn_idx}", end="", flush=True)
                result.num_turns += 1
                result.total_generation_ms += record.generation_ms
                result.total_prompt_tokens += record.prompt_tokens
                result.total_completion_tokens += record.completion_tokens

                # A replay fixture miss or divergence is permanent — the fixture cannot gain
                # the missing turn while the run is in flight. Continuing just
                # replays the same failure for every remaining turn (observed:
                # turns 0..199 on one miss), which buries the real cause and
                # wastes the run. Abort the trial, before or after a command (a
                # replayed trial the fixture cannot finish measured nothing), and
                # surface the fixture and the trial_key, which is the only thing
                # that identifies the missing entry. Known by the proxy's header,
                # not by the message: as a 4xx it would read as the model's limit.
                if record.failure_kind in (REPLAY_MISS, REPLAY_DIVERGED):
                    result.error = record.error
                    logger.error(
                        "Aborting %s at turn %d: %s", task_id, turn_idx, record.error
                    )
                    break

                # The model client or its configuration is broken, so every later call
                # would fail the same way, in this trial and in every other. Scoring the
                # untouched task would publish a 0 the agent never earned.
                if record.config_error:
                    result.error = result.abort_run = record.config_error
                    logger.error("Aborting %s at turn %d, and the run: %s",
                                 task_id, turn_idx, record.config_error)
                    break

                if record.action not in ("__thinking__",):
                    # Submitting is an action but runs nothing: it is not counted among
                    # the commands (task_results.num_commands, "after the agent ran K
                    # command(s)"), which tool_call spans count one for one.
                    if record.action != "submit":
                        result.num_commands += 1
                    result.total_command_ms += record.command_ms
                    consecutive_parse_fails = 0

                if record.action == "submit":
                    result.submitted = True
                    break

                consecutive_empty = consecutive_empty + 1 if (record.error or "").startswith(EMPTY_REPLY) else 0
                if consecutive_empty >= 2:
                    # Seen 2026-10-15: a hosted thinking model spent max_tokens=4096 on
                    # reasoning every time and the loop re-sent the same request until
                    # the task timed out.
                    why = (f"{EMPTY_REPLY} twice in a row ({record.error.split('(', 1)[-1].rstrip(')')}); "
                           "with finish_reason=length the output budget went to reasoning: "
                           "raise AGENTSYSPERF_LLM_MAX_TOKENS")
                    if result.num_commands:
                        # The agent has acted on the task, and an empty reply is the model's
                        # own doing (its output budget went to reasoning), as a model-limit
                        # failure is: the verifier's verdict is a result. End the loop, whose
                        # next request would be the same one, and let the oracle score.
                        result.stopped_early = (f"after turn {turn_idx} and "
                                                f"{result.num_commands} command(s): {why}")
                        logger.warning("Stopping %s at turn %d, scored as it stands: %s",
                                       task_id, turn_idx, why)
                    else:
                        result.error = why
                        logger.error("Aborting %s at turn %d: %s", task_id, turn_idx, why)
                    break

                # A failed model call (refused connection, 5xx, timeout) or an empty
                # reply leaves the conversation as it was. Before the agent has run
                # anything, a few such turns in a row mean the endpoint is not answering,
                # and the verifier would score the untouched task: end the trial as an
                # error instead. One count for both kinds: counted apart, each reset the
                # other, so an endpoint answering 500, 500, empty, ... used up every turn.
                no_reply = no_reply + 1 if _no_reply(record) else 0
                if no_reply >= self.max_failed_generations and not result.num_commands:
                    result.error = _no_reply_error(result.turns[-no_reply:])
                    logger.error("Aborting %s at turn %d: %s", task_id, turn_idx, result.error)
                    break

                # After a command the agent's work is on the task, and a failed call is
                # judged by its cause. The endpoint failing (5xx, 429, a timeout, a lost
                # connection) is not the agent's doing: a few such calls with no usable
                # reply between them end the trial as an error, or the verifier would score
                # work an outage cut short. A model-limit failure (another 4xx: the context
                # window, content policy) is the model's own, so the trial stays an attempt
                # and the count starts again. An empty reply says nothing about the endpoint
                # and leaves the count as it is; any other reply starts it again. A guardrail
                # block is the gateway's policy, not the agent's work, so it counts too: the
                # guard screens the last user message, which a failed turn leaves as it was,
                # so a refused trial would otherwise be scored on work the gateway cut short.
                if record.failure_kind in (INFRASTRUCTURE, UNIDENTIFIED, GUARDRAIL_BLOCK):
                    endpoint_failures.append(record)
                elif not _empty(record):
                    endpoint_failures = []
                if (len(endpoint_failures) >= self.max_failed_generations
                        and result.num_commands):
                    result.error = _endpoint_failure_error(endpoint_failures,
                                                           result.num_commands)
                    logger.error("Aborting %s at turn %d: %s", task_id, turn_idx, result.error)
                    break

                # Only a reply that names no action says the model is not using the
                # tools. A failed call or an empty reply says nothing about the format,
                # and counting them switched the agent to ReACT for the whole trial
                # whenever litellm could not make a tools= call at all.
                if record.error == NO_ACTION:
                    consecutive_parse_fails += 1
                    if self._use_native_tools and consecutive_parse_fails >= 2:
                        # A degraded trial, so say so where it is stored, not only here.
                        reason = (f"after turn {turn_idx}, {consecutive_parse_fails} replies "
                                  f"in a row named no action")
                        logger.warning("%s: native tool calls off, parsing ReACT text from "
                                       "here on (%s)", task_id, reason)
                        record.react_fallback = result.react_fallback = reason
                        self._use_native_tools = False
                        consecutive_parse_fails = 0
        except Exception as e:
            logger.exception("Fatal error in agent loop for %s", task_id)
            result.error = str(e)

        # Out of turns with no usable reply on any of them (max_turns below the limits
        # above), so the agent ran nothing and the verifier's 0 would not be its own.
        # A trial the agent acted on that ran out of turns on endpoint failures has met the
        # limit above on its last turn, or has fewer than the limit: it is scored.
        if result.error is None and result.turns and all(map(_no_reply, result.turns)):
            result.error = _no_reply_error(result.turns)
            logger.error("Ending %s as an error: %s", task_id, result.error)

        result.wall_clock_ms = (time.time() - t0) * 1000.0
        result.command_metrics = self.command_metrics.to_dict()
        self._gateway_summary(result)

        # Step traces are NOT built here any more. They are emitted at the
        # AgentInvoker boundary (`HarborAdapter._emit_step_traces`), because this
        # was the only place that ever called `turns_to_steptraces` — so swapping
        # the agent emitted zero `spans` rows and the trace-by-telemetry story
        # went dark silently. `result.turns` is what the boundary reads, so this
        # loop keeps its side of the contract by populating it.
        #
        # Emitting in both places would double every span: `add_step_traces`
        # appends, and the same rows would be persisted twice.
        return result

    @staticmethod
    def _gateway_summary(result: TrialResult) -> None:
        """What the gateway did to the trial's model calls, from its turns: the calls a
        response cache answered, the last guardrail block, the proxy versions named."""
        turns = result.turns
        cached = [t.turn for t in turns if t.timing_invalid == GATEWAY_CACHE_HIT]
        if cached:
            result.gateway_cache_hits = (
                f"turn{'s' if len(cached) > 1 else ''} {', '.join(map(str, cached))} of "
                f"{len(turns)}: answered from a response cache ({llm_path.CACHE_KEY_HEADER}), "
                f"so their time is a cache read, not inference")
            logger.warning("%s: %s", result.task_id, result.gateway_cache_hits)
        blocked = [t for t in turns if t.failure_kind == GUARDRAIL_BLOCK]
        if blocked:
            last = blocked[-1]
            reason = last.error[len(GENERATION_FAILED) + 2:]
            result.guardrail_blocked = f"turn {last.turn}: {reason}"
        result.litellm_versions = sorted({t.litellm_version for t in turns if t.litellm_version})

    def _run_turn(
        self,
        turn_idx: int,
        conversation: List[Dict[str, str]],
        parent_span_id: str = "unknown",
    ) -> TurnRecord:
        record = TurnRecord(turn=turn_idx)

        # Sub-span for LLM inference (Phase 03: Reason)
        gen_t0 = time.time()
        record.llm_start_ns = time.time_ns()  # epoch ns, for the StepTrace timeline
        span_id = f"{parent_span_id}/turn_{turn_idx}_llm"

        ctx = self._run_context
        if ctx is not None:
            span_ctx = track_span(
                ctx,
                span_id=span_id,
                kind="inference",
                node_id=f"llm_call_{turn_idx}",
                phase="reason",
            )
            span_ctx.__enter__()
        else:
            span_ctx = None

        # Guarantee EXACTLY ONE span close via a single exc-info path: the
        # finally always closes the span (with real exc info on failure, or
        # (None,None,None) on success), so an unexpected exception can never
        # leak a half-open span into a centralized stop() flush. The Langfuse
        # completion_metadata() call is left untouched in place.
        _exc_info: tuple = (None, None, None)
        try:
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": conversation,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            # Route through the gateway when configured; leaving them unset lets
            # litellm resolve base URL/key from the environment as before.
            if self.api_base:
                kwargs["api_base"] = self.api_base
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if self._use_native_tools:
                kwargs["tools"] = _TOOL_DEFINITIONS
                kwargs["tool_choice"] = "auto"
            if self.bypass_gateway_cache:
                # In the request body, where a LiteLLM proxy reads it; the SDK's own
                # `cache=` argument is for its in-process cache and is not sent.
                kwargs["extra_body"] = {k: dict(v) for k, v in llm_path.CACHE_BYPASS_BODY.items()}

            # Attach Langfuse trace metadata (run_id/task_id) when tracing is on;
            # returns {} otherwise so this is a harmless splat.
            run_id = getattr(ctx, "run_id", "") if ctx is not None else ""
            kwargs.update(
                completion_metadata(
                    run_id=run_id, task_id=parent_span_id, turn_idx=turn_idx
                )
            )

            response = litellm.completion(**kwargs)
        except Exception as e:
            miss = _replay_miss(e)
            diverged = None if miss is not None else _replay_refusal(e, REPLAY_DIVERGENCE_HEADER)
            blocked = (None if miss is not None or diverged is not None
                       else _guardrail_block(e))
            record.litellm_version = _exception_headers(e).get(llm_path.VERSION_HEADER)
            if miss is not None:
                record.error = _replay_miss_error(miss)
                record.failure_kind = REPLAY_MISS
            elif diverged is not None:
                record.error = _replay_divergence_error(diverged)
                record.failure_kind = REPLAY_DIVERGED
            elif blocked is not None:
                record.error = f"{GENERATION_FAILED}: {GUARDRAIL_BLOCKED}: {blocked}"
                record.failure_kind = GUARDRAIL_BLOCK
            else:
                record.error = f"{GENERATION_FAILED}: {e}"
                record.config_error = _configuration_error(e)
                record.failure_kind = CONFIGURATION if record.config_error else _failure_kind(e)
            logger.warning("LiteLLM call failed at turn %d (%s): %s", turn_idx,
                           record.failure_kind, e)
            _exc_info = (type(e), e, e.__traceback__)
        finally:
            if span_ctx is not None:
                span_ctx.__exit__(*_exc_info)
        # A failed call ends too, and the time it took is the model call's: set before the
        # error return, or its llm_call span was stored ending at 0 with duration 0, and the
        # trial's generation total left out the retries it waited through.
        record.generation_ms = (time.time() - gen_t0) * 1000.0
        record.llm_end_ns = time.time_ns()
        if record.error is not None:
            return record

        headers = llm_path.response_headers(response)
        record.litellm_version = headers.get(llm_path.VERSION_HEADER)
        if llm_path.served_from_cache(response, headers):
            # The reply is a real one (an earlier answer to this same request), so the
            # trial goes on with it; its time is a cache read and is marked as such.
            record.timing_invalid = GATEWAY_CACHE_HIT
        choice = response.choices[0]
        message = choice.message
        usage = getattr(response, "usage", None)
        if usage is not None:
            record.prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            record.completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            record.cached_tokens = cached_prompt_tokens(usage)
        record.stop_reason = getattr(choice, "finish_reason", "") or ""

        action: Optional[str] = None
        args: Dict[str, Any] = {}
        reply_text = (getattr(message, "content", None) or "").strip()
        tool_calls = getattr(message, "tool_calls", None) or []

        # LiteLLM 1.105.1 answers a guardrail block with HTTP 200: the block's text as the
        # reply, finish_reason content_filter. Taken as a reply it would enter the
        # conversation as the model's words; it is the gateway's refusal, as a 500 is.
        blocked = (llm_path.guardrail_block(reply_text)
                   if record.stop_reason == "content_filter" and not tool_calls else None)
        if blocked is not None:
            record.error = f"{GENERATION_FAILED}: {GUARDRAIL_BLOCKED}: {blocked}"
            record.failure_kind = GUARDRAIL_BLOCK
            logger.warning("LiteLLM call refused at turn %d (%s): %s", turn_idx,
                           GUARDRAIL_BLOCK, blocked)
            return record

        if tool_calls:
            tc = tool_calls[0]
            action = tc.function.name
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                args = {}
            conversation.append({
                "role": "assistant",
                "content": (
                    f"Thought: (native tool call)\n"
                    f"Action: {action}\n"
                    f"Action Input: {json.dumps(args)}"
                ),
            })
        elif reply_text:
            thought, action, args = parse_model_response(reply_text)
            if _HARMONY_MARKER in reply_text:
                clean = (
                    f"Thought: {thought or ''}\n"
                    f"Action: {action}\n"
                    f"Action Input: {json.dumps(args)}"
                ) if action is not None else _strip_harmony_markers(reply_text)
                conversation.append({"role": "assistant", "content": clean})
            else:
                conversation.append({"role": "assistant", "content": reply_text})

        if action is None and not tool_calls and not reply_text:
            # Nothing to append, so the next request would be byte-identical and get the
            # same empty reply; solve() stops after two of these in a row.
            record.error = f"{EMPTY_REPLY} (finish_reason={record.stop_reason or 'none'})"
            return record

        if action is None:
            record.error = NO_ACTION
            if not tool_calls and reply_text:
                conversation.append({
                    "role": "user",
                    "content": (
                        "Observation: Your response did not include a valid "
                        "Action. Respond with:\nThought: ...\nAction: shell\n"
                        'Action Input: {"command": "..."}'
                    ),
                })
            return record

        if action == "submit":
            record.action = "submit"
            conversation.append({
                "role": "user",
                "content": "Observation: Task submitted.",
            })
            return record

        record.action = "shell"
        command = args.get("command", "")
        if not command:
            record.error = "No command provided in Action Input"
            conversation.append({
                "role": "user",
                "content": (
                    "Observation: Error — no 'command' key in Action Input. "
                    'Use: Action Input: {"command": "your command"}'
                ),
            })
            return record

        record.command = command[:500]
        tier = classify_command(command)
        record.command_tier = tier.value if hasattr(tier, "value") else str(tier)

        # Sub-span for command execution: Phase 04 (Act) for ordinary shell
        # work, or Phase 02 (Retrieve) when the command is semantic /
        # index-backed retrieval — vector search, embedding generation,
        # BM25/TF-IDF, reranking. Retrieve is a first-class pipeline phase with
        # its own hardware signature and its own optimizations
        # (PHASE_SOLUTIONS["retrieve"]), so folding it into `act` hid it.
        # Filesystem inspection (grep/find/cat) stays `act` — see
        # benchmarks/terminal_bench/retrieval.py for the boundary and why a
        # false positive is worse than a miss here.
        #
        # Only the phase changes. The span kind stays "execution" because a
        # retrieval command is still a command executed in the environment, and
        # BreakdownAnalyzer splits task time by kind into inference, execution
        # and an orchestration residual: any other kind would move the
        # command's time into that residual.
        _signals = retrieval_signals(command)
        _phase = "retrieve" if _signals else "act"
        record.phase = _phase
        record.retrieval_signals = _signals

        cmd_span_id = f"{parent_span_id}/turn_{turn_idx}_cmd"
        ctx = self._run_context
        if ctx is not None:
            cmd_span_ctx = track_span(
                ctx,
                span_id=cmd_span_id,
                kind="execution",
                node_id=f"cmd_{turn_idx}",
                phase=_phase,
            )
            cmd_span_ctx.__enter__()
        else:
            cmd_span_ctx = None

        cmd_t0 = time.time()
        record.cmd_start_ns = time.time_ns()
        env_result = None
        exec_error: Optional[Exception] = None
        try:
            # polled: a command_timeout above AGENTSYSPERF_EXEC_POLL_ABOVE_S waits in
            # the pod (k8s sandbox), so no request outlives the router's wait.
            env_result = self._sync_env.exec(
                command, timeout_sec=self.command_timeout, polled=True)
        except Exception as e:  # env not started / backend failure
            exec_error = e
        finally:
            if cmd_span_ctx is not None:
                cmd_span_ctx.__exit__(None, None, None)

        # Fail closed: if the environment could not execute the command, record
        # an error turn and feed the agent an observation — NEVER fall through
        # to host execution, which once ran a task's install steps in the
        # driver's own virtualenv.
        if exec_error is not None:
            record.command_ms = (time.time() - cmd_t0) * 1000.0
            record.cmd_end_ns = time.time_ns()
            record.exit_code = -1
            record.error = f"Environment exec failed: {type(exec_error).__name__}: {exec_error}"
            logger.warning("Command exec failed in env at turn %d: %s", turn_idx, exec_error)
            conversation.append({
                "role": "user",
                "content": (
                    f"Observation: command could not be executed in the "
                    f"environment ({type(exec_error).__name__}). The environment "
                    f"may be unavailable."
                ),
            })
            return record

        cmd_ms = (time.time() - cmd_t0) * 1000.0
        record.command_ms = cmd_ms
        record.cmd_end_ns = time.time_ns()
        record.exit_code = env_result.return_code

        self.command_metrics.calls.append(
            CommandCallRecord(
                command=command[:200],
                resource_tier=tier,
                wall_clock_ms=cmd_ms,
                exit_code=env_result.return_code,
                output_length=len(env_result.output),
            )
        )

        output = env_result.output
        if len(output) > 6000:
            output = output[:6000] + "\n... [output truncated]"

        if env_result.success:
            observation = f"Observation: {output}" if output else "Observation: (no output)"
        else:
            observation = (
                f"Observation: Command exited with code {env_result.return_code}.\n"
                f"{output}"
            )

        conversation.append({"role": "user", "content": observation})
        return record

    @staticmethod
    def _build_initial_conversation(instruction: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_FIRST_TURN.format(instruction=instruction)},
        ]


__all__ = [
    "LiteLLMTerminalAgentLoop",
    "TurnRecord",
    "TrialResult",
]
