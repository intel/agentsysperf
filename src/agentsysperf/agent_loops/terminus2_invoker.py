#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Harbor's own Terminus-2 agent, driven as an AgentSysPerf :class:`AgentInvoker`.

**Why this exists.** Until now the only agent this suite could measure was its own
``litellm_terminal_loop``. That is a real credibility problem:
*"we wrote our own agent" is the first thing an external reviewer attacks.*
Terminus-2 is the agent Harbor ships and the one Terminal-Bench results are
normally quoted against, so being able to measure **it** — unmodified, imported
from the installed ``harbor`` package — is what makes a number here checkable by
someone who does not trust us.

**Driver-side, deliberately (not in the task container).** Harbor has 42 agent classes and
33 of them are ``BaseInstalledAgent``: they ``npm install`` / ``uv tool install``
*themselves inside the task container* and run as one opaque exec. Adopting those
would collapse ``reason`` and ``act`` into a single span and move the LLM client's
CPU and network into the pod, making every number non-comparable with everything
already stored. Terminus-2 is one of only five that run driver-side, and its LLM is
constructed by an instance method with an ``api_base`` argument — so the loop stays
in this process, the five-phase breakdown survives, and the model can be pointed at
a replay proxy.

**What it needs from the environment.** ``Terminus2.setup()`` opens a
``TmuxSession``, so the environment must have ``tmux`` — but it does not have to
ship it. Harbor's own installer supplies it in ~4 s on a task image that runs as
root with apt and network, which image-mode provisioning gives us; measured, and
``fix-git`` scores 1.0 end to end that way. So ``tmux`` is checked but **non-fatal**
in :meth:`Terminus2AgentInvoker.preflight`: refusing on its absence pre-empted the
installer that would have fixed it. The warm-pool runtime image is the harder case
(uid 1000, ``/`` not writable, so ``apt-get`` cannot help) and there ``setup()``
raises for real — from Harbor, with a real error, which is the right place for it.

Nothing here modifies Harbor. The agent is imported and called through its published
``setup`` / ``run`` contract, which is what makes "this is Terminus-2" a claim rather
than a resemblance.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from litellm.integrations.custom_logger import CustomLogger

from agentsysperf.runner import track_span
from agentsysperf.trace.builder import cached_prompt_tokens
from agentsysperf.trace.langfuse_setup import enable_langfuse

logger = logging.getLogger(__name__)

#: Recording needs ``asciinema`` in the environment, which the sandbox image lacks.
#: Off by default so a missing recorder cannot turn into a failed trial; the
#: recording is an artifact, not a measurement.
_RECORD_TERMINAL_DEFAULT = False


class _ActivePhaseCapture:
    """The one Terminus-2 invocation currently in flight — what the litellm
    hook attributes calls to.

    A bare module-level slot, not thread-local or locked. That is safe only
    because the callback can have exactly one legitimate owner at a time:
    ``agentsysperf run`` drives tasks serially, and Terminus-2's own loop
    (``_run_agent_loop`` in harbor's ``terminus_2.py``) has no
    ``asyncio.gather``/``create_task`` — checked by grep, not assumed — so
    every litellm call within one ``invoke()`` happens one at a time. If
    that ever changes upstream, attribution breaks silently; there is no
    cheap way to correlate a litellm call to a task otherwise, since Harbor
    does not pass the task id through ``kwargs["metadata"]``.

    ``reason`` spans are real: opened on ``log_pre_api_call``, closed
    on success/failure, so their duration and token counts are exactly what
    litellm measured for that one call. ``act`` spans are derived, not
    observed: opened the moment a ``reason`` span closes and left open until
    either the *next* call's pre-call hook fires (a real subsequent turn) or
    ``invoke()``'s own ``finally`` closes it (the trailing tail once the
    agent is done). That gap is mostly genuine tool-exec wait inside
    ``_execute_commands`` (confirmed by reading ``terminus_2.py`` — it really
    does ``await session.send_keys(...)`` / ``get_incremental_output()``),
    but it also folds in Terminus-2's own response parsing between the LLM
    reply and the next command dispatch, which is driver-side CPU, not pod
    tool time. Small, not zero — not split out here.

    **``act`` also absorbs the next call's client-side setup, and that is not
    always small.** The span stays open until ``log_pre_api_call`` fires, but
    litellm does credential resolution and request signing *before* dispatching
    pre-call, so whatever that costs lands in ``act``. Measured here: boto3's
    EC2 metadata probe times out at ~2.01 s per call on this non-EC2 harness,
    which charged ~10 s of a 6-turn fix-git run to tool execution and made
    ``act`` (17.6 s) outrank ``reason`` (16.0 s). With
    ``AWS_EC2_METADATA_DISABLED=true`` the same task gives ``act`` 7.1 s and
    ``PhaseProfiler``'s verdict flips from ``phase_profile_act`` to
    ``phase_profile_reason`` — i.e. this artifact was strong enough to invert
    which phase the run recommends optimizing. ``client_overhead_ms`` on each
    turn is what makes it visible rather than merely absent.
    """

    def __init__(self, *, run_context: Any, task_id: str) -> None:
        self.run_context = run_context
        self.task_id = task_id
        self.turns: List["Terminus2Turn"] = []
        self.turn_idx = 0
        self._open_span: Any = None
        self._open_phase = ""
        #: When the pre-call hook fired, monotonic for the duration and epoch for
        #: comparison against litellm's own ``start_time``. See ``_finish_call``.
        self._hook_ns = 0
        self._hook_epoch = 0.0

    def close_open_span(self) -> None:
        if self._open_span is None:
            return
        try:
            self._open_span.__exit__(None, None, None)
        except Exception:
            logger.warning(
                "phase capture: failed to close %s span", self._open_phase,
                exc_info=True,
            )
        self._open_span = None
        self._open_phase = ""

    def open_span(self, *, phase: str, kind: str, node_id: str, suffix: str) -> None:
        span_id = f"{self.task_id}/turn_{self.turn_idx}_{suffix}"
        cm = track_span(self.run_context, span_id, kind=kind, node_id=node_id, phase=phase)
        cm.__enter__()
        self._open_span = cm
        self._open_phase = phase


#: Set only for the duration of one ``Terminus2AgentInvoker.invoke()`` call.
#: ``None`` the rest of the time, which is what makes the litellm callback a
#: no-op during litellm-loop runs — that loop never touches this.
_ACTIVE: Optional[_ActivePhaseCapture] = None

#: Registered into ``litellm.callbacks`` at most once per process.
_PHASE_LOGGER_REGISTERED = False


class _Terminus2PhaseLogger(CustomLogger):
    """Brackets every litellm call Terminus-2 makes into real reason/act spans.

    Pre-call is sync even under ``acompletion``, and dispatched from a
    *different* list than success/failure. Verified against litellm's actual
    dispatch code (``litellm_logging.py``), not assumed from the method names
    on ``CustomLogger``:

    - ``Logging.pre_call`` iterates ``litellm.input_callback`` and calls the
      SYNC ``callback.log_pre_api_call(...)`` — there is no call site for
      ``async_log_pre_api_call`` anywhere in litellm (grepped, zero hits), so
      implementing only the async variant (the first version of this class)
      meant every ``reason`` span silently never opened.
    - Success/failure ARE dispatched from ``litellm.callbacks`` via the async
      methods, but as a background ``asyncio.create_task(...)`` — fire and
      forget, not awaited inline. So both lists need registering, and both
      the sync pre-call and async success/failure methods need implementing;
      neither alone is enough.
    """

    def log_pre_api_call(self, model, messages, kwargs) -> None:
        cap = _ACTIVE
        if cap is None:
            return
        cap.close_open_span()  # closes the previous turn's "act" span, if any
        cap.turn_idx += 1
        cap._hook_ns = time.monotonic_ns()
        cap._hook_epoch = time.time()
        cap.open_span(
            phase="reason", kind="inference",
            node_id=f"llm_call_{cap.turn_idx}", suffix="llm",
        )

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._finish_call(response_obj, start_time, end_time, error=None)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._finish_call(response_obj, start_time, end_time, error=str(response_obj))

    def _finish_call(self, response_obj, start_time, end_time, *, error: Optional[str]) -> None:
        cap = _ACTIVE
        if cap is None:
            return
        cap.close_open_span()  # closes this turn's "reason" span

        usage = getattr(response_obj, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        cached_tokens = cached_prompt_tokens(usage)

        # ``generation_ms`` is OUR bracket (pre-call hook -> this hook), not
        # litellm's ``end_time - start_time``. The two are not the same window and
        # the difference is not rounding: litellm stamps ``start_time`` at the top
        # of its wrapper, then resolves credentials and signs the request before
        # dispatching pre-call. Measured on this harness, that pre-dispatch step
        # costs a near-constant 2.01 s per call because boto3 probes the EC2
        # instance metadata service (169.254.169.254) and this box is not on EC2,
        # so the probe times out (1 s x 2 attempts). Setting
        # AWS_EC2_METADATA_DISABLED=true drops it to <80 ms and the two windows
        # then agree.
        #
        # Using litellm's pair put that local stall into the *trace's* llm span
        # (``trace/builder.py`` sets ``duration_us`` from ``generation_ms``),
        # overstating inference 28.1 s against 16.0 s on a 6-turn fix-git run,
        # while the ``reason`` phase span — a real bracket — said 16.0 s. Two
        # different per-turn latencies for the same call, differing by an amount
        # set by the network environment rather than by the model or the CPU under
        # test. The bracket below makes them agree by construction, and is
        # corroborated independently: `reason` + `act` summed to 6221 ms against a
        # measured 6224 ms turn-to-turn spacing.
        try:
            generation_ms = (time.monotonic_ns() - cap._hook_ns) / 1e6
        except Exception:
            generation_ms = 0.0

        # The stall is dropped from `generation_ms`, so record it rather than
        # letting it vanish: a reader comparing this run's wall clock against the
        # phase totals is otherwise left with an unexplained gap.
        client_overhead_ms = 0.0
        try:
            client_overhead_ms = max(
                0.0, (cap._hook_epoch - start_time.timestamp()) * 1000.0)
        except Exception as e:  # noqa: BLE001 — recorded as 0, so say it was not measured
            logger.warning("turn %d: client-side overhead not measured (%s: %s); recorded as 0 ms",
                           cap.turn_idx, type(e).__name__, e)
        if client_overhead_ms > 250.0:
            logger.warning(
                "litellm spent %.0f ms on client-side setup before dispatching "
                "turn %d's request (credential resolution/signing, not inference). "
                "If this is ~2 s per call, it is boto3's EC2 metadata probe timing "
                "out; export AWS_EC2_METADATA_DISABLED=true when credentials come "
                "from the environment. It is excluded from the reason phase but "
                "still counts against the task's wall clock.",
                client_overhead_ms, cap.turn_idx,
            )

        cap.turns.append(Terminus2Turn(
            turn=cap.turn_idx,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            cached_tokens=cached_tokens,
            generation_ms=generation_ms,
            client_overhead_ms=client_overhead_ms,
            llm_start_ns=int(cap._hook_epoch * 1e9),
            error=error,
        ))

        # Open "act" for whatever comes next: closed by the next call's
        # pre-call hook, or by invoke()'s finally if this was the last call.
        # The command is not known yet, so it cannot be classified as
        # "retrieve" the way the LiteLLM loop does (terminal_bench/retrieval.py):
        # every Terminus-2 command is tagged "act". A known gap, not a guess.
        cap.open_span(
            phase="act", kind="execution",
            node_id=f"cmd_{cap.turn_idx}", suffix="cmd",
        )


def _ensure_phase_logger_registered() -> None:
    """Append :class:`_Terminus2PhaseLogger` to both callback lists it needs.

    Same shape as :func:`agentsysperf.trace.langfuse_setup.enable_langfuse`:
    idempotent, append rather than overwrite so any callback already
    configured (Langfuse, etc.) keeps working, and never let a registration
    failure break a benchmark run — phase capture is best-effort.

    Two lists, not one — see :class:`_Terminus2PhaseLogger`'s docstring:
    ``litellm.callbacks`` for success/failure, ``litellm.input_callback`` for
    pre-call. One instance, registered into both.
    """
    global _PHASE_LOGGER_REGISTERED
    if _PHASE_LOGGER_REGISTERED:
        return
    try:
        import litellm

        # Its banners, one per failed call (litellm_terminal_loop says why).
        litellm.suppress_debug_info = True
        cbs = list(getattr(litellm, "callbacks", []) or [])
        existing = next((cb for cb in cbs if isinstance(cb, _Terminus2PhaseLogger)), None)
        instance = existing or _Terminus2PhaseLogger()
        if existing is None:
            cbs.append(instance)
        litellm.callbacks = cbs

        in_cbs = list(getattr(litellm, "input_callback", []) or [])
        if not any(isinstance(cb, _Terminus2PhaseLogger) for cb in in_cbs):
            in_cbs.append(instance)
        litellm.input_callback = in_cbs
    except Exception:
        logger.warning(
            "failed to register Terminus-2 phase logger; falling back to the "
            "coarse one-turn trace", exc_info=True,
        )
    _PHASE_LOGGER_REGISTERED = True


@dataclass
class AgentEnvRequirement:
    """One thing an agent needs from the environment, and whether it is there."""

    name: str
    ok: bool
    detail: str = ""
    #: False for a requirement whose absence only loses an artifact.
    fatal: bool = True

    def line(self) -> str:
        mark = "ok " if self.ok else ("FAIL" if self.fatal else "warn")
        return f"[{mark}] {self.name}: {self.detail}"


#: One shell program, run in one exec, reporting every environment requirement
#: Terminus-2 has. Written as a single script rather than N execs because on the
#: sandbox backend each exec crosses the router — and because a preflight that
#: costs one round trip will actually be run.
_PREFLIGHT_SH = r"""
have() { command -v "$1" >/dev/null 2>&1 && echo present || echo missing; }
echo "bash=$(have bash)"
echo "tmux=$(have tmux)"
echo "asciinema=$(have asciinema)"
echo "tmux_version=$(tmux -V 2>&1 | head -1)"
if [ -d /logs/agent ]; then echo "logs_agent=exists"
elif mkdir -p /logs/agent 2>/dev/null; then echo "logs_agent=created"
else echo "logs_agent=unwritable"; fi
if t=$(mktemp 2>/dev/null); then rm -f "$t"; echo "tmpdir=writable"; else echo "tmpdir=readonly"; fi
echo "whoami=$(id -u 2>/dev/null)"
"""


@dataclass
class Terminus2Turn:
    """One step of a Terminus-2 run, for the trace boundary.

    **One per real LLM call when the litellm callback is active, one coarse
    aggregate otherwise.** Harbor's trajectory ``Step`` carries ``step_id``,
    ``source``, ``message`` and ``model_name`` — **no per-step tokens and no
    per-step timing** — and token/cost figures exist on ``AgentContext`` only as
    run-level totals. So Harbor alone cannot fill this in per turn.

    :class:`_Terminus2PhaseLogger` supplies what Harbor does not, by observing
    litellm directly: real per-call tokens and timing, one row per call. When a
    run has no ``run_context`` (so no capture is installed),
    :meth:`Terminus2AgentInvoker._reduce_context` falls back to a single row
    holding the run-level totals — because emitting N turns with zero tokens each
    would put fabricated zeros into the trace, which this project treats as worse
    than missing data. The real turn count always travels separately as
    ``num_turns`` on the result (and thence into ``task_results.num_turns``), so
    the two shapes are distinguishable after the fact.
    """

    turn: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_ms: float = 0.0
    #: Client-side time inside ``litellm.completion`` before the request was
    #: dispatched — credential resolution and signing, not inference. Excluded
    #: from ``generation_ms`` on purpose; see ``_finish_call``.
    client_overhead_ms: float = 0.0
    llm_start_ns: int = 0
    error: Optional[str] = None
    #: Server-reported cached prompt tokens for this call
    #: (:func:`~agentsysperf.trace.builder.cached_prompt_tokens`). None = not
    #: reported, never 0.
    cached_tokens: Optional[int] = None


@dataclass
class Terminus2Result:
    """What :meth:`Terminus2AgentInvoker.invoke` returns.

    Read by ``HarborAdapter`` through plain attribute access, so the field names
    match what it looks for. ``passed``/``reward`` are **not** claimed: Terminus-2
    reports no verdict of its own, and the adapter's oracle is what scores the task
    — see the note on :attr:`passed`.
    """

    task_id: str = ""
    #: Always False. Terminus-2 does not self-report success, and the harness
    #: scores with Harbor's Verifier (`reward.txt`). Returning True here would be
    #: an agent grading its own work, which is the defect that made two other
    #: adapters UNSCORED.
    passed: bool = False
    reward: float = 0.0
    submitted: bool = False
    #: The real number of agent turns, from Harbor's own trajectory.
    num_turns: Optional[int] = None
    num_commands: Optional[int] = None
    total_prompt_tokens: Optional[int] = None
    total_completion_tokens: Optional[int] = None
    total_cached_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    wall_clock_ms: float = 0.0
    model: str = ""
    turns: List[Terminus2Turn] = field(default_factory=list)
    error: Optional[str] = None
    agent_metadata: Dict[str, Any] = field(default_factory=dict)


class Terminus2AgentInvoker:
    """Drive Harbor's ``Terminus2`` through the :class:`AgentInvoker` seam.

    Parameters
    ----------
    model:
        Model name passed to Harbor unchanged (it drives LiteLLM, same as this
        suite's own loop, so the same ``bedrock/...`` ids work).
    api_base:
        LLM base URL. **This is the replay seam**: point it at a ``ReplayProxy``
        and Terminus-2 becomes deterministic, which is what the ``baseline``
        measurement profile requires. Harbor exposes it as a constructor argument,
        so no patching is needed.
    max_turns:
        Turn cap, forwarded to Harbor's ``max_turns``.
    """

    name = "terminus-2"
    #: The agent loop runs in THIS process — only its shell commands are remote.
    #: So the five-phase breakdown survives and l1/driver CPU means what it
    #: normally means. An in-pod agent would have to declare ``"pod"``, and its
    #: rows would not be comparable with these.
    execution_locus = "driver"

    def __init__(
        self,
        *,
        model: str,
        api_base: Optional[str] = None,
        max_turns: int = 200,
        temperature: Optional[float] = None,
        parser_name: str = "json",
        record_terminal_session: bool = _RECORD_TERMINAL_DEFAULT,
        exec_timeout_sec: Optional[float] = None,
        send_session_id: bool = False,
    ) -> None:
        self.model = model
        self.api_base = api_base
        self.max_turns = max_turns
        self.temperature = temperature
        self.parser_name = parser_name
        self.record_terminal_session = record_terminal_session
        self.exec_timeout_sec = exec_timeout_sec
        #: Whether to hand Harbor a ``session_id``. **Off by default, and the
        #: reason is a measured failure, not caution.** Harbor puts the session id
        #: into the LLM call's ``extra_body`` (for KV-cache affinity on vLLM
        #: routers), and Bedrock's Converse API rejects the whole field:
        #: ``BedrockException - extra_body: Extra inputs are not permitted``.
        #: Harbor has a retry that strips *named* rejected params, but Bedrock's
        #: message names none, so the retry does not fire and the run dies 46 s in
        #: after tmux and the agent loop were both working. It buys nothing on a
        #: hosted endpoint; turn it on only for a vLLM router that wants it.
        self.send_session_id = send_session_id

    # ── Preflight ────────────────────────────────────────────────────

    def preflight(self, environment: Any) -> List[AgentEnvRequirement]:
        """Check every environment requirement Terminus-2 has, in one exec.

        **Why this exists.** Without it the first missing prerequisite surfaces as
        ``RuntimeError: Failed to start tmux session`` from inside Harbor's
        ``TmuxSession`` — which names the symptom, hides the cause, and reveals
        only ONE problem per attempt. That is a bad way to answer "will this work
        once we change the image?", because the answer is a *list*, and on this
        cluster the list has two entries, not one: pool pods lack ``tmux`` **and**
        cannot create ``/logs/agent``. Adding tmux alone would have produced a
        second failed run and a second guess.

        So this is both the pre-run gate and the acceptance test for an image or
        template change: change the image, run the preflight, and every remaining
        gap is named at once.
        """
        reqs: List[AgentEnvRequirement] = []
        if not hasattr(environment, "harbor_verifier_target"):
            reqs.append(AgentEnvRequirement(
                "harbor_environment_seam", False,
                f"{type(environment).__name__} exposes no Harbor environment seam; "
                f"Terminus-2 is a Harbor-native agent and cannot run on a bare "
                f"exec channel",
            ))
        facts = self._probe(environment)
        if facts is None:
            reqs.append(AgentEnvRequirement(
                "environment_reachable", False,
                "the environment did not answer a probe exec",
            ))
            return reqs

        reqs.append(AgentEnvRequirement(
            "bash", facts.get("bash") == "present",
            facts.get("bash", "unknown"),
        ))
        reqs.append(AgentEnvRequirement(
            "tmux", facts.get("tmux") == "present",
            facts.get("tmux_version") if facts.get("tmux") == "present"
            else "absent — Terminus2.setup() will try Harbor's own installer "
                 "(apt/source build) before opening a tmux session; measured "
                 "~4s on a real task image with apt+root. Non-fatal here "
                 "so that attempt gets to run; a read-only image or missing apt "
                 "will fail later, from setup() itself, with a real error.",
            fatal=False,
        ))
        reqs.append(AgentEnvRequirement(
            "logs_agent_dir", facts.get("logs_agent") in ("exists", "created"),
            f"/logs/agent {facts.get('logs_agent', 'unknown')} — Harbor logs the "
            f"tmux pane to EnvironmentPaths.agent_dir (/logs/agent). Normally a "
            f"mount from trial_dir/agent; a pool pod has no such volume and a "
            f"read-only / cannot create one.",
        ))
        reqs.append(AgentEnvRequirement(
            "writable_tmpdir", facts.get("tmpdir") == "writable",
            f"{facts.get('tmpdir', 'unknown')} — tmux needs somewhere for its "
            f"server socket",
        ))
        reqs.append(AgentEnvRequirement(
            "asciinema", facts.get("asciinema") == "present",
            facts.get("asciinema", "unknown") + (
                " — only needed with record_terminal_session=True"
                if not self.record_terminal_session else ""),
            fatal=bool(self.record_terminal_session),
        ))
        return reqs

    def _probe(self, environment: Any) -> Optional[Dict[str, str]]:
        """Run :data:`_PREFLIGHT_SH` and parse its ``key=value`` lines."""
        exec_fn = getattr(environment, "exec", None)
        if exec_fn is None:
            return None
        try:
            result = _run_coroutine(exec_fn(_PREFLIGHT_SH))
        except Exception:
            logger.debug("Terminus-2 preflight probe failed", exc_info=True)
            return None
        out: Dict[str, str] = {}
        for line in (getattr(result, "stdout", "") or "").splitlines():
            key, _, value = line.partition("=")
            if key:
                out[key.strip()] = value.strip()
        return out or None

    # ── AgentInvoker Protocol ────────────────────────────────────────

    def invoke(
        self,
        instruction: str,
        *,
        environment: Any = None,
        metadata: Optional[Mapping[str, Any]] = None,
        session_hint: Optional[str] = None,
        run_context: Any = None,
    ) -> Terminus2Result:
        """Run Terminus-2 against *environment* and reduce Harbor's context.

        Synchronous by Protocol, so the async agent is driven on a private loop —
        the same reason :class:`SyncEnvironmentWrapper` exists.
        """
        meta = dict(metadata or {})
        task_id = str(meta.get("task_id") or session_hint or "task")
        result = Terminus2Result(task_id=task_id, model=self.model)

        # Opt-in Langfuse tracing (config-only; no-op unless AGENTSYSPERF_LANGFUSE=1
        # and creds are set). Gated internally on langfuse_requested() and never
        # raises, so it is safe to call unconditionally — mirrors the litellm loop.
        # Terminus-2 drives litellm.completion under the hood, so the callback this
        # registers traces its calls just the same.
        enable_langfuse()

        # None when unmeasured (run_context is None) — matches every other
        # span call site's "unmeasured callers must still run" rule; track_span
        # itself does not tolerate a None ctx, so the guard has to be here.
        capture = (
            _ActivePhaseCapture(run_context=run_context, task_id=task_id)
            if run_context is not None else None
        )
        if capture is not None:
            _ensure_phase_logger_registered()

        global _ACTIVE
        t0 = time.time()
        try:
            unmet = [r for r in self.preflight(environment) if r.fatal and not r.ok]
            if unmet:
                # Every gap at once, named, instead of Harbor's
                # "Failed to start tmux session" one at a time.
                raise RuntimeError(
                    "environment cannot host Terminus-2:\n  "
                    + "\n  ".join(r.line() for r in unmet)
                )
            harbor_env, trial_paths = self._harbor_target(environment, meta, task_id)
            _ACTIVE = capture
            try:
                context = self._drive(instruction, harbor_env, trial_paths, task_id)
            finally:
                # Closes the trailing "act" tail (or nothing, if no call ever
                # opened one) so no span is left dangling once the agent is done.
                if capture is not None:
                    capture.close_open_span()
                _ACTIVE = None
        except Exception as exc:
            # A failed agent is a failed task, not a failed run: the adapter still
            # scores (the oracle may find the work was already done) and the
            # error travels on the result so the row says what happened.
            logger.warning("Terminus-2 failed on %s: %s", task_id, exc, exc_info=True)
            result.error = f"{type(exc).__name__}: {exc}"
            result.wall_clock_ms = (time.time() - t0) * 1000.0
            return result

        result.wall_clock_ms = (time.time() - t0) * 1000.0
        self._reduce_context(context, result, capture)
        return result

    # ── Internals ────────────────────────────────────────────────────

    def _harbor_target(self, environment: Any, meta: Mapping[str, Any], task_id: str):
        """Get a Harbor ``BaseEnvironment`` for this task, or explain why not.

        Reuses the seam the Verifier already goes through
        (``harbor_verifier_target``) rather than building a second facade: it
        already attaches an ``AgentSandboxEnvironment`` to the *running* pod with
        the task's ``TrialPaths``, which is exactly what an agent needs too. One
        facade means the agent and the scorer see the same container.
        """
        seam = getattr(environment, "harbor_verifier_target", None)
        if seam is None:
            raise RuntimeError(
                f"{type(environment).__name__} cannot host Terminus-2: it exposes "
                f"no Harbor environment seam (harbor_verifier_target). Terminus-2 "
                f"is a Harbor-native agent and needs a Harbor BaseEnvironment, not "
                f"a bare exec channel."
            )
        task_path = meta.get("harbor_task_path")
        trial_dir = meta.get("trial_dir")
        if not task_path or not trial_dir:
            raise RuntimeError(
                "Terminus-2 needs the Harbor task directory and a trial dir "
                "(metadata['harbor_task_path'], metadata['trial_dir']); this task "
                "carries no Harbor handle, so it is not a Harbor-packaged task"
            )
        from harbor.models.task.task import Task

        from agentsysperf.benchmarks import task_env

        target = seam(
            task=task_env.sanitize(Task(Path(task_path))),
            trial_dir=Path(trial_dir),
            session_id=f"{task_id}__terminus2",
            timeout_sec=self.exec_timeout_sec,
            # A command with a timeout above AGENTSYSPERF_EXEC_POLL_ABOVE_S (its tool
            # install's 120 s) waits in the pod, so no request outlives the router's
            # wait for an answer; one with none (its tmux keys and reads) stays one
            # request.
            polled_exec=True,
        )
        return target.environment, target.trial_paths

    def _resolve_api_base(self) -> Optional[str]:
        """The LLM base URL, resolved explicitly rather than left to LiteLLM.

        Harbor hands ``api_base`` straight to ``litellm.completion``, so a ``None``
        would fall through to LiteLLM's own environment precedence. That would
        *probably* pick up a replay proxy — and "probably" is not good enough for
        the switch the ``baseline`` profile's comparability depends on. Resolved
        and logged here so a run can be shown to have replayed.

        ``run_benchmark`` exports the proxy's ``OPENAI_BASE_URL`` /
        ``OPENAI_API_BASE`` before any task starts, which is why reading them at
        invoke time (not construction) is what catches it.
        """
        import os

        if self.api_base:
            return self.api_base
        for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
            value = os.environ.get(var, "").strip()
            if value:
                logger.info("Terminus-2 LLM base from %s: %s", var, value)
                return value
        return None

    def _build_agent(self, trial_paths: Any, task_id: str) -> Any:
        """Construct the real Harbor agent. No subclassing, no patching."""
        from harbor.agents.terminus_2.terminus_2 import Terminus2

        return Terminus2(
            logs_dir=Path(trial_paths.agent_dir),
            model_name=self.model,
            max_turns=self.max_turns,
            parser_name=self.parser_name,
            api_base=self._resolve_api_base(),
            temperature=self.temperature,
            session_id=(f"{task_id}__terminus2" if self.send_session_id else None),
            # See _RECORD_TERMINAL_DEFAULT: the recorder is an artifact and its
            # absence must not fail a measured trial.
            record_terminal_session=self.record_terminal_session,
        )

    def _drive(self, instruction: str, harbor_env: Any, trial_paths: Any,
               task_id: str) -> Any:
        """Run ``setup`` then ``run`` to completion from synchronous code."""
        from harbor.models.agent.context import AgentContext

        agent = self._build_agent(trial_paths, task_id)
        context = AgentContext()

        async def _go() -> None:
            await agent.setup(harbor_env)
            await agent.run(instruction, harbor_env, context)

        _run_coroutine(_go())
        # Kept for the turn count and any parser detail; the agent object is the
        # only place Harbor exposes its trajectory.
        self._last_agent = agent
        return context

    def _reduce_context(
        self, context: Any, result: Terminus2Result,
        capture: Optional[_ActivePhaseCapture] = None,
    ) -> None:
        """Map Harbor's ``AgentContext`` onto our result.

        Prefers the litellm hook's real per-call turns (see
        :class:`_ActivePhaseCapture`) when they exist; falls back to the
        single coarse aggregate — see :class:`Terminus2Turn` for why that
        fallback is one step, not N — when unmeasured or the hook never fired.
        """
        result.total_prompt_tokens = getattr(context, "n_input_tokens", None)
        result.total_completion_tokens = getattr(context, "n_output_tokens", None)
        result.total_cached_tokens = getattr(context, "n_cache_tokens", None)
        result.cost_usd = getattr(context, "cost_usd", None)
        result.agent_metadata = dict(getattr(context, "metadata", None) or {})

        agent = getattr(self, "_last_agent", None)
        steps = list(getattr(agent, "_trajectory_steps", None) or [])
        # Harbor's steps include user/system turns; an agent turn is an assistant
        # step. Counted from the trajectory rather than from our own loop, because
        # the agent owns its turn semantics.
        agent_steps = [s for s in steps if getattr(s, "source", "") == "agent"]
        result.num_turns = len(agent_steps) or None

        if capture is not None and capture.turns:
            result.turns = capture.turns
            return

        if result.total_prompt_tokens is None and result.total_completion_tokens is None:
            # Nothing measurable to trace. No turn rather than a zero-token one.
            return
        result.turns = [Terminus2Turn(
            turn=0,
            prompt_tokens=int(result.total_prompt_tokens or 0),
            completion_tokens=int(result.total_completion_tokens or 0),
            # Harbor's n_cache_tokens is `cached_tokens or 0` per call
            # (harbor/llms/lite_llm.py), so its 0 also means "not reported".
            # Only a positive total is a measurement; 0 stays missing.
            cached_tokens=(int(result.total_cached_tokens)
                           if result.total_cached_tokens else None),
            generation_ms=result.wall_clock_ms,
            llm_start_ns=int((time.time() - result.wall_clock_ms / 1000.0) * 1e9),
        )]


def _run_coroutine(coro: Any) -> Any:
    """Drive *coro* to completion from sync code, inside or outside a loop.

    Same problem and same answer as
    :meth:`agentsysperf.benchmarks.environments.base.SyncEnvironmentWrapper._drive`:
    a running loop cannot be re-entered and blocking it would deadlock the very
    awaitable being waited on, so the coroutine goes to a worker thread.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


__all__ = ["Terminus2AgentInvoker", "Terminus2Result", "Terminus2Turn"]
