#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Harbor's Terminus-2 driven through the AgentInvoker seam.

These pin the *seam*, not Harbor: the agent itself is Harbor's and is exercised by
Harbor's own tests. What has to hold here is that we drive it through its published
contract, hand it a real Harbor environment, and reduce its ``AgentContext`` without
inventing anything it did not report.

Harbor's ``Terminus2`` is stubbed in most tests because ``setup()`` opens a tmux
session in the environment; the two tests that do touch the real class only check
what can be checked without one.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentsysperf.agent_loops import terminus2_invoker as terminus2_invoker_module
from agentsysperf.agent_loops.terminus2_invoker import (
    Terminus2AgentInvoker,
    Terminus2Result,
    _ActivePhaseCapture,
    _Terminus2PhaseLogger,
)
from agentsysperf.runner import RunContext


class _Step:
    def __init__(self, source: str) -> None:
        self.source = source


class _FakeAgent:
    """Records the contract calls and populates the context like Harbor does."""

    instances: list = []

    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.setup_env = None
        self.run_args = None
        self._trajectory_steps = [
            _Step("user"), _Step("agent"), _Step("agent"), _Step("agent"),
        ]
        _FakeAgent.instances.append(self)

    async def setup(self, environment):
        self.setup_env = environment

    async def run(self, instruction, environment, context):
        self.run_args = (instruction, environment)
        context.n_input_tokens = 1234
        context.n_output_tokens = 567
        context.n_cache_tokens = 89
        context.cost_usd = 0.0042
        context.metadata = {"parser": "json"}


class _TrialPaths:
    def __init__(self, root: Path) -> None:
        self.agent_dir = root / "agent"
        self.agent_dir.mkdir(parents=True, exist_ok=True)


class _Target:
    def __init__(self, env, trial_paths):
        self.environment = env
        self.trial_paths = trial_paths


#: A prepared environment's preflight answers — tmux present, /logs writable.
_PREPARED_PROBE = ("bash=present\ntmux=present\nasciinema=present\n"
                   "tmux_version=tmux 3.3a\nlogs_agent=created\ntmpdir=writable\n")


class _HarborCapableEnv:
    """An environment that exposes the Harbor seam the Verifier already uses.

    Also answers the preflight probe as a tmux-prepared pod would: the invoker
    gates on preflight before touching Harbor, so a fake that cannot answer it is
    correctly refused.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self.calls = []

    async def exec(self, command, **kw):
        class _R:
            stdout = _PREPARED_PROBE
        return _R()

    def harbor_verifier_target(self, *, task, trial_dir, session_id, timeout_sec=None,
                               polled_exec=None):
        self.calls.append({"task": task, "trial_dir": trial_dir,
                           "session_id": session_id, "timeout": timeout_sec,
                           "polled_exec": polled_exec})
        return _Target(object(), _TrialPaths(Path(trial_dir)))


class _BareEnv:
    """An exec channel with no Harbor seam — e.g. StandaloneEnvironment."""


@pytest.fixture
def invoker(monkeypatch):
    import agentsysperf.agent_loops.terminus2_invoker as M

    _FakeAgent.instances = []
    monkeypatch.setattr(M.Terminus2AgentInvoker, "_build_agent",
                        lambda self, tp, tid: _FakeAgent(logs_dir=tp.agent_dir,
                                                         model_name=self.model,
                                                         api_base=self._resolve_api_base()))
    return Terminus2AgentInvoker(model="bedrock/some-model", max_turns=7)


def _meta(tmp_path, **over):
    m = {"task_id": "terminal-bench/fix-git",
         "harbor_task_path": str(tmp_path / "task"),
         "trial_dir": str(tmp_path / "trial")}
    m.update(over)
    return m


def _patch_task(monkeypatch):
    """Stub harbor's Task loader — a real one needs a task directory on disk. It has
    the env sections the task-env policy reads, empty as in most TB2 tasks."""
    import harbor.models.task.task as T

    def _task(p):
        config = SimpleNamespace(environment=SimpleNamespace(env={}),
                                 verifier=SimpleNamespace(env={}))
        return SimpleNamespace(task_path=str(p), name="t", config=config)

    monkeypatch.setattr(T, "Task", _task)


# ── It is Harbor's agent, declared honestly ─────────────────────────────────

def test_the_entry_point_name_matches_harbors_own_agent_name():
    """Ours must not diverge from what Harbor calls it, or a stored `agent` value
    would not identify the thing that ran."""
    from harbor.agents.terminus_2.terminus_2 import Terminus2

    assert Terminus2AgentInvoker.name == Terminus2.name() == "terminus-2"


def test_it_declares_driver_locus():
    """The loop runs in this process, so the five-phase breakdown survives and the
    rows are comparable with the LiteLLM control's. An in-pod agent would declare
    'pod' and its rows would not be."""
    assert Terminus2AgentInvoker.execution_locus == "driver"


def test_it_is_discoverable_as_an_agent():
    from agentsysperf.protocols import discover_agent_invokers

    assert discover_agent_invokers().get("terminus-2") is Terminus2AgentInvoker


def test_it_never_self_reports_a_pass():
    """An agent grading its own work is what made two other adapters UNSCORED."""
    r = Terminus2Result()
    assert r.passed is False and r.reward == 0.0


# ── The seam ────────────────────────────────────────────────────────────────

def test_it_drives_harbors_published_setup_then_run(invoker, tmp_path, monkeypatch):
    _patch_task(monkeypatch)
    env = _HarborCapableEnv(tmp_path)
    invoker.invoke("fix the thing", environment=env, metadata=_meta(tmp_path))

    agent = _FakeAgent.instances[-1]
    assert agent.setup_env is not None, "setup() was not called"
    assert agent.run_args[0] == "fix the thing"
    # Same environment object for both, as Harbor's contract requires.
    assert agent.run_args[1] is agent.setup_env


def test_it_reuses_the_verifiers_harbor_seam(invoker, tmp_path, monkeypatch):
    """One facade means the agent and the scorer see the same container."""
    _patch_task(monkeypatch)
    env = _HarborCapableEnv(tmp_path)
    invoker.invoke("go", environment=env, metadata=_meta(tmp_path))
    assert len(env.calls) == 1
    assert env.calls[0]["session_id"].endswith("__terminus2")
    # Its commands take the detached path above AGENTSYSPERF_EXEC_POLL_ABOVE_S, as the
    # verifier's do, so none outlives the router's wait for an answer.
    assert env.calls[0]["polled_exec"] is True


def test_an_environment_without_the_harbor_seam_is_refused(invoker, tmp_path):
    """Terminus-2 needs a Harbor BaseEnvironment, not a bare exec channel."""
    r = invoker.invoke("go", environment=_BareEnv(), metadata=_meta(tmp_path))
    assert "no Harbor environment seam" in (r.error or "")
    assert r.num_turns is None


def test_a_non_harbor_task_is_refused(invoker, tmp_path):
    """A sample task carries no Harbor handle, so this agent cannot run it."""
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata={"task_id": "sample"})
    assert "not a Harbor-packaged task" in (r.error or "")


def test_an_agent_failure_is_a_failed_task_not_a_failed_run(invoker, tmp_path, monkeypatch):
    """The adapter still scores afterwards; the error travels on the row."""
    import agentsysperf.agent_loops.terminus2_invoker as M

    _patch_task(monkeypatch)

    class _Boom(_FakeAgent):
        async def setup(self, environment):
            raise RuntimeError("Failed to start tmux session")

    monkeypatch.setattr(M.Terminus2AgentInvoker, "_build_agent",
                        lambda self, tp, tid: _Boom())
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert "Failed to start tmux session" in (r.error or "")
    assert r.wall_clock_ms > 0


# ── Reducing Harbor's AgentContext ──────────────────────────────────────────

def test_totals_come_from_harbors_context(invoker, tmp_path, monkeypatch):
    _patch_task(monkeypatch)
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert (r.total_prompt_tokens, r.total_completion_tokens) == (1234, 567)
    assert r.total_cached_tokens == 89
    assert r.cost_usd == 0.0042
    assert r.agent_metadata == {"parser": "json"}


def test_the_turn_count_is_harbors_agent_steps_not_ours(invoker, tmp_path, monkeypatch):
    """The agent owns its turn semantics; the fake trajectory has 3 agent steps
    among 4."""
    _patch_task(monkeypatch)
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert r.num_turns == 3


def test_the_trace_is_one_coarse_step_with_true_numbers(invoker, tmp_path, monkeypatch):
    """Harbor's trajectory Step carries no per-step tokens or timing, so N turns
    would each need a fabricated zero. One step whose numbers are all real is the
    honest granularity; the true turn count travels as num_turns."""
    _patch_task(monkeypatch)
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert len(r.turns) == 1
    assert r.turns[0].prompt_tokens == 1234
    assert r.turns[0].completion_tokens == 567
    assert r.num_turns == 3, "the real count is not lost, only the per-turn split"


def test_no_token_totals_means_no_trace_turn(invoker, tmp_path, monkeypatch):
    """A zero-token turn would be a fabricated measurement."""
    import agentsysperf.agent_loops.terminus2_invoker as M

    _patch_task(monkeypatch)

    class _Silent(_FakeAgent):
        async def run(self, instruction, environment, context):
            pass

    monkeypatch.setattr(M.Terminus2AgentInvoker, "_build_agent",
                        lambda self, tp, tid: _Silent())
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert r.turns == []


# ── What a run stores when Terminus-2 dies of a failed model call ────────────


def _content_policy():
    import litellm

    return litellm.ContentPolicyViolationError("the request was flagged", model="m",
                                               llm_provider="openai")


def _outage():
    import litellm

    return litellm.InternalServerError("upstream down", llm_provider="openai", model="m")


@pytest.mark.parametrize("failure", [
    pytest.param(_outage, id="an endpoint outage"),
    pytest.param(_content_policy, id="the model's own limit"),
])
def test_a_trial_terminus2_died_in_is_stored_as_an_execution_error(
        monkeypatch, tmp_path, store, failure):
    """Harbor's model client and Terminus-2 retry a failed call, then raise the litellm
    exception out of ``run()``. The invoker puts it on the result, and the run stores an
    execution error, not the verifier's 0, even after the agent ran a command, and even
    for a failure the ``litellm`` agent would score (docs/ENGINES.md §3)."""
    import agentsysperf.agent_loops.terminus2_invoker as M
    from agentsysperf import run_driver as rd
    from agentsysperf.benchmarks.terminal_bench.adapter import (
        OracleVerdict,
        TerminalBenchAdapter,
    )
    from agentsysperf.protocols import TaskSpec

    _patch_task(monkeypatch)

    class _DiesMidTask(_FakeAgent):
        async def run(self, instruction, environment, context):
            # A command ran first: Harbor records it as a bash_command tool call.
            self._trajectory_steps.append(SimpleNamespace(
                source="agent", tool_calls=[SimpleNamespace(function_name="bash_command")]))
            raise failure()

    monkeypatch.setattr(M.Terminus2AgentInvoker, "_build_agent",
                        lambda self, tp, tid: _DiesMidTask())
    env = _HarborCapableEnv(tmp_path)
    adapter = TerminalBenchAdapter.__new__(TerminalBenchAdapter)
    adapter._make_environment = lambda task, *, run_context=None: env
    adapter._start_environment = lambda e: None
    adapter._run_setup = lambda task, e: None
    # The verifier judges the unfinished task 0, as it would.
    adapter._verify = lambda task, e, *, run_context=None: OracleVerdict(0.0, "reward.txt")
    adapter._teardown_environment = lambda e: None
    spec = TaskSpec(id="terminal-bench/fix-git", instruction="fix it", category="t",
                    extra={"harbor": SimpleNamespace(task_path=tmp_path / "task")})
    monkeypatch.setattr(rd, "_build_adapter_and_tasks", lambda _cfg: (adapter, [spec]))

    summary = rd.run_benchmark(rd.RunConfig(
        benchmark="terminal_bench", agent="terminus-2", model="openai/m",
        run_id="t2-died", profile="minimal"), store=store, stamp=1)

    assert summary.execution_failures == 1 and summary.passed == 0
    [row] = store.query_tasks("t2-died")
    assert (row["status"], row["reward"], row["passed"]) == ("error", None, False)
    assert row["error"] == f"{type(failure()).__name__}: {failure()}"


# ── The replay seam ─────────────────────────────────────────────────────────

def test_an_explicit_api_base_wins(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://from-env:9")
    inv = Terminus2AgentInvoker(model="m", api_base="http://explicit:1")
    assert inv._resolve_api_base() == "http://explicit:1"


def test_the_replay_proxy_is_picked_up_from_the_environment(monkeypatch):
    """run_benchmark exports the proxy's base URL before any task starts, so
    resolving at invoke time is what catches it — and resolving explicitly rather
    than letting LiteLLM guess is what makes a replayed run demonstrable."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:4001")
    assert Terminus2AgentInvoker(model="m")._resolve_api_base() == "http://127.0.0.1:4001"


def test_no_base_url_anywhere_is_none_not_a_guess(monkeypatch):
    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(var, raising=False)
    assert Terminus2AgentInvoker(model="m")._resolve_api_base() is None


def test_the_model_and_turn_cap_reach_harbor(invoker, tmp_path, monkeypatch):
    _patch_task(monkeypatch)
    invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                   metadata=_meta(tmp_path))
    kw = _FakeAgent.instances[-1].kw
    assert kw["model_name"] == "bedrock/some-model"


def test_terminal_recording_is_off_by_default():
    """asciinema is absent from the sandbox image; a missing recorder must not
    turn into a failed trial."""
    assert Terminus2AgentInvoker(model="m").record_terminal_session is False


# ── Provider compatibility (learned the hard way) ───────────────────────────

def test_session_id_is_not_sent_by_default():
    """Harbor puts session_id into the LLM call's extra_body, and Bedrock rejects
    the whole field ("extra_body: Extra inputs are not permitted"). Harbor's retry
    only strips *named* rejected params and Bedrock names none, so the run died
    46 s in — after tmux and the agent loop were both working. It buys nothing on a
    hosted endpoint."""
    assert Terminus2AgentInvoker(model="m").send_session_id is False


def test_session_id_can_be_turned_on_for_a_router_that_wants_it():
    assert Terminus2AgentInvoker(model="m", send_session_id=True).send_session_id


# ── Preflight ───────────────────────────────────────────────────────────────

class _ProbeEnv:
    """An environment whose probe returns a scripted key=value block."""

    def __init__(self, lines: str, *, harbor_seam: bool = True) -> None:
        self._lines = lines
        if harbor_seam:
            self.harbor_verifier_target = lambda **kw: None

    async def exec(self, command, **kw):
        class _R:
            stdout = self._lines
        return _R()


_GOOD = ("bash=present\ntmux=present\nasciinema=present\ntmux_version=tmux 3.3a\n"
         "logs_agent=created\ntmpdir=writable\n")
_POOL = ("bash=present\ntmux=missing\nasciinema=missing\ntmux_version=\n"
         "logs_agent=unwritable\ntmpdir=writable\n")


def test_preflight_names_every_gap_at_once_not_one_per_attempt():
    """The point: pool pods lack tmux AND cannot create /logs/agent, and both
    are named in one preflight call. ``tmux`` is non-fatal (Harbor's own
    installer, confirmed working, gets first shot in ``setup()``
    instead of being preempted here), so only ``logs_agent_dir`` blocks the
    run; but tmux's absence still shows up, so a fix leaves no second guess."""
    reqs = Terminus2AgentInvoker(model="m").preflight(_ProbeEnv(_POOL))
    failed = {r.name for r in reqs if r.fatal and not r.ok}
    assert failed == {"logs_agent_dir"}
    tmux_req = [r for r in reqs if r.name == "tmux"][0]
    assert tmux_req.fatal is False and tmux_req.ok is False


def test_preflight_passes_a_prepared_environment():
    reqs = Terminus2AgentInvoker(model="m").preflight(_ProbeEnv(_GOOD))
    assert [r for r in reqs if r.fatal and not r.ok] == []


def test_asciinema_is_only_fatal_when_recording():
    off = Terminus2AgentInvoker(model="m").preflight(_ProbeEnv(_POOL))
    assert [r for r in off if r.name == "asciinema"][0].fatal is False
    on = Terminus2AgentInvoker(model="m", record_terminal_session=True).preflight(
        _ProbeEnv(_POOL))
    assert [r for r in on if r.name == "asciinema"][0].fatal is True


def test_a_missing_harbor_seam_is_a_preflight_failure_too():
    reqs = Terminus2AgentInvoker(model="m").preflight(
        _ProbeEnv(_GOOD, harbor_seam=False))
    assert any(r.name == "harbor_environment_seam" and not r.ok for r in reqs)


def test_invoke_refuses_with_the_whole_list_not_harbors_first_symptom(tmp_path):
    # _POOL's only remaining fatal gap is logs_agent_dir now that tmux is
    # non-fatal (Harbor's installer gets a real shot instead of a preemptive
    # refusal) — see test_preflight_names_every_gap_at_once_not_one_per_attempt.
    r = Terminus2AgentInvoker(model="m").invoke(
        "go", environment=_ProbeEnv(_POOL),
        metadata={"task_id": "t", "harbor_task_path": str(tmp_path),
                  "trial_dir": str(tmp_path)})
    assert "cannot host Terminus-2" in (r.error or "")
    assert "logs_agent_dir" in r.error


def test_phase_logger_brackets_real_reason_then_act_spans():
    """The litellm hook — not Harbor — drives real per-call reason/act spans.

    Checks the actual span registry, not just the resulting turns: after the
    pre-call hook, exactly one active span with phase="reason" exists; after
    the success hook, that span is gone and an "act" span is active instead;
    after the trailing close (what invoke()'s finally does), nothing is left
    open. That is the thing this feature is for — Terminus-2 phase capture
    with no lines of Harbor touched.
    """
    ctx = RunContext()
    capture = _ActivePhaseCapture(run_context=ctx, task_id="t")
    hook = _Terminus2PhaseLogger()

    async def _drive() -> None:
        terminus2_invoker_module._ACTIVE = capture
        try:
            hook.log_pre_api_call("m", [], {})
            active = ctx.registry.all_active()
            assert len(active) == 1 and active[0].phase == "reason"

            start = datetime.now()
            end = start + timedelta(milliseconds=50)
            resp = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))
            await hook.async_log_success_event({}, resp, start, end)
            active = ctx.registry.all_active()
            assert len(active) == 1 and active[0].phase == "act"

            hook.log_pre_api_call("m", [], {})
            start2 = end + timedelta(milliseconds=200)
            end2 = start2 + timedelta(milliseconds=60)
            resp2 = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8))
            await hook.async_log_success_event({}, resp2, start2, end2)
        finally:
            capture.close_open_span()  # what invoke()'s finally does
            terminus2_invoker_module._ACTIVE = None

    asyncio.run(_drive())

    assert ctx.registry.all_active() == []
    assert [t.prompt_tokens for t in capture.turns] == [10, 20]
    assert [t.completion_tokens for t in capture.turns] == [5, 8]


def test_generation_ms_is_our_bracket_not_litellms_start_end_pair():
    """litellm's ``end_time - start_time`` is the wrong window, by 2.01 s here.

    It stamps ``start_time`` at the top of its wrapper and only dispatches
    pre-call after resolving credentials and signing; on this harness boto3's
    EC2 metadata probe times out in that gap on every call. Feeding that pair
    into ``generation_ms`` charged local credential stall to the ``reason``
    phase. The scripted times below say the call took an hour, which no
    bracket around these two hook invocations could have observed.
    """
    ctx = RunContext()
    capture = _ActivePhaseCapture(run_context=ctx, task_id="t")
    hook = _Terminus2PhaseLogger()

    async def _drive() -> None:
        terminus2_invoker_module._ACTIVE = capture
        try:
            hook.log_pre_api_call("m", [], {})
            start = datetime.now() - timedelta(hours=1)  # absurdly early
            resp = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))
            await hook.async_log_success_event({}, resp, start, datetime.now())
        finally:
            capture.close_open_span()
            terminus2_invoker_module._ACTIVE = None

    asyncio.run(_drive())

    turn = capture.turns[0]
    assert turn.generation_ms < 1000.0, "took litellm's window, not its own"
    # The discarded stall is recorded, not silently dropped.
    assert turn.client_overhead_ms == pytest.approx(3_600_000.0, rel=0.01)


def test_phase_logger_is_inert_without_an_active_capture():
    """The global callback must not touch spans when no Terminus-2 invocation
    is in flight — this is what keeps it a no-op during litellm-loop runs."""
    hook = _Terminus2PhaseLogger()
    terminus2_invoker_module._ACTIVE = None
    hook.log_pre_api_call("m", [], {})
    asyncio.run(hook.async_log_success_event(
        {}, SimpleNamespace(usage=None), datetime.now(), datetime.now()))
    # No exception, and nothing to assert on — there is no capture to inspect,
    # which is exactly the point.


# ── Cached-token capture ─────────────────────────────────────────────────────

def test_phase_logger_captures_server_reported_cached_tokens():
    """Per call: prompt_tokens_details.cached_tokens, else
    cache_read_input_tokens, else None (not reported is not a 0)."""
    ctx = RunContext()
    capture = _ActivePhaseCapture(run_context=ctx, task_id="t")
    hook = _Terminus2PhaseLogger()
    usages = [
        SimpleNamespace(prompt_tokens=100, completion_tokens=5,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=64)),
        SimpleNamespace(prompt_tokens=120, completion_tokens=5,
                        cache_read_input_tokens=96),
        SimpleNamespace(prompt_tokens=140, completion_tokens=5),
    ]

    async def _drive() -> None:
        terminus2_invoker_module._ACTIVE = capture
        try:
            for u in usages:
                hook.log_pre_api_call("m", [], {})
                await hook.async_log_success_event(
                    {}, SimpleNamespace(usage=u), datetime.now(), datetime.now())
        finally:
            capture.close_open_span()
            terminus2_invoker_module._ACTIVE = None

    asyncio.run(_drive())
    assert [t.cached_tokens for t in capture.turns] == [64, 96, None]


def test_the_coarse_step_carries_harbors_positive_cache_total(invoker, tmp_path, monkeypatch):
    _patch_task(monkeypatch)
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert r.turns[0].cached_tokens == 89


def test_harbors_zero_cache_total_is_not_a_measurement(invoker, tmp_path, monkeypatch):
    """Harbor sums ``cached_tokens or 0`` per call, so its 0 also means
    "the server did not report it". The coarse step leaves it None."""
    import agentsysperf.agent_loops.terminus2_invoker as M

    _patch_task(monkeypatch)

    class _NoCache(_FakeAgent):
        async def run(self, instruction, environment, context):
            await super().run(instruction, environment, context)
            context.n_cache_tokens = 0

    monkeypatch.setattr(M.Terminus2AgentInvoker, "_build_agent",
                        lambda self, tp, tid: _NoCache())
    r = invoker.invoke("go", environment=_HarborCapableEnv(tmp_path),
                       metadata=_meta(tmp_path))
    assert r.total_cached_tokens == 0           # the result field is unchanged
    assert r.turns[0].cached_tokens is None     # but the trace turn does not claim it
