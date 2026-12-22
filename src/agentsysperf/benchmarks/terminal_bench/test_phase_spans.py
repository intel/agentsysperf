#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Terminal-Bench phase tagging: 4 phases for shell work, 5 with retrieval.

The adapter owns `admit` (env provisioning + setup) and `commit` (oracle); the
agent loop owns `reason`, `act` and `retrieve`. `retrieve` means semantic
retrieval — embeddings / vector index — so a Terminal-Bench agent's
`grep`/`find`/`cat` shell actions are `act`, not retrieval. Tagging them
`retrieve` would make PhaseProfiler recommend HNSW quantization for a file
search, so these tests pin the absence as much as the presence.

Run: pytest src/agentsysperf/benchmarks/terminal_bench/test_phase_spans.py -q
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from agentsysperf.benchmarks.environments.base import NetCounters
from agentsysperf.benchmarks.span_sink import span_step
from agentsysperf.benchmarks.terminal_bench.adapter import (
    OracleVerdict,
    TerminalBenchAdapter,
)
from agentsysperf.measurements.l1_subspan import L1SubSpanMeasurement
from agentsysperf.measurements.net import NetTelemetryMeasurement
from agentsysperf.protocols import TaskResult, TaskSpec
from agentsysperf.runner import RunContext, track_span


class _FakeEnv:
    def start(self):
        pass

    def cleanup(self):
        pass


class _SinkEnv(_FakeEnv):
    """An env that reports its own startup steps, like both real backends do."""

    def __init__(self) -> None:
        self.sink = None
        self.steps: list[str] = []
        self.sink_history: list[bool] = []

    def set_span_sink(self, sink) -> None:
        self.sink = sink
        self.sink_history.append(sink is not None)

    def start(self):
        for step in ("provision", "stage"):
            self.steps.append(step)
            with span_step(self.sink, step):
                pass


class _FakeInvoker:
    """Stands in for the agent loop, emitting its reason/act spans."""

    def __init__(self, turns: int = 2) -> None:
        self._turns = turns

    def invoke(self, instruction, **kw):
        ctx = kw.get("run_context")
        task_id = (kw.get("metadata") or {}).get("task_id", "t")
        if ctx is not None:
            for turn in range(self._turns):
                with track_span(ctx, f"{task_id}/turn_{turn}_llm",
                                kind="inference", node_id=f"llm_{turn}",
                                phase="reason"):
                    pass
                with track_span(ctx, f"{task_id}/turn_{turn}_cmd",
                                kind="execution", node_id=f"cmd_{turn}",
                                phase="act"):
                    pass
        return {"submitted": True, "num_turns": self._turns}


def _adapter(*, oracle_raises: bool = False, env=None) -> TerminalBenchAdapter:
    """An adapter with every environment/oracle touchpoint stubbed."""
    a = TerminalBenchAdapter.__new__(TerminalBenchAdapter)
    a._make_environment = lambda task, *, run_context=None: env or _FakeEnv()
    # Real backends do their provisioning inside start(); a stub that skips it
    # would also skip the sub-spans the backend is responsible for.
    a._start_environment = lambda e: e.start()
    a._run_setup = lambda task, env: None

    def _oracle(task, env):
        if oracle_raises:
            raise RuntimeError("oracle blew up")
        return OracleVerdict(1.0, "reward.txt")

    a._run_oracle = _oracle
    a._teardown_environment = lambda env: None
    a._score = lambda task, raw, *, elapsed_s, measured_s, verdict: TaskResult(
        task_id=task.id, passed=verdict.reward == 1.0, reward=verdict.reward,
    )
    return a


def _run(tmp_path, adapter=None, turns=2, spec=None, measurements=None):
    spec = spec or TaskSpec(id="terminal-bench/demo", instruction="do it", category="t")
    ctx = RunContext(measurements=measurements or [L1SubSpanMeasurement()],
                     output_dir=tmp_path, run_id="phasetest")
    with ctx:
        with track_span(ctx, spec.id, kind="terminal_bench", node_id=spec.id):
            (adapter or _adapter()).run_task(
                spec, agent_invoker=_FakeInvoker(turns), run_context=ctx,
            )
    return ctx


def test_emits_exactly_four_phases(tmp_path):
    ctx = _run(tmp_path)
    phases = {r.payload.get("phase") for r in ctx.records if r.payload.get("phase")}
    assert phases == {"admit", "reason", "act", "commit"}


def test_a_shell_only_trial_never_gets_a_retrieve_phase(tmp_path):
    """A shell-only agent emits no retrieve span.

    `retrieve` is a real phase and IS emitted for semantic / index-backed work
    (see test_retrieval.py and the agent loop), but it must never be invented
    for a task that only ran shell commands — the phase count is a property of
    the workload, not a fixed 5.
    """
    ctx = _run(tmp_path)
    assert not any(r.payload.get("phase") == "retrieve" for r in ctx.records)


def test_a_retrieval_command_produces_a_retrieve_span(tmp_path):
    """End-to-end: a vector-search command lands as phase=retrieve.

    Proves the tag survives the whole path — classifier -> track_span ->
    MeasurementRecord payload — which is what PhaseProfiler and the dashboard
    read.
    """
    from agentsysperf.benchmarks.terminal_bench.retrieval import classify_phase

    class _RetrievingInvoker:
        def invoke(self, instruction, **kw):
            ctx = kw.get("run_context")
            task_id = (kw.get("metadata") or {}).get("task_id", "t")
            commands = [
                "python -c 'import faiss; faiss.read_index(\"docs.faiss\")'",
                "grep -rn 'def main' /app",
            ]
            if ctx is not None:
                for turn, cmd in enumerate(commands):
                    with track_span(ctx, f"{task_id}/turn_{turn}_llm",
                                    kind="inference", node_id=f"llm_{turn}",
                                    phase="reason"):
                        pass
                    _phase = classify_phase(cmd)
                    # Same tagging as the LiteLLM loop: the phase changes,
                    # the kind stays "execution".
                    with track_span(ctx, f"{task_id}/turn_{turn}_cmd",
                                    kind="execution",
                                    node_id=f"cmd_{turn}", phase=_phase):
                        pass
            return {"submitted": True, "num_turns": len(commands)}

    spec = TaskSpec(id="terminal-bench/vec", instruction="search", category="t")
    ctx = RunContext(measurements=[L1SubSpanMeasurement()],
                     run_id="phase_retrieve", output_dir=tmp_path)
    with ctx:
        _adapter().run_task(spec, agent_invoker=_RetrievingInvoker(),
                            run_context=ctx)

    counts = Counter(r.payload.get("phase") for r in ctx.records)
    assert counts["retrieve"] == 1, "the faiss command must be phase=retrieve"
    assert counts["act"] == 1, "the grep must stay phase=act"
    # All five phases present for a workload that genuinely has all five.
    assert {"admit", "retrieve", "reason", "act", "commit"} <= set(counts)


def test_admit_and_commit_are_emitted_once_per_task(tmp_path):
    counts = Counter(r.payload.get("phase") for r in _run(tmp_path, turns=3).records)
    assert counts["admit"] == 1
    assert counts["commit"] == 1
    # ...while the turn phases scale with turns, proving they're distinct spans.
    assert counts["reason"] == 3
    assert counts["act"] == 3


def test_phase_span_ids_nest_under_the_task(tmp_path):
    ids = {r.span_id for r in _run(tmp_path).records}
    assert "terminal-bench/demo/admit" in ids
    assert "terminal-bench/demo/commit" in ids


def test_no_run_context_is_a_noop_not_a_crash(tmp_path):
    """Unmeasured callers must still be able to run tasks."""
    spec = TaskSpec(id="terminal-bench/demo", instruction="do it", category="t")
    result = _adapter().run_task(
        spec, agent_invoker=_FakeInvoker(), run_context=None,
    )
    assert result.passed is True


def test_commit_span_closes_when_the_oracle_raises(tmp_path):
    """A failing oracle must not leak an open span or lose admit."""
    spec = TaskSpec(id="terminal-bench/demo", instruction="do it", category="t")
    ctx = RunContext(measurements=[L1SubSpanMeasurement()],
                     output_dir=tmp_path, run_id="phasetest")
    try:
        with ctx:
            with track_span(ctx, spec.id, kind="terminal_bench", node_id=spec.id):
                _adapter(oracle_raises=True).run_task(
                    spec, agent_invoker=_FakeInvoker(), run_context=ctx,
                )
    except RuntimeError:
        pass
    phases = Counter(r.payload.get("phase") for r in ctx.records)
    assert phases["admit"] == 1, "admit must survive a later failure"


# ─── admit sub-spans ─────────────────────────────────────────────────
#
# `admit` is a multi-second phase whose cost has three very different causes:
# pulling/scheduling a container, pushing task files over the wire, and running
# the task's own setup commands. One coarse span cannot tell them apart, so the
# backend brackets its own steps via the span sink. The tests below pin the two
# properties that make this safe: the sub-spans exist, and they do NOT carry a
# phase tag (a nested `phase="admit"` would double-count the phase and break
# the sums-to-100% contract above).


def _spec_with_setup(*commands):
    class _Raw:
        setup_commands = list(commands)

    return TaskSpec(id="terminal-bench/demo", instruction="do it", category="t",
                    extra={"raw": _Raw()})


def test_backend_startup_steps_get_their_own_sub_spans(tmp_path):
    env = _SinkEnv()
    ids = {r.span_id for r in _run(tmp_path, adapter=_adapter(env=env)).records}
    assert env.steps == ["provision", "stage"], "backend must be asked in order"
    assert "terminal-bench/demo/admit/provision" in ids
    assert "terminal-bench/demo/admit/stage" in ids


def test_sub_spans_are_not_phase_tagged(tmp_path):
    """The load-bearing invariant: detail must not corrupt the rollup."""
    records = _run(tmp_path, adapter=_adapter(env=_SinkEnv())).records
    subs = [r for r in records if "/admit/" in r.span_id]
    assert subs, "no admit sub-spans were emitted"
    assert all(not r.payload.get("phase") for r in subs)
    # ...and the outer admit span is still counted exactly once.
    assert Counter(r.payload.get("phase") for r in records)["admit"] == 1


def test_sub_span_ids_avoid_the_turn_substrings(tmp_path):
    """`_llm`/`_cmd` in a span id makes PhaseProfiler reclaim it as reason/act."""
    for r in _run(tmp_path, adapter=_adapter(env=_SinkEnv())).records:
        if "/admit/" in r.span_id:
            assert "_llm" not in r.span_id and "_cmd" not in r.span_id


def test_the_sink_is_removed_at_the_end_of_every_phase(tmp_path):
    """Later work must not be filed under a phase that already closed.

    Two install/remove pairs, not one: the commit phase installs its own sink so
    that staging the oracle is attributed to verification rather than to setup.
    What matters is that no sink outlives its phase.
    """
    env = _SinkEnv()
    _run(tmp_path, adapter=_adapter(env=env))
    assert env.sink_history == [True, False, True, False]
    assert env.sink is None


def test_setup_gets_a_sub_span_only_when_the_task_declares_commands(tmp_path):
    with_setup = {r.span_id for r in _run(
        tmp_path, spec=_spec_with_setup("apt-get install -y jq")).records}
    assert "terminal-bench/demo/admit/setup" in with_setup
    # A ~0-duration span would feed noise into the phase's IPC averages, so a
    # task with no setup commands must emit no setup span at all.
    without = {r.span_id for r in _run(tmp_path).records}
    assert "terminal-bench/demo/admit/setup" not in without


def test_backend_without_a_span_sink_still_emits_admit(tmp_path):
    """No sub-spans is a reporting gap; a missing admit would be an error."""
    records = _run(tmp_path, adapter=_adapter(env=_FakeEnv())).records
    assert Counter(r.payload.get("phase") for r in records)["admit"] == 1
    assert not any("/admit/" in r.span_id for r in records)


def test_phase_breakdown_still_sums_to_100_with_sub_spans(tmp_path):
    from agentsysperf.analyzers.phase_profiler import PhaseProfiler

    ctx = _run(tmp_path, adapter=_adapter(env=_SinkEnv()),
               spec=_spec_with_setup("echo hi"))
    results = list(PhaseProfiler().analyze(ctx.records))
    bd = results[0].evidence.get("phase_breakdown", {})
    assert set(bd) == {"admit", "reason", "act", "commit"}
    assert abs(sum(v["wall_pct"] for v in bd.values()) - 100.0) < 0.5


# ─── per-phase network counters ──────────────────────────────────────
#
# The bytes half of the same picture: `phase_span` says a phase took 40s, and
# the `net` measurement says whether those 40s were a pip install. The adapter's
# only job is to expose the environment's counters for the task's lifetime; the
# tests below pin that the wiring reaches the probe, that it covers phases and
# not turns, and that a backend which cannot report counters still runs.


class _NetEnv(_FakeEnv):
    """A backend that can report counters, monotonically increasing per read."""

    def __init__(self, *, readable_before_start: bool = True) -> None:
        self._readable = readable_before_start
        self.reads = 0

    def start(self):
        self._readable = True

    async def net_counters(self):
        if not self._readable:
            return None
        self.reads += 1
        return NetCounters(rx_bytes=1_000 * self.reads,
                           tx_bytes=100 * self.reads,
                           interfaces=("eth0",))


def _net_records(tmp_path, **kw):
    ctx = _run(tmp_path, measurements=[NetTelemetryMeasurement()], **kw)
    return {r.span_id: r.payload for r in ctx.records if r.layer == "net"}


def test_each_phase_gets_its_own_network_delta(tmp_path):
    env = _NetEnv()
    records = _net_records(tmp_path, adapter=_adapter(env=env))
    assert set(records) == {
        "terminal-bench/demo/admit",
        "terminal-bench/demo/agent",
        "terminal-bench/demo/commit",
    }
    assert records["terminal-bench/demo/commit"]["rx_bytes"] == 1_000
    assert records["terminal-bench/demo/commit"]["baseline"] == "span_open"


def test_the_turn_spans_are_left_alone(tmp_path):
    """Two execs per turn would inflate `act` by the act of measuring it.

    The agent window is the alternative: it covers the same work for two readings
    per task instead of two per turn, which is why `reads` does not move with
    `turns` below.
    """
    env = _NetEnv()
    records = _net_records(tmp_path, adapter=_adapter(env=env), turns=3)
    assert not any("turn_" in span_id for span_id in records)
    assert env.reads == 6, "two readings each for admit, the agent window, commit"

    env10 = _NetEnv()
    _net_records(tmp_path, adapter=_adapter(env=env10), turns=10)
    assert env10.reads == 6, "cost is per task, not per turn"


def test_an_environment_born_inside_admit_reports_cumulative(tmp_path):
    """The real case: the container does not exist when the phase opens."""
    env = _NetEnv(readable_before_start=False)
    records = _net_records(tmp_path, adapter=_adapter(env=env))
    assert records["terminal-bench/demo/admit"]["baseline"] == "environment_start"
    assert records["terminal-bench/demo/commit"]["baseline"] == "span_open"


def test_a_backend_without_counters_emits_nothing_and_still_runs(tmp_path):
    """_FakeEnv has no net_counters(); the run must be unaffected.

    L1 rides along so the phase spans still produce records — the point is that
    the net layer contributes nothing, not that the run goes dark.
    """
    ctx = _run(tmp_path, adapter=_adapter(env=_FakeEnv()),
               measurements=[NetTelemetryMeasurement(), L1SubSpanMeasurement()])
    assert [r for r in ctx.records if r.layer == "net"] == []
    assert {r.payload.get("phase") for r in ctx.records if r.payload.get("phase")} == {
        "admit", "reason", "act", "commit",
    }


def test_the_source_is_unbound_when_the_task_ends(tmp_path):
    """A later task must not be scored against a torn-down environment."""
    spec = TaskSpec(id="terminal-bench/demo", instruction="do it", category="t")
    ctx = RunContext(measurements=[NetTelemetryMeasurement()],
                     output_dir=tmp_path, run_id="phasetest")
    with ctx:
        _adapter(env=_NetEnv()).run_task(
            spec, agent_invoker=_FakeInvoker(), run_context=ctx,
        )
        assert ctx.net_source() is None


# ─── the agent window ───────────────────────────────────────────────
#
# `cgroup_cpu` and `net` read the environment and attach by `node_id`, so the
# per-turn spans (tagged `reason`/`act`, node_id `llm_0`/`cmd_0`) are invisible to
# them — deliberately: two execs per turn would inflate the thing being measured.
# The consequence went unnoticed for 383 runs: with no span between `admit` and
# `commit`, the container's CPU was measured while the pod was being built and
# while it was being scored, and never while the agent used it. The `agent` window
# is one span per task that closes that hole. These tests pin both halves — that it
# is there, and that it did not become a fifth phase.


class _CgroupEnv(_FakeEnv):
    """A backend that can report its own cgroup CPU, rising per read."""

    def __init__(self) -> None:
        self.reads = 0

    async def cgroup_cpu_stats(self):
        from agentsysperf.benchmarks.environments.base import CgroupCpuStats

        self.reads += 1
        return CgroupCpuStats(
            usage_usec=1_000_000 * self.reads,
            nr_periods=10 * self.reads,
            nr_throttled=self.reads,
            quota_usec=100_000,
            period_usec=100_000,
            cpus_effective="97-104,289-296",
            fields_present=("usage_usec", "nr_periods", "nr_throttled"),
            host="worker1",
        )


def test_the_agent_window_brackets_the_invoke(tmp_path):
    ids = {r.span_id for r in _run(tmp_path).records}
    assert "terminal-bench/demo/agent" in ids


def test_the_agent_window_is_not_a_fifth_phase(tmp_path):
    """An `act`-tagged wrapper would double-count act and break sums-to-100."""
    agent = [r for r in _run(tmp_path).records
             if r.span_id == "terminal-bench/demo/agent"]
    assert agent, "no agent window record"
    assert all(not r.payload.get("phase") for r in agent)


def test_the_container_cpu_of_the_agent_phase_is_measured(tmp_path):
    """The deliverable: a cgroup row for the window the agent actually ran in."""
    from agentsysperf.measurements.cgroup_cpu import CgroupCpuMeasurement

    env = _CgroupEnv()
    ctx = _run(tmp_path, adapter=_adapter(env=env), turns=3,
               measurements=[CgroupCpuMeasurement()])
    rows = {r.span_id: r.payload for r in ctx.records if r.layer == "cgroup_cpu"}

    assert set(rows) == {
        "terminal-bench/demo/admit",
        "terminal-bench/demo/agent",
        "terminal-bench/demo/commit",
    }
    agent = rows["terminal-bench/demo/agent"]
    assert agent["cpu_seconds"] > 0
    assert agent["baseline"] == "span_open"
    assert agent["quota_cores"] == 1.0
    assert env.reads == 6, "two readings per window, not per turn"


def test_the_windows_account_for_the_container_with_any_gap_named(tmp_path):
    """The three windows plus the gaps between them equal the counter's own travel.

    This is the claim a "container CPU per task" figure rests on, and before the
    agent window it was false by the whole agent phase — invisibly so, because
    summing three deltas cannot reveal a fourth window nobody opened. Note the
    assertion is not "the gaps are zero": a live run spends real CPU between spans
    (this layer's own exec, for one), and the point of publishing the absolutes is
    that whatever falls outside is *quantified* rather than assumed away.
    """
    from agentsysperf.measurements.cgroup_cpu import CgroupCpuMeasurement

    ctx = _run(tmp_path, adapter=_adapter(env=_CgroupEnv()),
               measurements=[CgroupCpuMeasurement()])
    rows = {r.span_id: r.payload for r in ctx.records if r.layer == "cgroup_cpu"}
    order = ["terminal-bench/demo/admit", "terminal-bench/demo/agent",
             "terminal-bench/demo/commit"]

    gaps = [rows[later]["usage_usec_at_open"] - rows[earlier]["usage_usec_at_close"]
            for earlier, later in zip(order, order[1:])]
    assert all(gap >= 0 for gap in gaps), "a cgroup's counters cannot go backwards"

    travelled = (rows[order[-1]]["usage_usec_at_close"]
                 - rows[order[0]]["usage_usec_at_close"])
    measured = sum(rows[s]["usage_usec"] for s in order[1:])
    assert measured + sum(gaps) == travelled


def test_the_agent_window_closes_when_the_agent_raises(tmp_path):
    """A failed task must not leak the span or lose the windows around it."""
    class _Boom:
        def invoke(self, instruction, **kw):
            raise RuntimeError("agent blew up")

    spec = TaskSpec(id="terminal-bench/demo", instruction="do it", category="t")
    ctx = RunContext(measurements=[L1SubSpanMeasurement()],
                     output_dir=tmp_path, run_id="phasetest")
    with ctx:
        with track_span(ctx, spec.id, kind="terminal_bench", node_id=spec.id):
            result = _adapter().run_task(
                spec, agent_invoker=_Boom(), run_context=ctx,
            )
    assert result.passed is False
    ids = {r.span_id for r in ctx.records}
    assert "terminal-bench/demo/agent" in ids, "the window must still be recorded"
    assert "terminal-bench/demo/admit" in ids


def test_phase_breakdown_omits_retrieve_and_sums_to_100(tmp_path):
    """End-to-end: what PhaseProfiler reports for a Terminal-Bench run."""
    from agentsysperf.analyzers.phase_profiler import PhaseProfiler

    results = list(PhaseProfiler().analyze(_run(tmp_path).records))
    assert results, "PhaseProfiler emitted no verdict"
    bd = results[0].evidence.get("phase_breakdown", {})
    assert "retrieve" not in bd
    assert set(bd) == {"admit", "reason", "act", "commit"}
    assert abs(sum(v["wall_pct"] for v in bd.values()) - 100.0) < 0.5


class _AgentSinkEnv(_SinkEnv):
    """A backend that asks for a sink over the agent window too."""

    agent_sub_spans = True


class _WakingInvoker(_FakeInvoker):
    """An agent whose command finds the environment parked and wakes it."""

    def __init__(self, env) -> None:
        super().__init__(turns=1)
        self.env = env

    def invoke(self, instruction, **kw):
        with span_step(self.env.sink, "wake_1"):
            pass
        return super().invoke(instruction, **kw)


def test_only_a_backend_that_asks_gets_a_sink_over_the_agent_window(tmp_path):
    env = _AgentSinkEnv()
    spec = TaskSpec(id="terminal-bench/demo", instruction="do it", category="t")
    ctx = RunContext(measurements=[L1SubSpanMeasurement()], output_dir=tmp_path, run_id="phasetest")
    with ctx:
        with track_span(ctx, spec.id, kind="terminal_bench", node_id=spec.id):
            _adapter(env=env).run_task(spec, agent_invoker=_WakingInvoker(env), run_context=ctx)
    assert env.sink_history == [True, False, True, False, True, False]
    assert env.sink is None
    wake = [r for r in ctx.records if r.span_id == "terminal-bench/demo/agent/wake_1"]
    assert wake and all(not r.payload.get("phase") for r in wake)
