#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Phase and sub-phase span helpers shared by every benchmark adapter.

Nothing here knows about a benchmark. What it knows is the *taxonomy* — the
five pipeline phases :mod:`agentsysperf.analyzers.phase_profiler` reports on —
and the two rules that make a phase breakdown trustworthy:

**Only one span per phase carries the phase tag.** ``PhaseProfiler`` sums
``total_duration_us`` over every record tagged with a phase. A nested span
repeating its parent's tag makes that phase count roughly twice and the
breakdown stops summing to 100%. So sub-spans are emitted *untagged*: the
detail rides along in the span id and in the sub-span's own L1/L3 records,
where an analyzer can find it, without touching the rollup. (Untagged spans
are only reclaimed by ``_group_by_phase`` when the id contains ``_llm`` or
``_cmd``, which is why sub-span names must avoid those substrings.)

**Unmeasured callers must still run.** ``run_context`` is None whenever a task
is driven without measurement, so every helper degrades to a no-op instead of
requiring a context.

:func:`env_net_counters` and :func:`env_provision_facts` are here for the same
reason the sub-span sink is: they are plumbing every adapter needs so that a
per-phase measurement can see something only the environment knows.

Span ids are ``{task_id}/{phase}`` and ``{task_id}/{phase}/{step}``, matching
the convention the agent loops already use for their per-turn sub-spans, so all
of a task's spans sort together under the task-level parent.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from agentsysperf.benchmarks.environments.base import (
    SupportsCgroupCpuStats,
    SupportsNetCounters,
    SupportsProvisionFacts,
    SyncEnvironmentWrapper,
)
from agentsysperf.benchmarks.span_sink import SpanSink, SupportsSpanSink
from agentsysperf.runner import RunContext, track_span

logger = logging.getLogger(__name__)


@contextmanager
def phase_span(
    run_context: Optional[RunContext],
    task_id: str,
    phase: str,
    *,
    kind: str,
) -> Iterator[Any]:
    """Open the tagged span for one pipeline *phase* of *task_id*."""
    if run_context is None:
        yield None
        return
    with track_span(
        run_context, f"{task_id}/{phase}", kind=kind, node_id=phase, phase=phase,
    ) as span:
        yield span


#: ``node_id`` of the aggregate span bracketing the agent loop. Deliberately NOT
#: ``act``: the window covers ``reason`` and ``act`` interleaved, and the model
#: wait happens in *this* process rather than in the environment, so a core count
#: or quota fill taken over it is diluted by inference time. Wearing an ``act``
#: label it would sit in the same store as PhaseProfiler's ``act`` (per-turn
#: command time only) and mean something else — the lookalike this codebase keeps
#: refusing. Must stay a member of
#: :data:`agentsysperf.measurements.net.probe.PHASE_NODE_IDS`, which is what makes
#: the container-side layers attach to it; a test pins that the two agree.
AGENT_WINDOW_NODE_ID = "agent"


@contextmanager
def agent_window_span(
    run_context: Optional[RunContext],
    task_id: str,
    *,
    kind: str = "agent_step",
) -> Iterator[Any]:
    """Open the untagged span that brackets the whole agent loop.

    Why it has to exist. ``cgroup_cpu`` and ``net`` read the *environment*, and
    they can only attach to a span whose ``node_id`` they recognise — one exec per
    reading, and ``observe_span`` is not passed the phase tag. The agent loops tag
    their per-turn spans ``reason``/``act``, but attaching per turn is two execs
    per turn on the channel the agent itself is using. So with no span between
    ``admit`` and ``commit``, the container's CPU went unmeasured for the entire
    agent phase: across 383 stored runs every ``cgroup_cpu`` and ``net`` row is
    ``admit`` or ``commit``, and the layer that exists to measure the unit of work
    covered only provisioning and scoring. One span per task costs two readings
    per layer and closes that hole.

    Carries **no** phase tag, on purpose: PhaseProfiler sums per phase and reclaims
    untagged spans only when the id contains ``_llm``/``_cmd``, so this span is
    invisible to it and the 4-phase breakdown is unchanged.
    """
    if run_context is None:
        yield None
        return
    with track_span(
        run_context,
        f"{task_id}/{AGENT_WINDOW_NODE_ID}",
        kind=kind,
        node_id=AGENT_WINDOW_NODE_ID,
    ) as span:
        yield span


def sub_span_factory(
    run_context: RunContext, task_id: str, phase: str
) -> SpanSink:
    """Build the sink that opens untagged sub-spans under *phase*.

    Handed to environments (see :class:`SupportsSpanSink`) and used directly by
    adapters for steps they run themselves.
    """

    def sink(step: str):
        return track_span(
            run_context,
            f"{task_id}/{phase}/{step}",
            kind="governance",
            node_id=f"{phase}_{step}",
        )

    return sink


@contextmanager
def sub_span(
    run_context: Optional[RunContext], task_id: str, phase: str, step: str
) -> Iterator[Any]:
    """Open one untagged sub-span under *phase*, or no-op when unmeasured."""
    if run_context is None:
        yield None
        return
    with sub_span_factory(run_context, task_id, phase)(step) as span:
        yield span


@contextmanager
def env_sub_spans(
    env: Any,
    run_context: Optional[RunContext],
    task_id: str,
    phase: str,
) -> Iterator[None]:
    """Let *env* time its own internal steps for the duration of this block.

    The sink is removed on exit, because the environment outlives the phase:
    work it does later (a mid-run push of extra files, teardown) would
    otherwise be filed under a phase that had already ended, and a second span
    reusing the id would collide with the first.

    A backend that does not implement :class:`SupportsSpanSink` simply yields —
    one coarse phase span and no breakdown. That is a reporting gap; dropping
    the phase span itself would be a measurement error.
    """
    instrument = run_context is not None and isinstance(env, SupportsSpanSink)
    if instrument:
        env.set_span_sink(sub_span_factory(run_context, task_id, phase))
    try:
        yield
    finally:
        if instrument:
            env.set_span_sink(None)


@contextmanager
def env_net_counters(
    env: Any, run_context: Optional[RunContext]
) -> Iterator[None]:
    """Expose *env*'s network counters to the run's probes for this task.

    The other half of the phase picture: ``phase_span`` says how long a phase
    took, and :mod:`agentsysperf.measurements.net` says how many bytes crossed
    the environment's interfaces while it was open. The probe cannot find the
    container by itself, so the adapter — which owns it — binds a reader here
    (see :meth:`RunContext.set_net_source`).

    Bound for the whole task rather than per phase, because a probe reads its
    baseline when a span *opens*: binding inside a phase would arrive after the
    phase's own ``observe_span`` had already run. Unbound on exit, so a later
    task cannot be scored against an environment that has since been torn down.

    A backend that cannot report counters, or an unmeasured run, is a no-op.
    """
    if run_context is None or not isinstance(env, SupportsNetCounters):
        yield
        return
    run_context.set_net_source(SyncEnvironmentWrapper(env).net_counters)
    try:
        yield
    finally:
        run_context.set_net_source(None)


@contextmanager
def env_cgroup_cpu(
    env: Any, run_context: Optional[RunContext]
) -> Iterator[None]:
    """Expose *env*'s own cgroup CPU accounting to the run's probes for this task.

    The third of the per-phase environment readers, and the one that answers a
    question the other two cannot: ``phase_span`` says how long a phase took,
    :mod:`agentsysperf.measurements.net` says what it pulled over the network, and
    :mod:`agentsysperf.measurements.cgroup_cpu` says how much CPU **the task's own
    container** burned — as opposed to ``l1``, which is the driver process, and
    ``l1_system``/``l3_perf``, which are a whole node.

    Bound for the whole task and unbound on exit, for the same reasons as
    :func:`env_net_counters`: a probe reads its baseline when a span *opens*, and a
    later task must not be scored against a torn-down environment.

    A backend that cannot report cgroup stats, or an unmeasured run, is a no-op.
    """
    if run_context is None or not isinstance(env, SupportsCgroupCpuStats):
        yield
        return
    run_context.set_cgroup_source(SyncEnvironmentWrapper(env).cgroup_cpu_stats)
    identity = getattr(env, "pod_identity", None)
    # An environment that says when its pod is up lets the layers that need the pod
    # prepare for it while it provisions (RunContext.env_pod_known).
    pod_hook = getattr(env, "set_pod_hook", None)
    if callable(identity):
        run_context.set_env_identity(identity)
        if callable(pod_hook):
            pod_hook(run_context.env_pod_known)
    try:
        yield
    finally:
        run_context.set_cgroup_source(None)
        run_context.set_env_identity(None)
        if callable(identity) and callable(pod_hook):
            pod_hook(None)


@contextmanager
def env_provision_facts(
    env: Any, run_context: Optional[RunContext], task_id: str
) -> Iterator[None]:
    """Collect *env*'s account of how it was provisioned, once this block ends.

    The third half of the phase picture, and the one a duration alone cannot
    give: ``phase_span`` says the ``admit`` phase took 6.2 s, and this says
    whether that was a warm pool claim, an image pull, or a 300-second deadline
    that expired — the difference between "provisioning is expensive here" and
    "this configuration is broken".

    Collected in a ``finally`` **because the failure rows are the point.** When
    ``start()`` raises, the exception propagates out of ``run_task`` past the
    environment's last reference, and a success-only hook would drop exactly the
    provision a reader needs to see. :meth:`SupportsProvisionFacts.
    provision_facts` is specified to be callable after ``start()`` either
    returned or raised, for this reason.

    Anything the environment raises while describing itself is swallowed: on the
    failure path an exception here would *replace* the real one, turning a
    diagnosable timeout into a confusing telemetry traceback.

    A backend that does not implement the protocol, or an unmeasured run, is a
    no-op — no row, which is the schema's way of saying "not observable here".
    """
    if run_context is None or not isinstance(env, SupportsProvisionFacts):
        yield
        return
    try:
        yield
    finally:
        try:
            run_context.add_provision(task_id, env.provision_facts())
        except Exception:
            logger.warning(
                "environment %s failed to report provisioning facts",
                type(env).__name__, exc_info=True,
            )


__all__ = [
    "env_cgroup_cpu",
    "env_net_counters",
    "env_provision_facts",
    "env_sub_spans",
    "phase_span",
    "sub_span",
    "sub_span_factory",
]
