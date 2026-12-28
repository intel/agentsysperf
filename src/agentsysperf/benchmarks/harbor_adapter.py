#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
Adapter for Harbor-packaged benchmarks.

This is the **reference implementation** of :class:`BenchmarkAdapter`. It drives
any Harbor task directory through any agent that satisfies the
:class:`AgentInvoker` Protocol, and it is what external developers should read
alongside ``docs/PLUGIN_DEVELOPMENT.md`` when adding a benchmark.

What it couples to is the **Harbor task format**, not any one benchmark: a
directory with an ``environment/``, a ``tests/`` and a ``task.toml``. Supply
comes from :mod:`agentsysperf.benchmarks.harbor_dataset` (registry routing,
download, screened admission), the task shape from
:mod:`agentsysperf.benchmarks.harbor_task`, and scoring from
:mod:`agentsysperf.benchmarks.harbor_scoring` (``tests/test.sh`` +
``/logs/verifier/reward.{json,txt}``). A benchmark packaged for Harbor —
Terminal-Bench today, SWE-bench or tau3 next — subclasses this to supply its
default dataset and its ``name``; it does not reimplement any of the above.

Decoupling note: this adapter imports ONLY from :mod:`agentsysperf.protocols`,
the shared benchmark layer, and :mod:`agentsysperf.runner`. No external
agent-runtime imports. A different ``AgentInvoker`` (e.g. a LiteLLM CustomLLM-backed invoker)
plugs into the same adapter without code changes.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from agentsysperf.benchmarks.harbor_scoring import (
    UNSCORED,
    OracleVerdict,
    run_harbor_oracle,
    run_inline_oracle,
)
from agentsysperf.benchmarks.phase_spans import (
    AGENT_WINDOW_NODE_ID,
    agent_window_span,
    env_cgroup_cpu,
    env_net_counters,
    env_provision_facts,
    env_sub_spans,
    phase_span,
    sub_span,
)
from agentsysperf.protocols import (
    AgentInvoker,
    TaskResult,
    TaskSpec,
)
from agentsysperf.runner import RunContext
# Runtime import, not TYPE_CHECKING: `from __future__ import annotations` makes the
# hint on __init__'s resource_budget lazy, but _pin_environment CONSTRUCTS a
# ResourceBudget at runtime (see below), so the name must really be bound.
from agentsysperf.streams.resources import ResourceBudget

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _invoke_accepts_for(cls: type, name: str) -> bool:
    import inspect

    try:
        params = inspect.signature(cls.invoke).parameters
    except (TypeError, ValueError):        # C-implemented or unintrospectable
        # Cannot tell, so assume it accepts: refusing to pass run_context would
        # silently cost the run its per-turn trace, which is worse than a
        # TypeError that says exactly what is wrong.
        return True
    if name in params:
        return True
    # A `**kwargs` invoker accepts everything and declares nothing. Checking only
    # for named parameters called that shape unsupported and skipped run_context,
    # which cost the agent loop its reason/act spans — the exact failure this
    # introspection exists to prevent.
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _invoke_accepts(invoker: Any, name: str) -> bool:
    """Whether ``invoker.invoke`` can be passed *name* (cached per class)."""
    return _invoke_accepts_for(type(invoker), name)


class HostExecutionRefused(RuntimeError):
    """A task has no sandbox and host execution was not explicitly allowed."""


class HarborAdapter:
    """Drives Harbor-format tasks through any :class:`AgentInvoker`.

    Per-task environments are provisioned via the Harbor-managed Docker
    environment when the task carries a Harbor handle. A task with no handle and
    no ``environment_factory`` has no sandbox, and is refused unless host
    execution was asked for (``allow_host_exec``).

    Parameters
    ----------
    dataset_loader:
        Callable returning ``Iterable[HarborTask]``. Subclasses may supply a
        default via :meth:`_default_dataset_loader`.
    environment_factory:
        Optional callable ``(HarborTask) -> EnvironmentBackend`` that provisions
        a fresh env per task. Pass one to run somewhere other than local Docker
        (e.g. the Kubernetes sandbox backend).
    resource_budget:
        Worker cpuset; combined with each task's declared memory cap.
    force_build:
        Whether Harbor rebuilds the task image. Task-sized streams pre-pull and
        pass False; the single-run path keeps the historical True.
    delegate_verifier:
        Whether to score through ``harbor.verifier.Verifier`` on environments
        that support the delegation seam (see :meth:`_verify`). False forces the
        hand-rolled path, which is how the two are A/B'd on the same task.
    allow_host_exec:
        Permit tasks with no sandbox to run on THIS host via
        :class:`StandaloneEnvironment`. Off by default: the agent's commands are
        model-generated, so running them on the host is a lab-safety risk and
        measures a different system than the containerised benchmark. Without it
        such a task raises :class:`HostExecutionRefused`. ``None`` reads
        ``AGENTSYSPERF_ALLOW_HOST_EXEC`` (``1`` = allow). ``--engine host`` is a
        request for host execution and passes its own factory.
    """

    name = "harbor"
    version = "0.1.0"

    #: Class-level so the default holds for instances built without ``__init__``
    #: (tests stub the environment/oracle touchpoints on a bare ``__new__``).
    _delegate_verifier = True
    _allow_host_exec = False
    #: Guards every instance's live-task registry (see :meth:`_live_tasks`); only
    #: ever held for a dict operation.
    _live_lock = threading.Lock()

    def __init__(
        self,
        *,
        dataset_loader: Optional[Any] = None,
        environment_factory: Optional[Any] = None,
        resource_budget: Optional[ResourceBudget] = None,
        force_build: bool = True,
        delegate_verifier: bool = True,
        allow_host_exec: Optional[bool] = None,
    ) -> None:
        if allow_host_exec is None:
            allow_host_exec = os.environ.get("AGENTSYSPERF_ALLOW_HOST_EXEC", "") == "1"
        self._allow_host_exec = bool(allow_host_exec)
        self._dataset_loader = dataset_loader
        self._environment_factory = environment_factory
        self._resource_budget = resource_budget
        self._force_build = force_build
        self._delegate_verifier = delegate_verifier

    def cancel_task(self, task_id: str) -> bool:
        """Stop *task_id* from another thread: the driver has given up on it.

        A thread cannot be killed, and the driver used to just stop waiting: the
        task ran on with its pod, its CPU landed in the next task's rows, and the
        next task queued behind it on the clock of its own timeout. This tears the
        environment down, which ends a call blocked on it, and marks it cancelled so
        the next call raises TaskCancelled out of the agent loop rather than
        becoming another observation. run_task re-checks at each phase boundary, so
        an environment that finishes starting after this still comes back down.
        Returns False when the task is not running here.
        """
        from agentsysperf.benchmarks.environments.base import cancel_environment

        with self._live_lock:
            live = self._live_tasks().get(task_id)
        if live is None:
            return False
        env, teardown_lock = live
        cancel_environment(env)
        with teardown_lock:
            self._teardown_environment(env)
        return True

    def _live_tasks(self) -> Dict[str, tuple]:
        """task id -> (environment, lock serializing its teardown), for cancel_task.

        Created on first use so a bare ``__new__`` instance has one too."""
        return self.__dict__.setdefault("_live", {})

    @staticmethod
    def _raise_if_cancelled(env: Any) -> None:
        from agentsysperf.benchmarks.environments.base import (
            TaskCancelled,
            environment_cancelled,
        )

        if environment_cancelled(env):
            raise TaskCancelled(f"{type(env).__name__}: task cancelled")

    @staticmethod
    def _emit_step_traces(
        raw_result: Any,
        task: TaskSpec,
        run_context: Optional[RunContext],
        invoker: Any,
    ) -> None:
        """Build StepTrace rows from whatever the invoker returned.

        The contract is duck-typed and deliberately minimal: **if the result
        carries a ``turns`` sequence, it gets a trace.** Requiring a new Protocol
        method would mean every agent had to be rewritten before it could be
        measured, and the two turn-shaped fields the builder reads
        (``prompt_tokens``/``completion_tokens``/``generation_ms``, all via
        ``getattr`` with defaults) are already what an agent loop naturally has.

        Best-effort by design — tracing must never break the benchmark it
        observes — but it warns rather than passing silently, because "this agent
        produced no trace" and "tracing is broken" looked identical before.
        """
        if run_context is None:
            return
        turns = getattr(raw_result, "turns", None)
        if not turns:
            # Not an error: an agent with no turn concept (an opaque in-pod CLI
            # exec) legitimately has none. Debug, not warning — a warning per
            # task would train the reader to ignore it.
            logger.debug(
                "%s returned no turns for %s; no step traces emitted",
                type(invoker).__name__, task.id,
            )
            return
        try:
            from agentsysperf.trace.builder import turns_to_steptraces

            steps = turns_to_steptraces(
                run_id=run_context.run_id,
                task_id=task.id,
                turns=turns,
                # The model the agent actually used, asked of the invoker rather
                # than of the run config: with a pluggable agent the two can
                # differ, and the trace should say which one produced the tokens.
                model=getattr(invoker, "model", "") or "",
                task_duration_s=float(getattr(raw_result, "wall_clock_ms", 0.0) or 0.0) / 1000.0,
            )
            run_context.add_step_traces(steps)
        except Exception:
            logger.warning(
                "failed to build step traces for %s from %s; the run continues "
                "without per-turn trace rows",
                task.id, type(invoker).__name__, exc_info=True,
            )

    def _default_dataset_loader(self) -> Optional[Any]:
        """Loader used when the caller passes none. Subclass hook."""
        return None

    # ─── BenchmarkAdapter Protocol ───────────────────────────────────

    def list_tasks(
        self,
        *,
        include: Optional[Sequence[str]] = None,
        exclude: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> Iterable[TaskSpec]:
        """Yield :class:`TaskSpec` matching the include/exclude filters.

        Filters use exact-match against ``task_id``; glob patterns
        are not supported in v1 (TODO if useful).
        """
        loader = self._dataset_loader or self._default_dataset_loader()
        if loader is None:
            raise ValueError(
                f"{type(self).__name__} has no dataset_loader — pass one, or use "
                "a subclass that supplies a default"
            )
        raw_tasks = loader() if callable(loader) else iter(loader)

        include_set = set(include) if include else None
        exclude_set = set(exclude) if exclude else None
        emitted = 0

        # Helper: read a field whether ``raw`` is a HarborTask dataclass or a
        # plain dict.  We don't want ``a or b``-style fallback because it
        # conflates "missing" with falsy ("", 0, False) — the agent_timeout_sec
        # field is real and may be 0.
        def _field(obj: Any, name: str, default: Any) -> Any:
            if isinstance(obj, Mapping):
                return obj.get(name, default)
            return getattr(obj, name, default)

        for raw in raw_tasks:
            task_id = _field(raw, "task_id", None)
            if task_id is None:
                continue
            if include_set is not None and task_id not in include_set:
                continue
            if exclude_set is not None and task_id in exclude_set:
                continue

            # network_mode is authoritative when present (Harbor >=0.21 reads
            # allow_internet back as None); plain dicts may carry only the
            # older field.
            network_mode = _field(raw, "network_mode", None)
            expects_internet = (
                network_mode != "no-network" if network_mode is not None
                else _field(raw, "allow_internet", False)
            )

            yield TaskSpec(
                id=task_id,
                instruction=_field(raw, "instruction", ""),
                category=_field(raw, "category", ""),
                difficulty=_field(raw, "difficulty", ""),
                cpu_budget=_field(raw, "cpus", 1),
                memory_mb=_field(raw, "memory_mb", 2048),
                timeout_s=_field(raw, "agent_timeout_sec", 900.0),
                expects_internet=expects_internet,
                # Hold the original task object for run_task to consume.
                # AgentSysPerf's TaskSpec is a frozen dataclass with an
                # extra mapping; we stash the source under "raw" to
                # avoid losing fields we didn't elevate to first-class.
                extra={"raw": raw},
            )
            emitted += 1
            if limit is not None and emitted >= limit:
                return

    def run_task(
        self,
        task: TaskSpec,
        *,
        agent_invoker: AgentInvoker,
        on_step: Optional[Any] = None,
        run_context: Optional[RunContext] = None,
    ) -> TaskResult:
        """Provision env + run setup + drive the agent + score via oracle.

        Phase tagging: this adapter owns ``admit`` (environment provisioning +
        setup) and ``commit`` (oracle verification). ``reason``, ``act`` and
        ``retrieve`` are tagged inside the agent loop, which is the only place
        that sees turns.

        ``retrieve`` is emitted when a command performs semantic or
        index-backed retrieval — vector/ANN search, embedding generation,
        BM25/TF-IDF, inverted indexes, reranking (see
        :mod:`~agentsysperf.benchmarks.terminal_bench.retrieval`). Filesystem
        inspection (``grep``/``find``/``cat``) stays ``act``: tagging a ``grep``
        as retrieval would make PhaseProfiler recommend int8 HNSW quantization
        for a file search. Only the LiteLLM loop classifies; the Terminus-2
        invoker opens its ``act`` span before the command is known, so its
        commands are all ``act``.

        Phases with no spans are skipped by the analyzer, so the phase count is
        a property of the workload, not of the harness: a shell-only task
        reports 4, while a retrieval task (e.g. ``mteb-retrieve``) reports all 5.

        ``admit`` is additionally broken into ``admit/provision``,
        ``admit/stage`` and ``admit/setup`` sub-spans — the backend contributes
        the first two, this adapter the third. See
        :mod:`agentsysperf.benchmarks.phase_spans` for why only the outer span
        carries the phase tag.

        The environment's network counters are exposed to the run's measurements
        for the duration of the task, so a backend that can read them gets a
        per-phase byte count alongside the per-phase duration
        (:mod:`agentsysperf.measurements.net`). A backend that cannot is a no-op.

        The agent invocation is additionally bracketed by an untagged ``agent``
        window span. It adds no phase — the phase tagging above is unchanged — and
        exists so the container-side layers (``cgroup_cpu``, ``net``) have a span
        to attach to while the agent works. They key off ``node_id`` and cannot
        attach per turn (two execs per turn on the agent's own channel), so before
        this span every one of their rows was ``admit`` or ``commit``: the pod's CPU
        was measured while it was being built and scored, and not while it was used.
        """
        measured_t0 = time.time()
        env = self._make_environment(task, run_context=run_context)
        teardown_lock = threading.Lock()
        with self._live_lock:
            self._live_tasks()[task.id] = (env, teardown_lock)
        try:
            # Bound for the whole task, not per phase: a per-phase measurement
            # reads its baseline when the phase span *opens*, so the source has
            # to exist before the first one does.
            with env_net_counters(env, run_context), \
                    env_cgroup_cpu(env, run_context):
                # Phase 01: Admit — container provisioning and task setup. Real,
                # often multi-second work that was previously invisible.
                with phase_span(run_context, task.id, "admit", kind="governance"), \
                        env_sub_spans(env, run_context, task.id, "admit"):
                    # Around the start call only, not around setup: the facts
                    # describe how the environment came up, and a failed start
                    # raises straight out of run_task — past the last reference
                    # to `env` — so the collection point has to be here.
                    with env_provision_facts(env, run_context, task.id):
                        self._start_environment(env)
                    self._raise_if_cancelled(env)
                    self._run_setup_measured(task, env, run_context)
                self._raise_if_cancelled(env)
                t0 = time.time()
                try:
                    # session_hint = task.id is the contract for runtimes
                    # that support KV-cache affinity.  Runtimes that don't
                    # support it (LiteLLM CustomLLM path) ignore the field.
                    # run_context only for invokers that accept it. The
                    # published AgentInvoker Protocol omitted it while this call
                    # site passed it, so any third-party invoker written to the
                    # contract raised TypeError here. The Protocol is fixed; this
                    # keeps invokers written against the OLD signature working
                    # instead of breaking them on upgrade. Same introspection
                    # pattern as run_driver._run_task_params does for adapters.
                    # A Harbor-native agent (Terminus-2) needs the task directory
                    # and a trial dir to build the Harbor environment it runs in;
                    # they travel as task facts in `metadata` rather than as new
                    # Protocol parameters. Absent for a non-Harbor sample task,
                    # which is exactly when such an agent should refuse.
                    _handle = self._harbor_handle(task)
                    kwargs = {
                        "environment": env,
                        "metadata": {
                            "task_id": task.id,
                            "category": task.category,
                            "harbor_task_path": (
                                str(getattr(_handle, "task_path", "")) or None
                                if _handle is not None else None),
                            "trial_dir": str(self._trial_dir(task, run_context)),
                        },
                        "session_hint": task.id,
                    }
                    if _invoke_accepts(agent_invoker, "run_context"):
                        kwargs["run_context"] = run_context
                    else:
                        logger.warning(
                            "%s.invoke does not accept run_context; its agent "
                            "loop cannot emit sub-spans, so this run's trace will "
                            "have no per-turn detail",
                            type(agent_invoker).__name__,
                        )
                    # The agent window brackets ONLY the invoke — not the trace
                    # building below, which is driver-side work the environment
                    # takes no part in. Its job is to give the container-side
                    # layers a span to attach to for the agent's own work; see
                    # `agent_window_span` for why there was none before it.
                    # A backend that can do timed work of its own during the
                    # agent's commands (waking a paused sandbox) asks for a sink here
                    # too; for every other backend this is exactly as before.
                    agent_sink = (
                        env_sub_spans(env, run_context, task.id, AGENT_WINDOW_NODE_ID)
                        if getattr(env, "agent_sub_spans", False)
                        else contextlib.nullcontext()
                    )
                    with agent_window_span(run_context, task.id), agent_sink:
                        raw_result = agent_invoker.invoke(task.instruction, **kwargs)
                    # Trace emission lives HERE, at the AgentInvoker boundary,
                    # not inside one agent loop. `turns_to_steptraces` used to
                    # have exactly one caller — the LiteLLM loop — so swapping
                    # the agent emitted ZERO `spans` rows and the whole
                    # trace-by-telemetry story went dark without a word. Any
                    # invoker whose result carries turns now gets a trace.
                    self._emit_step_traces(
                        raw_result, task, run_context, agent_invoker)
                except Exception as e:
                    logger.warning("%s.run_task: %s failed: %s",
                                   type(self).__name__, task.id, e, exc_info=True)
                    return TaskResult(
                        task_id=task.id,
                        passed=False,
                        reward=0.0,
                        error=f"{type(e).__name__}: {e}",
                        extra={
                            "elapsed_s": time.time() - t0,
                            "measured_s": time.time() - measured_t0,
                        },
                    )

                elapsed = time.time() - t0
                self._raise_if_cancelled(env)
                # Phase 05: Commit — oracle staging + verification / writeback.
                with phase_span(run_context, task.id, "commit", kind="governance"), \
                        env_sub_spans(env, run_context, task.id, "commit"):
                    verdict = self._verify(task, env, run_context=run_context)
                return self._score(
                    task,
                    raw_result,
                    elapsed_s=elapsed,
                    measured_s=time.time() - measured_t0,
                    verdict=verdict,
                )
        finally:
            with self._live_lock:
                self._live_tasks().pop(task.id, None)
            # Under the lock, so it cannot interleave with a cancel's teardown. Not
            # skipped after one: a start that finished after the cancel has a pod
            # the cancel never saw.
            with teardown_lock:
                self._teardown_environment(env)

    def teardown(self) -> None:
        """No persistent resources to release at the adapter level."""
        return None

    # ─── Helpers ─────────────────────────────────────────────────────

    def _run_setup_measured(
        self, task: TaskSpec, env: Any, run_context: Optional[RunContext]
    ) -> None:
        """Run task setup inside its own sub-span, when there is any to run.

        Most Harbor tasks declare no ``setup_commands``. Opening a span anyway
        would add a ~0-duration sample to the phase's IPC and cache-miss
        averages, which is worse than no sample: a perf window that short reads
        as noise, not as "no setup work".
        """
        if not self._setup_commands(task):
            self._run_setup(task, env)
            return
        with sub_span(run_context, task.id, "admit", "setup"):
            self._run_setup(task, env)

    @staticmethod
    def _setup_commands(task: TaskSpec) -> Sequence[str]:
        """The task's declared setup commands, or empty when it has none."""
        raw = (task.extra or {}).get("raw") if task.extra else None
        if raw is None:
            return ()
        return getattr(raw, "setup_commands", None) or ()

    @staticmethod
    def _harbor_handle(task: TaskSpec) -> Optional[Any]:
        """The Harbor task handle, or None for a non-Harbor (sample) task.

        The handle is nested: ``list_tasks()`` stashes the source task object
        under ``extra["raw"]``, so it lives at ``extra["raw"].extra["harbor"]``
        — NOT ``extra["harbor"]``. (A prior bug looked only at
        ``extra["harbor"]``, always missed, and silently fell back to host
        subprocess execution — which ran the task's install steps in the
        driver's own environment and corrupted its virtualenv.)
        """
        extra = task.extra or {}
        handle = extra.get("harbor")
        if handle is not None:
            return handle
        raw = extra.get("raw")
        return (getattr(raw, "extra", None) or {}).get("harbor")

    def _make_environment(
        self,
        task: TaskSpec,
        *,
        run_context: Optional[RunContext] = None,
    ) -> Any:
        """Build the environment handle the agent will operate in.

        If the task carries a Harbor handle, provisions a Harbor Docker
        container. A task with no sandbox runs on the host only when that was
        explicitly allowed; otherwise this raises :class:`HostExecutionRefused`.
        """
        if self._environment_factory is not None:
            # Offer the run id, but never require it: a third-party factory is a
            # plain callable taking the task, and the frozen-interface contract
            # says additions must not break existing callers. Ours uses it to
            # label the Sandbox so cleanup can select on it.
            run_id = run_context.run_id if run_context is not None else ""
            try:
                env = self._environment_factory(task, run_id=run_id)
            except TypeError:
                env = self._environment_factory(task)
            self._pin_environment(env, task)
            return env

        harbor_handle = self._harbor_handle(task)
        if harbor_handle is not None:
            from agentsysperf.benchmarks.environments.harbor import (
                create_harbor_environment,
            )
            session_id = run_context.run_id if run_context is not None else task.id
            env = create_harbor_environment(
                task_path=harbor_handle.task_path,
                session_id=session_id,
                force_build=self._force_build,
            )
            self._pin_environment(env, task)
            return env

        # No sandbox for this task. Never fall through to host execution
        # silently: the agent's shell commands are model-generated.
        if not self._allow_host_exec:
            raise HostExecutionRefused(
                f"Task {task.id!r} has no sandbox (no Harbor handle and no "
                f"environment_factory). Refusing to run model-generated commands "
                f"on this host. Load tasks through Harbor, pass an "
                f"environment_factory, or opt in explicitly with "
                f"allow_host_exec=True / AGENTSYSPERF_ALLOW_HOST_EXEC=1 for "
                f"development smoke runs."
            )
        logger.warning("%s: %s runs on the HOST (allow_host_exec opt-in); results are "
                       "not comparable to sandboxed runs", type(self).__name__, task.id)
        from agentsysperf.benchmarks.environments.base import (
            StandaloneEnvironment,
        )
        env = StandaloneEnvironment()
        env.execution_target = "host"
        self._pin_environment(env, task)
        return env

    def _pin_environment(self, env: Any, task: TaskSpec) -> None:
        """Apply the worker cpuset and this task's declared memory cap."""
        if self._resource_budget is None:
            return
        pin = getattr(env, "pin", None)
        if pin is None:
            raise RuntimeError(
                f"{type(env).__name__} does not support task-sized resource pinning"
            )
        pin(
            ResourceBudget(
                cpuset=self._resource_budget.cpuset,
                memory_mb=task.memory_mb,
            )
        )

    def _run_setup(self, task: TaskSpec, env: Any) -> None:
        """Run task.setup_commands sequentially in the env. Aborts on failure."""
        raw = (task.extra or {}).get("raw") if task.extra else None
        setup = getattr(raw, "setup_commands", None) if raw is not None else None
        if not setup:
            return
        for cmd in setup:
            res = self._exec_in_env(env, cmd, timeout_sec=30.0)
            if res is None:
                # Skipping setup would run the agent against an unseeded
                # environment and score it as if the task were intact.
                raise RuntimeError(
                    f"Setup for {task.id} cannot run: environment "
                    f"{type(env).__name__} exposes no exec"
                )
            if res.return_code != 0:
                raise RuntimeError(
                    f"Setup failed for {task.id}: '{cmd}' exited {res.return_code}\n"
                    f"stderr: {res.stderr[:500]}"
                )

    def _verify(
        self,
        task: TaskSpec,
        env: Any,
        *,
        run_context: Optional[RunContext] = None,
    ) -> OracleVerdict:
        """Score the task, preferring Harbor's own verifier.

        Two scoring paths exist and the choice is a property of the environment,
        not of the benchmark:

        * **Delegated** — the environment can expose itself to Harbor
          (``SupportsHarborVerifier``), so ``harbor.verifier.Verifier`` uploads
          ``tests/``, runs the script, downloads ``/logs/verifier`` to the run's
          output dir and reads the reward. Harbor's contract cannot drift from
          ours because there is only one implementation of it. See
          :mod:`agentsysperf.benchmarks.harbor_verifier`.
        * **Hand-rolled** — everything else: sample tasks with an inline
          ``oracle_command``, ``StandaloneEnvironment``, and the Docker backend
          until its log mounts are wired (that reason is recorded in
          ``harbor_verifier``).

        Both run inside the caller's ``commit`` phase span, and both put the
        tests upload in ``commit`` rather than ``admit`` — ``tests/`` is the
        answer key (see :meth:`_stage_oracle`).
        """
        from agentsysperf.benchmarks.harbor_verifier import (
            SupportsHarborVerifier,
            verify_with_harbor,
        )

        handle = self._harbor_handle(task)
        if (
            self._delegate_verifier
            and handle is not None
            and isinstance(env, SupportsHarborVerifier)
        ):
            return verify_with_harbor(
                env,
                task_path=handle.task_path,
                task_id=task.id,
                trial_dir=self._trial_dir(task, run_context),
                session_id=(
                    run_context.run_id if run_context is not None else task.id
                ),
                verifier_env=self._verifier_env(task),
                timeout_sec=self._verifier_timeout(task),
            )

        self._stage_oracle(task, env)
        return self._run_oracle(task, env)

    @staticmethod
    def _trial_dir(task: TaskSpec, run_context: Optional[RunContext]) -> Path:
        """Host directory for this task's verifier artifacts.

        Under the run's own output dir so the downloaded ``/logs/verifier``
        (CTRF results, ``test-stdout.txt``, reward files) sits beside the run's
        measurements instead of in a temp dir nobody looks at. Task ids carry a
        ``/`` (``terminal-bench/fix-git``), flattened rather than nested so the
        path cannot depend on how a dataset happens to namespace its ids.
        """
        base = getattr(run_context, "output_dir", None) if run_context else None
        if base is None:
            import tempfile

            base = Path(tempfile.gettempdir()) / "agentsysperf_verify"
        return Path(base) / "trials" / task.id.replace("/", "__")

    def _stage_oracle(self, task: TaskSpec, env: Any) -> None:
        """Upload the task's ``tests/`` to ``/tests``, after the agent has run.

        The oracle is staged *here*, in the commit phase, and not with the rest
        of the environment, because ``tests/`` is the answer key. SWE-bench
        Verified's ``tests/config.json`` carries the gold ``patch``,
        ``FAIL_TO_PASS`` and ``hints_text``, so an agent that ran with ``/tests``
        already present could ``cat`` its way to a pass. (Harbor itself uploads
        tests inside ``Verifier.verify()`` for the same reason; this repo drives
        environments directly and so has to do it explicitly.) Checked before
        moving it: no TB2 instruction refers to ``/tests``, so nothing depends on
        the earlier placement.

        Staging cost lands in ``commit``, where it belongs — it is verification
        work, not setup the agent benefits from.
        """
        handle = self._harbor_handle(task)
        if handle is None:
            return  # sample task: inline oracle_command, nothing to upload
        from agentsysperf.benchmarks.harbor_staging import harbor_verify_plan

        plan = harbor_verify_plan(handle.task_path)
        if plan is None:
            # Not fatal — a separate-verifier task may score elsewhere — but say
            # so, because the alternative is a silent 0 for every trial.
            logger.warning(
                "%s: no tests/ dir for %s (looked in %s) — /tests will be absent "
                "and the Harbor oracle cannot score this task",
                type(self).__name__, task.id, handle.task_path / "tests",
            )
            return
        stage = getattr(env, "stage", None)
        if stage is None:
            raise RuntimeError(
                f"{type(env).__name__} cannot stage the oracle for {task.id}: no "
                "stage() method, so tests/ would never reach the environment and "
                "every trial would score 0"
            )
        import asyncio
        import inspect

        if inspect.iscoroutinefunction(stage):
            asyncio.run(stage(plan))
        else:
            stage(plan)

    @staticmethod
    def _verifier_timeout(task: TaskSpec) -> Optional[float]:
        """The task's declared ``[verifier].timeout_sec``, if it declares one.

        Harbor tasks size their own verification, and the spread is wide: TB2
        allows minutes, while SWE-bench Verified asks for 3000 s because its
        ``test.sh`` reinstalls the repo and runs pytest before it can grade.
        Imposing a shorter default on those would time the oracle out and record
        UNSCORED for a task that was on its way to a verdict — a harness fault
        that reads like a benchmark result.
        """
        raw = (task.extra or {}).get("raw") if task.extra else None
        declared = getattr(raw, "verifier_timeout_sec", None) if raw is not None else None
        return float(declared) if declared else None

    @staticmethod
    def _verifier_env(task: TaskSpec) -> Optional[Dict[str, str]]:
        """The task's ``[verifier.env]``, resolved under :mod:`task_env`'s policy.

        A template reads only a variable listed in ``AGENTSYSPERF_TASK_ENV_ALLOW``,
        and never one of the driver's own credentials: the task's test script runs
        in the same pod as the agent's code.

        It raises when a ``${VAR}`` has no host value and no default, and that is
        the point: tau3-bench's LLM-judged tasks need ``OPENAI_API_KEY`` to reach
        a verdict at all, so grading them with it unset does not produce a bad
        score, it produces a *fabricated* one. Abort, don't degrade.
        """
        raw = (task.extra or {}).get("raw") if task.extra else None
        declared = getattr(raw, "verifier_env", None) if raw is not None else None
        if not declared:
            return None
        from agentsysperf.benchmarks import task_env

        try:
            return task_env.resolve(dict(declared), task_id=task.id, section="verifier")
        except task_env.TaskEnvRefused as exc:
            raise RuntimeError(
                f"{task.id} declares [verifier.env] this host cannot satisfy: {exc}. "
                f"Set the variable(s) ({', '.join(sorted(declared))}) before running "
                "this task; scoring it without them would report a verdict the "
                "verifier never actually reached."
            ) from exc

    def _run_oracle(self, task: TaskSpec, env: Any) -> OracleVerdict:
        """Run the task oracle and return its reward plus the reward's source.

        Harbor-packaged tasks are scored by ``tests/test.sh`` + the reward file;
        sample tasks by their inline ``oracle_command``. Both paths live in
        :mod:`agentsysperf.benchmarks.harbor_scoring`, which documents why the
        exit code is not the verdict and why an unreadable reward is UNSCORED
        rather than a guess.
        """
        exec_fn = functools.partial(
            self._exec_in_env, env, env_vars=self._verifier_env(task),
        )

        if self._harbor_handle(task) is not None:
            timeout = self._verifier_timeout(task)
            if timeout is None:
                return run_harbor_oracle(exec_fn, task_id=task.id)
            return run_harbor_oracle(exec_fn, task_id=task.id, timeout_sec=timeout)

        raw = (task.extra or {}).get("raw") if task.extra else None
        oracle = getattr(raw, "oracle_command", "") if raw is not None else ""
        return run_inline_oracle(exec_fn, task_id=task.id, command=oracle)

    @staticmethod
    def _start_environment(env: Any) -> None:
        """Start the environment (provisions the container for Harbor envs).

        Drives the backend's async ``start()`` synchronously. Without this the
        Harbor container is never provisioned and command execution would fall
        back to the host, where a task's install steps land in the driver's own
        environment.
        """
        start = getattr(env, "start", None)
        if start is None:
            return
        import asyncio
        import inspect

        if inspect.iscoroutinefunction(start):
            asyncio.run(start())
        else:
            start()

    @staticmethod
    def _exec_in_env(
        env: Any,
        command: str,
        *,
        timeout_sec: float,
        env_vars: Optional[Dict[str, str]] = None,
    ) -> Any:
        """Run *command* in *env*, handling sync/async backends transparently.

        ``env_vars`` is named that way and not ``env`` only because the
        environment already owns that name in this signature.

        Returns the env's result object (with stdout/stderr/return_code),
        or None if the env exposes no exec method.
        """
        from agentsysperf.benchmarks.environments.base import (
            SyncEnvironmentWrapper,
        )
        exec_attr = getattr(env, "exec", None)
        if exec_attr is None:
            return None
        # All current backends expose async exec; wrap for sync use. polled: past
        # AGENTSYSPERF_EXEC_POLL_ABOVE_S a setup or oracle command waits in the pod
        # (k8s sandbox), so no request outlives the router's wait for an answer.
        return SyncEnvironmentWrapper(env).exec(
            command, timeout_sec=timeout_sec, env=env_vars, polled=True,
        )

    def _teardown_environment(self, env: Any) -> None:
        """Best-effort env cleanup: async stop() (Harbor) + teardown/close."""
        from agentsysperf.benchmarks.environments.base import (
            close_environment_loop,
            run_on_environment_loop,
        )

        # Async stop() — stops + removes the Harbor container/image. Run on the
        # loop the task's sync calls used, so the client they shared is closed
        # where it lives; then that loop and its thread are stopped.
        stop = getattr(env, "stop", None)
        if stop is not None:
            import inspect
            try:
                if inspect.iscoroutinefunction(stop):
                    run_on_environment_loop(env, stop())
                else:
                    stop()
            except Exception:  # noqa: BLE001
                logger.debug("%s: env stop failed", type(self).__name__,
                             exc_info=True)

        teardown = getattr(env, "teardown", None) or getattr(env, "close", None)
        if callable(teardown):
            try:
                teardown()
            except Exception:  # noqa: BLE001
                logger.debug("%s: env teardown failed", type(self).__name__,
                             exc_info=True)
        close_environment_loop(env)

    def _score(
        self,
        task: TaskSpec,
        raw_result: Any,
        *,
        elapsed_s: float,
        measured_s: float,
        verdict: OracleVerdict = UNSCORED,
    ) -> TaskResult:
        """Score the agent's output against the task's test oracle.

        If the oracle produced a reward, it is authoritative: ``passed`` is
        ``reward == 1.0``, so partial credit is recorded as a real number but
        does not count as a pass. Without a verdict the task is UNSCORED: it does
        not pass, whatever the agent says about itself (``extra["scored"]`` is
        False, and the claim is kept in ``agent_self_reported_passed``).
        """
        def _get(name: str, default: Any = None) -> Any:
            if hasattr(raw_result, name):
                return getattr(raw_result, name)
            if isinstance(raw_result, Mapping):
                return raw_result.get(name, default)
            return default

        if verdict.reward is not None:
            reward = verdict.reward
            passed = reward == 1.0
        else:
            passed = False
            reward = 0.0

        error = _get("error")
        traj = _get("trajectory_path")

        return TaskResult(
            task_id=task.id,
            passed=passed,
            reward=reward,
            error=str(error) if error else None,
            trajectory_path=Path(traj) if traj else None,
            extra={
                "elapsed_s": elapsed_s,
                "measured_s": measured_s,
                "raw_result_type": type(raw_result).__name__,
                "oracle_run": verdict.reward is not None,
                "scored": verdict.reward is not None,
                "oracle_reward": verdict.reward,
                "oracle_reward_source": verdict.source,
                "agent_self_reported_passed": bool(_get("passed", False)),
                "submitted": bool(_get("submitted", False)),
                # None, not 0. An agent that has no turn concept at all — an
                # opaque in-pod CLI exec, harbor's installed agents — is not an
                # agent that took zero turns, and a 0 here makes the two
                # identical in the store while reading as a measurement. The
                # whole path already tolerates None: `run_driver` passes
                # `(result.extra or {}).get("num_turns")`, the column is a
                # nullable INTEGER, and the upsert COALESCEs — the adapter was
                # the only place manufacturing a number.
                "num_turns": _get("num_turns", None),
                "num_commands": _get("num_commands", None),
                # Set when the agent hit a failure every later task would repeat (a
                # model client that cannot import what it needs, a refused key):
                # run_driver stops the run on it rather than failing each task.
                "abort_run": _get("abort_run", None),
                # The agent stopped using native tool calls part-way (see
                # TrialResult.react_fallback); run_driver records it on the run.
                "react_fallback": _get("react_fallback", None),
                # The agent loop ended a trial the agent had acted on, without an error
                # (TrialResult.stopped_early); scored, and recorded on the run.
                "stopped_early": _get("stopped_early", None),
                # What the LLM gateway did to the trial's calls (TrialResult): which a
                # response cache answered, the last guardrail block, the LiteLLM versions
                # the responses named. run_driver records them on the run.
                "gateway_cache_hits": _get("gateway_cache_hits", None),
                "guardrail_blocked": _get("guardrail_blocked", None),
                "litellm_versions": list(_get("litellm_versions", None) or []) or None,
            },
        )


__all__ = ["HarborAdapter", "HostExecutionRefused"]
