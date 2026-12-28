#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Run driver — the shared benchmark-run loop behind `agentsysperf run`.

Folds the canonical runner (scripts/run_tb2_dashboard_demo.py) into a reusable
function built on the unified storage path: RunContext(result_store=open()) +
persist_run, one run_id across store/Prometheus/Langfuse, per-task timeout with
error isolation, dual-write (JSON + store).

Benchmarks resolve through the ``agentsysperf.benchmarks`` entry-point group,
so any installed adapter plugin runs through the same loop, store and
analyzers as the built-ins:
- synthetic_cpu: no LLM, no network, no key — uses a noop invoker (CI-testable).
- Harbor-packaged (terminal-bench, swe-bench): loads tasks from a Harbor
  registry, drives LiteLLM; optionally wrapped in a ReplayProxy (--record /
  --replay) so the costly/nondeterministic LLM calls are journalled once and
  served free thereafter, while hardware is still measured on the current
  silicon. These differ only in adapter class and default dataset — see
  ``_HARBOR_BENCHMARKS`` — because everything else is shared by ``HarborAdapter``.
- any other installed adapter (a third-party plugin): constructed from its entry
  point with ``RunConfig.adapter_kwargs``; tasks from its ``list_tasks``. An
  adapter declares ``uses_llm = False`` to get the noop invoker.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import logging
import json
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agentsysperf.agent_loops import llm_path
from agentsysperf.protocols import discover_analyzers, discover_measurements
from agentsysperf.runner import RunContext, track_span
import tempfile

# Scratch root for run artifacts. gettempdir() honours TMPDIR and falls
# back to "/tmp", so this resolves to the same paths as the hardcoded
# /tmp literals it replaced while no longer pinning output to a
# world-writable directory on systems that configure TMPDIR elsewhere.
_TMP = tempfile.gettempdir()

logger = logging.getLogger(__name__)

#: How long a timed-out task gets to unwind after cancel_task before the run gives
#: up on it. Tearing a pod down is seconds; this bounds a thread stuck in a call
#: nothing can interrupt.
TASK_CANCEL_GRACE_S = 60


class TaskOrphanedError(RuntimeError):
    """A timed-out task's thread survived cancellation, so the run was aborted.

    Carrying on would run the next task beside it: its CPU charged to rows that
    are not its own, and the next task queued behind it in the one-worker pool on
    its own timeout's clock. The rows up to it are persisted, status "aborted".
    """


class RunAbortedError(RuntimeError):
    """A task failed in a way every later task would repeat, so the run was aborted.

    The adapter says so in ``TaskResult.extra["abort_run"]``: the litellm agent sets
    it when the model client cannot import a module it needs, or the endpoint
    refuses the key or the model. Carrying on would store each remaining task as one
    more error with the same cause. The rows up to it are persisted, status
    "aborted", and the remaining tasks as not run.
    """


def _cancel_and_wait(adapter: Any, spec: Any, fut: "cf.Future", grace_s: float) -> bool:
    """Cancel a timed-out task and wait up to *grace_s* for its thread. True if it ended."""
    from agentsysperf.benchmarks.environments.base import TaskCancelled

    cancel = getattr(adapter, "cancel_task", None)
    if cancel is not None:
        try:
            cancel(spec.id)
        except Exception as e:
            logger.warning("  cancel_task(%s) failed: %s", spec.id, e)
    try:
        fut.result(timeout=grace_s)
    except (Exception, TaskCancelled):
        pass
    return fut.done()


@dataclass(frozen=True)
class _HarborBenchmark:
    """A Harbor-packaged benchmark: which adapter, and which dataset by default."""

    module: str
    adapter: str
    dataset: str

    def adapter_class(self) -> Any:
        import importlib

        return getattr(importlib.import_module(self.module), self.adapter)


#: Every benchmark whose tasks are Harbor packages. Adding one is a row here:
#: provisioning, phase spans, staging and reward-file scoring are all inherited
#: from :class:`~agentsysperf.benchmarks.harbor_adapter.HarborAdapter`.
_HARBOR_BENCHMARKS: dict[str, _HarborBenchmark] = {
    "terminal-bench": _HarborBenchmark(
        "agentsysperf.benchmarks.terminal_bench",
        "TerminalBenchAdapter",
        "terminal-bench/terminal-bench-2",
    ),
    "swe-bench": _HarborBenchmark(
        "agentsysperf.benchmarks.swe_bench",
        "SweBenchVerifiedAdapter",
        "swebench-verified",
    ),
}


def _harbor_benchmark(name: str) -> Optional[_HarborBenchmark]:
    """Look up a benchmark slug, accepting either ``-`` or ``_`` as separator."""
    return _HARBOR_BENCHMARKS.get(name.replace("_", "-"))


def benchmark_takes_engine(name: str) -> bool:
    """Whether *name*'s tasks run in an engine-provisioned environment.

    True for every Harbor benchmark. False for ``synthetic_cpu``, whose tasks run in
    this process: it builds its adapter with no ``adapter_kwargs``, so an engine's
    factory would be dropped without a word.
    """
    return _harbor_benchmark(name) is not None


class ProfileNotSatisfied(RuntimeError):
    """The requested profile cannot be honoured or verified on this host."""


@dataclass
class RunConfig:
    """Transport configuration for one benchmark run.

    ``dataset_name``, ``dataset_ref``, and ``preresolved_tasks`` are parent
    to worker transport fields used by ``run-streams`` so Harbor is resolved
    once before workers start. ``adapter_kwargs`` carries internal adapter
    state such as the task-sized resource budget. ``proxy_port`` selects the
    per-worker replay proxy port; None lets the proxy take a free one.
    ``stream_metadata`` records the admission decision and scheduling mode in
    run provenance.
    """

    benchmark: str = "terminal-bench"
    model: str = "gpt-4o-mini"
    #: LLM base URL and key, threaded to whichever invoker declares them (see
    #: ``_INVOKER_KWARGS``). ``None`` falls back to the invoker's own env
    #: precedence — OPENAI_BASE_URL/OPENAI_API_BASE and OPENAI_API_KEY — so a
    #: gateway can be pointed at by export just as well as by flag. Terminus-2
    #: takes only ``api_base`` (its key comes via env); LiteLLM takes both.
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    num_tasks: Optional[int] = None          # None + full=False -> a small default
    full: bool = False
    tasks: Optional[Sequence[str]] = None     # explicit task names (include=)
    # 30 turns truncated real work: a 10-task Terminal-Bench run had 7 of 8
    # failures stop at exactly the cap, mid-task, and scored 2/10. Harbor's own
    # reference agent (terminus_2) defaults to 1_000_000 turns and warns that a
    # cap "artificially limited" the run. 200 is a compromise: it clears the
    # measured need (passes used 18-50 turns) without letting a thrashing agent
    # run unbounded. Raise it rather than accept a truncated score.
    max_turns: int = 200
    # Sized from the same run: 7.1s/turn median, so 200 turns ~ 24 min typical
    # and ~95 min at the slowest observed rate. 420s could not even fit 60
    # median turns. Matches the `run-streams` default.
    timeout_s: int = 3600                      # per-task wall-clock cap
    run_id: Optional[str] = None
    output_dir: Optional[Path] = None
    replay_mode: str = "off"                  # off | record | replay
    fixture: Optional[Path] = None
    upstream: Optional[str] = None            # record: real LLM base URL to forward to
                                              # (defaults to $OPENAI_BASE_URL, else $OPENAI_API_BASE)
    # Empty means "the benchmark's own default dataset", filled in by
    # __post_init__. It is not defaulted to TB2 here: that made
    # `-b swe-bench` with no --dataset silently run Terminal-Bench tasks and
    # store them under the wrong benchmark id.
    dataset_name: str = ""
    # None means "let the registry resolve it": ``latest`` for package datasets
    # (org/name), best-available version for legacy ones. Passing "latest" to a
    # legacy dataset is an error — it has no such version row.
    dataset_ref: Optional[str] = None
    adapter_kwargs: Optional[Mapping[str, Any]] = None
    preresolved_tasks: Optional[Sequence[Any]] = None
    #: What resolving the dataset recorded (``dataset_resolved_ref``,
    #: ``dataset_tasks_skipped``, ``dataset_skip_reasons``), from the process that
    #: resolved it. ``run-streams`` hands its workers the tasks it resolved
    #: (``preresolved_tasks``), so a worker never loads the dataset and has no record of
    #: its own; this one is stored on every task run. ``None`` = this process's own load.
    dataset_meta: Optional[Mapping[str, Any]] = None
    proxy_port: Optional[int] = None
    #: Where the record/replay proxy's own log goes. ``None`` = ``replay_proxy.log``
    #: in the output directory. ``run-streams`` gives each task run its own: the
    #: task runs of a rung share ``--output``, and each concurrent proxy truncated
    #: the one file there and wrote over the others' lines.
    proxy_log: Optional[Path] = None
    stream_metadata: Optional[Mapping[str, Any]] = None
    #: Which execution engine ran the tasks and how it was named: the
    #: ``runs.metadata["engine"]`` block from :meth:`agentsysperf.engines.EngineBinding.
    #: metadata`. ``None`` = not recorded (a library caller that bound no engine);
    #: never filled in with a guess.
    engine: Optional[Mapping[str, Any]] = None
    #: Run even when the measurement profile's requirements are not met, and
    #: record that fact on the run. Default False = refuse before doing any work.
    #: An escape hatch rather than a silent one: a run taken this way stores
    #: ``measurement_profile_satisfied = False`` and the requirement it broke, so
    #: an exploratory number can never be mistaken for a comparable one.
    allow_profile_mismatch: bool = False
    #: Which agent invoker drives the run, by entry-point name (``litellm``,
    #: ``noop``, or a third party's). ``None`` keeps the historical choice —
    #: ``noop`` for benchmarks with no LLM, ``litellm`` otherwise — so no existing
    #: caller changes behaviour. Recorded on the run either way: ADR 0001 makes
    #: the agent a recorded parameter, and it was not recorded at all.
    agent: Optional[str] = None
    #: Print a run header, one ``[i/n] task ... STATUS (s)`` line per task and the
    #: agent loop's turn heartbeat to stdout. Set only by ``agentsysperf run``:
    #: run-streams workers copy their cfg from a base built without it, so
    #: hundreds of slots and Kubernetes driver pods never interleave progress
    #: text; library callers get the historical silence.
    progress: bool = False
    #: Named measurement profile (see :mod:`agentsysperf.profiles`). ``None`` keeps
    #: the historical behaviour — every discovered measurement — rather than
    #: silently applying `baseline`, because changing what an existing command
    #: collects would make old and new runs differ invisibly in the results.
    profile: Optional[str] = None
    #: Which task set the run was given and what the shipped image screen did to it
    #: (:meth:`agentsysperf.image_screen.Selection.metadata`), stored as
    #: ``runs.metadata.task_selection``. ``None`` = not recorded (a library caller).
    task_selection: Optional[Mapping[str, Any]] = None
    #: Drop the tasks the shipped image screen did not pass from a dataset slice (``-n``,
    #: ``--full`` or neither; never from named ``tasks``) and record them in
    #: ``task_selection``. Set by ``agentsysperf run`` when the k8s-sandbox engine boots
    #: each task from its own image.
    image_screen: bool = False
    #: Optimization profile the run is taken under. None = uncontrolled: the
    #: host's tuning state is recorded but nothing is claimed about it.
    optimization_profile: Optional[str] = None
    #: Replay validity policy (see agentsysperf.replay.proxy). abort fails a trial whose
    #: observation diverges from the recording; flag keeps going but the run is
    #: stamped invalid. Legacy fixtures without observations are refused unless
    #: allow_unverified_fixture, and such a run is stamped invalid too.
    on_divergence: str = "abort"
    divergence_threshold: float = 0.95
    allow_unverified_fixture: bool = False
    #: How the agent waits for commands, written into a recorded fixture and checked on
    #: replay. ``None`` = what the run's agent does (:func:`_command_wait`).
    command_wait: Optional[str] = None

    def __post_init__(self) -> None:
        """Resolve the dataset once, so every reader sees the same name.

        ``_run_metadata`` stores it, ``streams.orchestrator`` forwards it to
        workers and ``_build_adapter_and_tasks`` loads from it; resolving in
        three places is how they drift apart.
        """
        if not self.dataset_name:
            spec = _harbor_benchmark(self.benchmark)
            if spec is not None:
                self.dataset_name = spec.dataset


@dataclass
class RunSummary:
    run_id: str
    total: int
    passed: int
    records: int
    db_path: str
    coverage: Optional["RunCoverage"] = None
    execution_failures: int = 0
    oracle_failures: int = 0
    #: Tasks that ran and that nothing scored (status unscored): out of the pass rate,
    #: as execution failures are.
    unscored: int = 0
    #: False when something the run claims could not be verified (optimization profile
    #: not engaged, replay diverged or unverified). The data is kept, stamped invalid.
    valid: bool = True
    invalid_reasons: List[str] = field(default_factory=list)


@dataclass
class RunCoverage:
    """Which measurements produced data and which analyzers spoke, and why not.

    A silently-skipped probe is indistinguishable from one that ran unless the
    run says so: a PMU probe with no driver and one that collected 629 metrics
    both end in "9 records". This is computed from what actually reached
    ``ctx.records`` — not from what ``discover_measurements()`` returned — so it
    cannot claim a layer that produced nothing.
    """

    measurements_active: List[str]
    measurements_silent: List[tuple]     # (name, reason)
    analyzers_emitted: List[str]
    analyzers_silent: List[tuple]        # (name, reason)

    @property
    def measurements_total(self) -> int:
        return len(self.measurements_active) + len(self.measurements_silent)

    @property
    def analyzers_total(self) -> int:
        return len(self.analyzers_emitted) + len(self.analyzers_silent)

    def as_metadata(self) -> dict:
        """The coverage record as stored provenance.

        Until this existed, coverage was computed and then **discarded**: it went
        to ``logger.info`` and the in-process ``RunSummary`` only, so the database
        recorded what the profile *asked for* and never what was *obtained*. At
        N=104 that put a layer's silence in 104 worker logs and nowhere queryable
        — and on the ``run-streams`` path, worker-side INFO is dropped below
        WARNING anyway, so it was in no log either.

        ``silent`` keeps the reason with the name, because that is the whole
        distinction the class exists for: ``perfspect`` absent for want of its
        binary and ``perfspect`` denied the node lease are different facts, and a
        reader who sees only "3 of 8 active" cannot tell which curve to trust.
        Lists of pairs rather than a dict so the JSON round-trips without
        key-order surprises.
        """
        return {
            "measurements_active": list(self.measurements_active),
            "measurements_silent": [[n, r] for n, r in self.measurements_silent],
            "analyzers_emitted": list(self.analyzers_emitted),
            "analyzers_silent": [[n, r] for n, r in self.analyzers_silent],
            # Precomputed so a consumer cannot disagree with the CLI's amber/green
            # decision (`cli.py`'s `partial`) about the same run.
            "partial": bool(self.measurements_silent or self.analyzers_silent),
        }

    def as_lines(self) -> List[str]:
        """Two human-readable lines: one per plugin family."""
        def _fmt(silent: List[tuple]) -> str:
            return "; ".join(f"{n}: {r}" for n, r in silent)

        out = [
            f"measurements {len(self.measurements_active)}/{self.measurements_total} active"
            + (f" ({_fmt(self.measurements_silent)})" if self.measurements_silent else ""),
            f"analyzers {len(self.analyzers_emitted)}/{self.analyzers_total} emitted"
            + (f" ({_fmt(self.analyzers_silent)})" if self.analyzers_silent else ""),
        ]
        return out


def _measurement_skip_reason(probe: Any) -> str:
    """Best available explanation for a probe that emitted no records.

    Probes signal unavailability inconsistently — ``_available=False`` (l3_perf,
    perfspect), a ``skip_reason`` of its own (net, whose availability
    depends on the benchmark's environment rather than on the host), or no flag
    at all (the l1_* probes, which always work). We read whichever is present
    and otherwise report the honest thing: it was asked and produced nothing.
    """
    # Checked before _available: losing the node-layer election is a deliberate
    # refusal, not a broken host, and reporting it as "unavailable" would send a
    # reader off to install a profiler that is already installed and working.
    # Profile exclusion first: "you did not ask for this layer" is the primary
    # fact about the run, and it outranks both "unavailable on this host" and
    # "no records" — a reader told a layer produced nothing goes looking for a
    # broken probe, when the honest answer is that it was never registered.
    for attr in ("_profile_excluded", "_node_lease_denied", "_pmu_election_denied"):
        denied = getattr(probe, attr, None)
        if isinstance(denied, str) and denied:
            return denied
    if getattr(probe, "_available", True) is False:
        return "unavailable on this host (tool/driver/permission)"
    reason = getattr(probe, "skip_reason", None)
    if isinstance(reason, str) and reason:
        return reason
    return "no records for any span"


#: Analyzers that have their layers and still say nothing on a single run, and
#: why. "ran but emitted no verdict" is true of them but reads as a defect;
#: the real reason is scope, and the hint names the command that has it.
_SILENT_ANALYZER_HINTS = {
    "phase_profiler": "no phase-tagged spans (synthetic workloads have none; use terminal-bench or swe-bench)",
    "scaling": "single-run scope (scaling needs a multi-density sweep: agentsysperf sweep run, "
               "or run-streams --rungs then agentsysperf sweep import)",
}


def _analyzer_skip_reason(
    analyzer: Any, layers_present: set, failed: Optional[str],
) -> str:
    """Why an analyzer emitted no verdict."""
    if failed is not None:
        return f"failed: {failed}"
    required = getattr(analyzer, "input_layers", None)
    if required:
        missing = sorted(set(required) - layers_present)
        if missing:
            return f"needs layer(s) {', '.join(missing)}"
    hint = _SILENT_ANALYZER_HINTS.get(getattr(analyzer, "name", ""))
    if hint:
        return hint
    return "ran but emitted no verdict"


def _compute_coverage(
    *,
    measurements: dict,
    analyzers: dict,
    records: Sequence[Any],
    verdicts: Sequence[Any],
    analyzer_errors: dict,
    analyzers_skipped: Optional[str] = None,
) -> RunCoverage:
    """Reconcile discovered plugins against what they actually produced.

    ``analyzers_skipped`` is why no analyzer ran at all, when none did.
    """
    layers_present = {r.layer for r in records}

    active, silent = [], []
    for name, probe in sorted(measurements.items()):
        # Two probes may share a layer (l3_perf and l3_cgroup both write "l3"), so a
        # present layer does not by itself prove THIS probe ran: one the profile left
        # out, or that lost the node election, is silent whatever its layer shows.
        denied = any(isinstance(getattr(probe, a, None), str) and getattr(probe, a)
                     for a in ("_profile_excluded", "_node_lease_denied", "_pmu_election_denied"))
        if getattr(probe, "layer", None) in layers_present and not denied:
            active.append(name)
        else:
            silent.append((name, _measurement_skip_reason(probe)))

    spoke = {getattr(v, "analyzer_name", None) for v in verdicts}
    emitted, quiet = [], []
    for name, an in sorted(analyzers.items()):
        if name in spoke or getattr(an, "name", None) in spoke:
            emitted.append(name)
        else:
            quiet.append((
                name,
                analyzers_skipped
                or _analyzer_skip_reason(an, layers_present, analyzer_errors.get(name)),
            ))

    return RunCoverage(
        measurements_active=active, measurements_silent=silent,
        analyzers_emitted=emitted, analyzers_silent=quiet,
    )


def _run_task_params(adapter: Any) -> frozenset:
    """Parameter names accepted by adapter.run_task (cached per class)."""
    import inspect
    cache = _run_task_params.__dict__.setdefault("_cache", {})
    cls = type(adapter)
    if cls not in cache:
        cache[cls] = frozenset(inspect.signature(adapter.run_task).parameters)
    return cache[cls]


def _resolve_run_id(cfg: RunConfig, stamp: int) -> str:
    if cfg.run_id:
        return cfg.run_id
    run_id = f"{cfg.benchmark.replace('/', '-')}_{stamp}"
    # An Indexed Job's pods (the chart's fan-out) start together, so they share this
    # one-second stamp; into a shared store the second would be refused as another
    # host's run. Kubernetes sets the completion index in every such pod.
    shard = os.environ.get("JOB_COMPLETION_INDEX")
    return f"{run_id}_shard{shard}" if shard else run_id


_BUILTIN_ALIASES = {
    "terminal-bench": "terminal_bench",
    "synthetic-cpu": "synthetic_cpu",
}


def _benchmark_key(name: str) -> str:
    """Entry-point name for a ``--benchmark`` value (dashes or underscores)."""
    return _BUILTIN_ALIASES.get(name, name.replace("-", "_"))


def _benchmark_entry_points() -> dict:
    """{entry-point name: EntryPoint} for installed benchmark adapters."""
    from importlib.metadata import entry_points

    from agentsysperf.protocols import ENTRY_POINT_BENCHMARKS
    return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_BENCHMARKS)}


def _load_benchmark_class(name: str):
    """Load the adapter class registered for ``name``, or raise listing what is.

    Unlike ``discover_benchmarks()`` this does not swallow import errors: the
    user asked for THIS benchmark, so a broken plugin must say why.
    """
    eps = _benchmark_entry_points()
    key = _benchmark_key(name)
    if key not in eps:
        installed = ", ".join(sorted(eps)) or "none"
        raise ValueError(
            f"benchmark {name!r} is not installed (installed: {installed}). "
            f"Adapters register under the 'agentsysperf.benchmarks' entry-point group."
        )
    return eps[key].load()


def _uses_llm(cfg: RunConfig) -> bool:
    """Whether this run drives a real model.

    Single source of truth for both the invoker choice and the recorded
    metadata: ``RunConfig.model`` carries a default whether or not a model is
    ever called, so recording it unconditionally stamped every synthetic run
    with a model it never invoked — visible in `db ls` and every report.
    Plugin adapters opt out with a class attribute ``uses_llm = False``.
    """
    key = _benchmark_key(cfg.benchmark)
    if key == "synthetic_cpu":
        return False
    try:
        cls = _load_benchmark_class(cfg.benchmark)
    except Exception:
        return True
    return bool(getattr(cls, "uses_llm", True))


def _uses_harbor_dataset(cfg: RunConfig) -> bool:
    """Whether the run's tasks come from a Harbor dataset.

    Synthetic tasks are generated in-process, so stamping a dataset name on them
    would be the same class of lie as stamping a model on a run that never
    called one.
    """
    return _harbor_benchmark(cfg.benchmark) is not None


def _record_upstream(cfg: RunConfig, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The model endpoint a ``--record`` run's proxy forwards to: the flag's, else the
    environment's in litellm's order. ``OPENAI_API_BASE`` too: it is the one the toolkit's
    contract sets, and a live run already falls back to it."""
    env = os.environ if env is None else env
    return cfg.upstream or env.get("OPENAI_BASE_URL") or env.get("OPENAI_API_BASE")


def _llm_endpoint(cfg: RunConfig) -> str:
    """Where this run's model calls go, for the run header. Never the key."""
    if cfg.replay_mode == "replay":
        return "local replay proxy (no LLM calls)"
    default = "https://api.openai.com/v1 (default)"
    if cfg.replay_mode == "record":
        upstream = _record_upstream(cfg) or default
        return f"{upstream} via the local record proxy"
    return (cfg.api_base or os.environ.get("OPENAI_API_BASE")
            or os.environ.get("OPENAI_BASE_URL") or default)


def _llm_path(cfg: RunConfig) -> Optional[llm_path.LLMPath]:
    """The path this run's model calls take (:mod:`agentsysperf.agent_loops.llm_path`), or
    None for a run that calls no model (synthetic, or a replay, whose calls go to the local
    proxy). Raises ValueError on a contract value it does not know.

    The base URL is the one litellm would call: the flag's, else ``OPENAI_BASE_URL``, else
    ``OPENAI_API_BASE``; under ``--record``, the upstream the proxy forwards to. Read before
    the record proxy repoints the environment at itself.
    """
    if not _uses_llm(cfg) or cfg.replay_mode == "replay":
        return None
    env = os.environ
    if cfg.replay_mode == "record":
        base = _record_upstream(cfg, env)
    else:
        base = cfg.api_base or env.get("OPENAI_BASE_URL") or env.get("OPENAI_API_BASE")
    return llm_path.resolve(base, env)


def _print_run_header(cfg: RunConfig, specs: Sequence[Any], *,
                      agent_name: str, agent_locus: str, cache_bypass: bool = False) -> None:
    """The run's shape, before the first task starts.

    A Harbor task spends its first minutes in a Docker build or a pod pull with
    nothing on the terminal, which looks like a hang; say what the wait is. Only
    when ``cfg.progress`` (``agentsysperf run``): workers and pods stay silent.
    """
    mode = {"record": "recording", "replay": "replaying"}.get(cfg.replay_mode, "live")
    n = len(specs)
    print(f"Running {cfg.benchmark} ({n} task{'s' if n != 1 else ''}, mode={mode})", flush=True)
    if _uses_llm(cfg):
        print(f"  LLM endpoint: {_llm_endpoint(cfg)}", flush=True)
        path = _llm_path(cfg)
        if path is not None and path.path_class:
            source = llm_path.PATH_KEY if path.source == "contract" else "the base URL"
            print(f"  LLM path: {path.path_class} (from {source})"
                  + ("; the gateway's response cache is bypassed" if cache_bypass else ""),
                  flush=True)
        print(f"  Model: {cfg.model}", flush=True)
        print(f"  Agent: {agent_name} ({agent_locus})", flush=True)
    if _uses_harbor_dataset(cfg) and n:
        # The environment decides the wait, not the benchmark name: a sandbox pod
        # pulls the task image; Docker builds it.
        if "environment_factory" in (cfg.adapter_kwargs or {}):
            print("  (each task: sandbox pod provisioning -> agent turns -> score)", flush=True)
        else:
            print("  (each task: Docker build -> agent turns -> score; first task is slowest)",
                  flush=True)


#: Constructor kwargs an invoker class may accept, filtered to what it declares.
#: An invoker needs the run's model and turn limit; one that takes neither (the
#: no-op) must not be handed them. ``api_base``/``api_key`` route the LLM through
#: a gateway: Terminus-2 declares only ``api_base`` (its key comes via env), the
#: no-op declares none, LiteLLM declares both — the signature filter below hands
#: each exactly what it accepts. ``progress`` is the turn heartbeat: LiteLLM
#: declares it, the no-op and Terminus-2 (whose turns run in the pod) do not.
_INVOKER_KWARGS = ("model", "max_turns", "temperature", "api_base", "api_key", "progress")


def _default_agent_name(cfg: RunConfig) -> str:
    """Which invoker a run uses when the caller names none.

    Unchanged behaviour: synthetic needs no LLM, everything else drives LiteLLM.
    Named rather than branched inline so the choice is recordable — ADR 0001's
    "the agent is a recorded parameter" cannot hold while the parameter exists
    only as an if/else.
    """
    return "litellm" if _uses_llm(cfg) else "noop"


def _build_invoker(cfg: RunConfig):
    """Resolve the run's agent invoker through the entry-point group.

    Was a hardcoded if/else with no entry-point group, so a third party could
    not register an agent at all. Now discovered by name, with the historical
    choice as the default so no existing caller changes behaviour.

    Constructed here rather than by ``_discover`` because only this function has
    the run configuration — see :func:`~agentsysperf.protocols.discover_agent_invokers`.
    """
    import inspect

    from agentsysperf.protocols import discover_agent_invokers

    name = cfg.agent or _default_agent_name(cfg)
    available = discover_agent_invokers()
    if name not in available:
        raise ValueError(
            f"unknown agent invoker {name!r}; installed: "
            f"{', '.join(sorted(available)) or '(none)'}. Register one under the "
            f"'agentsysperf.agent_invokers' entry-point group."
        )
    cls = available[name]
    try:
        params = frozenset(inspect.signature(cls).parameters)
    except (TypeError, ValueError):
        params = frozenset()
    kwargs = {}
    for key in _INVOKER_KWARGS:
        if key in params:
            kwargs[key] = 0.0 if key == "temperature" else getattr(cfg, key)
    if "bypass_gateway_cache" in params:
        # Only on a LiteLLM path: another endpoint may refuse the unknown request field.
        path = _llm_path(cfg)
        kwargs["bypass_gateway_cache"] = bool(path is not None and path.litellm_proxy)
    invoker = cls(**kwargs)
    # Declared by the invoker, not guessed from its name: a driver-side loop and
    # an in-pod CLI exec produce non-comparable rows, and only the invoker knows
    # which it is. Defaults to "driver" for invokers predating the attribute.
    locus = getattr(invoker, "execution_locus", "driver")
    return invoker, name, locus


_harbor_task_cache: dict[tuple[Any, ...], list[Any]] = {}
# Provenance of the last load per (dataset, ref): the resolved pin and how many
# tasks admission refused. Kept next to the task cache so it survives the
# memoised path, and read by _run_metadata so a stored run says which dataset
# revision produced it.
_harbor_dataset_meta: dict[tuple[str, str], dict[str, Any]] = {}


def harbor_dataset_meta(dataset_name: str, ref: Optional[str]) -> dict[str, Any]:
    """What this process's last load of *dataset_name* at *ref* recorded; ``{}`` if none."""
    return dict(_harbor_dataset_meta.get((dataset_name, ref or ""), {}))


def _load_harbor_tasks_cached(
    *,
    dataset_name: str,
    ref: Optional[str],
    task_names: Optional[Sequence[str]],
    limit: Optional[int],
) -> list[Any]:
    """Resolve Harbor metadata once per process for identical task requests."""
    from agentsysperf.benchmarks.harbor_dataset import load_harbor_dataset
    from agentsysperf.benchmarks.harbor_task import tasks_from_load

    key = (dataset_name, ref, tuple(task_names) if task_names else None, limit)
    if key not in _harbor_task_cache:
        load = load_harbor_dataset(
            dataset_name=dataset_name,
            ref=ref,
            task_names=list(task_names) if task_names else None,
            limit=limit,
        )
        _harbor_dataset_meta[(dataset_name, ref or "")] = {
            "dataset_resolved_ref": load.resolved_ref or None,
            "dataset_tasks_skipped": len(load.skipped),
            "dataset_skip_reasons": load.skip_counts or None,
        }
        _harbor_task_cache[key] = tasks_from_load(load)
    return _harbor_task_cache[key]


def _build_adapter_and_tasks(cfg: RunConfig):
    """Return (adapter, task_specs). Selection: --tasks > --num-tasks > --full."""
    if cfg.benchmark == "synthetic_cpu":
        from agentsysperf.benchmarks.synthetic_cpu import SyntheticCpuAdapter
        adapter = SyntheticCpuAdapter()
        limit = None if cfg.full else (cfg.num_tasks or None)
        specs = list(adapter.list_tasks(include=cfg.tasks, limit=limit))
        return adapter, specs

    spec_entry = _harbor_benchmark(cfg.benchmark)
    if spec_entry is not None:
        # Bare task names — the loader matches on the name without its org
        # prefix, so this works for any dataset, not just terminal-bench/*.
        names = [name.split("/")[-1] for name in cfg.tasks] if cfg.tasks else None
        limit = None if cfg.full else (cfg.num_tasks or 5)
        harbor_tasks = list(cfg.preresolved_tasks) if cfg.preresolved_tasks is not None else (
            _load_harbor_tasks_cached(
                dataset_name=cfg.dataset_name,
                ref=cfg.dataset_ref,
                task_names=names,
                limit=None if names else limit,
            )
        )
        adapter = spec_entry.adapter_class()(
            dataset_loader=lambda: harbor_tasks,
            **dict(cfg.adapter_kwargs or {}),
        )
        specs = list(adapter.list_tasks(limit=None if names else limit))
        if names:
            by_name = {spec.id.split("/")[-1]: spec for spec in specs}
            missing = [name for name in names if name not in by_name]
            if missing:
                raise ValueError(f"{cfg.benchmark} task(s) not found: {missing}")
            specs = [by_name[name] for name in names]
        return adapter, specs

    return _build_plugin_adapter_and_tasks(cfg)


def _build_plugin_adapter_and_tasks(cfg: RunConfig):
    """Any installed adapter: construct from its entry point, list its tasks.

    ``adapter_kwargs`` go to the adapter's constructor. ``--tasks`` names must
    all resolve: an adapter whose include filter silently drops a name would
    otherwise run a smaller set than was asked for.
    """
    cls = _load_benchmark_class(cfg.benchmark)
    adapter = cls(**dict(cfg.adapter_kwargs or {}))
    limit = None if cfg.full else (cfg.num_tasks or 5)
    specs = list(adapter.list_tasks(
        include=list(cfg.tasks) if cfg.tasks else None,
        limit=None if cfg.tasks else limit,
    ))
    if cfg.tasks:
        def _matches(spec, name):
            return spec.id == name or spec.id.split("/")[-1] == name.split("/")[-1]
        missing = [n for n in cfg.tasks if not any(_matches(s, n) for s in specs)]
        if missing:
            raise ValueError(f"{cfg.benchmark} task(s) not found: {missing}")
        specs = [s for s in specs if any(_matches(s, n) for n in cfg.tasks)]
    if not specs:
        raise ValueError(f"{cfg.benchmark}: adapter listed no tasks")
    return adapter, specs


def _prepare_profile(cfg: RunConfig):
    """Resolve, check and arm the run's optimization profile.

    Returns ``(profile, telemetry, metadata)``. Everything that can be checked
    before any task runs is checked here and raises ProfileNotSatisfied:
    the ISA prerequisite (apply()), the declared host settings, and that some
    installed telemetry advertises every engagement counter. Counter
    engagement itself is sampled during the run (_EngagementProbe).
    """
    from agentsysperf.optimization_profiles.host_state import read_host_state

    state = read_host_state()
    if cfg.optimization_profile is None:
        return None, None, {
            "optimization_profile": None,
            "tuning_control": {"mode": "uncontrolled", "host_state": state},
        }

    from agentsysperf.optimization_profiles._base import UnsupportedProfileError
    from agentsysperf.protocols import (
        discover_hardware_telemetry, discover_optimization_profiles,
    )

    profiles = discover_optimization_profiles()
    prof = profiles.get(cfg.optimization_profile)
    if prof is None:
        raise ProfileNotSatisfied(
            f"optimization profile {cfg.optimization_profile!r} is not installed "
            f"(installed: {', '.join(sorted(profiles)) or 'none'})"
        )
    try:
        applied = prof.apply(sut_config={})
    except UnsupportedProfileError as e:
        raise ProfileNotSatisfied(str(e)) from e

    failures = (prof.host_state_failures(state)
                if hasattr(prof, "host_state_failures") else [])
    if failures:
        raise ProfileNotSatisfied(
            f"host is not in the state profile {cfg.optimization_profile!r} declares; "
            f"refusing to label this run with it:\n  - " + "\n  - ".join(failures)
        )

    spec = getattr(prof, "SPEC", None)
    wanted = list(getattr(spec, "verify_counters", {}) or {})
    telemetry = None
    if wanted:
        for tel in discover_hardware_telemetry().values():
            if set(wanted) <= set(getattr(tel, "available_events", ()) or ()):
                telemetry = tel
                break
        if telemetry is None:
            raise ProfileNotSatisfied(
                f"optimization profile {cfg.optimization_profile!r} must prove engagement via "
                f"{', '.join(wanted)}, and no installed HardwareTelemetryPlugin "
                f"advertises all of them (`agentsysperf telemetry list`). "
                f"An unverifiable profile is not applied (abort, don't degrade)."
            )
    return prof, telemetry, {
        "optimization_profile": cfg.optimization_profile,
        "tuning_control": {
            "mode": "controlled",
            "profile": cfg.optimization_profile,
            "vendor": getattr(spec, "vendor", None),
            "axes": applied.get("profile_axes"),
            "host_state_expected": dict(getattr(spec, "host_state", {}) or {}),
            "host_state": state,
            "engagement_counters": wanted,
        },
    }


class _EngagementProbe:
    """Sample a profile's engagement counters once, while tasks are running.

    Counters read after the workload has finished measure an idle host, so
    the sample is taken on a side thread ``warmup_s`` into the first task.
    """

    def __init__(self, prof: Any, telemetry: Any, run_id: str, warmup_s: float = 5.0):
        import threading

        self.result: Optional[dict] = None
        self._prof, self._tel, self._run_id = prof, telemetry, run_id
        self._warmup_s = warmup_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "_EngagementProbe":
        self._thread.start()
        return self

    def _run(self) -> None:
        if self._stop.wait(self._warmup_s):
            return
        try:
            self.result = self._prof.verify_engaged(
                telemetry=self._tel, run_id=self._run_id, warmup_done=True)
        except Exception as e:  # noqa: BLE001 — recorded as not engaged
            self.result = {"engaged": False, "failures": [f"verify_engaged raised: {e}"]}

    def finish(self) -> Optional[dict]:
        self._stop.set()
        self._thread.join(timeout=60)
        return self.result


def _screen_dataset_slice(cfg: RunConfig, specs: List[Any]) -> Tuple[List[Any], RunConfig]:
    """*specs* minus the tasks the shipped image screen did not pass, and *cfg* recording it.

    A ``-n``/``--full`` slice is the dataset's choice, not the operator's, so it is
    trimmed the way the dataset loader's own refusals trim it (the run can hold fewer
    tasks than ``-n``), said on the terminal, and recorded. A slice with nothing left is
    refused before any Sandbox is created.
    """
    from agentsysperf import image_screen

    names = [spec.id.split("/")[-1] for spec in specs]
    selection = image_screen.select(names, source=image_screen.DATASET_SLICE, image=True,
                                    dataset=cfg.dataset_name)
    for line in selection.notes():
        logger.warning("%s", line)
    if not selection.tasks:
        raise ValueError(selection.refusal())
    kept = set(selection.tasks)
    return ([spec for spec, name in zip(specs, names) if name in kept],
            dataclasses.replace(cfg, task_selection=selection.metadata()))


def _read_first_line(path: str) -> Optional[str]:
    """Read a single sysfs/procfs value, or None if unreadable."""
    try:
        with open(path) as f:
            return f.read().strip()
    except (IOError, OSError):
        return None


def _env_fingerprint() -> dict:
    """Capture the tuning knobs that change measured numbers.

    Recorded so a run can be interpreted (and compared) later: a benchmark
    collected under governor=powersave is not comparable to one under
    performance, and perf_event_paranoid silently determines whether hardware
    counters were available at all. Warn-only — a misconfigured host still
    runs, but the run says so.
    """
    env: dict = {}

    governor = _read_first_line(
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    )
    if governor:
        env["cpu_governor"] = governor
        if governor != "performance":
            logger.warning(
                "cpu_governor=%s (not 'performance') — frequency will vary "
                "during measurement. Run `agentsysperf preflight --fix` to set "
                "it. Recorded in run provenance.",
                governor,
            )

    paranoid = _read_first_line("/proc/sys/kernel/perf_event_paranoid")
    if paranoid is not None:
        env["perf_event_paranoid"] = paranoid
        try:
            if int(paranoid) > 1:
                logger.warning(
                    "perf_event_paranoid=%s on THIS node (need <=1) — the node-wide "
                    "counter layers run here (l3_perf, PerfSpect) will collect nothing. "
                    "l3_cgroup is unaffected: it counts on the sandbox node through its "
                    "observer. Recorded in run provenance.",
                    paranoid,
                )
        except ValueError:
            pass

    # Governor across EVERY policy, not just cpu0. A partial switch looks
    # identical to a clean one in any single-CPU spot check, and a run whose
    # cores were half powersave is not one measurement. Measured here as
    # "384 performance"; anything else is reported spelled out.
    all_governors = _governor_histogram()
    if all_governors:
        env["cpu_governor_all"] = all_governors
        if len(all_governors) > 1:
            logger.warning(
                "cpu governors are NOT uniform across policies (%s) — a run whose "
                "cores were in different power states is not one measurement. "
                "Recorded in run provenance.",
                ", ".join(f"{g}={n}" for g, n in sorted(all_governors.items())),
            )

    watchdog = _read_first_line("/proc/sys/kernel/nmi_watchdog")
    if watchdog is not None:
        env["nmi_watchdog"] = watchdog

    # Turbo/boost, tried on BOTH paths. `intel_pstate/no_turbo` exists only under
    # the Intel P-state driver; `cpufreq/boost` is the generic one (and what an
    # AMD host exposes). A benchmark that records turbo only on Intel silicon
    # leaves the field blank in exactly the comparison where it matters.
    no_turbo = _read_first_line("/sys/devices/system/cpu/intel_pstate/no_turbo")
    boost = _read_first_line("/sys/devices/system/cpu/cpufreq/boost")
    if no_turbo is not None:
        env["turbo_enabled"] = no_turbo == "0"
        env["turbo_source"] = "intel_pstate/no_turbo"
    elif boost is not None:
        env["turbo_enabled"] = boost == "1"
        env["turbo_source"] = "cpufreq/boost"

    # SMT. Derivable from logical/physical in the platform block, but read
    # directly because "2 threads per core exist" and "SMT is active now" are
    # different facts and only the second one affects a measurement.
    smt_active = _read_first_line("/sys/devices/system/cpu/smt/active")
    if smt_active is not None:
        env["smt_active"] = smt_active == "1"
    smt_control = _read_first_line("/sys/devices/system/cpu/smt/control")
    if smt_control is not None:
        env["smt_control"] = smt_control

    kernel = _uname_release()
    if kernel:
        env["kernel_release"] = kernel

    # Microcode revision. Mitigations shipped in microcode change measured
    # performance materially, so two runs on the same SKU at different revisions
    # are not automatically comparable.
    ucode = _read_first_line("/sys/devices/system/cpu/cpu0/microcode/version")
    if ucode:
        env["microcode"] = ucode

    # A digest, not the 17 files: which mitigations are actually active is a
    # first-order performance fact and it differs by vendor, but the full text is
    # long and unstable across kernels. The count of non-"Not affected" entries
    # plus their names is enough for a reader to ask the right follow-up.
    mitigations = _active_mitigations()
    if mitigations is not None:
        env["mitigations_active"] = mitigations

    cpuset = _self_cpuset()
    if cpuset:
        env["cpuset_allowed"] = cpuset

    return env


def _governor_histogram() -> dict:
    """``{governor: count}`` over every cpufreq policy, or ``{}`` if unreadable."""
    out: dict = {}
    try:
        import glob
        paths = glob.glob("/sys/devices/system/cpu/cpufreq/policy*/scaling_governor")
    except Exception:
        return out
    for path in paths:
        g = _read_first_line(path)
        if g:
            out[g] = out.get(g, 0) + 1
    return out


def _uname_release() -> Optional[str]:
    try:
        return os.uname().release
    except Exception:
        return None


def _active_mitigations() -> Optional[list]:
    """Names of CPU vulnerabilities this kernel reports as anything but clean.

    ``None`` when the directory is unreadable — absent means "not recorded", which
    is not the same as "no mitigations active".
    """
    try:
        import glob
        paths = glob.glob("/sys/devices/system/cpu/vulnerabilities/*")
    except Exception:
        return None
    if not paths:
        return None
    out = []
    for path in sorted(paths):
        val = _read_first_line(path) or ""
        if val and not val.startswith("Not affected"):
            out.append(os.path.basename(path))
    return out


def _self_cpuset() -> Optional[str]:
    """The CPUs this process may run on, as a range string.

    A run confined to a cpuset has a different denominator from one that was not,
    and nothing else in the metadata says which.
    """
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except Exception:
        return None
    if not cpus:
        return None
    parts, start, prev = [], cpus[0], cpus[0]
    for c in cpus[1:] + [None]:
        if c is not None and c == prev + 1:
            prev = c
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        if c is not None:
            start = prev = c
    return ",".join(parts)


#: What an Istio ambient mesh puts in an enrolled pod's network namespace: ztunnel's
#: listeners for outbound capture, inbound plaintext and inbound HBONE.
_ZTUNNEL_PORTS = frozenset({15001, 15006, 15008})
#: What an Envoy sidecar listens on there and ztunnel does not (health, Prometheus).
_SIDECAR_PORTS = frozenset({15021, 15090})


def _listening_ports(paths: Sequence[str] = ("/proc/net/tcp", "/proc/net/tcp6")) -> Optional[set]:
    """TCP ports in LISTEN in this process's network namespace; None when none is readable."""
    ports: set = set()
    read = False
    for path in paths:
        try:
            lines = Path(path).read_text().splitlines()[1:]
        except OSError:
            continue
        read = True
        for line in lines:
            fields = line.split()
            if len(fields) > 3 and fields[3] == "0A":     # st 0A = TCP_LISTEN
                try:
                    ports.add(int(fields[1].rsplit(":", 1)[1], 16))
                except (IndexError, ValueError):
                    continue
    return ports if read else None


def _istio_ambient() -> Optional[bool]:
    """Whether this pod's traffic goes through an Istio ambient mesh's ztunnel.

    Read from the pod's own network namespace, not from a namespace label it may not
    honour: ztunnel opens its listeners (15001, 15006, 15008) inside every pod it
    captures, and a pod labelled out of the mesh has none. The mesh is on both the
    ``reason`` hop (to the gateway) and the ``act`` hop (to the router). None when the
    socket tables are unreadable.
    """
    ports = _listening_ports()
    if ports is None:
        return None
    return _ZTUNNEL_PORTS <= ports and not (_SIDECAR_PORTS & ports)


#: The contract's placement keys worth keeping with a run. Not its URLs (cluster
#: facts, not run facts) and never its secrets (those arrive as separate env, not here).
#: AGENTSYSPERF_NRI_OWNER says whose CPU policy placed the pods (pool.NRI_OWNER_ENV).
_CONTRACT_PLACEMENT_KEYS = ("AGENTSYSPERF_NODE_SELECTOR", "AGENTSYSPERF_SANDBOX_NODES",
                            "AGENTSYSPERF_SANDBOX_POOL", "AGENTSYSPERF_TOLERATIONS",
                            "AGENTSYSPERF_NRI_OWNER")


def _provenance() -> Optional[dict]:
    """What produced this run, from the environment a toolkit Job runs in.

    A stored number is reproducible only with the build that measured it and the
    cluster shape it ran on. ``agentsysperf_version`` is the distribution's version,
    which does not change between commits; the source ref, image, chart release and
    profile do. The contract (ConfigMap asp-cluster-env) reaches the driver as env, so
    this costs no API call. None on a host run, where none of it applies.

    The run names what ran, and the contract's account only where it differs, because
    a Job can run another image than the contract's (``toolkit.image``,
    ``devRepoMount.image``). ``driver_image`` is AGENTSYSPERF_DRIVER_IMAGE where the
    chart set it to the image this container runs, over the envFrom copy
    (storage.provenance.chart_sets_driver_image); the contract's
    (AGENTSYSPERF_CONTRACT_DRIVER_IMAGE) is kept as ``contract_driver_image`` when it is
    another. Under an older chart, or a Job no chart rendered, AGENTSYSPERF_DRIVER_IMAGE
    is the contract's whatever ran: it is kept as ``contract_driver_image``, and no
    ``driver_image`` is recorded. ``source_ref`` is the ref the running image was built
    from (AGENTSYSPERF_IMAGE_SOURCE_REF, its own build argument, deploy/driver/Dockerfile),
    else the contract's AGENTSYSPERF_SOURCE_REF where the pod is known to run the
    contract's image; for any other image that ref names another build. The contract's
    ref is kept as ``contract_source_ref`` when it is not the ``source_ref``. Records
    written before 2.0.0rc5 are read with storage.provenance.built_from.
    """
    from agentsysperf.storage.provenance import chart_sets_driver_image

    e = os.environ.get
    contract_ref = e("AGENTSYSPERF_SOURCE_REF") or None
    image_ref = _image_source_ref()
    chart = e("AGENTSYSPERF_CHART") or None
    if chart_sets_driver_image(chart):
        image = e("AGENTSYSPERF_DRIVER_IMAGE") or None
        contract_image = e("AGENTSYSPERF_CONTRACT_DRIVER_IMAGE") or None
    else:   # the envFrom copy: the contract's, not necessarily what ran
        image, contract_image = None, e("AGENTSYSPERF_DRIVER_IMAGE") or None
    if not (contract_ref or image_ref or image or contract_image or chart):
        return None
    contracts_image = bool(image and image == contract_image)
    source_ref = image_ref or (contract_ref if contracts_image else None)
    profile = e("AGENTSYSPERF_PROFILE", "")
    out = {
        "source_ref": source_ref,
        "contract_source_ref": contract_ref if contract_ref != source_ref else None,
        "driver_image": image,
        "contract_driver_image": None if contracts_image else contract_image,
        "chart": chart,                                    # <name>-<version>, from the Job
        "release": e("AGENTSYSPERF_RELEASE") or None,      # <helm release>/<revision>
        # deploy/cluster profile: "<cluster> sha=<sha> commit=<rev>", published by apply.sh
        "profile": profile or None,
        "contract": {k: e(k) for k in _CONTRACT_PLACEMENT_KEYS if e(k)} or None,
        "driver_node": e("NODE_NAME") or None,
        "driver_pod": e("POD_NAME") or None,
        # Whether the driver pod is in an Istio ambient mesh, read from its own sockets.
        "mesh_ambient": _istio_ambient(),
        "dashboard_url": e("AGENTSYSPERF_DASHBOARD_URL") or None,
        # Set by the dashboard's launcher: which experiment package and choices, and who
        # pressed Start. Absent for a helm install from a shell.
        "experiment": _json_env("AGENTSYSPERF_EXPERIMENT"),
    }
    return {k: v for k, v in out.items() if v is not None}


def _suite_version() -> Optional[str]:
    """Which build of the suite produced these numbers (the installed distribution).

    Migration 0004 promoted a column for this and nothing ever wrote it:
    `agentsysperf_version` was NULL on all 83 runs in the local store. A benchmark result
    that cannot name the code that measured it is not reproducible, whatever else it
    records. None (not "unknown") when the distribution is not installed: an absent value
    reads as "not recorded", which is true; a placeholder string would sort and group as
    if it were a version.
    """
    try:
        from importlib.metadata import version as _dist_version
        return _dist_version("agentsysperf")
    except Exception:  # PackageNotFoundError, or a broken dist-info
        return None


def _image_source_ref() -> Optional[str]:
    """The source ref the running image was built from, or None.

    ``unknown`` is the Dockerfile's default, what an image built without
    ``--build-arg AGENTSYSPERF_SOURCE_REF`` carries: no ref, so not recorded as one."""
    ref = os.environ.get("AGENTSYSPERF_IMAGE_SOURCE_REF", "").strip()
    return ref if ref and ref != "unknown" else None


def _sandbox_stack(cfg: RunConfig) -> Optional[dict]:
    """The agent-sandbox client this run drove and the runtime it injects, or None when the
    tasks did not run in agent-sandbox pods (the k8s-sandbox engine).

    ``sdk`` is the installed ``k8s-agent-sandbox`` (None when it is not installed).
    ``runtime_image`` is the image whose runtime server an image-mode task pod serves; a
    pool-mode pod runs its template's image instead, which this does not know.
    """
    if (cfg.engine or {}).get("name") != "k8s-sandbox":
        return None
    from agentsysperf.benchmarks.environments.sandbox import DEFAULT_RUNTIME_IMAGE

    try:
        from importlib.metadata import version as _dist_version
        sdk: Optional[str] = f"k8s-agent-sandbox {_dist_version('k8s-agent-sandbox')}"
    except Exception:  # PackageNotFoundError: the sandbox extra is not installed
        sdk = None
    return {"sdk": sdk, "runtime_image": DEFAULT_RUNTIME_IMAGE}


def _json_env(name: str) -> Optional[dict]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return {"unparsed": raw[:200]}
    return value if isinstance(value, dict) else {"value": value}


def _run_metadata(
    cfg: RunConfig,
    stamp: int,
    *,
    profile: Any = None,
    profile_missing: Optional[Sequence[str]] = None,
    profile_unmet: Optional[Sequence[str]] = None,
    agent: Optional[str] = None,
    agent_execution_locus: Optional[str] = None,
    agent_max_tokens: Optional[int] = None,
    agent_max_failed_generations: Optional[int] = None,
    llm_cache_bypass: Optional[bool] = None,
) -> dict:
    sku = None
    platform_meta: dict = {}
    try:
        from agentsysperf.platform.detect import detect_platform
        p = detect_platform()
        sku = p.model_name
        import platform as _platform
        platform_meta = {
            "machine": _platform.machine(),
            "vendor": p.vendor,
            "microarchitecture": p.microarchitecture,
            "uarch_source": p.uarch_source,
            "cpu_family": p.cpu_family,
            "cpu_model": p.cpu_model,
            "cpu_stepping": p.cpu_stepping,
            "physical_cores": p.physical_cores,
            "logical_cpus": p.logical_cpus,
            "sockets": p.sockets,
            "numa_nodes": p.numa_nodes,
            "dram_bw_total_gbs": p.dram_bw_total_gbs or None,
            "dram_bw_source": p.dram_bw_source,
        }
    except Exception:
        logger.debug("platform detection failed for run metadata", exc_info=True)

    env = {}
    try:
        env = _env_fingerprint()
    except Exception:
        logger.debug("environment fingerprint failed", exc_info=True)

    stream_scheduling = dict(cfg.stream_metadata or {}) or None
    budget = (cfg.adapter_kwargs or {}).get("resource_budget")
    numa_policy = None
    if budget is not None and budget.cpuset:
        numa_policy = f"cpuset:{budget.cpuset_str()}"
    elif stream_scheduling and stream_scheduling.get("mode") == "unpinned":
        numa_policy = "unpinned"
    # Which dataset revision produced these numbers. Without this a run is
    # unattributable the moment a second dataset (or a second revision of the
    # same one) is measured — the task ids alone do not say.
    dataset = (cfg.dataset_meta if cfg.dataset_meta is not None
               else harbor_dataset_meta(cfg.dataset_name, cfg.dataset_ref))
    path = _llm_path(cfg)

    return {
        "start_time": stamp,
        "benchmark_id": cfg.benchmark.replace("_", "-"),
        "agentsysperf_version": _suite_version(),
        "model": cfg.model if _uses_llm(cfg) else None,
        "hardware_sku": sku,
        "owner_id": os.environ.get("USER") or os.environ.get("USERNAME"),
        "owner_kind": "os_user",
        "host_id": _host_id(),
        "numa_policy": numa_policy,
        "stream_scheduling": stream_scheduling,
        # Where the tasks ran (agentsysperf.engines): name + how it was selected.
        "engine": dict(cfg.engine) if cfg.engine else None,
        # The agent-sandbox client and the runtime image-mode task pods serve, when the
        # tasks ran in agent-sandbox pods: a controller or SDK change moves provisioning.
        "sandbox_stack": _sandbox_stack(cfg),
        # The path the model calls took, by class (agent_loops/llm_path.py), and what the
        # contract says the gateway on it does: the guardrail and the response cache change
        # what `reason` measures. The class, never the URL; None when no model is called.
        # litellm_version is filled in from the responses when the run ends.
        "llm_path": path.metadata(cache_bypass=llm_cache_bypass) if path is not None else None,
        # Whether replayed responses waited out their recorded model latency.
        "replay_inject_latency": replay_inject_latency() if cfg.replay_mode == "replay" else None,
        "platform": platform_meta or None,
        "environment": env or None,
        # The build and cluster shape that produced the row (None on a host run).
        "provenance": _provenance(),
        # The measurement configuration this run was taken under. Persisted
        # because a cross-machine comparison is only checkable if a reader can
        # confirm the configuration held constant — and an unrecorded
        # configuration difference is indistinguishable from a hardware one.
        # None means no profile was requested (every discovered layer ran).
        # ADR 0001: the agent is a recorded parameter, never implied by which
        # file was run. It was implied by an if/else and stored nowhere, so no row
        # in the corpus names the agent that produced it — two runs by different
        # agents are indistinguishable in the database.
        "agent": agent,
        # Where that agent's loop executed. driver-side and in-pod agents produce
        # non-comparable rows (in-pod collapses reason+act into one exec and moves
        # the LLM client's CPU into the container), so this has to travel with the
        # result rather than be inferred from the agent's name.
        "agent_execution_locus": agent_execution_locus,
        # The agent's output budget per model turn, for an agent that has one. It
        # changes what a thinking model can do in a turn, and it can come from the
        # environment (AGENTSYSPERF_LLM_MAX_TOKENS), so it is recorded, not implied.
        "agent_max_tokens": agent_max_tokens,
        # How many turns in a row with no usable reply (a failed model call or an empty
        # reply) before the agent ran anything, or failed calls that were not the model's
        # own limit after it had, made a trial an error instead of a scored attempt. It
        # decides which trials count, and it can come from
        # AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS.
        "agent_max_failed_generations": agent_max_failed_generations,
        "measurement_profile": profile.as_metadata() if profile is not None else None,
        # Layers the profile asked for that are not installed here. Recorded
        # separately from "collected nothing": requested-and-absent and
        # never-requested are different facts about a run.
        "measurement_profile_missing": list(profile_missing or []) or None,
        # Whether the run actually met what its profile requires. False is the
        # load-bearing value: it marks a number as exploratory rather than
        # comparable, and it is recorded rather than merely warned about because
        # the warning scrolls past and the row does not.
        "measurement_profile_satisfied": (
            None if profile is None else not bool(profile_unmet)),
        "measurement_profile_unmet": list(profile_unmet or []) or None,
        "dataset_name": cfg.dataset_name if _uses_harbor_dataset(cfg) else None,
        "dataset_ref": cfg.dataset_ref,
        "dataset_resolved_ref": dataset.get("dataset_resolved_ref"),
        # Promoted column is the total; the per-reason breakdown stays in the
        # metadata JSON blob.
        "dataset_tasks_skipped": dataset.get("dataset_tasks_skipped"),
        "dataset_skip_reasons": dataset.get("dataset_skip_reasons"),
        # The task set the run was given (packaged default, named, or a dataset slice)
        # and, under image provisioning, the tasks the shipped image screen dropped and
        # any that AGENTSYSPERF_SANDBOX_SCREEN_OK let through. None = not recorded.
        "task_selection": dict(cfg.task_selection) if cfg.task_selection else None,
    }


def _host_id() -> str:
    """The driver's identity in ``runs.host_id``, which the store's foreign-run
    guard compares. Inside a pod the hostname is the pod name, new on every Job,
    so a re-run of the same run id reads as another host's;
    ``AGENTSYSPERF_HOST_ID`` names a driver that outlives its pods."""
    return os.environ.get("AGENTSYSPERF_HOST_ID", "").strip() or socket.gethostname()


def _refuse_a_foreign_run_id(store: Any, run_id: str) -> None:
    """Refuse *run_id* now if another host already recorded it.

    The store refuses the overwrite anyway, but only at persist time -- after
    every task has run, so the whole run's cluster time was spent to produce
    nothing. Same rule as the store: a NULL on either side is not a conflict.
    """
    row = store.get_run(run_id) if hasattr(store, "get_run") else None
    theirs, ours = (row or {}).get("host_id"), _host_id()
    if theirs and theirs != ours:
        from agentsysperf.storage.errors import StoreError

        raise StoreError(
            f"run_id {run_id!r} is already recorded by host {theirs!r}; this driver "
            f"is {ours!r}, so the run would be refused when it persisted. Give it a "
            f"distinct --run-id, delete the old run (agentsysperf db rm), or, if "
            f"this is the same driver in a new pod, set AGENTSYSPERF_HOST_ID={theirs}."
        )


def run_benchmark(cfg: RunConfig, *, store: Any = None, stamp: Optional[int] = None) -> RunSummary:
    """Execute a benchmark run, persisting to the canonical store.

    ``store`` defaults to open_store(store_dsn()); ``stamp`` is an epoch-seconds
    timestamp (injectable for deterministic run_ids in tests).

    A store this function opens, it closes; a caller's store is the caller's. The run
    context keeps a reference past return, so leaving the close to ``__del__`` held
    one Postgres connection per *task* until the worker process exited — a
    run-streams rung then needed a connection per task run, not per slot (measured:
    49 at N=16 over 50 task runs, against a server that allows 100).
    """
    if store is not None:
        return _run_benchmark(cfg, store=store, stamp=stamp)
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store
    store = open_store(store_dsn())
    try:
        return _run_benchmark(cfg, store=store, stamp=stamp)
    finally:
        store.close()


def _run_benchmark(cfg: RunConfig, *, store: Any, stamp: Optional[int]) -> RunSummary:
    stamp = stamp if stamp is not None else int(time.time())
    run_id = _resolve_run_id(cfg, stamp)
    _refuse_a_foreign_run_id(store, run_id)
    # Before any work: a contract value the path cannot be read from (ValueError) would
    # otherwise put the cache bypass where it does not belong, or leave it off.
    _llm_path(cfg)
    # Before anything is built: an unsatisfiable optimization profile must cost nothing.
    tuning_profile, tuning_telemetry, tuning_meta = _prepare_profile(cfg)
    adapter, specs = _build_adapter_and_tasks(cfg)
    if cfg.image_screen and not cfg.tasks:
        specs, cfg = _screen_dataset_slice(cfg, specs)
    invoker, agent_name, agent_locus = _build_invoker(cfg)
    measurements = discover_measurements()
    analyzers = discover_analyzers()

    # A profile narrows WHICH layers collect; `_elect_pmu_owner` in RunContext
    # still guarantees only one PMU layer runs, profile or not.
    from agentsysperf import profiles as _profiles

    profile = _profiles.resolve(cfg.profile)
    # Checked BEFORE any work: the point of refusing is to not spend an hour of
    # cluster time producing a number that cannot be used.
    profile_unmet = _profiles.unmet_requirements(profile, cfg)
    if profile_unmet and not cfg.allow_profile_mismatch:
        raise ValueError(
            "; ".join(profile_unmet)
            + " (or pass allow_profile_mismatch=True / --allow-profile-mismatch "
              "to run anyway — the run will be recorded as not meeting its profile)"
        )
    if profile_unmet:
        logger.warning(
            "running with UNMET profile requirements: %s — this run is recorded "
            "as measurement_profile_satisfied=False and must not be compared "
            "against runs that met the profile",
            "; ".join(profile_unmet),
        )
    active_measurements, profile_missing = _profiles.select(measurements, profile)
    # Coverage reports over the DISCOVERED set, so a layer the profile left out
    # must say so rather than appearing as one that ran and produced nothing.
    _active_ids = {id(m) for m in active_measurements}
    for _name, _probe in measurements.items():
        if id(_probe) not in _active_ids:
            try:
                _probe._profile_excluded = (
                    f"not selected by measurement profile {profile.name!r}"
                    if profile is not None else "not registered for this run"
                )
            except Exception:  # a probe that refuses the attribute gives no reason  # nosec B110
                pass

    # Computed ONCE and reused for both writes. It used to be called twice — at
    # RunContext construction and again in persist_run — which meant the
    # environment fingerprint was captured twice and the two copies could
    # disagree with each other (a governor changed mid-run would be recorded
    # both ways), and it made it possible for one call site to be updated
    # without the other. The fingerprint now names the configuration the run
    # STARTED under, which is the one the measurements were taken beneath.
    base_metadata = _run_metadata(
        cfg, stamp, profile=profile, profile_missing=profile_missing,
        profile_unmet=profile_unmet,
        agent=agent_name, agent_execution_locus=agent_locus,
        agent_max_tokens=getattr(invoker, "max_tokens", None),
        agent_max_failed_generations=getattr(invoker, "max_failed_generations", None),
        llm_cache_bypass=bool(getattr(invoker, "bypass_gateway_cache", False)),
    )
    base_metadata.update(tuning_meta)

    out = cfg.output_dir or Path(f"{_TMP}/agentsysperf_scratch/{run_id}")
    ctx = RunContext(
        run_id=run_id,
        measurements=active_measurements,
        output_dir=out,
        result_store=store,
        run_metadata=base_metadata,
    )
    invalid_reasons: List[str] = []

    # Optional replay/record proxy: point litellm at it via env (litellm reads
    # OPENAI_API_BASE/OPENAI_BASE_URL from the environment — no invoker change).
    proxy_cm = _maybe_proxy(cfg, log_path=cfg.proxy_log or out / "replay_proxy.log")

    task_results: List = []
    passed = 0
    execution_failures = 0
    oracle_failures = 0
    unscored_tasks = 0
    coverage: Optional[RunCoverage] = None
    orphaned: Optional[str] = None
    fatal: Optional[str] = None
    react_fallbacks: Dict[str, str] = {}
    stopped_early: Dict[str, str] = {}
    cache_hits: Dict[str, str] = {}
    guardrail_blocks: Dict[str, str] = {}
    litellm_versions: set = set()
    ex = cf.ThreadPoolExecutor(max_workers=1)
    if cfg.progress:
        _print_run_header(cfg, specs, agent_name=agent_name, agent_locus=agent_locus,
                          cache_bypass=bool(getattr(invoker, "bypass_gateway_cache", False)))
    try:
        with proxy_cm as proxy:
            if proxy is not None:
                os.environ.update(proxy.env)
                # Two hops with OPPOSITE proxy needs:
                #   1. litellm (here) -> local proxy (127.0.0.1): must BYPASS the
                #      corporate proxy.
                #   2. proxy subprocess -> upstream LLM (maybe external, e.g.
                #      Bedrock): must USE the corporate proxy (no direct egress).
                # So we KEEP HTTP(S)_PROXY (hop 2, in the subprocess) and only
                # ensure NO_PROXY lists the loopback host explicitly (hop 1), or
                # leave a * wildcard alone, since it already covers loopback.
                # The openai/httpx client honors an explicit host in NO_PROXY
                # even when it ignores the CIDR form (127.0.0.0/8).
                merged = _merge_no_proxy(["127.0.0.1", "localhost", proxy.host])
                os.environ["NO_PROXY"] = merged
                os.environ["no_proxy"] = merged
            probe = (_EngagementProbe(tuning_profile, tuning_telemetry, run_id).start()
                     if tuning_telemetry is not None else None)
            with ctx:
                for i, spec in enumerate(specs):
                    short = spec.id.split("/")[-1]
                    logger.info("▶ %s", short)
                    if cfg.progress:
                        # 0-based `i` stays: `specs[i + 1:]` below drives the orphan abort.
                        print(f"  [{i + 1}/{len(specs)}] {short} ...", end="", flush=True)
                    t0 = time.time()
                    result = None
                    with track_span(ctx, spec.id, kind=cfg.benchmark, node_id=short):
                        # run_context is TerminalBenchAdapter-specific (it threads
                        # StepTraces back); synthetic_cpu.run_task doesn't accept
                        # it. Pass only what the adapter's signature declares.
                        kw = {"agent_invoker": invoker}
                        if "run_context" in _run_task_params(adapter):
                            kw["run_context"] = ctx
                        fut = ex.submit(adapter.run_task, spec, **kw)
                        task_execution_failed = False
                        task_error = None
                        try:
                            result = fut.result(timeout=cfg.timeout_s)
                        except Exception as e:  # one bad task != dead run
                            task_execution_failed = True
                            # `cf.TimeoutError IS the builtin TimeoutError` on
                            # 3.11+, so a bare `except cf.TimeoutError` also
                            # swallows a TimeoutError raised INSIDE the task —
                            # e.g. agent-sandbox's 300s pod-readiness expiry,
                            # a provisioning failure that never ran the agent.
                            # That mislabelled it as our task cap and logged a
                            # timeout value the run never waited (900s for a
                            # 299s failure), discarding the real message.
                            # fut.done() is the discriminator: the waiter leaves
                            # the future RUNNING, whereas the task's own
                            # exception COMPLETES it.
                            if isinstance(e, cf.TimeoutError) and not fut.done():
                                task_error = f"task exceeded the {cfg.timeout_s}s cap"
                                logger.warning("  TIMEOUT after %ds — span still captured",
                                               cfg.timeout_s)
                                # Inside the span: the teardown is this task's cost.
                                if not _cancel_and_wait(adapter, spec, fut,
                                                        TASK_CANCEL_GRACE_S):
                                    orphaned = (
                                        f"{spec.id} still running {TASK_CANCEL_GRACE_S}s "
                                        f"after its {cfg.timeout_s}s timeout and cancel")
                            else:
                                task_error = f"{type(e).__name__}: {e}"
                                logger.warning("  ERROR (%s) — span still captured", task_error)
                    dur = time.time() - t0
                    fatal = ((result.extra or {}).get("abort_run") if result else None) or None
                    if task_execution_failed or result is None or result.error or fatal:
                        execution_failures += 1
                    elif (result.extra or {}).get("oracle_run") and not result.passed:
                        oracle_failures += 1
                    measured = (result.extra or {}).get("measured_s") if result else None
                    elapsed = (result.extra or {}).get("elapsed_s") if result else None
                    # Separate "the agent ran and did not pass" from "the task
                    # never started". Both were stored as passed=0, so a pod that
                    # died in provisioning counted against the pass rate exactly
                    # like a wrong answer. `error` is the adapter's own message
                    # when it returned one, else ours from the except block.
                    err = task_error or (result.error if result else None) or fatal
                    if task_execution_failed or result is None:
                        status = "error"
                    elif result.error or fatal:
                        status = "error"
                    elif _unscored(result):
                        # The agent ran and nothing scored it: an adapter that says so,
                        # or an oracle that was tried and reached no verdict (a verifier
                        # download that failed, no reward file). Its reward is the
                        # agent's self-report, so storing it would publish a 0 the
                        # benchmark never gave.
                        status = "unscored"
                        unscored_tasks += 1
                    else:
                        status = "scored"
                    # Counted only for a scored task. An unscored result's `passed` is
                    # the agent's self-report, and an errored one's verdict, if the
                    # oracle ran at all, judged a task the agent did not finish: the
                    # pass rate (taken over scored tasks) counts neither.
                    ok = bool(result and result.passed) and status == "scored"
                    passed += ok
                    fallback = (result.extra or {}).get("react_fallback") if result else None
                    if fallback:
                        react_fallbacks[result.task_id] = fallback
                    stopped = (result.extra or {}).get("stopped_early") if result else None
                    if stopped:
                        stopped_early[result.task_id] = stopped
                    gateway = (result.extra or {}) if result else {}
                    if gateway.get("gateway_cache_hits"):
                        cache_hits[result.task_id] = gateway["gateway_cache_hits"]
                    if gateway.get("guardrail_blocked"):
                        guardrail_blocks[result.task_id] = gateway["guardrail_blocked"]
                    litellm_versions.update(gateway.get("litellm_versions") or ())
                    if cfg.progress:
                        # From `status`, not `passed` alone: an unscored or never-started
                        # task must not read as a wrong answer.
                        label = ("PASS" if ok else "FAIL") if status == "scored" else status.upper()
                        mode = (" [ReACT fallback]" if fallback else "") + (
                            " [stopped early]" if stopped else "")
                        print(f" {label}{mode} ({dur:.1f}s)", flush=True)
                    task_results.append((
                        (result.task_id if result else spec.id),
                        {"passed": ok, "duration_s": measured if measured is not None else dur,
                         "elapsed_s": elapsed,
                         "reward": (result.reward if result and status == "scored" else None),
                         "status": status,
                         "error": err,
                         "num_turns": (result.extra or {}).get("num_turns") if result else None,
                         # The adapter reports this in extra; omitting it here left
                         # task_results.num_commands NULL for every run ever stored,
                         # which reads as "the agent ran no commands" rather than
                         # "nobody wrote the value down". The counts were only
                         # recoverable by counting */turn_*_cmd spans.
                         "num_commands": (result.extra or {}).get("num_commands") if result else None},
                    ))
                    abort = orphaned or fatal
                    if abort:
                        logger.error("  ABORT: %s", abort)
                        for rest in specs[i + 1:]:
                            execution_failures += 1
                            task_results.append((rest.id, {
                                "passed": False, "duration_s": None, "elapsed_s": None,
                                "reward": None, "status": "error",
                                "error": f"not run: {abort}", "num_turns": None,
                                "num_commands": None}))
                        break
            if probe is not None:
                engagement = probe.finish()
                base_metadata["tuning_control"]["engagement"] = engagement
                if not engagement or not engagement.get("engaged"):
                    why = "; ".join((engagement or {}).get("failures") or
                                    ["no engagement sample (run shorter than warmup)"])
                    invalid_reasons.append(f"optimization profile {cfg.optimization_profile!r} "
                                           f"did not verify as engaged: {why}")
            replay_meta: dict = {}
            if proxy is not None and getattr(proxy, "mode", None) == "replay":
                report = proxy.fetch_report()
                replay_meta["replay_validity"] = report
                invalid_reasons.extend(_replay_invalid_reasons(report))
            # ctx.stop() (on __exit__) already dual-wrote run+measurements+spans
            # via persist_run. Persist the task results + analyzer verdicts too
            # (the runner doesn't own those) in one transaction.
            if ctx.persist_error is not None:
                # Committing task results on their own would store a run with no
                # spans, measurements or provisions that still reads as complete.
                from agentsysperf.storage.errors import StoreError

                raise StoreError(
                    f"run {run_id}: the store refused its measurements, spans and "
                    f"provisions ({type(ctx.persist_error).__name__}: "
                    f"{ctx.persist_error}); not writing its task results alone. "
                    f"The JSON under {ctx.output_dir} is intact."
                ) from ctx.persist_error
            # An errored task's spans time a failed model call or a wait for an
            # environment that never came up, and an analyzer reading them diagnoses
            # that as the workload: a dead endpoint read as inference-dominant. Their
            # measurements are stored; the analyzers see the tasks that ran. A task a
            # response cache answered in part is left out the same way: its `reason`
            # spans time cache reads, and its phase split would be read as inference.
            from agentsysperf.storage.task_outcomes import without_tasks

            errored = sorted(tid for tid, row in task_results if row["status"] == "error")
            excluded = sorted(set(errored) | set(cache_hits))
            none_ran = bool(excluded) and len(excluded) == len(task_results)
            analyzed = without_tasks(ctx.records, excluded)
            analysis = []
            analyzer_errors: dict = {}
            for name, an in ({} if none_ran else analyzers).items():
                try:
                    analysis.extend(an.analyze(analyzed))
                except Exception as e:
                    logger.warning("analyzer %s failed: %s", name, e)
                    analyzer_errors[name] = str(e)
            skipped = None
            if none_ran:
                skipped = ("not run: every task ended in an execution error"
                           if len(errored) == len(task_results) else
                           "not run: every task ended in an execution error or had model "
                           "calls a response cache answered")
            coverage = _compute_coverage(
                measurements=measurements, analyzers=analyzers,
                records=ctx.records, verdicts=analysis,
                analyzer_errors=analyzer_errors,
                analyzers_skipped=skipped,
            )
            llm = base_metadata.get("llm_path")
            if llm is not None and litellm_versions:
                llm = {**llm, "litellm_version": ", ".join(sorted(litellm_versions))}
            store.persist_run(
                run_id=run_id,
                metadata={**base_metadata, **replay_meta,
                          "end_time": int(time.time()),
                          "total_tasks": len(specs), "passed_tasks": passed,
                          "execution_failures": execution_failures,
                          "oracle_failures": oracle_failures,
                          "unscored_tasks": unscored_tasks,
                          # Tasks whose agent stopped using native tool calls part-way
                          # ({task_id: after which turn and why}): a different agent
                          # mode, so their turns and timings are not comparable.
                          "react_fallback_tasks": react_fallbacks or None,
                          # Tasks whose agent loop ended after the agent had acted, with
                          # no error ({task_id: after which turn and why}): scored as
                          # they stood, so their agent had fewer turns than it could have.
                          "stopped_early_tasks": stopped_early or None,
                          # The tasks whose records the analyzers did not see: those in
                          # status error, and those in gateway_cache_hit_tasks. A reader
                          # can tell a run analyzed this way from one stored before, whose
                          # verdicts include them.
                          "analysis_excluded_tasks": excluded or None,
                          # Tasks with model calls a response cache answered ({task_id:
                          # which turns}): their verdict stands, their timings are not a
                          # measurement of inference, and the analyzers did not see them.
                          "gateway_cache_hit_tasks": cache_hits or None,
                          # Tasks with model calls the gateway's content-safety guardrail
                          # refused ({task_id: the last turn refused and the guardrail's
                          # reason}): a gateway policy, not the agent's work or the model's.
                          "guardrail_blocked_tasks": guardrail_blocks or None,
                          # The path block, with the LiteLLM version the responses named.
                          "llm_path": llm,
                          # What was *obtained*, alongside
                          # the existing measurement_profile keys that say what was
                          # *asked for*. Additive, and None-safe so a path that
                          # somehow skipped coverage stores an explicit null rather
                          # than an absent key a reader could mistake for "all fine".
                          "measurement_coverage": (
                              coverage.as_metadata() if coverage is not None else None
                          ),
                          "invalid_reasons": invalid_reasons or None,
                          "status": ("aborted" if (orphaned or fatal)
                                     else "invalid" if invalid_reasons else "complete"),
                          **({"abort_reason": orphaned or fatal} if (orphaned or fatal) else {})},
                task_results=task_results,
                verdicts=analysis,
            )
    finally:
        ex.shutdown(wait=False)
        adapter.teardown() if hasattr(adapter, "teardown") else None

    if orphaned:
        raise TaskOrphanedError(f"run {run_id} aborted: {orphaned}")
    if fatal:
        raise RunAbortedError(f"run {run_id} aborted: {fatal}")

    if coverage is not None:
        for line in coverage.as_lines():
            logger.info("%s", line)

    return RunSummary(run_id=run_id, total=len(specs), passed=passed,
                      records=len(ctx.records), db_path=store.describe(),
                      coverage=coverage, execution_failures=execution_failures,
                      oracle_failures=oracle_failures, unscored=unscored_tasks,
                      valid=not invalid_reasons, invalid_reasons=invalid_reasons)


def _replay_invalid_reasons(report: Optional[dict]) -> List[str]:
    """Why a replayed run cannot be trusted, from the proxy's validity report."""
    if report is None:
        return ["replay validity report unavailable (proxy unreachable at end of run)"]
    out = []
    if report.get("diverged_trials"):
        trials = report["trials"]
        detail = ", ".join(
            f"{k} (first at turn {trials[k]['first_diverged_turn']}, "
            f"min similarity {trials[k]['min_similarity']})"
            for k in report["diverged_trials"]
        )
        out.append(f"replay diverged from the recording in "
                   f"{len(report['diverged_trials'])} trial(s): {detail}")
    if report.get("unverified_trials"):
        if report.get("flexible_trial"):
            out.append(f"flexible replay (--replay-trial {report['flexible_trial']}) "
                       f"serves one recording to other prompts; its turns are not "
                       f"checked against the recording (unverified)")
        else:
            out.append(f"{len(report['unverified_trials'])} trial(s) replayed from a "
                       f"fixture without observation fingerprints (unverified)")
    if report.get("missed_trials"):
        out.append(f"{len(report['missed_trials'])} trial(s) asked for turns the "
                   f"fixture does not hold (fixture miss)")
    if report.get("mode") == "replay" and not report.get("turns_served"):
        out.append("replay served no recorded turns: no request reached the proxy "
                   "or every request missed, so nothing was replayed")
    return out


def _unscored(result: Any) -> bool:
    """Whether a result that ran carries no benchmark verdict (``task_results.status='unscored'``).

    True when the adapter flags it (``extra["unscored"]``, or ``extra["scored"]`` false) or when it ran an oracle
    that produced none (``extra["oracle_run"]`` present and false). An adapter with
    no oracle concept sets neither and stays ``scored``.
    """
    extra = getattr(result, "extra", None) or {}
    return bool(extra.get("unscored")) or extra.get("scored") is False or ("oracle_run" in extra and not extra["oracle_run"])


def replay_inject_latency() -> bool:
    """Whether a replay re-imposes each recorded response's model latency.

    ``AGENTSYSPERF_REPLAY_INJECT_LATENCY=true``, exactly; unset or ``false`` is
    off, which is how every stored replay run so far was taken. Anything else
    raises rather than guessing, as ``AWS_EC2_METADATA_DISABLED`` should have.
    Off, a replayed agent has no model wait at all, so an experiment about what
    the sandbox does *during* that wait has nothing to measure. Recorded in the
    run metadata either way.
    """
    raw = os.environ.get("AGENTSYSPERF_REPLAY_INJECT_LATENCY", "").strip().lower()
    if raw in ("", "false"):
        return False
    if raw == "true":
        return True
    raise ValueError(f"AGENTSYSPERF_REPLAY_INJECT_LATENCY must be 'true' or 'false', got {raw!r}")


def _merge_no_proxy(hosts: Sequence[str]) -> str:
    """``NO_PROXY`` with ``hosts`` appended, each listed once; a ``*`` entry wins.

    Both spellings are read, because tools disagree on which one they honour and the
    run writes both: an entry set only in ``no_proxy`` must survive. Entries are
    compared whole, so ``127.0.0.1`` is still added when ``127.0.0.10`` is listed,
    and the order is the order given, so the value is the same on every run. A ``*``
    entry in either spelling already bypasses every host, and urllib and requests
    honour it only as the whole value, so the result is then ``*`` alone. The run
    writes the result to both spellings, so a ``*`` in one spelling also replaces
    a host list in the other.
    """
    entries: List[str] = []
    for value in (os.environ.get("NO_PROXY", ""), os.environ.get("no_proxy", ""), ",".join(hosts)):
        for entry in value.split(","):
            entry = entry.strip()
            if entry and entry not in entries:
                entries.append(entry)
    if "*" in entries:
        return "*"
    return ",".join(entries)


def _command_wait(cfg: RunConfig) -> str:
    """The command-wait mode of the run's agent (``replay.fixture.COMMAND_WAIT_MODES``).

    Terminus-2 sleeps the duration the model chose (``fixed``); the LiteLLM loop runs
    every command to completion (``agent``). A trajectory recorded under one is not the
    other's.
    """
    return cfg.command_wait or ("fixed" if cfg.agent == "terminus-2" else "agent")


def _maybe_proxy(cfg: RunConfig, *, log_path: Optional[Path] = None):
    """Return a context manager: the ReplayProxy when record/replay, else a
    null context yielding None. ``log_path`` is where the proxy's own log goes."""
    if cfg.replay_mode == "off":
        from contextlib import nullcontext
        return nullcontext(None)
    from agentsysperf.replay import ReplayProxy
    if cfg.replay_mode == "replay":
        from agentsysperf.replay import validate_fixture
        ok, issues, _ = validate_fixture(
            cfg.fixture,
            require_observations=not cfg.allow_unverified_fixture,
            command_wait=_command_wait(cfg),
        )
        if not ok:
            raise ValueError(f"fixture failed validation: {issues}")
        return ReplayProxy(
            mode="replay",
            fixture=cfg.fixture,
            port=cfg.proxy_port,
            inject_latency=replay_inject_latency(),
            log_path=log_path,
            on_divergence=cfg.on_divergence,
            divergence_threshold=cfg.divergence_threshold,
            allow_unverified_fixture=cfg.allow_unverified_fixture,
            command_wait=_command_wait(cfg),
        )
    # record: forward to the real LLM (_record_upstream). The proxy inherits
    # OPENAI_API_KEY from this process env and re-signs the Authorization header
    # (the agent only has the proxy's dummy key).
    upstream = _record_upstream(cfg)
    if not upstream:
        raise ValueError(
            "record mode needs an upstream LLM URL — set --upstream, $OPENAI_BASE_URL "
            "or $OPENAI_API_BASE"
        )
    return ReplayProxy(
        mode="record", fixture=cfg.fixture, upstream=upstream,
        upstream_key=os.environ.get("OPENAI_API_KEY"),
        port=cfg.proxy_port,
        log_path=log_path,
        command_wait=_command_wait(cfg),
    )


__all__ = ["ProfileNotSatisfied", "RunConfig", "RunCoverage", "RunSummary",
           "run_benchmark"]
