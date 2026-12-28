#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""HarborSweep — run a concurrency-scaling sweep via Harbor (``agentsysperf sweep run``).

The single-node Docker sweep: it drives ``harbor run -n`` at rising concurrency,
runs :class:`ScalingAnalyzer` over the finished cells and persists the verdict
with the sweep. ``agentsysperf run-streams`` is the task-sized concurrency path
(Docker or Kubernetes sandboxes) and ``agentsysperf run`` the scored serial
reference; ``sweep import`` brings in a shell-runner sweep and analyzes it the
same way (:func:`agentsysperf.sweep.import_points._analyze_imported_sweep`).

The MVP execution mechanism: each density cell runs N agents concurrently using
Harbor's own ``-n`` (container-per-agent) path — the same way an earlier AWS
study ran, already container-isolated, so per-agent attribution is clean at
the container/node level. For each cell we:

  1. point the agents' ``OPENAI_API_BASE`` at a :class:`ReplayProxy` (so the LLM
     is deterministic and the wall time reflects silicon, not model variance),
  2. sample node telemetry with :class:`L1SystemMeasurement` over the cell,
  3. run ``harbor run -n {concurrency} -k {attempts}`` over the task set, with
     the cell's attempts sized to its concurrency (:meth:`SweepSpec.attempts_for`):
     Harbor never runs more agents at once than the cell has trials,
  4. parse per-trial timings from Harbor ``result.json`` files, and from their
     trial, environment-setup and agent windows the concurrency the cell
     achieved (:func:`_cell_concurrency`),
  5. roll the cell up into a ``sweep_points`` row.

Before the first cell, :mod:`agentsysperf.sweep.images` makes every task's image
ready (its prebuilt image pulled, or under ``force_build`` its Dockerfile built
once), so no cell times an image being made.

After all cells, :class:`ScalingAnalyzer` finds the knee + bottleneck across the
sweep and the verdict is stored. Per-span hardware detail for in-container
agents is out of scope here (the native process-pool runner is the full-scope
path); this runner deliberately works at cell granularity, which is the right
level for density/throughput/knee.

Why Harbor's concurrency and not threads: AgentSysPerf's ``PsutilSampler`` reads
whole-process CPU% and would assign it to every in-process agent identically.
Containers give each agent its own process and the node telemetry captures the
aggregate — the quantity the sweep is actually about.
"""
from __future__ import annotations

import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agentsysperf.analyzers.scaling import ScalingAnalyzer
from agentsysperf.measurements.l1_system import L1SystemMeasurement
from agentsysperf.platform.detect import detect_platform
from agentsysperf.protocols import discover_measurements
from agentsysperf.replay import ReplayProxy, validate_fixture
from agentsysperf.runner import RunContext, track_span
from agentsysperf.sweep import images
from agentsysperf.sweep.spec import SweepSpec

logger = logging.getLogger(__name__)

# How long `harbor run` gets for each round of a cell's trials before it is killed
# (_harbor_run). A hang guard, not a limit on what is measured: Harbor enforces each
# trial's own timeouts. A round in which a task runs to its full agent timeout under
# --agent-timeout-multiplier can still outlast it (CHANGELOG, Known issues).
_HARBOR_ROUND_TIMEOUT_S = 7200


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(len(sorted_vals) * (pct / 100.0)), len(sorted_vals) - 1)
    return sorted_vals[idx]


# The (start, end) timestamp pairs _collect_task_phases reads from each Harbor
# TrialResult: the whole trial, its environment setup, and the agent's run.
_WINDOWS = {
    "trial": ("started_at", "finished_at"),
    "env_setup": ("env_setup_started_at", "env_setup_finished_at"),
    "agent": ("agent_started_at", "agent_finished_at"),
}
_WINDOW_KEYS = tuple(key for pair in _WINDOWS.values() for key in pair)


def _epoch(value: Any) -> Optional[float]:
    """A TrialResult timestamp (ISO 8601) as epoch seconds; None if absent or unreadable."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _windows(rows: List[Dict[str, Any]], kind: str) -> List[Tuple[float, float]]:
    start, end = _WINDOWS[kind]
    return [(r[start], r[end]) for r in rows
            if r.get(start) is not None and r.get(end) is not None]


def _peak_overlap(windows: List[Tuple[float, float]]) -> Optional[int]:
    """Most windows open at one instant; one ending as another starts do not overlap."""
    if not windows:
        return None
    # At a tie the end (-1) sorts before the start (+1).
    events = sorted([(s, 1) for s, _ in windows] + [(e, -1) for _, e in windows])
    open_now = peak = 0
    for _, step in events:
        open_now += step
        peak = max(peak, open_now)
    return peak


def _cell_concurrency(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What a cell's trials achieved, from their own timestamps.

    ``achieved_concurrency_peak`` is the most trials open at once and
    ``achieved_concurrency_mean`` their time-weighted mean over the cell's trial
    span (first start to last finish); ``agent_concurrency_peak`` the most agents
    running at once; ``env_setup_s_*`` the environment setup each trial waited
    for. A trial missing any of the three windows is counted in
    ``trials_missing_timestamps``, and each figure uses only the trials that
    have its window; a figure with no such trial is None, not 0.
    """
    trial = _windows(rows, "trial")
    span = (max(e for _, e in trial) - min(s for s, _ in trial)) if trial else 0.0
    setup = [e - s for s, e in _windows(rows, "env_setup")]
    return {
        "achieved_concurrency_peak": _peak_overlap(trial),
        "achieved_concurrency_mean": (
            round(sum(e - s for s, e in trial) / span, 2) if span > 0 else None
        ),
        "agent_concurrency_peak": _peak_overlap(_windows(rows, "agent")),
        "env_setup_s_mean": round(sum(setup) / len(setup), 2) if setup else None,
        "env_setup_s_max": round(max(setup), 2) if setup else None,
        "trials_missing_timestamps": sum(
            1 for r in rows if any(r.get(k) is None for k in _WINDOW_KEYS)
        ),
    }


def _docker_bridge_gateway(default: str = "172.17.0.1") -> str:
    """Host IP reachable from inside a Docker container (the bridge gateway).

    Reads the docker0 interface address; falls back to the conventional
    172.17.0.1. This is the address a containerized agent dials to reach a
    host-bound replay proxy.
    """
    try:
        import subprocess as _sp
        out = _sp.run(["ip", "-4", "addr", "show", "docker0"],
                      capture_output=True, text=True, timeout=5).stdout
        for tok in out.split():
            if tok.count(".") == 3 and tok[0].isdigit():
                return tok.split("/")[0]
    except Exception:  # falls back to the default gateway  # nosec B110
        pass
    return default


def _agent_arg(command_wait: str) -> str:
    """Harbor ``-a`` value for the sweep's command-wait mode."""
    if command_wait == "fixed":
        return "terminus-2"
    if command_wait == "completion":
        return "agentsysperf.agent_loops.terminus2_completion:Terminus2Completion"
    raise ValueError(f"command_wait must be fixed|completion for Terminus-2, got {command_wait!r}")


class HarborSweep:
    """Drive a density sweep over Harbor + TB2, persisting to a ResultStore."""

    def __init__(self, spec: SweepSpec, *, store: Optional[Any] = None):
        self.spec = spec
        self.platform = detect_platform()
        # Resolve the density basis from the platform if not set explicitly.
        if spec.vcpu_basis is None:
            spec.vcpu_basis = (
                self.platform.physical_cores
                if spec.vcpu_basis_kind == "physical_cores"
                else self.platform.logical_cpus
            ) or (os.cpu_count() or 1)
        spec.output_dir.mkdir(parents=True, exist_ok=True)
        # Default to the single canonical store (the open_store seam), NOT a
        # per-dir DB — otherwise the live dashboard (which reads the canonical
        # store via the DAL) never sees freshly-run sweeps. An explicit store=
        # still wins (tests, callers that want isolation).
        if store is None:
            from agentsysperf.home import store_dsn
            from agentsysperf.storage import open_store
            store = open_store(store_dsn())
        self.store = store
        self.analyzer = ScalingAnalyzer()
        # EMON collection is optional and Intel-only: it comes from a plugin
        # (not part of this release), discovered here rather than imported. When
        # spec.emon is set but the plugin is not installed, the sweep runs
        # without EMON (warn-once) instead of failing.
        self._emon = discover_measurements().get("emon") if spec.emon else None
        if spec.emon and self._emon is None:
            logger.warning(
                "EMON collection requested (spec.emon=True) but the 'emon' "
                "measurement plugin is not installed — install the Intel-only "
                "plugin `agentsysperf-emon` to collect EDP during a sweep. "
                "Running this sweep WITHOUT EMON."
            )

    # ── Top-level ────────────────────────────────────────────────────

    def run(self, *, sweep_id: Optional[str] = None, dry_run: bool = False) -> str:
        spec = self.spec
        # The epoch keeps ids sortable; the suffix keeps two sweeps started in the same
        # second from writing their points under one id.
        sweep_id = sweep_id or f"sweep_{int(time.time())}_{uuid.uuid4().hex[:8]}"

        # Before anything is written: a cell with fewer trials than its
        # concurrency would store a concurrency Harbor never ran.
        spec.check_cells_fill()

        # Fail before the proxy or EMON start, not inside the first cell.
        _agent_arg(spec.command_wait)
        if spec.on_divergence not in ("abort", "flag"):
            raise ValueError(
                f"on_divergence must be abort|flag, got {spec.on_divergence!r}")

        if spec.llm_mode == "replay":
            if spec.fixture is None:
                raise ValueError("replay mode requires spec.fixture")
            ok, issues, stats = validate_fixture(
                spec.fixture,
                require_observations=not spec.allow_unverified_fixture,
                command_wait=spec.command_wait,
            )
            if not ok:
                raise ValueError(f"fixture failed validation: {issues}")
            logger.info("Fixture OK: %d trials / %d entries", stats.n_trials, stats.n_entries)

        # Every task's image ready before the first cell and before any row is
        # written: a cell must not time an image build or pull (sweep/images.py).
        # A dry run runs no image, so it prepares none.
        image_meta = {} if dry_run else images.prepare(spec)

        self.store.store_sweep_metadata(sweep_id=sweep_id, metadata={
            "created_at": int(time.time()),
            "hardware_sku": self.platform.model_name,
            "vcpu_basis": spec.vcpu_basis,
            "vcpu_basis_kind": spec.vcpu_basis_kind,
            "numa_policy": spec.numa_policy,
            "model": "agentsysperf-proxy",
            "replay_fixture": str(spec.fixture) if spec.fixture else None,
            "benchmark": spec.benchmark,
            # How each cell's Harbor -k was chosen: a fixed number, or None when
            # each cell is sized to `waves` rounds per concurrency slot. The
            # points carry the attempts each cell ran.
            "attempts": spec.attempts,
            "waves": spec.waves,
            # Provenance: dry-run cells are synthetic/illustrative (no Harbor,
            # modeled points), real cells are measured. Stored in the metadata
            # JSON blob so the dashboard can badge synthetic sweeps and not
            # mistake them for measurements. (lands in sweeps.metadata)
            "data_source": "synthetic" if dry_run else "measured",
            # image_source "prebuilt" | "local_build" and, per task, the image
            # reference it ran or that it was built locally.
            **image_meta,
        })
        # The scaling verdict is stored under run_id=sweep_id (below), and each
        # cell's sweep_point uses run_id="{sweep_id}::d..r..". Both reference
        # runs(run_id) via ON DELETE CASCADE FKs — so the
        # parent runs rows MUST exist or the inserts fail once foreign_keys=ON.
        # Insert the sweep_id run row now; per-cell run rows are inserted in the
        # cell loop before store_sweep_point (docs/STORAGE_LAYER.md §4).
        self._ensure_run_row(sweep_id, kind="sweep")

        cells = spec.cells()
        logger.info(
            "Sweep %s: %d cells (densities=%s, basis=%d %s, replicates=%d, attempts=%s)",
            sweep_id, len(cells), list(spec.densities), spec.vcpu_basis,
            spec.vcpu_basis_kind, spec.replicates,
            spec.attempts if spec.attempts is not None else f"per cell (waves={spec.waves:g})",
        )

        all_points: List[Dict[str, Any]] = []
        per_task_points: Dict[str, List[Dict[str, Any]]] = {}

        for (density, concurrency, replicate) in cells:
            logger.info(
                "── cell: density=%g concurrency=%d attempts=%d trials=%d replicate=%d ──",
                density, concurrency, spec.attempts_for(concurrency),
                spec.trials_for(concurrency), replicate,
            )
            if dry_run:
                point = self._synthetic_point(sweep_id, density, concurrency, replicate)
            else:
                point, task_rows = self._run_cell(sweep_id, density, concurrency, replicate)
                for tr in task_rows:
                    per_task_points.setdefault(tr["task"], []).append({**point, **tr})
            # Parent runs row for this cell before its sweep_point (FK target).
            self._ensure_run_row(point["run_id"], kind="sweep_cell", sweep_id=sweep_id)
            self.store.store_sweep_point(sweep_id=sweep_id, point=point)
            all_points.append(point)

        # Sweep-level analysis: knee + bottleneck across all cells.
        result = self.analyzer.analyze_sweep(
            all_points,
            logical_cpus=self.platform.logical_cpus or (os.cpu_count() or 1),
            per_task_points=per_task_points or None,
        )
        if result is not None:
            # Store under the sweep_id (reuse span_id slot as the grouping key).
            from dataclasses import replace
            self.store.store_analysis_results(
                run_id=sweep_id, results=[replace(result, span_id=sweep_id)]
            )
            logger.info("Scaling verdict: %s (conf=%.2f)", result.verdict, result.confidence)
        return sweep_id

    def _ensure_run_row(self, run_id: str, *, kind: str, sweep_id: Optional[str] = None) -> None:
        """Insert a minimal runs row so sweep FKs (run_id) are not dangling.

        Sweeps live ABOVE runs additively: the sweep_id and each cell run_id are
        used as run_ids by sweep_points / the scaling verdict, but harbor_sweep
        never created the matching runs rows. With foreign_keys=ON + the
        cascade FKs, those inserts would fail (and a fail-loud migration would
        reject the dangling rows). store_run_metadata upserts, so this is safe to
        call repeatedly. hardware_sku comes from the detected platform, never a
        literal.
        """
        meta = {
            "start_time": int(time.time()),
            "hardware_sku": self.platform.model_name,
            "model": "agentsysperf-proxy",
            "benchmark": self.spec.benchmark,
            "run_kind": kind,
            # Was NULL on every sweep row ever written, which made "group by host"
            # silently drop 62 of 83 runs. This path drives Harbor's containers
            # locally, so the driver node IS the execution node — recorded as both
            # rather than leaving a reader to assume it.
            "host_id": socket.gethostname(),
            "execution_hosts": [socket.gethostname()],
        }
        if sweep_id is not None:
            meta["sweep_id"] = sweep_id
        self.store.store_run_metadata(run_id=run_id, metadata=meta)

    # ── One cell ─────────────────────────────────────────────────────

    def _run_cell(
        self, sweep_id: str, density: float, concurrency: int, replicate: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        spec = self.spec
        run_id = f"{sweep_id}::d{density:g}_r{replicate}"
        cell_dir = spec.output_dir / f"d{density:g}_r{replicate}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        jobs_dir = cell_dir / "jobs"

        l1sys = L1SystemMeasurement(sample_interval_s=spec.sample_interval_s)
        ctx = RunContext(measurements=[l1sys], output_dir=cell_dir)

        # Start EMON collection for the cell — delegated to the discovered
        # Intel-only plugin (self._emon); a no-op when it is not installed.
        emon = self._emon
        if emon is not None:
            try:
                emon.start(run_id=run_id, output_dir=cell_dir)
                logger.info("EMON collecting for cell d%g_r%d", density, replicate)
                time.sleep(1.0)  # warmup
            except Exception as e:  # optional telemetry never fails a cell
                logger.warning("EMON: start failed (%s) — cell runs without EMON", e)
                emon = None

        elapsed = 0.0
        # Terminus-2's LLM call runs HOST-SIDE (in the `harbor run` process), so
        # it dials 127.0.0.1, and the proxy binds only that: in record mode it
        # forwards to the live upstream with the upstream key, so any other bind
        # would be a relay on that key. The corp-proxy hijack of this local call
        # is handled in _harbor_run via NO_PROXY=* (httpx honors the wildcard).
        replay_report = None
        with ReplayProxy(
            mode=spec.llm_mode, fixture=spec.fixture, port=spec.proxy_port,
            on_divergence=spec.on_divergence,
            allow_unverified_fixture=spec.allow_unverified_fixture,
            command_wait=spec.command_wait,
            host="127.0.0.1", advertise_host="127.0.0.1",
            log_path=cell_dir / "replay_proxy.log",
        ) as proxy, ctx:
            span_id = f"{run_id}::cell"
            with track_span(ctx, span_id, kind="execution", node_id=f"density={density:g}"):
                t0 = time.time()
                harbor_rc = self._harbor_run(jobs_dir, concurrency, proxy.env)
                elapsed = time.time() - t0
            if spec.llm_mode == "replay":
                replay_report = proxy.fetch_report()

        # Stop EMON collection and pull the post-processed metrics-CSV path from
        # the plugin's own record (the plugin owns collection + post-processing).
        emon_csv_path = None
        if emon is not None:
            time.sleep(0.5)  # cooldown
            try:
                for rec in emon.stop():
                    csv = rec.payload.get("csv_path")
                    if csv:
                        emon_csv_path = csv
                        logger.info("EMON: metrics CSV → %s", Path(csv).name)
            except Exception as e:
                logger.warning("EMON: stop/post-process failed (%s)", e)

        # Pull node telemetry rollup for this cell.
        rec = next((r for r in ctx.records
                    if r.layer == "l1_system" and r.span_id == span_id), None)
        tele = rec.payload if rec else {}

        # Per-trial timings from Harbor.
        task_rows = self._collect_task_phases(jobs_dir)
        if not task_rows:
            # No result.json anywhere means `harbor run` never completed a trial —
            # a bad flag, an unreachable dataset, a dead Docker. Storing this cell
            # would put throughput=0 / p95=0 on the sweep curve and bend the knee
            # toward a failure that never measured anything. Abort the sweep.
            raise RuntimeError(
                f"harbor run produced no trials for cell density={density:g} "
                f"concurrency={concurrency} replicate={replicate} "
                f"(exit {harbor_rc}); see {jobs_dir.parent / 'harbor_stderr.txt'}"
            )
        raised = [t for t in task_rows if t["exception"]]
        if raised:
            # Harbor recorded an exception for these trials (exception_info): Terminus-2
            # died of a failed model call, timed out, or never got set up. Such a trial
            # completed nothing, yet its wall time is inside `elapsed`, so counting it
            # as completed made an endpoint outage, or a replay fixture without the
            # task, read as throughput. `sweep import` refuses such a cell for the same
            # reason: a cell is an operating point only when every trial completed.
            shown = "; ".join(f"{t['task']}: {t['exception'][:200]}" for t in raised[:3])
            raise RuntimeError(
                f"{len(raised)} of {len(task_rows)} trial(s) in cell density={density:g} "
                f"concurrency={concurrency} replicate={replicate} ended in an exception, "
                f"so the cell measures no operating point: {shown}"
                f"{f' (and {len(raised) - 3} more)' if len(raised) > 3 else ''}; "
                f"see the trials under {jobs_dir}"
            )
        if harbor_rc != 0:
            logger.warning(
                "harbor run exited %d but %d trial(s) completed — keeping the cell; "
                "rewards below reflect the failures",
                harbor_rc, len(task_rows),
            )
        latencies = sorted(t["duration_s"] for t in task_rows if t.get("duration_s"))
        completed = len(task_rows)
        # None, not 0, when no trial has an agent window: 0 reads as instant agents.
        p95 = _percentile(latencies, 95) if latencies else None
        throughput = completed / (elapsed / 60.0) if elapsed > 0 else 0.0

        # What the cell achieved, next to what it asked for: Harbor's -n is a
        # ceiling, and image builds or slow setup can keep a cell below it. The
        # shortfall is taken from the lower of the trial and agent peaks: a trial
        # counts as open while it waits for its environment, so trials can reach the
        # request while far fewer agents ever run together (at most 131 of 192 on a
        # 288-core host, with the trial peak at 192).
        achieved = _cell_concurrency(task_rows)
        trial_peak = achieved["achieved_concurrency_peak"]
        agent_peak = achieved["agent_concurrency_peak"]
        peaks = [p for p in (trial_peak, agent_peak) if p is not None]
        peak = min(peaks) if peaks else None
        achieved["concurrency_shortfall"] = (
            None if peak is None else max(0, concurrency - peak)
        )
        missing = achieved["trials_missing_timestamps"]
        logger.info(
            "cell density=%g replicate=%d: requested %d, trials open at most %s (mean %s), "
            "agents running at most %s (%d of %d trial(s) missing timestamps)",
            density, replicate, concurrency, trial_peak, achieved["achieved_concurrency_mean"],
            agent_peak, missing, completed,
        )
        if peak is None:
            logger.warning(
                "cell density=%g replicate=%d: achieved concurrency not measured — "
                "none of its %d trial(s) recorded start and finish times",
                density, replicate, completed,
            )
        elif peak < concurrency:
            logger.warning(
                "cell density=%g replicate=%d ran at most %d agent(s) at once, %d below "
                "the requested concurrency %d (trials open at most %s, mean %s; "
                "environment setup mean %s s, max %s s%s). The cell is kept; its point "
                "stores the shortfall.",
                density, replicate, peak, concurrency - peak, concurrency, trial_peak,
                achieved["achieved_concurrency_mean"], achieved["env_setup_s_mean"],
                achieved["env_setup_s_max"],
                f"; {missing} trial(s) lack a timestamp window and are left out of the figures "
                "that need it" if missing else "",
            )

        point = {
            "run_id": run_id,
            "density": density,
            "concurrency": concurrency,
            "replicate": replicate,
            # The plan the cell ran under: Harbor -k and the trials it implies.
            "attempts": spec.attempts_for(concurrency),
            "trials_planned": spec.trials_for(concurrency),
            **achieved,
            "elapsed_s": round(elapsed, 1),
            "throughput_per_min": round(throughput, 2),
            "completed_trials": completed,
            "p95_trial_latency_s": None if p95 is None else round(p95, 2),
            "cpu_avg": tele.get("cpu_avg"),
            "cpu_p95": tele.get("cpu_p95"),
            "cpu_peak": tele.get("cpu_peak"),
            "runqueue_max": tele.get("runqueue_max"),
            "ctx_sw_per_s": tele.get("ctx_sw_per_s_avg"),
            "mem_avail_mb_min": tele.get("mem_avail_mb_min"),
            "iowait_pct_avg": tele.get("iowait_pct_avg"),
            "emon_csv": str(emon_csv_path) if emon_csv_path else None,
            "command_wait": spec.command_wait,
        }
        if spec.llm_mode == "replay":
            # A cell whose trials diverged from the recording measured a
            # different workload; keep the numbers but never present them as
            # comparable.
            from agentsysperf.run_driver import _replay_invalid_reasons
            reasons = _replay_invalid_reasons(replay_report)
            point["replay_valid"] = not reasons
            point["replay_invalid_reasons"] = reasons or None
            point["scripted_wait_s_total"] = (replay_report or {}).get("scripted_wait_s_total")
            if reasons:
                logger.error("cell d%g_r%d is INVALID: %s", density, replicate, "; ".join(reasons))
        # Per-task rows carry their own latency for the per-task sweep curve.
        task_curve_rows = [
            {"task": t["task"], "p95_trial_latency_s": t.get("duration_s"),
             "throughput_per_min": throughput}
            for t in task_rows
        ]
        return point, task_curve_rows

    def _harbor_run(self, jobs_dir: Path, concurrency: int, proxy_env: Dict[str, str]) -> int:
        spec = self.spec
        api_base = proxy_env["OPENAI_API_BASE"]
        # Dataset source: local --path (no registry egress) or -d registry name.
        # With --path to a local dataset dir, -i includes are bare task names;
        # with the registry dataset they're "terminal-bench/<name>".
        if spec.dataset_path:
            dataset_arg = f"--path {shlex.quote(str(spec.dataset_path))}"
            include = " ".join(f"-i {shlex.quote(t.split('/')[-1])}" for t in spec.tasks)
        else:
            dataset_arg = f"-d {images.TB2_DATASET}"
            include = " ".join(
                f"-i {shlex.quote('terminal-bench/' + t.split('/')[-1])}" for t in spec.tasks
            )
        # Without --force-build Harbor runs each task's prebuilt image, which
        # run() made local before the first cell. With it, Harbor builds every
        # trial's image from the task's Dockerfile inside the cell, one build at
        # a time per task image (run() built each once first, so the cache is warm).
        force_build = "--force-build " if spec.force_build else ""
        cmd = (
            f"harbor run {dataset_arg} -a {_agent_arg(spec.command_wait)} "
            f'-m "openai/agentsysperf-proxy" {force_build}'
            f"-n {concurrency} -k {spec.attempts_for(concurrency)} {include} "
            f"-o {shlex.quote(str(jobs_dir))} "
            f'--ae "OPENAI_API_BASE={api_base}" '
            f'--ae "OPENAI_API_KEY=sk-not-needed-local-only" '
            f'--ae "OPENAI_BASE_URL={api_base}" '
            f'--ae "NO_PROXY=*" --ae "no_proxy=*" '
            f"--agent-timeout-multiplier {spec.agent_timeout_multiplier} "
            f"--agent-setup-timeout-multiplier 3.0 --no-delete -y"
        )
        # Terminus-2's LLM call runs HOST-SIDE via harbor.llms.lite_llm (litellm),
        # in this `harbor run` process, which inherits the corporate HTTP_PROXY.
        # litellm's httpx client routes even the local replay-proxy call
        # (127.0.0.1) through the corp proxy → an HTML error page ("IE friendly
        # error"). httpx does NOT honor NO_PROXY's host/CIDR forms, but it DOES
        # honor the WILDCARD `NO_PROXY=*` (bypass all). Verified: trust_env-bypass
        # is the only thing that reaches the proxy. This replay run needs no corp
        # proxy (the LLM is local and the task images were made ready before the
        # first cell), so bypass everything.
        env = {**os.environ, **proxy_env}
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"
        # The harbor CLI sends usage telemetry unless HARBOR_TELEMETRY is set
        # to an off value. Default it off for the runs we launch; an explicit
        # HARBOR_TELEMETRY in the caller's environment still wins.
        env.setdefault("HARBOR_TELEMETRY", "0")
        # litellm fetches its model-cost map from GitHub when harbor imports it unless
        # this is "True". Under NO_PROXY=* that fetch cannot reach GitHub through the
        # corporate proxy and hangs until it times out: about 20 s of every cell on a
        # host with a proxy, before the first trial starts (preflight warns about the
        # same variable; the dashboard launcher sets it for its children). An explicit
        # value in the caller's environment still wins.
        env.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        # Ensure the venv bin/ is on PATH so harbor CLI is found
        venv_bin = Path(sys.executable).parent
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
        logger.info("harbor: %s", cmd[:140])
        # No shell. The command is a single `harbor run` invocation with no
        # pipeline, redirect, glob or substitution, so shlex.split reproduces
        # exactly the argv /bin/sh would have built (the `*` in NO_PROXY=* is
        # inside quotes either way, so it stays literal) — minus the sh layer
        # that made every interpolated task name and path a metacharacter risk.
        # Harbor starts a trial whenever one of its -n slots frees, so the cell's
        # trials take at most ceil(trials / concurrency) rounds, none longer than the
        # slowest trial: the hang guard grows with the rounds, not the cell.
        rounds = -(-spec.trials_for(concurrency) // concurrency)
        timeout_s = _HARBOR_ROUND_TIMEOUT_S * rounds
        try:
            proc = subprocess.run(shlex.split(cmd), env=env, capture_output=True,
                                  text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as e:
            # run() has killed harbor; what it had read comes as bytes, text=True or not.
            for name, data in (("harbor_stdout.txt", e.stdout), ("harbor_stderr.txt", e.stderr)):
                (jobs_dir.parent / name).write_text(
                    data.decode(errors="replace") if isinstance(data, bytes) else data or "")
            raise RuntimeError(
                f"harbor run did not finish within {timeout_s} s ({rounds} round(s) of "
                f"trials, {_HARBOR_ROUND_TIMEOUT_S} s each) in the cell at concurrency "
                f"{concurrency}, so it was killed and the sweep stopped; the containers of "
                f"its unfinished trials may still be running. Its output is in "
                f"{jobs_dir.parent} (harbor_stdout.txt, harbor_stderr.txt), its trials "
                f"under {jobs_dir}"
            ) from e
        (jobs_dir.parent / "harbor_stdout.txt").write_text(proc.stdout)
        (jobs_dir.parent / "harbor_stderr.txt").write_text(proc.stderr)
        if proc.returncode != 0:
            # Not raised here: `harbor run` also exits non-zero when individual
            # trials fail, which is a legitimate measurement. The caller decides,
            # using the trial count as the tie-breaker.
            logger.error(
                "harbor run exited %d — see %s\n%s",
                proc.returncode,
                jobs_dir.parent / "harbor_stderr.txt",
                "\n".join((proc.stderr or proc.stdout or "").splitlines()[-15:]),
            )
        return proc.returncode

    @staticmethod
    def _collect_task_phases(jobs_dir: Path) -> List[Dict[str, Any]]:
        """Extract per-trial timing, reward and exception from Harbor result.json files.

        ``exception`` is Harbor's ``exception_info`` as ``"<type>: <message>"``, or
        None; ``reward`` is None for a trial the verifier never scored. The
        ``*_at`` keys are the trial's TrialResult windows (``started_at`` /
        ``finished_at``, ``environment_setup`` and ``agent_execution``) in epoch
        seconds, None where the file lacks them. ``duration_s`` is the agent's run,
        ``agent_execution``'s finish minus its start, None without both: Harbor
        0.21's TimingInfo holds only those two timestamps, so the
        ``agent_execution.duration_s`` this used to read was never there and every
        cell stored a p95 of 0.
        """
        rows: List[Dict[str, Any]] = []
        if not jobs_dir.exists():
            return rows
        for job_dir in sorted(jobs_dir.iterdir()):
            if not job_dir.is_dir():
                continue
            for sub in sorted(job_dir.iterdir()):
                rf = sub / "result.json"
                if not rf.exists():
                    continue
                try:
                    d = json.loads(rf.read_text())
                    ae = d.get("agent_execution") or {}
                    vr = d.get("verifier_result") or {}
                    rewards = vr.get("rewards") or {}
                    # None, not 0.0: an agent that died before the verifier was not scored.
                    reward = rewards.get("reward") if isinstance(rewards, dict) else None
                    exc = d.get("exception_info") or None
                    es = d.get("environment_setup") or {}
                    agent_start = _epoch(ae.get("started_at"))
                    agent_end = _epoch(ae.get("finished_at"))
                    rows.append({
                        "task": d.get("task_name") or sub.name,
                        "duration_s": (
                            round(agent_end - agent_start, 3)
                            if agent_start is not None and agent_end is not None else None
                        ),
                        "reward": reward,
                        "turns": ae.get("total_turns", 0),
                        "exception": (f"{exc.get('exception_type')}: "
                                      f"{exc.get('exception_message')}" if exc else None),
                        # TrialResult's own windows, as epoch seconds (None when absent).
                        "started_at": _epoch(d.get("started_at")),
                        "finished_at": _epoch(d.get("finished_at")),
                        "env_setup_started_at": _epoch(es.get("started_at")),
                        "env_setup_finished_at": _epoch(es.get("finished_at")),
                        "agent_started_at": agent_start,
                        "agent_finished_at": agent_end,
                    })
                except (ValueError, OSError) as e:
                    logger.warning("could not parse %s: %s", rf, e)
        return rows

    # ── Dry-run synthetic cell (no Harbor; smoke-tests the pipeline) ──

    def _synthetic_point(
        self, sweep_id: str, density: float, concurrency: int, replicate: int,
    ) -> Dict[str, Any]:
        """A plausible saturating cell so the pipeline can be exercised offline.

        Throughput rises then flattens; CPU and runqueue climb with density —
        enough for the analyzer to find a knee. NOT real data; dry-run only.
        """
        # Diminishing-returns throughput: saturates around density ~1.
        throughput = 40.0 * (1.0 - 1.0 / (1.0 + 2.0 * density))
        cpu = min(99.0, 30.0 + 45.0 * density)
        return {
            "run_id": f"{sweep_id}::d{density:g}_r{replicate}",
            "density": density, "concurrency": concurrency, "replicate": replicate,
            "attempts": self.spec.attempts_for(concurrency),
            "trials_planned": self.spec.trials_for(concurrency),
            "elapsed_s": round(120.0 / max(density, 0.1), 1),
            "throughput_per_min": round(throughput, 2),
            "completed_trials": self.spec.trials_for(concurrency),
            "p95_trial_latency_s": round(5.0 + 6.0 * density, 2),
            "cpu_avg": round(cpu, 1),
            "cpu_p95": round(min(100.0, cpu + 5), 1),
            "cpu_peak": round(min(100.0, cpu + 8), 1),
            "runqueue_max": round(concurrency * 0.5, 1),
            "ctx_sw_per_s": 5000.0 + 3000.0 * density,
            "mem_avail_mb_min": 900000.0,
            # A literal here is a fixture value, not a fabricated measurement:
            # this whole cell is declared synthetic and lands with
            # `data_source='synthetic'`. It
            # deliberately does NOT carry an `iowait_scope` marker, so the views
            # caveat it as unmeasured rather than reading 0.0 as a quiet disk.
            "iowait_pct_avg": 0.0,
        }


__all__ = ["HarborSweep"]
