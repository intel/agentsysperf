#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""L3 :class:`Measurement` plugin — per-span perf-counter rows.

Lifecycle:

1. :meth:`start` — boots a long-lived ``perf stat -I 100 -a`` process
   that streams interval-tagged counter values to a CSV file. This is
   the same continuous-sampling pattern ``harness/scripts/perf_sampler.py``
   uses; we just attach to the
   :class:`Measurement` Protocol so the records flow through the
   universal output schema.

2. :meth:`observe_span` — records the wall-clock time the span opened.
   Per-span counter sampling is **not** done by re-attaching perf;
   instead we attribute already-running interval samples to spans by
   wall-clock overlap on close. This keeps overhead at a single global
   perf process for the whole run regardless of how many spans open.

3. :meth:`finalize_span` — reads interval samples whose timestamps fall
   inside the span window, sums per-event counts, and emits one
   :class:`MeasurementRecord` per span with derived metrics (IPC,
   cache-miss%, branch-miss%, LLC-miss/s).

4. :meth:`stop` — sends SIGINT to the perf process so it flushes
   trailing samples; reads any final records that closed after the
   last :meth:`finalize_span` call.

Graceful degradation: if ``perf`` is unavailable or
``kernel.perf_event_paranoid`` is locked down, :meth:`start` logs a
warning and the plugin degrades to a no-op for the run. The benchmark
still produces results — just without L3 counters.

**Which machine it measures.** ``perf`` only ever sees the host it runs on. In a
multi-node run the harness is on one node and the workload's containers are on
another, so a local ``perf stat -a`` describes the *harness* — measured here as
IPC 1.53 / 62.9% cache-miss against the workload's own 5.51 / 9.1%, which is
enough to flip every ``CPUBoundAnalyzer`` verdict to ``memory_bound``. Set
``AGENTSYSPERF_L3_HOST`` (or pass ``host=``) to sample on the node the workload
runs on instead; every record then carries ``measured_host``.
"""

from __future__ import annotations

import atexit
import logging
import os
import shlex
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from agentsysperf.measurements.l3_perf._perf_subprocess import (
    DEFAULT_EVENTS,
    _MAX_PLAUSIBLE_GHZ,
    _counts_are_physical,
    parse_perf_csv_enabled,
    parse_perf_csv_interval,
    perf_available,
    target_to_perf_args,
)
from agentsysperf.protocols import MeasurementRecord, NullMeasurement

logger = logging.getLogger(__name__)

#: ssh options for every remote call: never prompt for a password or a host key
#: (a probe that blocks on a prompt hangs the whole run) and fail fast.
_SSH_OPTS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
             "-o", "ConnectTimeout=10")

#: Hard wall-clock ceiling on the perf child, enforced by ``timeout`` rather than
#: by us. Overridable via ``$AGENTSYSPERF_L3_MAX_RUNTIME_S``.
#:
#: This exists because :meth:`stop` is the ONLY thing that reaps perf, and it is
#: not reached when the driver dies abruptly — SIGKILL, a closed terminal, OOM, a
#: hard crash. Measured consequence, 2026-09-18: three orphaned ``perf stat -a``
#: samplers were found still counting, one for **15 days** on the worker node the
#: task pods run on, holding the PMU against every measurement taken meanwhile
#: and reporting to nobody (stdout was ``/dev/null``). ``_node_lease.py`` could
#: not see them: it arbitrates between processes that ask for the lease, and an
#: orphan never asks.
#:
#: ``timeout`` is the mechanism because an orphaned ``timeout`` keeps its own
#: clock and kills its child with no cooperation from anything upstream — the one
#: property a leak-on-SIGKILL fix must have. ``-s INT`` so perf still flushes its
#: trailing rows, and ``timeout`` forwards a *received* INT to its child, so
#: :meth:`_stop_remote`'s ``kill -INT $(cat pidfile)`` still works through it
#: (all three behaviours verified on this host, not assumed).
#:
#: PR_SET_PDEATHSIG would be the textbook answer for the local path and is
#: deliberately NOT used: it needs ``preexec_fn``, which is unsafe in a process
#: that has threads (this sampler runs alongside ``PsutilSampler``'s), and it
#: fires when the creating *thread* exits rather than the process — a
#: premature-kill hazard. ``timeout`` has neither problem and covers both paths.
#:
#: The default is generous on purpose: it must exceed the longest legitimate run
#: (a full SWE-bench pass is many hours), so the cap alone cannot be tight. It
#: bounds a leak; :func:`_pmu_holders` is what stops a leak from silently
#: corrupting the *next* run.
_DEFAULT_MAX_RUNTIME_S = 24 * 3600


#: Attribution scope used when nobody names one: ``None``, i.e. ``perf stat -a``
#: on the measured host. Kept node-wide on purpose, although node-wide counters
#: read per span are the failure ``_attribution_guard`` documents (``dram_bound``
#: on 743 of 743 spans). The guard *demotes* ``node`` rows, and it *accepts*
#: ``process:<pid>`` ones, so a narrower default is only an improvement where the
#: process really is the workload. For ``synthetic_cpu`` it is — set
#: ``AGENTSYSPERF_L3_TARGET=self``. For a sandbox run the work is in a pod on
#: another node, ``self`` is the driver, and a ``self`` default would replace a
#: demoted verdict about the node with a licensed one about the harness process.
_DEFAULT_TARGET: Optional[str] = None


def _resolve_target(target: Optional[str]) -> Optional[str]:
    """The attribution scope: explicit argument, else env, else node-wide.

    An explicit constructor argument always wins, so the ``examples/`` scripts
    and other in-process callers keep passing their own target and are unaffected. The
    env var exists because it is the *only* channel that reaches an entry-point
    plugin, the same reason ``AGENTSYSPERF_L3_HOST`` is read here.
    """
    if target is not None:
        return target
    raw = os.environ.get("AGENTSYSPERF_L3_TARGET", "").strip()
    return raw or _DEFAULT_TARGET


def _max_runtime_s() -> int:
    """The ``timeout`` ceiling, from the environment or :data:`_DEFAULT_MAX_RUNTIME_S`."""
    raw = os.environ.get("AGENTSYSPERF_L3_MAX_RUNTIME_S", "").strip()
    if not raw:
        return _DEFAULT_MAX_RUNTIME_S
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "L3 perf: AGENTSYSPERF_L3_MAX_RUNTIME_S=%r is not an integer; using %ds",
            raw, _DEFAULT_MAX_RUNTIME_S,
        )
        return _DEFAULT_MAX_RUNTIME_S
    if value <= 0:
        logger.warning(
            "L3 perf: AGENTSYSPERF_L3_MAX_RUNTIME_S=%d is not positive; using %ds",
            value, _DEFAULT_MAX_RUNTIME_S,
        )
        return _DEFAULT_MAX_RUNTIME_S
    return value


def _pmu_holders(host: str = "") -> list[str]:
    """PIDs of ``perf`` processes already running on *host* (``""`` = local).

    Returns ``[]`` when nothing holds it AND when the question cannot be answered
    — an unreachable host or a missing ``pgrep`` must not block a run, because
    "unknown" is not "contended". The caller logs what it found; it does not
    infer contention from silence.

    ``pgrep -x perf`` rather than a ``ps | grep`` pipeline: the latter matches its
    own command line and always reports at least one hit.
    """
    argv = (["ssh", *_SSH_OPTS, host] if host else []) + ["pgrep", "-x", "perf"]
    try:
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    # pgrep exits 1 for "no match", which is the common case, not an error.
    return [line.strip() for line in proc.stdout.split() if line.strip()]


class L3PerfMeasurement(NullMeasurement):
    """L3: hardware perf counters per span.

    One instance per benchmark run. Spawns one ``perf stat`` subprocess
    in :meth:`start`, attributes its interval samples to spans by
    wall-clock overlap on :meth:`finalize_span`.
    """

    name: str = "l3_perf"
    layer: str = "l3"
    # `perf stat -a` counts the whole node, and the PMU is a fixed set of
    # counters: two collectors on one node multiplex them. Measured with three
    # concurrent sessions here — 22-91% counter-enabled, cycles diverging
    # 1.81e9 / 4.98e9 / 1.96e9. So exactly one process per node may own this.
    node_scoped: bool = True
    # Programs the PMU, so it also contends with any OTHER PMU probe in the
    # same process — which the node lease cannot see, because that arbitrates
    # between processes.
    pmu_exclusive: bool = True

    def __init__(
        self,
        *,
        events: Optional[List[str]] = None,
        sample_interval_ms: int = 100,
        core_range: Optional[str] = None,
        target: Optional[str] = None,
        host: Optional[str] = None,
    ) -> None:
        """Build an L3 plugin instance.

        Parameters
        ----------
        events:
            Override the default counter event list.
        sample_interval_ms:
            How often perf emits an interval row (lower = finer span
            attribution, higher = lower overhead). 100 ms matches the
            harness default.
        core_range:
            Restrict sampling to a CPU range (perf ``-C`` flag), e.g.
            ``"0-21"``. Ignored unless target is system-wide.
        target:
            Attribution scope. ``None`` / ``"system"`` is system-wide
            (legacy behaviour); ``"self"`` attaches to the current
            process's PID; ``"pid:<N>"`` and ``"cgroup:<PATH>"`` attach
            to specific PIDs or cgroups. See
            :func:`target_to_perf_args` for the full grammar. Use
            ``"self"`` for in-process benchmark adapters like
            synthetic_cpu — system-wide on a 344-core box dilutes IPC
            by a large factor.
        host:
            ssh target to sample **on** instead of this machine, defaulting
            from ``AGENTSYSPERF_L3_HOST``. Required for multi-node runs: the
            workload's containers live on the worker node, and a local perf
            cannot see them at all. The env var is the only channel that
            reaches this plugin, because ``discover_measurements()``
            instantiates entry-point plugins with no arguments.
        """
        super().__init__()
        self._events = list(events or DEFAULT_EVENTS)
        self._sample_interval_ms = sample_interval_ms
        self._core_range = core_range
        self._target = _resolve_target(target)
        self._host = (
            host if host is not None else os.environ.get("AGENTSYSPERF_L3_HOST", "")
        ).strip()
        # CPU count of the *measured* host: it sets the physical-impossibility
        # ceiling, so taking it from the harness would misjudge remote counts.
        self._cpu_count = os.cpu_count() or 1
        self._remote_pidfile = ""
        self._proc: Optional[subprocess.Popen] = None
        self._csv_path: Optional[Path] = None
        self._csv_file = None
        self._t0_perf_clock: Optional[float] = None
        # span_id -> (open_rel_ts_s, kind, node_id)
        self._open_spans: Dict[str, Tuple[float, str, str]] = {}
        # span_id -> finalized record window so stop() doesn't re-emit
        self._closed: set = set()
        self._lock = threading.Lock()
        self._available = False
        # The remote ssh probe's answer, once asked, so the PMU election and
        # start() do not each spend a round trip on it.
        self._remote_ok: Optional[bool] = None

    def pmu_available(self) -> bool:
        """Whether start() would collect, asked before it runs.

        The PMU election keeps one PMU probe and drops the rest, and it used to
        elect this one by rank alone: on a host with no perf, the one probe it kept
        stood down at start and the run had no PMU layer at all. Same checks as
        start(), spawning nothing that outlives the check.
        """
        if self._host and self._target == "self":
            return False
        if self._host:
            if self._remote_ok is None:
                self._remote_ok = self._check_remote_available()
            return self._remote_ok
        return perf_available()

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self, *, run_id: str, output_dir: Path) -> None:
        """Spawn the long-lived perf-stat subprocess.

        On a host without perf access this logs a warning and leaves
        ``_available=False`` — every subsequent observe_span/finalize_span
        becomes a no-op and the run continues without L3 records.
        """
        # ``self`` is a PID on THIS machine. Sent over ssh it names nothing, or
        # some unrelated process on the other node, and the row would still say
        # ``process:<pid>`` — a scope the attribution guard accepts. Stand down
        # before touching the remote host: an absent layer, not a lying one.
        if self._host and self._target == "self":
            logger.warning(
                "L3 perf: standing down for run %s — target 'self' is this "
                "machine's pid %d, but AGENTSYSPERF_L3_HOST=%s samples another "
                "host. Use AGENTSYSPERF_L3_TARGET=cgroup:<path> (the pod's cgroup "
                "there) or leave it unset for node-wide.",
                run_id, os.getpid(), self._host,
            )
            return
        if self._host:
            if self._remote_ok is None:
                self._remote_ok = self._check_remote_available()
            if not self._remote_ok:
                return
        elif not perf_available():
            logger.warning(
                "L3 perf: perf binary unavailable or kernel.perf_event_paranoid "
                "blocks counter access; L3 records will be empty for run %s",
                run_id,
            )
            return

        # Stand down rather than collect contended counts. A second perf on the
        # same PMU time-slices both, and the damage is silent: measured in
        # `_node_lease.py`'s own notes as counter-enabled fractions of 22-91% and
        # cycle counts diverging 1.81e9/4.98e9/1.96e9 for one interval. A PMU
        # probe has no useful degraded mode, so this follows perfspect and
        # reports nothing with a reason rather than something wrong — the
        # difference between an absent layer and a lying one.
        #
        # This is the half of the leak fix that protects the NEXT run: the
        # ``timeout`` ceiling bounds how long a stray can live, this refuses to
        # measure while one does. The node lease cannot cover it (an orphan never
        # takes the lease) and neither can `_elect_pmu_owner` (it only sees
        # probes registered in this process).
        holders = _pmu_holders(self._host)
        if holders:
            self._available = False
            logger.warning(
                "L3 perf: standing down for run %s — perf already holds the PMU "
                "on %s (pid%s %s). Two system-wide collectors multiplex the same "
                "counters and both readings become scaled estimates, so no L3 "
                "records is the honest outcome. Investigate before re-running: "
                "`pgrep -x perf` there, and note a stray may be an orphan from an "
                "earlier run that died before stop() ran.",
                run_id, self.measured_host,
                "" if len(holders) == 1 else "s", ",".join(holders),
            )
            return

        output_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = output_dir / "l3_perf_continuous.csv"
        self._csv_file = self._csv_path.open("w")

        cmd = [
            "perf", "stat",
            "-e", ",".join(self._events),
            "-I", str(self._sample_interval_ms),
            "-x", ",",
        ]
        cmd += target_to_perf_args(self._target)
        # ``-C <range>`` only makes sense for system-wide sampling; perf
        # rejects it alongside ``-p`` / ``--cgroup``. Honour it only in
        # the system-wide path so callers don't get a startup error.
        if self._core_range and (self._target is None or self._target == "system"):
            cmd += ["-C", self._core_range]

        # perf stat writes counter rows to stderr; stdout is unused. Remotely
        # that is the whole transport: ssh forwards the remote stderr into the
        # same CSV file, so the parsing below is unchanged. Unlike perfspect
        # (which must be detached), keeping this channel open IS the stream —
        # what ssh cannot do is deliver the SIGINT that makes perf flush, hence
        # the pid file, written by a shell that then ``exec``s perf so the
        # recorded pid is perf's own.
        # Every spawn goes through `timeout -s INT <cap>` so the child cannot
        # outlive its usefulness even if nothing ever calls stop(). See
        # _DEFAULT_MAX_RUNTIME_S for why this shape and not PR_SET_PDEATHSIG.
        # Note the recorded remote pid becomes `timeout`'s rather than perf's;
        # that is fine because timeout forwards a received INT to its child, so
        # _stop_remote's flush still reaches perf (verified, not assumed).
        capped = ["timeout", "-s", "INT", str(_max_runtime_s()), *cmd]

        self._t0_perf_clock = time.monotonic()
        if self._host:
            # The REMOTE host's /tmp, reached over ssh; this host's TMPDIR says nothing about it.
            self._remote_pidfile = f"/tmp/asp_l3_{uuid.uuid4().hex[:12]}.pid"  # nosec B108
            argv = ["ssh", *_SSH_OPTS, self._host,
                    f"echo $$ > {self._remote_pidfile}; exec "
                    + " ".join(shlex.quote(part) for part in capped)]
        else:
            argv = capped
        # start_new_session makes the child a session/group leader so its pid is
        # its pgid, which is what lets _signal_local_group reap the whole
        # `timeout … perf` tree. The thread-safe modern equivalent of setsid —
        # deliberately not preexec_fn, which is unsafe alongside this process's
        # sampler threads.
        # stdin=DEVNULL here and on every other ssh in this module: ssh forwards its
        # stdin to the remote command, so with an inherited stdin it read the caller's
        # input, the rest of a `while read ...; agentsysperf run ...; done < list` loop
        # or of an `ssh host bash -s` script.
        self._proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=self._csv_file, start_new_session=True,
        )
        self._available = True
        # Covers the exits that DO run Python cleanup — SIGTERM with a handler,
        # an unhandled exception, interpreter shutdown — where stop() would
        # otherwise simply never be called. Not a substitute for the timeout
        # ceiling: atexit does not run on SIGKILL, which is how the 15-day
        # orphan survived. stop() is idempotent, so running twice is harmless.
        atexit.register(self._reap_at_exit)
        if self._host and not self._align_to_first_sample():
            return
        logger.info(
            "L3 perf: started continuous sampling (run=%s, events=%d, "
            "interval=%dms, target=%s, host=%s, csv=%s)",
            run_id, len(self._events), self._sample_interval_ms,
            self._target or "system", self.measured_host, self._csv_path,
        )

    @property
    def measured_host(self) -> str:
        """The machine whose PMU this reads — ``"local"`` or an ssh target."""
        return self._host or "local"

    @property
    def measured_scope(self) -> str:
        """What on that machine the counters cover.

        ``node``
            ``perf stat -a``: every CPU on the host, all processes. The default.
        ``cores:<range>``
            ``-a -C <range>``: the listed CPUs only. Measured on this cluster,
            scoping to the sandbox balloon's ``97-104,289-296`` reports ~13.4M
            cycles per 100 ms against ~294M node-wide — a ~22x difference, so
            this distinction decides whether a number means anything.
        ``process:<pid>`` / ``cgroup:<path>``
            ``-p`` / ``--cgroup``: that process tree or cgroup only.

        ``self`` and ``pid:<N>`` are both reported in the documented
        ``process:<pid>`` form rather than echoed back verbatim: the scope is
        what a reader of a stored row needs, and "self" does not say whose
        process it was once the row outlives the process that wrote it.

        An unrecognised target is reported as what perf actually does with it:
        :func:`target_to_perf_args` falls back to ``-a``, so echoing the string
        back would label a node-wide row with a scope the guard accepts.
        """
        target = self._target
        if target == "self":
            return f"process:{os.getpid()}"
        if target and target.startswith("pid:"):
            return f"process:{target[4:]}"
        if target and target.startswith("cgroup:"):
            return str(target)
        # ``-C`` is only passed on the system-wide path (see start()).
        if self._core_range and target in (None, "system"):
            return f"cores:{self._core_range}"
        return "node"

    def _check_remote_available(self) -> bool:
        """Probe perf on the remote node, and learn its CPU count.

        Failing here is the honest outcome: with a host configured, sampling
        locally instead would answer a different question than the caller asked.
        """
        probe = subprocess.run(
            ["ssh", *_SSH_OPTS, self._host,
             "perf stat -a -e cycles -- sleep 0.05 >/dev/null 2>&1; "
             "echo rc=$?; nproc"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
        )
        lines = [ln.strip() for ln in (probe.stdout or "").splitlines() if ln.strip()]
        rc = next((ln[3:] for ln in lines if ln.startswith("rc=")), "")
        if probe.returncode != 0 or rc != "0":
            logger.warning(
                "L3 perf: system-wide perf does not work on %s (ssh rc=%s, perf "
                "rc=%s: %s) — no L3 records for this run. Fix on that node: "
                "sudo sysctl kernel.perf_event_paranoid=0",
                self._host, probe.returncode, rc or "?",
                (probe.stderr or "").strip()[:200],
            )
            return False
        if lines and lines[-1].isdigit():
            self._cpu_count = int(lines[-1])
        return True

    def _align_to_first_sample(self, timeout_s: float = 20.0) -> bool:
        """Re-base the span clock on the remote perf's own first interval.

        perf's ``-I`` timestamps count from *its* start, which over ssh is
        connection setup plus perf init later than our ``time.monotonic()``
        reference. Left uncorrected that skew shifts every span window by up to
        a second, which silently mis-attributes short phases. The first emitted
        row is one interval old, so ``t0 = now - first_ts`` lands within one
        interval of the truth.
        """
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            rows = self._read_intervals()
            if rows:
                self._t0_perf_clock = time.monotonic() - rows[0][0]
                return True
            if self._proc is not None and self._proc.poll() is not None:
                break
            time.sleep(0.1)
        self._available = False
        logger.warning(
            "L3 perf: no interval rows arrived from %s within %.0fs (ssh exit=%s)"
            " — disabling the layer rather than attributing samples we don't "
            "have. Check that perf runs there and that the events are supported.",
            self._host, timeout_s,
            self._proc.poll() if self._proc is not None else "?",
        )
        return False

    def _read_intervals(self) -> List[Tuple[float, str, float]]:
        if self._csv_path is None or not self._csv_path.exists():
            return []
        try:
            return parse_perf_csv_interval(self._csv_path.read_text())
        except OSError:
            return []

    def observe_span(
        self, *, span_id: str, kind: str, node_id: str,
    ) -> None:
        """Record the span's open time so finalize can attribute samples."""
        if not self._available or self._t0_perf_clock is None:
            return
        rel = time.monotonic() - self._t0_perf_clock
        with self._lock:
            self._open_spans[span_id] = (rel, kind, node_id)

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        """Slice the interval CSV to this span's window, emit one record."""
        if not self._available or self._t0_perf_clock is None:
            return
        with self._lock:
            opened = self._open_spans.pop(span_id, None)
            if opened is None:
                return
            self._closed.add(span_id)
        open_rel, kind, node_id = opened
        close_rel = time.monotonic() - self._t0_perf_clock

        record = self._emit_for_window(
            span_id=span_id, kind=kind, node_id=node_id,
            window_start_s=open_rel, window_end_s=close_rel,
        )
        if record is not None:
            yield record

    def stop(self) -> Iterable[MeasurementRecord]:
        """SIGINT the perf subprocess so it flushes; close the CSV.

        Does not retroactively emit per-span records that finalize_span
        missed — those would carry trailing samples we couldn't have
        attributed deterministically. Callers should ensure every
        opened span has a matching close before stop() runs.
        """
        if not self._available:
            return ()
        if self._host:
            self._stop_remote()
        elif self._proc is not None:
            self._signal_local_group(signal.SIGINT)
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # SIGINT didn't land (perf can ignore it while flushing a
                # large event set). Escalate, then reap: without a second
                # wait() the child stays a zombie and any thread joining on
                # it blocks forever, which hangs RunContext teardown.
                self._signal_local_group(signal.SIGKILL)
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "L3 perf: perf stat (pid %s) survived SIGKILL; "
                        "leaving it unreaped rather than blocking teardown",
                        self._proc.pid,
                    )
            self._proc = None
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        logger.info(
            "L3 perf: stopped continuous sampling (host=%s, csv=%s)",
            self.measured_host, self._csv_path,
        )
        return ()

    def _signal_local_group(self, sig: int) -> None:
        """Signal the whole local process group, not just ``self._proc``.

        Load-bearing, and measured rather than assumed: the child is
        ``timeout … perf``, and **SIGKILL cannot be forwarded** — sending it to
        ``timeout`` alone reaps the wrapper and leaves perf running as an orphan,
        which is precisely the leak the runtime ceiling exists to prevent (tested
        directly on this host: SIGKILL to ``timeout`` left its child alive;
        killing the group got both). ``start_new_session=True`` at spawn makes
        the child a session/group leader, so its pid *is* the pgid.

        Falls back to signalling the bare pid if the group is already gone
        (``ProcessLookupError``) — nothing left to clean up in that case.
        """
        proc = self._proc
        if proc is None:
            return
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            # Group already reaped, or we never became a group leader; fall back
            # so behaviour is never worse than signalling the pid directly.
            try:
                proc.send_signal(sig)
            except (ProcessLookupError, OSError):
                pass

    def _reap_at_exit(self) -> None:
        """Kill a still-running perf child at interpreter shutdown.

        Registered from :meth:`start`. Deliberately minimal and never raising:
        this runs during shutdown, where the import system and logging may
        already be partly torn down, so it does not try to parse, emit records or
        recover data — the run is over. Its only job is to not leave a counter
        running.

        Not a substitute for the ``timeout`` ceiling; ``atexit`` does not run on
        SIGKILL, which is the case that produced the 15-day orphan.
        """
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if self._host:
                self._stop_remote()
            else:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:  # noqa: BLE001 — shutdown path, must not raise  # nosec B110
            pass

    def _stop_remote(self) -> None:
        """Flush and reap the remote perf, then the ssh client that carried it.

        Killing the local ssh client would strand the remote perf still counting
        (ssh forwards no signals), so the SIGINT goes over a second connection to
        the pid the launcher recorded. perf's trailing rows travel back through
        the still-open first channel, which is why the CSV is only closed after
        ssh exits on its own.
        """
        pidfile = self._remote_pidfile
        # Signal the process GROUP, derived from the recorded pid at kill time.
        # The recorded pid is now `timeout`'s (it is what the launcher exec's),
        # and SIGKILL cannot be forwarded through it — so a bare `kill -KILL
        # <pid>` would reap the wrapper and orphan perf, recreating the very leak
        # the ceiling prevents. The pgid is read with `ps` rather than assumed
        # equal to the pid, because whether sshd's shell is a group leader is not
        # a property we control. `kill -- -PGID` signals every member, so perf is
        # reached whatever wraps it.
        pgid_expr = (
            f'P=$(cat {pidfile} 2>/dev/null); '
            f'G=$(ps -o pgid= -p "$P" 2>/dev/null | tr -d " ")'
        )
        try:
            subprocess.run(
                ["ssh", *_SSH_OPTS, self._host,
                 f'{pgid_expr}; [ -n "$G" ] && kill -INT -- "-$G" 2>/dev/null; '
                 f'kill -INT "$P" 2>/dev/null; :'],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
            )
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("L3 perf: remote stop on %s failed: %s", self._host, exc)
        finally:
            # A survivor would keep counting into the next run, and its rows
            # would land in whatever CSV the next ssh happens to write to. Group
            # kill for the reason above: SIGKILL to `timeout` alone orphans perf.
            subprocess.run(
                ["ssh", *_SSH_OPTS, self._host,
                 f'{pgid_expr}; [ -n "$G" ] && kill -KILL -- "-$G" 2>/dev/null; '
                 f'kill -KILL "$P" 2>/dev/null; rm -f {pidfile}; :'],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
            )
            self._proc = None

    # ── Internal: window → record ─────────────────────────────────────

    def _emit_for_window(
        self,
        *,
        span_id: str,
        kind: str,
        node_id: str,
        window_start_s: float,
        window_end_s: float,
    ) -> Optional[MeasurementRecord]:
        if self._csv_path is None or not self._csv_path.exists():
            return None
        # Re-read the CSV every finalize. The cost is dominated by
        # subprocess wakeup latency at the perf-stat sampler, not by
        # parsing a few KB of CSV per span — fine for the typical
        # ~10 spans/run at this scale. If span counts grow large we
        # can switch to a tail-follower; for now, simplicity wins.
        try:
            text = self._csv_path.read_text()
        except OSError:
            return None
        intervals = parse_perf_csv_interval(text)
        if not intervals:
            return None

        # Per-interval sanity gate, applied BEFORE summing. Corruption arrives
        # in bursts (54 contiguous blocks over one 21-min run), so summing first
        # would let a handful of ~1e17 intervals poison a span that is otherwise
        # 74% good. Drop the impossible intervals and keep the rest.
        interval_ceiling = (
            self._cpu_count * _MAX_PLAUSIBLE_GHZ * 1e9
            * (self._sample_interval_ms / 1000.0)
        )
        # When cycles is impossible at a timestamp, every event sampled at that
        # timestamp is suspect (they are corrupted together), so reject the
        # whole interval rather than just the one counter.
        bad_ts = {
            ts for ts, event, value in intervals
            if event == "cycles" and value > interval_ceiling
        }

        # Counter-enabled fractions for the same rows. Read from the text already
        # in hand, and looked up only for intervals that survive the window and
        # sanity filters below — an enabled fraction from a discarded interval
        # describes nothing.
        enabled_by_row = parse_perf_csv_enabled(text)

        sums: Dict[str, float] = {}
        sample_counts: Dict[str, int] = {}
        enabled_seen: List[float] = []
        for ts, event, value in intervals:
            if ts < window_start_s or ts > window_end_s:
                continue
            if ts in bad_ts:
                continue
            sums[event] = sums.get(event, 0.0) + value
            sample_counts[event] = sample_counts.get(event, 0) + 1
            en = enabled_by_row.get((ts, event))
            if en is not None:
                enabled_seen.append(en)

        if not sums:
            return None  # Window too short to capture any sample.

        dropped = sum(
            1 for ts, event, _ in intervals
            if event == "cycles" and ts in bad_ts
            and window_start_s <= ts <= window_end_s
        )
        if dropped:
            kept = sample_counts.get("cycles", 0)
            logger.warning(
                "L3 perf: span %s dropped %d of %d intervals as physically "
                "impossible (>%.3g cycles per %dms on %d CPUs); metrics "
                "derived from the remaining %d.",
                span_id, dropped, dropped + kept, interval_ceiling,
                self._sample_interval_ms, self._cpu_count, kept,
            )

        duration_s = max(window_end_s - window_start_s, 1e-9)

        # Counter-sanity check. `perf stat` can exit 0 and emit well-formed CSV
        # in which every event reads back a near-identical ~1e18 count, giving
        # IPC ~= 1.0 and miss rates ~= 100% (sometimes >100%) — numbers the
        # analyzers turn into confident, wrong verdicts. Two triggers observed
        # on a 288-core Clearwater Forest host:
        #   - an exclusive-PMU collector holding the counters (every interval corrupt)
        #   - heavy event multiplexing under contention for a limited number of
        #     PMU slots (bursty: 26% of intervals over a 21-min run, in 54
        #     contiguous blocks, all at a low counter-enabled fraction)
        # Reject on physical impossibility rather than trusting the exit code.
        if not _counts_are_physical(sums, duration_s, self._cpu_count):
            logger.warning(
                "L3 perf: discarding span %s — counter values are physically "
                "impossible (cycles=%.3g over %.1fs on %d CPUs). perf exited "
                "cleanly but the counts cannot be real. Usual causes: another "
                "tool holds the PMU (an exclusive-PMU collector cannot run "
                "alongside perf; AGENTSYSPERF_DISABLE_EMON=1 stands the "
                "agentsysperf-emon plugin down), or severe event multiplexing.",
                span_id, sums.get("cycles", 0.0), duration_s, self._cpu_count,
            )
            return None

        payload = {
            "kind": kind,
            "node_id": node_id,
            "duration_s": duration_s,
            # Which machine these counters came from. Without it a multi-node
            # run stores rows that cannot be attributed to anything.
            "measured_host": self.measured_host,
            # *What* on that machine they cover. ``node`` means ``perf -a``: the
            # whole host, every other process included, so the numbers are node
            # context and not this span's cost. Consumers need to tell that apart
            # from a cpuset- or process-scoped capture, and could not before —
            # which is how three analyzers came to publish node-wide counters as
            # per-span verdicts. Written forward-only: rows stored before this
            # existed carry no scope, and inferring one for them would be
            # fabrication, so the analyzers treat absent scope as unknown.
            "measured_scope": self.measured_scope,
            "events": dict(sums),
            "sample_counts": dict(sample_counts),
        }
        if enabled_seen:
            # How much of the window the counters were actually running. Under
            # 100% perf SCALES the counts up to estimate the full interval, so
            # every derived metric below is an extrapolation and its error grows
            # as this falls. Recorded because it was not: all 745 stored l3 rows
            # carry no such field, so a 100%-enabled IPC and a 41%-enabled one
            # read identically to the analyzers that threshold on them.
            #
            # The MINIMUM, not the mean: multiplexing arrives in bursts (26% of
            # intervals over one 21-min run, in 54 contiguous blocks), and a mean
            # over a mostly-clean window hides exactly the stretch that corrupted
            # the sum. Names match the vocabulary the sweep's point.json already
            # uses, so one caveat serves both paths.
            payload["counter_enabled_pct_min"] = round(min(enabled_seen), 2)
            payload["counter_enabled_pct_mean"] = round(
                sum(enabled_seen) / len(enabled_seen), 2)
            payload["counters_multiplexed"] = min(enabled_seen) < 100.0
        # Derived metrics — only emit when the underlying counters
        # are present, never coerce missing data to zero.
        cyc = sums.get("cycles", 0.0)
        ins = sums.get("instructions", 0.0)
        if cyc > 0:
            payload["ipc"] = ins / cyc
        cache_refs = sums.get("cache-references", 0.0)
        cache_miss = sums.get("cache-misses", 0.0)
        if cache_refs > 0:
            payload["cache_miss_pct"] = 100.0 * cache_miss / cache_refs
        br = sums.get("branch-instructions", 0.0)
        br_miss = sums.get("branch-misses", 0.0)
        if br > 0:
            payload["branch_miss_pct"] = 100.0 * br_miss / br
        if cache_miss > 0 and duration_s > 0:
            payload["llc_miss_per_s"] = cache_miss / duration_s

        return MeasurementRecord(
            span_id=span_id,
            layer=self.layer,
            payload=payload,
        )


__all__ = ["L3PerfMeasurement"]
