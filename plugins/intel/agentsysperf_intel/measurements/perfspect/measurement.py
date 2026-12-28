#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
PerfSpect Measurement Plugin for AgentSysPerf
============================================

Integrates Intel PerfSpect metrics collection into AgentSysPerf's measurement
framework. Provides TMA (Top-down Microarchitecture Analysis) breakdown,
cache metrics and memory bandwidth per span.

NO POWER OR ENERGY DATA. This plugin maps only the TMA buckets, IPC/CPI, memory
bandwidth and branch-misprediction ratio, plus a raw passthrough of whatever
else the summary CSV carries — and across the 115 distinct payload keys stored
to date, not one is a watt, joule, RAPL or energy figure. Nothing else in
AgentSysPerf reads power either, so no perf-per-watt or joules-per-token number
can be produced here. The earlier "power data
per span" claim in this docstring was wrong.

References:
- Intel PerfSpect: https://github.com/intel/PerfSpect
- Intel Top-Down Methodology: https://www.intel.com/content/www/us/en/developer/articles/technical/top-down-microarchitecture-analysis.html
- Yasin, "A Top-Down method for performance analysis and counters architecture", ISPASS 2014

PerfSpect advantages over raw `perf stat`:
- Pre-built TMA metric formulas per microarchitecture
- Compact core + uncore metrics in one collection
- CSV output for easy parsing
- Works without a vendor kernel driver: it drives plain perf

Prerequisites:
- PerfSpect binary available (~/perfspect/perfspect or on PATH)
- kernel.perf_event_paranoid <= 1
- Linux perf subsystem available
"""

from __future__ import annotations

import csv
import io
import logging
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from agentsysperf.protocols import MeasurementRecord

logger = logging.getLogger(__name__)


def _norm_kind(kind: str) -> str:
    """Normalize a span kind so "terminal-bench" and "terminal_bench" match."""
    return kind.replace("-", "_")


#: Shortest span that can yield metrics, measured — not the 10s this once
#: assumed. PerfSpect writes nothing until it has finished configuring the
#: target, collected metadata, and completed one ``--interval`` (5s default),
#: and the configure/metadata phase scales with core count: on a 384-CPU
#: Granite Rapids host the first metrics file appears at **30.3s**, and a run
#: terminated at 20s exits reporting "no metrics collected" with an empty
#: output dir. The old 10s floor therefore passed spans that could only ever
#: produce zero rows, and the layer went silent with no stated cause.
#:
#: A span below this floor is not measurable by this tool at all — the fix is a
#: longer span (task-level, not phase-level) or a different layer, not a
#: smaller interval, because init dominates.
MIN_SPAN_S = 30.0

#: PerfSpect's own default ``--interval``; we do not override it (lowering it
#: does not help, since configure+metadata dominates the floor above).
_PERFSPECT_INTERVAL_S = 5

#: Where a remote target is expected to keep the binary. Auto-detection cannot
#: run over there, so this is a convention (the install path PerfSpect's own
#: tarball produces); override with ``perfspect_path=``.
_REMOTE_PERFSPECT_PATH = "~/perfspect/perfspect"

#: ssh options for every remote call: never prompt (a prompt inside a measured
#: span would hang the workload), and fail fast rather than stalling a span.
_SSH_OPTS = (
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
    "-o", "ConnectTimeout=10",
)


def _disabled_by_env() -> bool:
    """True when ``AGENTSYSPERF_DISABLE_PERFSPECT`` stands the layer down."""
    return os.environ.get("AGENTSYSPERF_DISABLE_PERFSPECT", "").lower() in (
        "1", "true", "yes",
    )


def _needs_noroot() -> bool:
    """True when PerfSpect must be told not to elevate.

    PerfSpect defaults to re-exec'ing itself under sudo. On a host where the
    user is not root and sudo needs a password, that fails non-interactively
    with "failed to elevate privileges on local target / no targets remain"
    and NO metric files are written. `--noroot` collects core metrics only
    (no uncore), so only pass it when elevation would actually fail.
    """
    if os.geteuid() == 0:
        return False
    try:
        return subprocess.run(
            ["sudo", "-n", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).returncode != 0
    except (OSError, subprocess.SubprocessError):
        return True


def _pmu_corrupted(metrics: Mapping[str, Any]) -> bool:
    """True when the parsed metrics carry the PMU-contention fingerprint.

    An exclusive-PMU collector reserves the counters. A PerfSpect collection
    that overlaps one still exits cleanly and writes a full summary CSV, but perf
    hands back identical counts for cycles and instructions, so IPC and CPI
    both come out as exactly 1.0 (stddev 0) and CPU utilization reads in the
    tens of millions of percent. Neither tool reports an error, so this has to
    be caught on the values themselves.
    """
    # CPU utilization is a percentage; anything past 100% per-CPU is impossible
    # and the contended reading lands in the tens of millions.
    util = metrics.get("cpu_utilization_pct")
    if isinstance(util, (int, float)) and util > 100.0:
        return True

    # cycles == instructions exactly, to six decimal places, in both
    # directions. A real workload does not sit on 1.000000/1.000000.
    ipc, cpi = metrics.get("ipc"), metrics.get("cpi")
    return ipc == 1.0 and cpi == 1.0


class PerfSpectMeasurement:
    """Measurement plugin that collects PerfSpect metrics per span.

    Collects TMA L1/L2 breakdown, CPI/IPC, cache hit rates and memory
    bandwidth using PerfSpect's `metrics` subcommand. No power or energy
    metric is collected — see the module docstring.

    Parameters
    ----------
    perfspect_path : str, optional
        Path to perfspect binary. Auto-detected if not specified.
    scope : str, default="system"
        Collection scope: "system", "process", or "cgroup".
    target_pids : list of int, optional
        PIDs to monitor (only with scope="process").
    categories : list of str, optional
        Metric categories to collect. Default: all available.
    host : str, optional
        ssh target whose PMU to read, instead of this machine's. Defaults to
        ``$AGENTSYSPERF_PERFSPECT_HOST`` (empty = local). Use it whenever the
        workload runs on another node — on the Kubernetes sandbox backend the
        task pods run on the node given to ``--sandbox-node``, and a local
        collection there measures the harness, not the workload. Requires
        PerfSpect installed on that node (``~/perfspect/perfspect``),
        key-based ssh, and — for uncore metrics — passwordless sudo there.
    """

    name = "perfspect"
    layer = "perfspect"
    # PerfSpect drives `perf` underneath, so two collectors on one node contend
    # for the same PMU as l3_perf's do. True even at scope="process": the
    # counters are the node's hardware either way.
    node_scoped = True
    # Drives perf underneath, so it multiplexes l3_perf's counters when both
    # are registered — measured, and the reason CPUBoundAnalyzer refused a CPU
    # exerciser until one of the two was disabled.
    pmu_exclusive = True

    def __init__(
        self,
        *,
        perfspect_path: Optional[str] = None,
        scope: str = "system",
        target_pids: Optional[List[int]] = None,
        categories: Optional[List[str]] = None,
        max_duration_s: int = 3600,
        collect_kinds: Optional[List[str]] = None,
        noroot: Optional[bool] = None,
        host: Optional[str] = None,
    ) -> None:
        # Which machine's PMU this reads. On a multinode cluster the harness and
        # the workload are on different hosts: the agent driver runs here, the
        # task containers run on a worker node, and a system-scope collection on
        # THIS host would profile the harness while reporting numbers that read
        # as the workload's. Set host (or AGENTSYSPERF_PERFSPECT_HOST) to the
        # node the workload actually runs on — the same node passed to
        # ``--sandbox-node``.
        self._host = (
            host if host is not None
            else os.environ.get("AGENTSYSPERF_PERFSPECT_HOST", "")
        ).strip()
        self._perfspect_path = (
            perfspect_path or (_REMOTE_PERFSPECT_PATH if self._host
                               else self._find_perfspect())
        )
        self._scope = scope
        self._target_pids = target_pids
        self._categories = categories
        # PerfSpect needs a span of at least MIN_SPAN_S and spawns a heavy
        # process per span. The agent loop emits many 0-4s sub-spans
        # (kind=inference/execution), so collecting on those wastes spawns and
        # yields nothing. Restrict to long top-level task spans.
        # Match separator-insensitively: span kinds arrive as the benchmark id
        # (run_driver passes kind=cfg.benchmark), and the CLI spells it
        # "terminal-bench" while the entry points spell it "terminal_bench".
        # synthetic_cpu is deliberately NOT in this default set: its tasks target
        # default_duration_s=3.0 and the CLI exposes no way to lengthen them, so
        # every such span falls far below MIN_SPAN_S. Instrumenting them spawned
        # a perfspect per task, blocked for the teardown, and produced nothing.
        # Pass collect_kinds=["synthetic_cpu"] explicitly if you drive the
        # adapter from Python with a duration above the floor.
        self._collect_kinds = {
            _norm_kind(k) for k in (
                collect_kinds
                or ("terminal_bench", "harbor", "task", "swe_bench", "tau_bench")
            )
        }
        #: Kinds already reported as skipped, so the warning below fires once per
        #: distinct kind instead of once per span.
        self._warned_kinds: set[str] = set()
        # PerfSpect only writes metric files on NATURAL completion of a fixed
        # --duration run (a killed `--duration 0` run yields "no metrics
        # collected"). So we launch with a generous upper-bound duration at
        # span start and terminate-then-parse at span end; PerfSpect flushes a
        # partial summary on its own interval cadence.
        self._max_duration_s = max_duration_s
        self._noroot_explicit = noroot is not None
        self._noroot = _needs_noroot() if noroot is None else noroot
        if self._noroot:
            logger.info(
                "PerfSpect running with --noroot (no passwordless sudo); "
                "core metrics only, uncore/memory-bandwidth metrics unavailable"
            )
        self._output_dir: Optional[Path] = None
        self._active_spans: Dict[str, Dict[str, Any]] = {}
        self._available = self._check_available()

    # ─── Measurement Protocol ────────────────────────────────────────

    def start(self, *, run_id: str = "", output_dir: Optional[Path] = None) -> None:
        """Initialize measurement plugin.

        Signature matches the Measurement protocol (``run_id``/``output_dir``
        keyword args, as L1/L3 declare). PerfSpect collects into its own temp
        dir, so the args are accepted for protocol conformance but unused.
        """
        # PerfSpect's ~30 event groups and l3_perf's 9 events are both
        # system-wide perf collections; on the same node they multiplex and
        # each layer's counts become time-scaled estimates. That is not the
        # silent corruption a concurrent exclusive-PMU collector causes, but a
        # per-phase study wants the finer layer to hold the PMU alone — and
        # PerfSpect can't describe spans below MIN_SPAN_S anyway. This stands
        # the layer down without unregistering the plugin.
        if _disabled_by_env():
            self._available = False
            logger.info(
                "PerfSpect: disabled via AGENTSYSPERF_DISABLE_PERFSPECT — "
                "leaving the PMU to l3_perf"
            )
            return

        if not self._available:
            logger.warning(
                "PerfSpect not available; measurements will be empty. "
                "Install from: https://github.com/intel/PerfSpect/releases"
            )
            return

        self._output_dir = Path(tempfile.mkdtemp(prefix="agentsysperf_perfspect_"))
        logger.info(f"PerfSpect measurement ready (output: {self._output_dir})")

    def observe_span(self, span_id: str, kind: str = "", node_id: str = "") -> None:
        """Start PerfSpect collection for a span.

        Only top-level task spans (see ``collect_kinds``) are instrumented;
        short turn-level sub-spans (kind=inference/execution) are skipped
        because PerfSpect can't produce metrics for windows below MIN_SPAN_S.
        """
        if not self._available:
            return
        normalized = _norm_kind(kind)
        if normalized not in self._collect_kinds:
            # Once per distinct kind at WARNING, not per span at DEBUG: a kind
            # missing from the allowlist means this layer contributes ZERO rows
            # for it, and the previous DEBUG line made that indistinguishable
            # from "PerfSpect ran and found nothing". A new benchmark id (the
            # run driver passes kind=benchmark) is exactly this case.
            if normalized not in self._warned_kinds:
                self._warned_kinds.add(normalized)
                logger.warning(
                    "PerfSpect is collecting nothing for kind=%s (not in %s) — "
                    "no perfspect rows will exist for these spans. Pass "
                    "collect_kinds=[...] to include it.",
                    kind, sorted(self._collect_kinds),
                )
            else:
                logger.debug("PerfSpect skipping span %s (kind=%s)", span_id, kind)
            return

        span_dir = self._output_dir / span_id.replace("::", "__")
        span_dir.mkdir(parents=True, exist_ok=True)

        try:
            handle = self._start_collector(span_dir)
            self._active_spans[span_id] = {
                "proc": handle,
                "dir": span_dir,
                "start_time": time.time(),
                "kind": kind,
                "node_id": node_id,
            }
            logger.debug("PerfSpect started for span %s on %s", span_id, self.measured_host)
        except Exception as e:
            logger.error(f"Failed to start PerfSpect for span {span_id}: {e}")

    def finalize_span(self, span_id: str) -> List[MeasurementRecord]:
        """Stop PerfSpect collection and parse results."""
        if span_id not in self._active_spans:
            return []

        span_info = self._active_spans.pop(span_id)
        proc = span_info["proc"]
        span_dir = span_info["dir"]
        start_time = span_info["start_time"]
        duration_s = time.time() - start_time

        # Stop perfspect (SIGTERM triggers the metric-file flush) and, for a
        # remote target, bring the metric files back to span_dir.
        try:
            self._stop_collector(proc, span_dir)
        except Exception as e:  # a broken probe must not fail the workload
            logger.error("PerfSpect could not be stopped for span %s: %s", span_id, e)

        # Parse results. Deliberately NOT gated on duration_s: MIN_SPAN_S is a
        # measurement from one host, and init varies with core count, sudo
        # elevation latency and microarchitecture. Whether the summary file was
        # written is ground truth, so it decides; duration only explains an
        # empty result below.
        metrics = self._parse_metrics(span_dir)

        if not metrics:
            # PerfSpect writes metric files only after it has configured the
            # target, collected metadata, and completed one --interval; that
            # init scales with core count (see MIN_SPAN_S). Say which of the two
            # cases this is, with the number, rather than letting the layer go
            # silent and reporting only "no records for any span".
            if duration_s < MIN_SPAN_S:
                logger.warning(
                    "PerfSpect span %s ran only %.1fs; needs >~%.0fs on this "
                    "host (configure + metadata + one %ds interval, and init "
                    "scales with core count) — this span will contribute no "
                    "rows. Expected for a span this short: the perfspect layer "
                    "is UNMEASURED here, not zero — no record is emitted and "
                    "analyzers see the layer as absent. Measure a longer span "
                    "(task-level rather than per-phase).",
                    span_id, duration_s, MIN_SPAN_S, _PERFSPECT_INTERVAL_S,
                )
            else:
                logger.warning(
                    "PerfSpect: no metrics for span %s despite running %.1fs, "
                    "which clears the ~%.0fs floor — this is unexpected. Check "
                    "privilege elevation (--noroot collects no uncore metrics) "
                    "and whether another tool holds the PMU.",
                    span_id, duration_s, MIN_SPAN_S,
                )
            return []

        if _pmu_corrupted(metrics):
            logger.warning(
                "PerfSpect span %s discarded: IPC and CPI both read exactly "
                "1.0, the fingerprint of perf returning identical values for "
                "cycles and instructions. This happens when an exclusive-PMU "
                "collector holds the counters — the two cannot collect at once. "
                "Stop the other collector to get PerfSpect metrics.",
                span_id,
            )
            return []

        # Build measurement record. ``measured_host`` is not decoration: with a
        # remote target these counters come from a different machine than the
        # harness, and a stored row that does not say which host it profiled is
        # unusable evidence.
        payload = {
            "kind": span_info["kind"],
            "node_id": span_info["node_id"],
            "duration_s": duration_s,
            "scope": self._scope,
            "measured_host": self.measured_host,
            **metrics,
        }

        return [
            MeasurementRecord(
                span_id=span_id,
                layer=self.layer,
                payload=payload,
            )
        ]

    def stop(self) -> None:
        """Cleanup all active collections."""
        for span_id in list(self._active_spans.keys()):
            self.finalize_span(span_id)

        if self._output_dir and self._output_dir.exists():
            shutil.rmtree(self._output_dir, ignore_errors=True)

    def _check_remote_available(self) -> bool:
        """Verify the remote node can collect, before a span depends on it.

        Checked over there, not here: this host's paranoid setting and binary
        say nothing about the node being measured, and a span that discovers
        the problem at collection time has already been wasted.
        """
        probe = (
            f"{self._perfspect_path} --version >/dev/null 2>&1 && "
            "cat /proc/sys/kernel/perf_event_paranoid && "
            "(sudo -n true 2>/dev/null && echo sudo_ok || echo sudo_no)"
        )
        try:
            result = self._ssh(probe)
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning("PerfSpect: cannot reach %s (%s)", self._host, e)
            return False
        if result.returncode != 0:
            logger.warning(
                "PerfSpect: %s on %s is not runnable (rc=%s %s)",
                self._perfspect_path, self._host, result.returncode,
                result.stderr.strip()[:200],
            )
            return False
        lines = [ln.strip() for ln in result.stdout.strip().split("\n") if ln.strip()]
        try:
            paranoid = int(lines[-2])
        except (IndexError, ValueError):
            logger.warning("PerfSpect: could not read perf_event_paranoid on %s",
                           self._host)
            return False
        # Elevation is a property of the node being measured, not of this one:
        # local passwordless sudo would otherwise omit --noroot for a remote
        # host that cannot elevate, and PerfSpect then writes no files at all.
        if not self._noroot_explicit:
            self._noroot = lines[-1] != "sudo_ok"
            if self._noroot:
                logger.info(
                    "PerfSpect: no passwordless sudo on %s — collecting with "
                    "--noroot (core metrics only, no uncore/memory bandwidth)",
                    self._host,
                )
        if paranoid > 1:
            logger.warning(
                "PerfSpect: perf_event_paranoid=%s on %s (need <=1) — counters "
                "would come back empty. Fix on that node: "
                "sudo sysctl kernel.perf_event_paranoid=0",
                paranoid, self._host,
            )
            return False
        logger.info("PerfSpect will measure %s (remote), binary %s",
                    self._host, self._perfspect_path)
        return True

    # ─── Collection transport: this host, or the node the workload is on ──
    #
    # Both transports must satisfy the same contract: start a collection whose
    # metric files end up in ``span_dir`` on THIS filesystem by the time
    # ``_stop_collector`` returns, because ``_parse_metrics`` only reads locally.

    @property
    def measured_host(self) -> str:
        """The machine whose PMU this reads — ``"local"`` or an ssh target."""
        return self._host or "local"

    def _start_collector(self, span_dir: Path) -> Dict[str, Any]:
        if self._host:
            return self._start_remote(span_dir)
        # IMPORTANT: do NOT use subprocess.PIPE here. PerfSpect streams a
        # progress spinner to stderr; with an unread PIPE it fills the ~64KB
        # buffer, blocks, and never flushes its metric files (the span dir
        # stays empty). Discard the streams instead.
        proc = subprocess.Popen(
            self._build_command(span_dir),
            # Not the caller's stdin, as on the ssh transport below.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {"local_proc": proc}

    def _stop_collector(self, handle: Dict[str, Any], span_dir: Path) -> None:
        if "remote_dir" in handle:
            self._stop_remote(handle, span_dir)
            return
        proc = handle["local_proc"]
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self._await_summary(lambda: bool(list(span_dir.glob("*_metrics_summary.csv"))))

    # ─── ssh transport ───────────────────────────────────────────────

    def _ssh(self, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
        # stdin=DEVNULL: ssh forwards its stdin to the remote command, so with an
        # inherited stdin it read the caller's input, the rest of a
        # `while read ...; agentsysperf run ...; done < list` loop or of an
        # `ssh host bash -s` script.
        return subprocess.run(
            ["ssh", *_SSH_OPTS, self._host, *args],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
        )

    @staticmethod
    def _kill_pattern(remote_dir: str) -> str:
        """A ``pkill -f`` pattern that cannot match the shell running the pkill.

        ``pkill -f`` matches full command lines, and the command line of the
        remote ``bash -c`` that runs the pkill contains the pattern itself — so
        a literal path kills our own ssh session before it kills perfspect
        (observed: the stop silently produced nothing). Bracketing one character
        makes the regex match the real path while not matching its own text.
        """
        return remote_dir.replace("perfspect_", "perfspec[t]_", 1)

    def _start_remote(self, span_dir: Path) -> Dict[str, Any]:
        """Launch a detached perfspect on the remote node.

        Two ssh facts shape this, both learned the hard way on worker1:

        1. ssh does not forward signals to the remote command, so a collection
           cannot be flushed by terminating the local ssh process — it would die
           with its metric files unwritten. The stop path therefore signals it
           over a second connection.
        2. ``nohup ... &`` is not enough to let ssh exit. perfspect re-execs
           part of itself under ``sudo`` (``sudo bash /tmp/perfspect.tmp.*/
           perf_stat.sh``), and that child inherits the ssh channel and holds it
           open — the pid is echoed, then the ssh call blocks until it is killed.
           ``setsid --fork`` plus redirecting all three fds away from the channel
           is what actually detaches it.

        The handle is the remote directory, not a pid: the pid we could capture
        is the launcher's, and the process that must receive SIGTERM is the
        (possibly re-exec'd, possibly root-owned) one whose command line names
        that directory.
        """
        # The REMOTE host's /tmp, reached over ssh; this host's TMPDIR says nothing about it.
        remote_dir = f"/tmp/agentsysperf_perfspect_{uuid.uuid4().hex[:12]}"  # nosec B108
        cmd = " ".join(
            shlex.quote(part) if part != self._perfspect_path else part
            for part in self._build_command(Path(remote_dir))
        )
        pattern = self._kill_pattern(remote_dir)
        started = self._ssh(
            f"mkdir -p {remote_dir} && "
            f"setsid --fork {cmd} >{remote_dir}/perfspect.log 2>&1 </dev/null && "
            # Confirm it is still alive a moment later, excluding this shell
            # (whose own command line contains the unbracketed path). Without
            # this check a start failure — missing binary, denied sudo — would
            # only surface as an empty span 30s later.
            f"sleep 2 && echo alive=$(pgrep -f {pattern} | grep -cvx $$)"
        )
        alive = ""
        for line in (started.stdout or "").splitlines():
            if line.startswith("alive="):
                alive = line.split("=", 1)[1].strip()
        if started.returncode != 0 or alive in ("", "0"):
            log = self._ssh(f"tail -c 400 {remote_dir}/perfspect.log 2>/dev/null")
            self._ssh(f"rm -rf {remote_dir}")
            raise RuntimeError(
                f"could not start perfspect on {self._host}: "
                f"rc={started.returncode} {started.stderr.strip()[:200]} "
                f"{(log.stdout or '').strip()[:300]}"
            )
        return {"remote_dir": remote_dir, "pattern": pattern}

    def _stop_remote(self, handle: Dict[str, Any], span_dir: Path) -> None:
        """SIGTERM the remote collection, then copy its metric files here."""
        remote_dir, pattern = handle["remote_dir"], handle["pattern"]
        try:
            # sudo because perfspect elevates itself: the login user cannot
            # signal the root-owned half, and the summary is only written on a
            # clean shutdown of the whole collection.
            self._ssh(f"sudo -n pkill -TERM -f {pattern} || pkill -TERM -f {pattern}")
            # perfspect writes root-owned files; the scp below runs as the login
            # user and would silently copy nothing without the chmod.
            self._await_summary(
                lambda: self._ssh(
                    f"ls {remote_dir}/*_metrics_summary.csv >/dev/null 2>&1"
                ).returncode == 0
            )
            self._ssh("sudo", "-n", "chmod", "-R", "a+r", remote_dir)
            copied = subprocess.run(
                ["scp", *_SSH_OPTS, "-q",
                 f"{self._host}:{remote_dir}/*_metrics_summary.csv", str(span_dir)],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
            )
            if copied.returncode != 0:
                logger.warning(
                    "PerfSpect metrics stayed on %s (%s): %s", self._host,
                    remote_dir, copied.stderr.strip()[:200],
                )
        finally:
            # A survivor would keep counting into the next span, and one tree per
            # span would accumulate on a node nobody is watching.
            #
            # These MUST be two separate execs. Bracketing the pattern only
            # protects a command line that does not *also* spell the directory
            # out: put the `rm -rf /tmp/...perfspect_<hex>` in the same line and
            # the bracketed regex matches that literal text, so the pkill kills
            # its own shell — observed on worker1 as 16 half-deleted trees where
            # `rm` got as far as the summary files before dying.
            self._ssh(f"sudo -n pkill -KILL -f {pattern} >/dev/null 2>&1")
            self._ssh(f"sudo -n rm -rf {remote_dir}")

    def _await_summary(self, ready: Any, timeout_s: float = 20.0) -> None:
        """Poll for the summary CSV, which is written during shutdown."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if ready():
                return
            time.sleep(0.5)

    # ─── Internal Helpers ────────────────────────────────────────────

    def _find_perfspect(self) -> Optional[str]:
        """Auto-detect PerfSpect binary location.

        Search order — PATH first, then the two locations PerfSpect's release
        tarball is commonly unpacked into:
        1. On PATH
        2. ~/perfspect/perfspect
        3. ~/dev/perfspect/perfspect
        """
        # Check PATH
        path_bin = shutil.which("perfspect")
        if path_bin:
            logger.debug(f"Found perfspect on PATH: {path_bin}")
            return path_bin

        # Check common locations
        home = Path.home()
        candidates = [
            Path("perfspect/perfspect"),  # Relative to project root
            Path(".venv/perfspect/perfspect"),  # Relative path to .venv
            home / "perfspect" / "perfspect",
            home / "dev" / "perfspect" / "perfspect",
            Path("/opt/intel/perfspect/perfspect"),
        ]

        logger.debug(f"Searching for perfspect binary in {len(candidates)} locations")
        for candidate in candidates:
            logger.debug(f"Checking: {candidate} (exists={candidate.exists()}, executable={candidate.exists() and os.access(candidate, os.X_OK)})")
            if candidate.exists() and os.access(candidate, os.X_OK):
                logger.info(f"Found perfspect at: {candidate}")
                return str(candidate)

        logger.warning(f"PerfSpect binary not found in any candidate location. Searched: {[str(c) for c in candidates]}")
        return None

    def pmu_available(self) -> bool:
        """Whether this layer can collect; read by the PMU owner election.

        The election runs before :meth:`start`, so the env switch that
        :meth:`start` honours is checked here too: a layer that is about to
        stand down must not take the PMU from ``l3_perf``.
        """
        if _disabled_by_env():
            return False
        return bool(self._available)

    def _check_available(self) -> bool:
        """Check if PerfSpect can run on this system."""
        from agentsysperf.platform import vendor_gate

        # The host measured, not the driver's: with a remote target, this CPU's vendor
        # says nothing about the one PerfSpect will read.
        not_here = None if self._host else vendor_gate("intel")
        if not_here:
            # Intel TMA formulas on another vendor's PMU would be wrong numbers.
            logger.info("PerfSpect unavailable: %s", not_here)
            return False
        if not self._perfspect_path:
            logger.warning("PerfSpect binary not found - check search paths with --verbose")
            return False

        logger.debug(f"PerfSpect binary found at: {self._perfspect_path}")

        if self._host:
            return self._check_remote_available()

        # Check perf_event_paranoid
        try:
            with open("/proc/sys/kernel/perf_event_paranoid") as f:
                paranoid = int(f.read().strip())
            logger.debug(f"perf_event_paranoid = {paranoid}")
            if paranoid > 1:
                logger.warning(
                    f"perf_event_paranoid={paranoid} (need <=1 for PerfSpect metrics). "
                    f"Fix with: sudo sysctl -w kernel.perf_event_paranoid=1"
                )
                return False
        except (IOError, ValueError) as e:
            logger.debug(f"Could not check perf_event_paranoid: {e}")
            pass

        logger.info(f"PerfSpect is available at: {self._perfspect_path}")
        return True

    def _build_command(self, output_dir: Path) -> List[str]:
        """Build perfspect metrics command.

        Flag semantics per ``perfspect metrics --help``
        (https://github.com/intel/PerfSpect):
        - --duration is unbounded unless set, so always set it
        - --format csv for parsing
        - --scope process + --pids for per-process attribution
        """
        cmd = [
            self._perfspect_path,
            "metrics",
            # A killed `--duration 0` run flushes NOTHING ("no metrics
            # collected"). A fixed --duration run flushes a partial summary
            # when terminated early, so use a generous upper bound and stop it
            # when the span ends.
            "--duration", str(self._max_duration_s),
            "--format", "csv",
            "--output", str(output_dir),
            "--scope", self._scope,
            "--noupdate",            # skip the Intel-network update check
        ]

        if self._noroot:
            cmd.append("--noroot")

        if self._scope == "process" and self._target_pids:
            cmd.extend(["--pids", ",".join(str(p) for p in self._target_pids)])

        return cmd

    def _parse_metrics(self, span_dir: Path) -> Dict[str, Any]:
        """Parse PerfSpect's summary CSV into a metric dict.

        PerfSpect writes ``<host>_metrics_summary.csv`` with one row per metric
        and columns ``metric,mean,min,max,stddev``. We take the ``mean`` column.
        Metric names are the verbose PerfSpect labels, e.g. ``IPC``,
        ``TMA_Frontend_Bound(%)``, ``memory bandwidth total (MB/sec)``. We map
        the handful the analyzers/exporter consume to stable keys and also keep
        normalized copies of everything for debugging.
        """
        metrics: Dict[str, Any] = {}

        # Prefer the *summary* file; the per-interval file has a wide,
        # timestamped row format we don't need here.
        summary = list(span_dir.glob("*_metrics_summary.csv"))
        csv_files = summary or [
            p for p in span_dir.glob("*.csv")
            if not p.name.endswith("_metrics.csv")  # avoid the wide per-interval file
        ] or list(span_dir.glob("*.csv"))
        if not csv_files:
            stdout_file = span_dir / "stdout.log"
            if stdout_file.exists():
                return self._parse_text_output(stdout_file)
            return {}

        raw: Dict[str, float] = {}
        try:
            with open(csv_files[0]) as f:
                for row in csv.DictReader(f):
                    name = (row.get("metric") or row.get("Metric") or "").strip()
                    val = row.get("mean", row.get("value", row.get("Value", "")))
                    if not name or val in (None, ""):
                        continue
                    try:
                        parsed = float(val)
                    except (ValueError, TypeError):
                        continue
                    # PerfSpect emits "NaN" for metrics it could not compute on
                    # this part (e.g. TMA_......MEM_Bandwidth(%) on some SKUs),
                    # and float("NaN") does NOT raise. A NaN that reaches an
                    # analyzer fails every `>` comparison silently, which reads
                    # downstream as "measured and below threshold" rather than
                    # "not measured" — the same fabrication as a counter
                    # recorded as 0.0. Drop it so the key is simply absent.
                    if not math.isfinite(parsed):
                        continue
                    raw[name] = parsed
        except Exception as e:
            logger.error(f"Failed to parse PerfSpect summary CSV: {e}")
            return {}

        # Map verbose PerfSpect labels -> stable keys the rest of AgentSysPerf uses.
        # TMA buckets are reported as percentages; store as 0-1 ratios.
        label_map = {
            "TMA_Frontend_Bound(%)": ("frontend_bound", 0.01),
            "TMA_Bad_Speculation(%)": ("bad_speculation", 0.01),
            "TMA_Backend_Bound(%)": ("backend_bound", 0.01),
            # Level-2 bucket (the dots encode TMA depth). Previously unmapped,
            # which left MemoryBandwidthAnalyzer's tma_memory_bound signal
            # unreachable on EVERY platform — that was a gap in this label_map,
            # not a property of the silicon. Mapping it here is automatically
            # platform-correct because of the `if label in raw` guard below: on
            # E-core parts PerfSpect emits no TMA rows at all, so the key stays
            # absent and consumers see None from the data rather than from a
            # hardcoded constant. Verified present on this class of P-core part
            # (it read 16.29% on a Xeon Platinum 8592+, perfspect 3.17.0).
            "TMA_..Memory_Bound(%)": ("tma_memory_bound", 0.01),
            "TMA_Retiring(%)": ("retiring", 0.01),
            "IPC": ("ipc", 1.0),
            "CPI": ("cpi", 1.0),
            "memory bandwidth total (MB/sec)": ("memory_bandwidth_gbs", 0.001),
            "branch misprediction ratio": ("branch_miss_ratio", 1.0),
        }
        for label, (key, scale) in label_map.items():
            if label in raw:
                metrics[key] = raw[label] * scale

        # Record the collection scope alongside the numbers. "memory bandwidth
        # total" is machine-wide at --scope system, and consumers that divide it
        # by a per-socket or per-node peak need to know that rather than assume.
        metrics["scope"] = self._scope

        # Keep a normalized copy of every raw metric for debugging/extra panels.
        for name, value in raw.items():
            norm = name.strip().lower().replace(" ", "_").replace("%", "pct")
            metrics.setdefault(norm, value)

        return self._derive_summary(metrics)

    def _parse_text_output(self, stdout_file: Path) -> Dict[str, Any]:
        """Fallback parser for text output."""
        metrics = {}
        try:
            content = stdout_file.read_text()
            for line in content.splitlines():
                if ":" in line and not line.startswith("#"):
                    parts = line.split(":", 1)
                    key = parts[0].strip().lower().replace(" ", "_")
                    value = parts[1].strip()
                    try:
                        metrics[key] = float(value.split()[0])
                    except (ValueError, IndexError):
                        pass
        except Exception as e:  # noqa: BLE001 — a fallback parser; the caller sees no metrics
            logger.warning("could not read PerfSpect text output %s: %s", stdout_file, e)
        return metrics

    def _derive_summary(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Derive summary insights from raw metrics.

        The TMA level-1 buckets and their meaning are defined by the Top-Down
        Methodology (see module docstring). The cut-offs below are **this
        project's triage heuristics**, not values specified by TMA — they exist
        to label a dominant bucket for reporting, and are deliberately coarse:

        - Frontend_Bound > 20%: instruction fetch/decode bottleneck
        - Backend_Bound > 40%: memory or execution unit stalls
        - Bad_Speculation > 10%: branch mispredictions significant
        - Retiring > 70%: workload is efficient (IPC is the limit)

        Treat the ``tma_classification`` they produce as a pointer to where to
        drill down, not as a measurement. ``tma_dominant_bucket`` is threshold
        free and is the sounder field of the two.
        """
        # TMA L1 classification
        tma_keys = {
            "frontend_bound": metrics.get("frontend_bound", None),
            "bad_speculation": metrics.get("bad_speculation", None),
            "backend_bound": metrics.get("backend_bound", None),
            "retiring": metrics.get("retiring", None),
        }

        if all(v is not None for v in tma_keys.values()):
            # Determine dominant bottleneck
            dominant = max(tma_keys, key=lambda k: tma_keys[k])
            metrics["tma_dominant_bucket"] = dominant

            # TMA buckets are stored as 0-1 ratios (see _parse_metrics), so the
            # percentage thresholds documented above become ratios here.
            if tma_keys["retiring"] > 0.70:
                metrics["tma_classification"] = "efficient"
            elif tma_keys["backend_bound"] > 0.40:
                metrics["tma_classification"] = "backend_bound"
            elif tma_keys["frontend_bound"] > 0.20:
                metrics["tma_classification"] = "frontend_bound"
            elif tma_keys["bad_speculation"] > 0.10:
                metrics["tma_classification"] = "speculation_bound"
            else:
                metrics["tma_classification"] = "balanced"

        # Memory subsystem classification
        mem_bw = metrics.get("dram_bandwidth_gbs", metrics.get("mem_bandwidth_gbs"))
        if mem_bw is not None:
            metrics["memory_bandwidth_gbs"] = mem_bw

        # CPI/IPC
        ipc = metrics.get("ipc", metrics.get("instructions_per_cycle"))
        cpi = metrics.get("cpi", metrics.get("cycles_per_instruction"))
        if ipc is not None:
            metrics["ipc"] = ipc
        if cpi is not None:
            metrics["cpi"] = cpi

        return metrics


__all__ = ["PerfSpectMeasurement"]
