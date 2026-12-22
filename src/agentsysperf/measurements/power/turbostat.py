#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Best-effort host package-power monitoring, via turbostat's ``PkgWatt``.

Adapted from an earlier AgentSysPerf power sampler (``agentsysperf/streams/power.py``,
same project and license): the parsing, the Hampel/MAD outlier filter and the metadata
shape. Kept close to the original on purpose — two details in here are hard-won and
easy to get wrong:

* **The aggregate row is preferred over the per-package rows.** turbostat emits one
  aggregate row followed by one row per package; averaging the per-package rows
  instead divides package power by the socket count. Observed on this host:
  aggregate ``319.38 W`` against per-socket ``158.90`` and ``160.56`` — so the
  wrong choice silently halves the answer on a 2-socket part.
* **The filter is versioned** (:data:`POWER_FILTER_VERSION`) and recorded in the
  output, so a number can be re-derived later rather than trusted.

Two adaptations for this tree, both additive:

1. :data:`DEFAULT_TURBOSTAT` was a fixed wrapper path. Here the binary is
   *resolved* (see :func:`resolve_turbostat`) because **PerfSpect already ships a
   working turbostat** — verified producing real PkgWatt on this host — so power
   measurement needs no new install. That closes the gap recorded as "nothing reads
   RAPL, turbostat is docs-only, so we cannot produce or contest a perf-per-watt
   number".
2. Samples are retained **with timestamps** as well as with a phase label. The
   original tags each line with whichever phase is current when it arrives, which
   is right for a sequential matrix but wrong here: this tree's spans nest and
   interleave across threads, so "current phase" would resolve to whichever span
   opened most recently. Timestamps let a consumer slice a span's own window
   instead — the same approach ``l3_perf`` takes with its continuous sampler.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


#: Wrapper path a deployment may install. Tried last: it is a deployment
#: convention rather than something present by default.
DEFAULT_TURBOSTAT = "/usr/local/sbin/agentsysperf-turbostat"

#: Where PerfSpect unpacks its embedded helpers. PerfSpect is a ``go:embed``
#: archive containing ~25 static binaries per arch, turbostat among them, so a
#: host with PerfSpect already has a turbostat that works.
_PERFSPECT_CANDIDATES = (
    "~/perfspect/perfspect",
    "/opt/intel/perfspect/perfspect",
)


def resolve_turbostat(explicit: str = "") -> tuple[str, str]:
    """``(command, source)`` for a usable turbostat, or ``("", reason)``.

    Order: an explicit path, then that wrapper, then ``$PATH``, then
    PerfSpect's embedded copy. Returns the *reason* rather than raising so a
    missing turbostat disables the layer with an explanation instead of failing a
    run — power is additive context, never the point of a benchmark.
    """
    if explicit:
        if os.path.exists(os.path.expanduser(explicit)):
            return os.path.expanduser(explicit), "explicit"
        return "", f"explicit turbostat path does not exist: {explicit}"
    if os.path.exists(DEFAULT_TURBOSTAT):
        return DEFAULT_TURBOSTAT, "wrapper"
    found = shutil.which("turbostat")
    if found:
        return found, "path"
    for candidate in _PERFSPECT_CANDIDATES:
        binary = Path(os.path.expanduser(candidate))
        if not binary.exists():
            continue
        extracted = _extract_perfspect_turbostat(binary)
        if extracted:
            return extracted, "perfspect"
    return "", (
        "no turbostat found (tried an explicit path, "
        f"{DEFAULT_TURBOSTAT}, $PATH, and PerfSpect's embedded copy)"
    )


def _extract_perfspect_turbostat(perfspect: Path) -> str:
    """Unpack PerfSpect's embedded turbostat once, into a cached location.

    ``perfspect extract`` writes ~130 MB of helpers into a timestamped directory,
    so the result is cached rather than re-extracted per run. The destination must
    be exec-permitted, which rules out a ``noexec`` tmpfs.
    """
    cache = Path(os.path.expanduser("~/.cache/agentsysperf/turbostat"))
    cached = cache / "turbostat"
    if cached.exists():
        return str(cached)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        staging = cache / "_extract"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(perfspect), "extract"], cwd=staging, capture_output=True,
            text=True, timeout=180, check=True,
        )
        for found in staging.rglob("turbostat"):
            if found.is_file():
                shutil.copy2(found, cached)
                cached.chmod(0o755)
                break
        shutil.rmtree(staging, ignore_errors=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return str(cached) if cached.exists() else ""
POWER_FILTER_VERSION = "pkg_watt_hampel_mad_v1"
POWER_HARD_CEILING_W = 10_000.0
POWER_MIN_ROBUST_SAMPLES = 10
POWER_MAD_MULTIPLIER = 8.0
POWER_MAD_SCALE = 1.4826
POWER_SCALE_FLOOR_W = 5.0


def _parse_pkg_watt_diagnostics(lines: list[str]) -> dict[str, Any]:
    values: list[float] = []
    raw_numeric_values: list[float] = []
    aggregate_rows: list[float | None] = []
    numeric_rows: list[float | None] = []
    median_w: float | None = None
    mad_w: float | None = None
    accepted_deviation_w: float | None = None
    robust_filter_applied = False
    columns: list[str] | None = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if "PkgWatt" in fields:
            columns = fields
            continue
        if columns is None or len(fields) < len(columns):
            continue
        try:
            index = columns.index("PkgWatt")
            value = float(fields[index])
        except (ValueError, IndexError):
            value = None
        if fields[0] == "-":
            aggregate_rows.append(value)
        else:
            numeric_rows.append(value)

    # Turbostat emits one aggregate row followed by one row per package.
    # Prefer the aggregate so package power is not divided by the row count.
    selected_rows = aggregate_rows if aggregate_rows else numeric_rows
    raw_sample_count = len(selected_rows)
    invalid_sample_count = 0
    hard_ceiling_count = 0
    for value in selected_rows:
        if value is None or not math.isfinite(value):
            invalid_sample_count += 1
            continue
        raw_numeric_values.append(value)
        if value < 0:
            invalid_sample_count += 1
            continue
        if value > POWER_HARD_CEILING_W:
            hard_ceiling_count += 1
            continue
        values.append(value)

    outlier_count = hard_ceiling_count
    if len(values) >= POWER_MIN_ROBUST_SAMPLES:
        robust_filter_applied = True
        median_w = statistics.median(values)
        deviations = [abs(value - median_w) for value in values]
        mad_w = statistics.median(deviations)
        accepted_deviation_w = POWER_MAD_MULTIPLIER * max(
            POWER_MAD_SCALE * mad_w,
            POWER_SCALE_FLOOR_W,
        )
        accepted_values = [
            value
            for value in values
            if abs(value - median_w) <= accepted_deviation_w
        ]
        outlier_count += len(values) - len(accepted_values)
        values = accepted_values

    return {
        "raw_sample_count": raw_sample_count,
        "accepted_sample_count": len(values),
        "invalid_sample_count": invalid_sample_count,
        "outlier_count": outlier_count,
        "hard_ceiling_rejection_count": hard_ceiling_count,
        "median_w": median_w,
        "mad_w": mad_w,
        "accepted_deviation_w": accepted_deviation_w,
        "robust_filter_applied": robust_filter_applied,
        "raw_numeric_values": raw_numeric_values,
        "accepted_values": values,
    }


def _parse_pkg_watt(lines: list[str]) -> list[float]:
    """Return hard-valid PkgWatt values for compatibility with callers."""
    return _parse_pkg_watt_diagnostics(lines)["accepted_values"]


def _extrema(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "max": max(values)}


class TurbostatMonitor:
    """Run one host-level turbostat process and retain phase-aware samples."""

    def __init__(
        self,
        output_dir: Path,
        *,
        command: str = DEFAULT_TURBOSTAT,
        scope: str = "execution",
        interval_s: float = 1.0,
    ) -> None:
        if scope not in ("execution", "all"):
            raise ValueError(f"unsupported power monitor scope: {scope!r}")
        self.output_dir = output_dir
        self.command = command
        self.scope = scope
        self.interval_s = interval_s
        self.log_path = output_dir / "turbostat.log"
        self.samples_path = output_dir / "turbostat_samples.jsonl"
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._phase = "execution"
        self._phase_lock = threading.Lock()
        self._samples: dict[str, list[str]] = {}
        #: ``(arrival_time, line)`` for every sample, in arrival order. The
        #: adaptation described in the module docstring: phase labels cannot
        #: attribute interleaved spans, timestamps can. Guarded by the same lock as
        #: ``_phase`` because the reader thread appends while a span may be closing.
        self._timed: list[tuple[float, str]] = []
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._error: str | None = None
        self._status = "disabled"
        self._warning_emitted = False

    def _argv(self) -> list[str]:
        """The turbostat command line.

        The original invoked ``sudo -n <command>`` with **no arguments**, because its
        ``command`` is a wrapper that embeds them. Here ``command`` may be a bare
        ``turbostat`` resolved from ``$PATH`` or unpacked from PerfSpect, and a bare
        turbostat defaults to every column at a 5 s interval — which both floods the
        parser and means any span shorter than 5 s contains no sample at all. So the
        arguments are supplied unless the resolved binary is the wrapper.

        ``--interval 1`` because span durations here are often single-digit seconds
        (a measured ``admit`` is ~7 s, an ``act`` can be under 1 s); a 5 s interval
        would leave most spans empty. Root is required for RAPL/MSR, hence
        ``sudo -n`` — non-interactive, so a host without passwordless sudo disables
        the layer with a reason instead of hanging on a prompt.
        """
        if self.command == DEFAULT_TURBOSTAT:
            return ["sudo", "-n", self.command]
        return [
            "sudo", "-n", self.command,
            "--quiet",                  # suppress the topology preamble
            # -S is load-bearing, not tidiness. Without it turbostat emits the
            # aggregate row PLUS one row per core — 386 lines per interval on this
            # 384-CPU host — and if the column set does not include a per-core
            # column then field 0 is the wattage on every row, so the parser cannot
            # tell the aggregate from the per-socket rows and averages them
            # together. Measured: that mixture reads ~165 W where the true package
            # total is ~320 W, i.e. it silently halves the answer on a 2-socket
            # part. -S emits ONLY the summary row, so there is nothing to confuse
            # and 2 lines per interval instead of 386.
            "-S",
            "--show", "Core,PkgWatt",
            "--interval", str(self.interval_s),
        ]

    def window_values(self, start: float, end: float) -> list[float]:
        """Accepted PkgWatt values whose samples arrived within ``[start, end]``.

        The span-attribution entry point. Runs the same Hampel/MAD filter the phase
        path uses, so a windowed number and a phase number are derived identically —
        otherwise the two would not be comparable, which is the whole point of
        having both.
        """
        with self._phase_lock:
            lines = [line for stamp, line in self._timed if start <= stamp <= end]
        if not lines:
            return []
        # The parser needs the header row to locate the PkgWatt column, and a
        # window will usually have sliced it off.
        header = next((line for _, line in self._timed if "PkgWatt" in line.split()), "")
        if header and "PkgWatt" not in lines[0].split():
            lines = [header, *lines]
        return _parse_pkg_watt_diagnostics(lines)["accepted_values"]

    def _record_line(self, line: str) -> None:
        with self._phase_lock:
            phase = self._phase
            self._timed.append((time.time(), line))
        self._samples.setdefault(phase, []).append(line)
        with self.samples_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "phase": phase,
                        "time": time.time(),
                        "line": line.rstrip("\n"),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    def _read_output(self, stream: Any) -> None:
        with self.log_path.open("w", encoding="utf-8") as log:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace")
                log.write(line)
                log.flush()
                self._record_line(line)
        stream.close()

    def start(self, phase: str) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._phase = phase
        self._started_at = time.time()
        self._status = "unavailable"
        try:
            # stdin=DEVNULL: `sudo turbostat` reads an inherited stdin, which silently
            # ate the rest of a `while read ...; agentsysperf run ...; done < list`
            # loop's input, or of an `ssh host bash -s` script.
            self._process = subprocess.Popen(
                self._argv(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except (OSError, ValueError) as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._warn()
            return
        if self._process.stdout is None:
            self._error = "turbostat process did not expose stdout"
            self._warn()
            return
        self._status = "running"
        self._reader = threading.Thread(
            target=self._read_output,
            args=(self._process.stdout,),
            name="turbostat-reader",
            daemon=True,
        )
        self._reader.start()
        time.sleep(0.1)
        if self._process.poll() is not None:
            self._error = f"turbostat exited during startup with code {self._process.returncode}"
            self._status = "unavailable"
            self._warn()

    def set_phase(self, phase: str) -> None:
        with self._phase_lock:
            self._phase = phase

    def _warn(self) -> None:
        if self._error and not self._warning_emitted:
            self._warning_emitted = True
            print(
                f"WARNING: turbostat unavailable: {self._error}; "
                "continuing without power data",
                flush=True,
            )

    def stop(self) -> dict[str, Any]:
        if self._stopped_at is not None:
            return self.metadata()
        self._stopped_at = time.time()
        process = self._process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired) as exc:
                self._error = self._error or f"{type(exc).__name__}: {exc}"
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired) as kill_exc:
                    self._error = self._error or (
                        f"{type(kill_exc).__name__}: {kill_exc}"
                    )
        if self._reader is not None:
            self._reader.join(timeout=5)
        if self._status == "running":
            self._status = "available" if self._samples else "unavailable"
        if self._error:
            self._warn()
        return self.metadata()

    def metadata(self) -> dict[str, Any]:
        phase_diagnostics = {
            phase: _parse_pkg_watt_diagnostics(lines)
            for phase, lines in self._samples.items()
        }
        phase_values = {
            phase: diagnostic["accepted_values"]
            for phase, diagnostic in phase_diagnostics.items()
        }
        execution_values = phase_values.get("execution", [])
        averages = {
            phase: sum(values) / len(values)
            for phase, values in phase_values.items()
            if values
        }
        if self._status == "running":
            status = "running"
        elif self._status == "disabled":
            status = "disabled"
        elif execution_values:
            status = "available"
        else:
            status = "unavailable"
        metadata: dict[str, Any] = {
            "enabled": self._status != "disabled",
            "scope": self.scope,
            "status": status,
            "command": self.command,
            "log_path": str(self.log_path),
            "samples_path": str(self.samples_path),
            "started_at": self._started_at,
            "stopped_at": self._stopped_at,
            "wall_s": (
                self._stopped_at - self._started_at
                if self._started_at is not None and self._stopped_at is not None
                else None
            ),
            "power_filter": {
                "version": POWER_FILTER_VERSION,
                "hard_ceiling_w": POWER_HARD_CEILING_W,
                "minimum_samples": POWER_MIN_ROBUST_SAMPLES,
                "mad_multiplier": POWER_MAD_MULTIPLIER,
                "mad_scale": POWER_MAD_SCALE,
                "scale_floor_w": POWER_SCALE_FLOOR_W,
            },
            "phase_sample_counts": {
                phase: len(values) for phase, values in phase_values.items()
            },
            "phase_raw_sample_counts": {
                phase: diagnostic["raw_sample_count"]
                for phase, diagnostic in phase_diagnostics.items()
            },
            "phase_accepted_sample_counts": {
                phase: diagnostic["accepted_sample_count"]
                for phase, diagnostic in phase_diagnostics.items()
            },
            "phase_invalid_sample_counts": {
                phase: diagnostic["invalid_sample_count"]
                for phase, diagnostic in phase_diagnostics.items()
            },
            "phase_outlier_counts": {
                phase: diagnostic["outlier_count"]
                for phase, diagnostic in phase_diagnostics.items()
            },
            "phase_power_diagnostics": {
                phase: {
                    "raw_sample_count": diagnostic["raw_sample_count"],
                    "accepted_sample_count": diagnostic["accepted_sample_count"],
                    "invalid_sample_count": diagnostic["invalid_sample_count"],
                    "outlier_count": diagnostic["outlier_count"],
                    "hard_ceiling_rejection_count": diagnostic[
                        "hard_ceiling_rejection_count"
                    ],
                    "median_w": diagnostic["median_w"],
                    "mad_w": diagnostic["mad_w"],
                    "accepted_deviation_w": diagnostic["accepted_deviation_w"],
                    "robust_filter_applied": diagnostic["robust_filter_applied"],
                    "raw_extrema_w": _extrema(diagnostic["raw_numeric_values"]),
                    "filtered_extrema_w": _extrema(diagnostic["accepted_values"]),
                }
                for phase, diagnostic in phase_diagnostics.items()
            },
            "execution_avg_power_w": (
                sum(execution_values) / len(execution_values)
                if execution_values
                else None
            ),
            "execution_sample_count": len(execution_values),
        }
        execution_diagnostic = phase_diagnostics.get("execution")
        if execution_diagnostic is not None:
            metadata.update(
                {
                    "execution_raw_sample_count": execution_diagnostic[
                        "raw_sample_count"
                    ],
                    "execution_accepted_sample_count": execution_diagnostic[
                        "accepted_sample_count"
                    ],
                    "execution_invalid_sample_count": execution_diagnostic[
                        "invalid_sample_count"
                    ],
                    "execution_outlier_count": execution_diagnostic["outlier_count"],
                    "execution_filtered_sample_count": (
                        execution_diagnostic["invalid_sample_count"]
                        + execution_diagnostic["outlier_count"]
                    ),
                    "execution_raw_extrema_w": _extrema(
                        execution_diagnostic["raw_numeric_values"]
                    ),
                    "execution_filtered_extrema_w": _extrema(
                        execution_diagnostic["accepted_values"]
                    ),
                }
            )
        if self._error:
            metadata["error"] = self._error
        if averages:
            metadata["phase_avg_power_w"] = averages
        return metadata


__all__ = ["DEFAULT_TURBOSTAT", "TurbostatMonitor"]
