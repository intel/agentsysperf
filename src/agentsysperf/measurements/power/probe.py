#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``power`` :class:`Measurement` — host package power per span, from turbostat.

Closes a gap this suite had recorded as open: *"nothing reads RAPL, turbostat is
docs-only, so we cannot produce or contest a perf-per-watt number."* We can now,
and with no new install — see :func:`~.turbostat.resolve_turbostat`.

**Shaped like l3_perf, deliberately.** One long-lived sampler for the whole run,
windowed per span, rather than a process per span: turbostat needs a warm-up
interval before its first reading, so a per-span process would return nothing for
any span shorter than that interval, and would serialise badly.

**What this layer is honest about.** Package power is a property of the *socket*,
not of a task. At N>1 concurrent spans the same watts are visible to every open
span, so a per-span number here is "what the package drew while this span was
open", never "what this span consumed". That is why ``node_scoped`` is True and why
the payload carries ``concurrent_spans`` — a reader that ignores it will divide one
socket's power among N tasks and call it attribution. The same caveat the
``"density"`` profile states for PMU counters applies here for the same reason.
"""

from __future__ import annotations

import logging
import os
import socket
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from agentsysperf.measurements.power.turbostat import (
    POWER_FILTER_VERSION,
    TurbostatMonitor,
    resolve_turbostat,
)
from agentsysperf.protocols import MeasurementRecord

logger = logging.getLogger(__name__)


class PowerMeasurement:
    """Per-span host package power (watts), sampled once for the whole run."""

    layer = "power"
    #: One socket's watts belong to the node, not to a task — and two turbostat
    #: processes on one host would both read the same MSRs and report the same watts
    #: twice. Setting this opts the layer into the runner's cross-process node lease;
    #: the layer itself must NOT acquire it (see :meth:`start`).
    node_scoped = True
    #: Does NOT program the PMU: turbostat reads RAPL/MSR counters, so it does not
    #: contend with perf and must not be excluded by the PMU-owner election.
    pmu_exclusive = False

    def __init__(self, *, command: str = "", scope: str = "execution") -> None:
        self._command = command or os.environ.get("AGENTSYSPERF_TURBOSTAT", "")
        self._scope = scope
        self._monitor: Optional[TurbostatMonitor] = None
        self._available = False
        self._skip_reason = ""
        self._open: Dict[str, Tuple[float, str, str]] = {}

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self, *, run_id: str = "", output_dir: Optional[Path] = None) -> None:
        """Resolve turbostat and start one sampler for the whole run.

        Every failure path disables the layer with a stated reason rather than
        raising: a missing turbostat, no passwordless sudo, or absent RAPL must not
        fail a benchmark, because power is additive context. That mirrors how
        l3_perf and perfspect behave when their prerequisites are absent.
        """
        command, source = resolve_turbostat(self._command)
        if not command:
            self._skip_reason = source
            logger.info("power: disabled — %s", source)
            return

        # NO lease acquisition here, deliberately. `node_scoped = True` already
        # opts this layer into `RunContext._elect_node_layer_owner`, which takes ONE
        # lease for the whole process and drops every node-scoped probe if another
        # process owns it. Acquiring again here would contend with the runner's own
        # flock from inside the same process and disable this layer whenever it was
        # working correctly — a silent self-denial. Cross-process exclusion is real
        # and necessary (two turbostats read the same MSRs and report the same watts
        # twice), it is just not this layer's job.

        target = Path(output_dir) if output_dir else Path(".")
        self._monitor = TurbostatMonitor(target, command=command, scope=self._scope)
        self._monitor.start("execution")
        if self._monitor._status not in ("running", "available"):
            self._skip_reason = self._monitor._error or "turbostat did not start"
            logger.warning("power: disabled — %s", self._skip_reason)
            return
        self._available = True
        logger.info(
            "power: sampling host package power (turbostat=%s via %s, run=%s)",
            command, source, run_id,
        )

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        if not self._available:
            return
        self._open[span_id] = (time.time(), kind, node_id)

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        """One record per span, from the samples that arrived inside its window."""
        if not self._available or self._monitor is None:
            return ()
        opened = self._open.pop(span_id, None)
        if opened is None:
            return ()
        started, kind, node_id = opened
        ended = time.time()
        values = self._monitor.window_values(started, ended)
        if not values:
            # No row is not zero watts. A span shorter than turbostat's interval
            # legitimately contains no sample, and emitting 0 W would read as an
            # idle socket.
            logger.debug(
                "power: span %s (%.2fs) contained no turbostat sample",
                span_id, ended - started,
            )
            return ()
        payload: Dict[str, Any] = {
            "kind": kind,
            "node_id": node_id,
            "duration_s": round(ended - started, 6),
            "avg_power_w": round(statistics.fmean(values), 3),
            "min_power_w": round(min(values), 3),
            "max_power_w": round(max(values), 3),
            "sample_count": len(values),
            # Without this a reader cannot tell whether these watts were this
            # span's alone. See the module docstring.
            "concurrent_spans": len(self._open) + 1,
            "power_filter_version": POWER_FILTER_VERSION,
            "measured_host": self.measured_host,
            "scope": "host_package",
        }
        return (MeasurementRecord(span_id=span_id, layer=self.layer, payload=payload),)

    def stop(self) -> Iterable[MeasurementRecord]:
        if self._monitor is not None:
            try:
                self._monitor.stop()
            except Exception:  # noqa: BLE001 — teardown must not fail a run
                logger.debug("power: turbostat stop raised", exc_info=True)
        self._available = False
        return ()

    # ── Reporting ────────────────────────────────────────────────────

    @property
    def measured_host(self) -> str:
        """Which machine's socket these watts came from.

        Named rather than implied: turbostat is strictly local, so on a multinode
        run this is the *driver's* node and not the node the task pods ran on — the
        same trap the L3 layer had. A stored row that does not say which host
        it measured is unusable evidence.
        """
        return socket.gethostname()

    def skip_reason(self) -> str:
        return self._skip_reason
