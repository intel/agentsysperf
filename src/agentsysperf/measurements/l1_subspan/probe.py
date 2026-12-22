#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""L1: sub-span decomposition — the canonical Measurement reference plugin.

For every closed span, emits one :class:`MeasurementRecord` carrying
per-thread CPU time, wall duration, and resource metrics that the
:class:`PsutilSampler` already captured.  No new sampling, no kernel
access — pure observation of state the sampler produced.

This is the simplest real measurement plugin.  External developers
writing L2/L3/L4/L5/VTune probes should read this file as the
worked example of the Measurement Protocol lifecycle.

Per-span emission shape::

    MeasurementRecord(
        span_id="run-abc::task-1",
        layer="l1",
        payload={
            "kind": "synthetic_cpu",
            "node_id": "linalg",
            "duration_us": 2_014_332,
            "cpu_time_s": 1.98,
            "cpu_pct_mean": 99.1,
            "cpu_pct_peak": 100.0,
            "rss_kb_peak": 312_448,
            "num_threads_peak": 4,
            "sample_count": 100,
            "measured_host": "node-a",
            "measured_scope": "harness_process",
            "span_started_at_ns": 812_004_991_338,
        },
    )
"""

from __future__ import annotations

import logging
import socket
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from agentsysperf.protocols import MeasurementRecord, NullMeasurement

logger = logging.getLogger(__name__)

#: Resolved once: this probe reads the harness process's own psutil counters, so
#: the box cannot change within a run. See the ``measured_host`` note in
#: :meth:`L1SubSpanMeasurement.finalize_span`.
_LOCAL_HOST = socket.gethostname()


class L1SubSpanMeasurement(NullMeasurement):
    """L1 reference: emit per-span CPU + duration + resource records.

    Passive plugin — depends on :class:`PsutilSampler` running in the
    :class:`RunContext`.  Declares ``_needs_sampler = True`` so the
    context auto-starts the sampler when L1 is registered.
    """

    name: str = "l1_subspan"
    layer: str = "l1"
    _needs_sampler: bool = True

    def __init__(self, *, _ctx: Optional[Any] = None) -> None:
        super().__init__()
        self._ctx = _ctx

    def set_context(self, ctx: Any) -> None:
        """Attach the RunContext (called automatically by RunContext.start)."""
        self._ctx = ctx

    def start(self, *, run_id: str, output_dir: Path) -> None:
        return None

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        return None

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        """Read the closed SpanRecord from the registry and emit one record.

        Every record carries ``measured_host``, and for this layer it is always
        this box. That is not a limitation to be fixed here — the numbers *are*
        the harness process's own CPU and RSS, so on a cluster run they describe
        the driver and never the node the task executed on. Recording it makes
        that legible in the store; leaving it off made an untagged row
        indistinguishable from a sampler that simply forgot.
        """
        if self._ctx is None:
            return

        tid = threading.get_native_id()
        record = self._ctx.registry.current(tid)
        if record is None or record.span_id != span_id:
            logger.debug(
                "L1 finalize_span(%s): registry top didn't match (got %s)",
                span_id, getattr(record, "span_id", None),
            )
            return

        payload: Dict[str, Any] = {
            "kind": record.kind,
            "node_id": record.node_id,
            "duration_us": record.duration_us(),
            "cpu_time_s": float(record.cpu_time_s),
            "cpu_pct_mean": float(record.cpu_pct_mean),
            "cpu_pct_peak": float(record.cpu_pct_peak),
            "rss_kb_peak": int(record.rss_kb_peak),
            "num_threads_peak": int(record.num_threads_peak),
            "sample_count": int(record.sample_count),
            "measured_host": _LOCAL_HOST,
            "measured_scope": "harness_process",
            # Where this span sits on the run's timeline. Nothing else in an l1
            # record says: ``duration_us`` is a length, and ``MeasurementRecord``
            # is (span_id, layer, payload) with no timestamp, so an analyzer
            # handed these records could not order them. MemoryLeakAnalyzer
            # substituted each span's own duration for its position and was
            # therefore regressing RSS against span length, not against time.
            #
            # ``time.monotonic_ns``, so it orders and subtracts correctly within
            # one process and means nothing across processes or hosts — which is
            # all a within-run growth trend needs. Written forward-only: rows
            # stored before this existed have no timeline and the analyzers
            # refuse rather than inventing one.
            "span_started_at_ns": int(record.started_at_ns),
        }
        if record.peak_concurrent_span_threads:
            # How many threads held an open span at once while this one was open.
            # 1 is the serial path and means the CPU fields above are this span's
            # own; >1 means they are the union of every concurrent task's work,
            # credited in full to each — a wrong number, not a missing one, and
            # the only field that lets a consumer tell. `attribution_refusal`
            # reads it. Omitted when no tick landed inside the span, because 0
            # is "not observed", not "one thread".
            payload["peak_concurrent_span_threads"] = int(
                record.peak_concurrent_span_threads
            )
        if record.phase:
            payload["phase"] = record.phase
        yield MeasurementRecord(
            span_id=span_id,
            layer=self.layer,
            payload=payload,
        )

    def stop(self) -> Iterable[MeasurementRecord]:
        return ()


__all__ = ["L1SubSpanMeasurement"]
