#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Net :class:`Measurement` plugin — per-phase network counters for a task.

What it answers: **how much network does each pipeline phase actually pull?**
An agentic coding task can spend a minute of its ``admit`` phase on ``pip
install`` and another minute of ``commit`` on the verifier reinstalling the same
wheels, and neither shows up in CPU or wall-clock attribution as anything but
"slow". Two readings of the environment's interface counters per phase turn that
into bytes.

Scope — the thing to read before quoting a number from this layer:

* These are the **environment's** interfaces (the container's / the pod's
  network namespace), not the host's. So they count what the *task* did: pip and
  apt, the agent's ``curl`` and ``git clone``, the verifier's reinstall.
* They do **not** count the LLM/gateway traffic of an agentic run. The agent
  loop runs in the AgentSysPerf process on the host and talks to the gateway
  from there; the container never sees those bytes. A "reason" phase reading
  ~0 here means the container was idle, not that inference was free.
* They do **not** count the image pull, which the container runtime does before
  the namespace exists.
* The ``StandaloneEnvironment`` backend reports *host* counters, because for
  that backend the host is the environment. Everything else on the box shares
  them.

This is a span-scoped :class:`~agentsysperf.protocols.Measurement`, not a
request-scoped ``NetworkTelemetry`` protocol. That one would be per-HTTP
DNS/TLS/TTFB for the host-side gateway calls — and is not built. The
two are complementary and neither substitutes for the other.

Cost, and why only phase spans are covered by default: each reading is one
``exec`` into the environment, taken just outside the span being measured
(``track_span`` reads before the start stamp and after the end stamp), so it is
on the enclosing task's clock, not that span's. Two readings per phase span (six
execs per task in practice, for ``admit``, the ``agent`` window and ``commit``)
is noise: measured on this cluster one exec costs ~9.3 ms p50, so those six are
~0.1% of a 40 s task. Covering every span instead means two execs per agent turn
on the same channel the agent is using — 228 execs on a 29-turn task, ~2.1 s of
added serialized router time — which would lengthen the ``agent`` window,
between the agent's own commands, by exactly the thing being measured. Pass
``phases_only=False`` when per-turn network matters more than per-turn timing.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from agentsysperf.benchmarks.environments.base import NetCounters
from agentsysperf.protocols import MeasurementRecord, NullMeasurement

logger = logging.getLogger(__name__)

#: ``phase_span`` opens each phase with ``node_id`` set to the phase name (see
#: :mod:`agentsysperf.benchmarks.phase_spans`), which is the only phase signal a
#: probe gets — ``observe_span`` is not passed the phase tag, and widening that
#: protocol method would break every third-party plugin's signature.
#:
#: ``agent`` is not a phase. It is the aggregate window bracketing the agent loop
#: (:data:`agentsysperf.benchmarks.phase_spans.AGENT_WINDOW_NODE_ID`), admitted
#: here because the per-turn spans that *are* tagged ``reason``/``act`` cannot be:
#: two execs per turn would inflate the thing being measured. Without it this layer
#: saw only ``admit`` and ``commit`` — provisioning and scoring, never the work.
PHASE_NODE_IDS = frozenset({"admit", "retrieve", "reason", "act", "commit",
                            "agent"})


class NetTelemetryMeasurement(NullMeasurement):
    """Per-span network deltas, read from the task's own environment.

    One instance per run. Needs a counter source bound by the adapter for the
    thread running the task (``phase_spans.env_net_counters`` does this); with no
    source bound the plugin emits nothing at all, which is the correct outcome
    for a run whose backend cannot report counters.
    """

    name: str = "net"
    layer: str = "net"

    def __init__(self, *, phases_only: bool = True) -> None:
        super().__init__()
        self._phases_only = phases_only
        self._ctx: Optional[Any] = None
        self._lock = threading.Lock()
        # span_id -> (t0_monotonic, baseline_or_None, kind, node_id, source)
        self._open: Dict[str, Tuple[float, Optional[NetCounters], str, str, Any]] = {}
        #: Whether any environment ever offered counters. Drives skip_reason.
        self._saw_source = False

    @property
    def skip_reason(self) -> str:
        """Why this probe emitted nothing, for the run's coverage report.

        Silence here usually means the benchmark's environment cannot report
        counters (an in-process simulator, a local subprocess, or a backend
        predating :class:`SupportsNetCounters`) — not that the probe is broken.
        Saying so keeps a coverage line from reading like a defect.
        """
        if not self._saw_source:
            return "no environment offered network counters"
        return "counters were unreadable for every span"

    # ── Lifecycle ────────────────────────────────────────────────────

    def set_context(self, ctx: Any) -> None:
        """Called by :class:`~agentsysperf.runner.RunContext` at start()."""
        self._ctx = ctx

    def start(self, *, run_id: str, output_dir: Path) -> None:
        logger.info(
            "net: per-%s network counters (run=%s)",
            "phase" if self._phases_only else "span", run_id,
        )

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        if self._ctx is None:
            return
        if self._phases_only and node_id not in PHASE_NODE_IDS:
            return
        source = self._ctx.net_source()
        if source is None:
            return  # no environment bound on this thread — nothing to read
        self._saw_source = True
        with self._lock:
            self._open[span_id] = (
                time.monotonic(), _read(source), kind, node_id, source,
            )

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        with self._lock:
            opened = self._open.pop(span_id, None)
        if opened is None:
            return ()
        t0, baseline, kind, node_id, source = opened

        after = _read(source)
        if after is None:
            # The environment went away (torn down before the span closed, or
            # never came up). No reading, no record — not a zero.
            return ()
        duration_s = time.monotonic() - t0

        if baseline is None:
            # The environment was unreadable when the span opened, which for the
            # `admit` phase is the normal case: the container is created inside
            # it. Report the cumulative counters and say so, rather than
            # discarding the one phase whose network cost (staging, setup
            # installs) is often the largest.
            deltas: Optional[Dict[str, int]] = {
                name: getattr(after, name)
                for name in (
                    "rx_bytes", "tx_bytes", "rx_packets", "tx_packets",
                    "rx_errors", "tx_errors", "rx_dropped", "tx_dropped",
                )
            }
            baseline_kind = "environment_start"
        else:
            deltas = after.since(baseline)
            baseline_kind = "span_open"

        if deltas is None:
            logger.warning(
                "net: counters for %s went backwards (environment replaced "
                "mid-span?); emitting no record rather than a negative delta",
                span_id,
            )
            return ()

        if baseline is not None and baseline.host and after.host \
                and baseline.host != after.host:
            # The same defect `since()` guards against, in the one shape it cannot
            # see: a pool pod swapped for one on another node can leave both
            # deltas non-negative while the window spans two machines. The bytes
            # would look plausible and belong to neither node.
            logger.warning(
                "net: %s opened on %s and closed on %s; emitting no record "
                "rather than one window attributed to two nodes",
                span_id, baseline.host, after.host,
            )
            return ()

        payload: Dict[str, Any] = {
            "kind": kind,
            "node_id": node_id,
            "duration_s": duration_s,
            # What the numbers describe, so a reader never has to guess whether
            # LLM traffic is in here (it is not — see the module docstring).
            "scope": "environment",
            "baseline": baseline_kind,
            "interfaces": ",".join(after.interfaces),
            **deltas,
        }
        # The node whose namespace these bytes crossed, when the backend could
        # name it. Omitted rather than guessed: `net_scope` saying "pod veth" is
        # not the same as knowing WHICH node's pod, and a consumer that sees the
        # key absent is told exactly that instead of being handed the driver.
        if after.host:
            payload["measured_host"] = after.host
        if duration_s > 0:
            payload["rx_bytes_per_s"] = deltas["rx_bytes"] / duration_s
            payload["tx_bytes_per_s"] = deltas["tx_bytes"] / duration_s
        return (
            MeasurementRecord(span_id=span_id, layer=self.layer, payload=payload),
        )

    def stop(self) -> Iterable[MeasurementRecord]:
        with self._lock:
            leaked = list(self._open)
            self._open.clear()
        if leaked:
            logger.debug("net: %d span(s) never finalized: %s", len(leaked), leaked)
        return ()


def _read(source: Any) -> Optional[NetCounters]:
    """One reading, or None for any reason at all.

    A probe must not break the workload it measures (``track_span`` catches, but
    a raise here would still lose the span's other records), and an environment
    that is not up yet is the expected case at ``admit`` open, not an error.
    """
    try:
        return source()
    except Exception:
        logger.debug("net: counter read failed", exc_info=True)
        return None


__all__ = ["NetTelemetryMeasurement", "PHASE_NODE_IDS"]
