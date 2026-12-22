#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``vllm_serving`` :class:`Measurement` — vLLM ``/metrics`` windows per task and per run.

Follows the ``power`` probe's pattern: one long-lived sampler for the run, windowed
per span, disabled with a stated reason (never raising) when it cannot work —
every discovered layer runs by default, so an unconfigured probe must be inert.

**What it is honest about.** An endpoint's counters belong to the *server*, not to
a task. At N>1 concurrent spans the same deltas are visible to every open span,
so each record carries ``concurrent_spans``; the exporter decides whether a run
window is ``exclusive`` (it is not decided here).

Configuration (environment):

- ``AGENTSYSPERF_VLLM_METRICS``  ``name=url[,name=url…]`` — required to enable
- ``AGENTSYSPERF_DCGM_METRICS``  DCGM exporter URL (optional), with
  ``AGENTSYSPERF_DCGM_POD`` (regex over ``namespace/pod``) or
  ``AGENTSYSPERF_DCGM_GPU`` (``0,1``) — one is required when DCGM is set
- ``AGENTSYSPERF_VLLM_SAMPLE_S`` gauge sampling interval (default 1.0)
- ``AGENTSYSPERF_VLLM_TIMEOUT_S`` per-GET timeout (default 10)
- ``AGENTSYSPERF_VLLM_SCRAPE_PROXY`` ``direct`` (default: the host's HTTP proxy is not
  used) or ``env`` (use ``http_proxy``/``https_proxy``)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agentsysperf.protocols import MeasurementRecord

from .scrape import (
    DEFAULT_TIMEOUT_S,
    Sampler,
    ScrapeError,
    Snapshot,
    dcgm_window,
    serving_window,
    snapshot,
)

logger = logging.getLogger(__name__)

ENV_VLLM = "AGENTSYSPERF_VLLM_METRICS"
ENV_DCGM = "AGENTSYSPERF_DCGM_METRICS"
ENV_DCGM_POD = "AGENTSYSPERF_DCGM_POD"
ENV_DCGM_GPU = "AGENTSYSPERF_DCGM_GPU"
ENV_SAMPLE = "AGENTSYSPERF_VLLM_SAMPLE_S"
ENV_TIMEOUT = "AGENTSYSPERF_VLLM_TIMEOUT_S"


def parse_endpoints(spec: str) -> List[Tuple[str, str]]:
    """``"a=http://x/metrics,b=http://y/metrics"`` -> ``[("a", …), ("b", …)]``."""
    out: List[Tuple[str, str]] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"{ENV_VLLM}: expected name=url, got {part!r}")
        name, url = part.split("=", 1)
        out.append((name.strip(), url.strip()))
    return out


class VllmServingMeasurement:
    """Server-side serving counters (tokens, prefix-cache hits, latency histograms)."""

    name = "vllm_serving"
    layer = "vllm_serving"
    #: The endpoint is reached over HTTP; two runs scraping it do not interfere.
    node_scoped = False
    pmu_exclusive = False

    def __init__(
        self,
        *,
        endpoints: Optional[Sequence[Tuple[str, str]]] = None,
        dcgm_url: Optional[str] = None,
        dcgm_pod: Optional[str] = None,
        dcgm_gpus: Optional[Sequence[str]] = None,
        sample_s: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> None:
        self._config_error = ""
        try:
            self._endpoints = (list(endpoints) if endpoints is not None
                               else parse_endpoints(os.environ.get(ENV_VLLM, "")))
        except ValueError as exc:
            self._endpoints, self._config_error = [], str(exc)
        self._dcgm_url = dcgm_url if dcgm_url is not None else (os.environ.get(ENV_DCGM) or None)
        self._dcgm_pod = dcgm_pod if dcgm_pod is not None else (os.environ.get(ENV_DCGM_POD) or None)
        gpus_env = os.environ.get(ENV_DCGM_GPU, "")
        self._dcgm_gpus = (list(dcgm_gpus) if dcgm_gpus is not None
                           else ([g for g in gpus_env.split(",") if g] or None))
        self._sample_s = float(sample_s if sample_s is not None
                               else os.environ.get(ENV_SAMPLE, "1.0"))
        self._timeout_s = float(timeout_s if timeout_s is not None
                                else os.environ.get(ENV_TIMEOUT, str(DEFAULT_TIMEOUT_S)))
        self._enabled = False
        self._skip_reason = ""
        self._run_id = ""
        self._output_dir: Optional[Path] = None
        self._baseline: Dict[str, Snapshot] = {}
        self._dcgm_baseline: Optional[Snapshot] = None
        self._sampler: Optional[Sampler] = None
        self._open: Dict[str, Tuple[Dict[str, Snapshot], Optional[Snapshot], str, str]] = {}

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self, *, run_id: str = "", output_dir: Optional[Path] = None) -> None:
        self._run_id = run_id
        self._output_dir = Path(output_dir) if output_dir else None
        if self._config_error:
            return self._disable(self._config_error)
        if not self._endpoints:
            return self._disable(f"not configured: set {ENV_VLLM}=name=url[,name=url…]")
        if self._dcgm_url and not (self._dcgm_pod or self._dcgm_gpus):
            return self._disable(f"{ENV_DCGM} is set but neither {ENV_DCGM_POD} nor "
                                 f"{ENV_DCGM_GPU} selects GPUs (refusing an unfiltered node)")
        try:
            self._baseline = self._snap_all()
            self._dcgm_baseline = self._snap_dcgm()
        except ScrapeError as exc:
            return self._disable(f"baseline scrape failed: {exc}")
        urls = [u for _, u in self._endpoints] + ([self._dcgm_url] if self._dcgm_url else [])
        self._sampler = Sampler(urls, interval_s=self._sample_s, timeout_s=self._timeout_s).start()
        self._enabled = True
        logger.info("vllm_serving: scraping %d endpoint(s)%s, run=%s", len(self._endpoints),
                    " + DCGM" if self._dcgm_url else "", run_id)

    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        """Bracket task-level spans only: a span nested under an open one
        (``<task>/turn_0_llm``) is part of the task's window already."""
        if not self._enabled or self._is_nested(span_id):
            return
        try:
            self._open[span_id] = (self._snap_all(), self._snap_dcgm(), kind, node_id)
        except ScrapeError as exc:
            logger.warning("vllm_serving: span %s not bracketed: %s", span_id, exc)

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        opened = self._open.pop(span_id, None)
        if not self._enabled or opened is None:
            return ()
        before, dcgm_before, kind, node_id = opened
        try:
            after, dcgm_after = self._snap_all(), self._snap_dcgm()
        except ScrapeError as exc:
            logger.warning("vllm_serving: span %s has no closing snapshot: %s", span_id, exc)
            return ()
        records = self._records(span_id, before, after, dcgm_before, dcgm_after,
                                concurrent=len(self._open) + 1)
        for r in records:
            r.payload["window"].update({"kind": kind, "node_id": node_id})
        return records

    def stop(self) -> Iterable[MeasurementRecord]:
        """The run-window record(s), keyed to the run's root span (the run id)."""
        if self._sampler is not None:
            self._sampler.stop()
        if not self._enabled:
            return ()
        self._enabled = False
        try:
            after, dcgm_after = self._snap_all(), self._snap_dcgm()
        except ScrapeError as exc:
            logger.warning("vllm_serving: no closing run snapshot: %s", exc)
            return ()
        self._write_raw(after, dcgm_after)
        return self._records(self._run_id or "run", self._baseline, after,
                             self._dcgm_baseline, dcgm_after, concurrent=1,
                             window_span="run")

    # ── Internals ────────────────────────────────────────────────────

    def _disable(self, reason: str) -> None:
        self._enabled = False
        self._skip_reason = reason
        logger.info("vllm_serving: disabled — %s", reason)

    def _is_nested(self, span_id: str) -> bool:
        return any(span_id.startswith(o + "/") for o in self._open)

    def _snap_all(self) -> Dict[str, Snapshot]:
        return {u: snapshot(u, self._timeout_s) for _, u in self._endpoints}

    def _snap_dcgm(self) -> Optional[Snapshot]:
        return snapshot(self._dcgm_url, self._timeout_s) if self._dcgm_url else None

    def _records(self, span_id: str, before: Dict[str, Snapshot], after: Dict[str, Snapshot],
                 dcgm_before: Optional[Snapshot], dcgm_after: Optional[Snapshot], *,
                 concurrent: int, window_span: Optional[str] = None,
                 ) -> Tuple[MeasurementRecord, ...]:
        s = self._sampler

        def inside(url: Optional[str], lo: Snapshot, hi: Snapshot) -> List[Snapshot]:
            if s is None or url is None:
                return []
            return [x for x in list(s.snaps.get(url, [])) if lo.t_unix <= x.t_unix <= hi.t_unix]

        dcgm = None
        if dcgm_before is not None and dcgm_after is not None:
            dcgm = dcgm_window(dcgm_before, dcgm_after,
                               samples=inside(self._dcgm_url, dcgm_before, dcgm_after),
                               pod=self._dcgm_pod, gpus=self._dcgm_gpus)
        out = []
        for name, u in self._endpoints:
            snaps = inside(u, before[u], after[u])
            payload: Dict[str, Any] = serving_window(
                before[u], after[u], name=name, samples=snaps, sample_s=self._sample_s,
                span_id=window_span or span_id, concurrent_spans=concurrent,
                scrape_errors=(s.errors.get(u, 0) if s else 0), dcgm=dcgm)
            out.append(MeasurementRecord(span_id=span_id, layer=self.layer, payload=payload))
        return tuple(out)

    def _write_raw(self, after: Dict[str, Snapshot], dcgm_after: Optional[Snapshot]) -> None:
        """Raw before/after text (full URLs) into the run's own output dir only."""
        if self._output_dir is None:
            return
        try:
            d = self._output_dir / "vllm_serving"
            d.mkdir(parents=True, exist_ok=True)
            for name, u in self._endpoints:
                for tag, snap in (("before", self._baseline[u]), ("after", after[u])):
                    (d / f"{name}.{tag}.txt").write_text(
                        f"# url: {u}\n# t_unix: {snap.t_unix}\n{snap.text}")
            for tag, snap in (("before", self._dcgm_baseline), ("after", dcgm_after)):
                if snap is not None:
                    (d / f"dcgm.{tag}.txt").write_text(
                        f"# url: {self._dcgm_url}\n# t_unix: {snap.t_unix}\n{snap.text}")
        except OSError:
            logger.warning("vllm_serving: could not write raw snapshots", exc_info=True)

    # ── Reporting ────────────────────────────────────────────────────

    @property
    def skip_reason(self) -> str:
        return self._skip_reason

    @property
    def enabled(self) -> bool:
        return self._enabled
