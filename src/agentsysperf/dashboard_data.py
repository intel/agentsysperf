#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Dashboard data-access layer.

The single data source for the Streamlit dashboards (demo_app, live_dashboard).
Each accessor tries the canonical ResultStore first and, when the store has no
data for a benchmark yet, FALLS BACK to the legacy filesystem path verbatim — so
rendering is byte-identical before and during the store migration (the fallback
goes once parity is proven).

Design rules (from the storage plan):
- Open the store read-only, per call. Never cache a live connection; callers
  (Streamlit @st.cache_data) may cache the returned plain dicts/lists.
- Return raw measurement-record dicts ({span_id, layer, payload}) with payload
  intact, so the dashboards' existing transforms/analyzers run unchanged.
- Resolve file-addressed artifacts (EMON CSV, scaling PNG) to a real on-disk
  path, falling back to the legacy glob when the store has no registration.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

log = logging.getLogger(__name__)


def _store() -> Optional[Any]:
    """Open the canonical store read-only. None if it can't be opened (no
    SQLite file yet, or the server is unreachable) — callers then use their
    legacy fallback.

    We ``ping()`` so a missing file (a read-only sqlite connect is lazy and never
    creates it) or an unreachable server fails here rather than on first query,
    and treat any failure as 'no store'.
    """
    try:
        from agentsysperf.home import store_dsn
        from agentsysperf.storage import open_store

        store = open_store(store_dsn(), read_only=True)
        if not store.ping():  # force a round-trip now so a dead server fails here
            return None
        return store
    except Exception:
        return None


def _records_from_json(path: Path) -> List[Dict[str, Any]]:
    """Legacy fallback: read a measurement_records.json verbatim."""
    try:
        if path.exists():
            return json.loads(path.read_text())
    except (ValueError, OSError):
        pass
    return []


def get_records(
    benchmark_id: str,
    *,
    fallback_paths: Sequence[Path] = (),
    layer: Optional[str] = None,
    run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Measurement records for a benchmark's latest run (or ``run_id``).

    Tries the store (``run_id``, else the latest run for ``benchmark_id``); if it
    has none, returns
    the first existing legacy ``measurement_records.json`` from ``fallback_paths``
    (the dashboards' current hardcoded probe, lifted verbatim). Records are
    ``{span_id, layer, payload}`` dicts — the shape both the store and the JSON
    already use, so dashboard transforms are unchanged.
    """
    store = _store()
    if store is not None:
        run_id = run_id or store.latest_run(benchmark_id=benchmark_id)
        if run_id:
            rows = store.query_measurements(run_id, layer=layer)
            if rows:
                return [
                    {"span_id": r["span_id"], "layer": r["layer"], "payload": r["payload"]}
                    for r in rows
                ]
    # Fallback: legacy JSON probe (first existing path wins — same as today).
    for cand in fallback_paths:
        recs = _records_from_json(Path(cand) / "measurement_records.json"
                                  if Path(cand).is_dir() else Path(cand))
        if recs:
            return recs if layer is None else [r for r in recs if r.get("layer") == layer]
    return []


def task_rows(run_id: Optional[str]) -> List[Dict[str, Any]]:
    """The run's ``task_results`` rows (``query_tasks``), or [] with no store or run.

    A page needs them for each task's status: an ``error`` task never ran, or its
    agent never got a usable reply from the model, and its spans are not the workload.
    """
    store = _store() if run_id else None
    if store is None:
        return []
    try:
        return store.query_tasks(run_id)
    except Exception:  # noqa: BLE001 — a page renders without statuses rather than failing
        return []


def latest_run_id(benchmark_id: str) -> Optional[str]:
    """The most-recent run_id for a benchmark in the store, or None."""
    store = _store()
    return store.latest_run(benchmark_id=benchmark_id) if store else None


def serial_runs(benchmark_id: str) -> List[Dict[str, Any]]:
    """The benchmark's runs newest-first, minus ``run-streams`` per-task runs.

    A ladder writes one run per task, so "the latest run" is almost always one
    task of some ladder, and a ladder started after a serial run silently replaced
    it on every page that followed ``latest_run``. Excluded on either signal: the
    orchestrator's ``stream_scheduling`` metadata, or the ``<prefix>_n<N>_s<slot>_``
    id a ladder writes. Runs named in ``AGENTSYSPERF_DASH_EXCLUDE_RUNS`` are dropped too.
    """
    from fnmatch import fnmatchcase

    store = _store()
    if store is None:
        return []
    excluded = excluded_runs()
    # The metadata test is streams.summary.is_stream_run, inlined: importing the
    # streams package pulls in the orchestrator and Harbor for one dict lookup.
    return [r for r in store.list_runs(benchmark_id=benchmark_id, limit=100_000)
            if not (r.get("metadata") or {}).get("stream_scheduling")
            and not fnmatchcase(str(r["run_id"]), "*_n*_s*")
            and r["run_id"] not in excluded]


def excluded_runs() -> set:
    """Run ids a deployment hides from the run selectors (known-invalid runs):
    ``AGENTSYSPERF_DASH_EXCLUDE_RUNS``, comma-separated."""
    import os

    return {s.strip() for s in os.environ.get("AGENTSYSPERF_DASH_EXCLUDE_RUNS", "").split(",")
            if s.strip()}


def get_artifact_path(
    benchmark_id: str,
    *,
    kind: str,
    fallback_dirs: Sequence[Path] = (),
    fallback_patterns: Sequence[str] = (),
) -> Optional[Path]:
    """Resolve a file-addressed artifact (EMON CSV, scaling plot) to a real path.

    Store first (artifacts registered for the benchmark's latest run); else the
    legacy dir+glob probe verbatim (first existing match wins). Always returns a
    path that exists on disk, or None — EmonAnalyzer/st.image need a real file.

    Use :func:`artifact_source` when the caller needs to tell the user WHICH of
    those two answered, because the difference matters: the store path is
    addressed by run_id, while a /tmp glob is whatever survived the last reboot
    and may belong to an entirely different run.
    """
    return artifact_source(
        benchmark_id, kind=kind,
        fallback_dirs=fallback_dirs, fallback_patterns=fallback_patterns,
    )[0]


def artifact_source(
    benchmark_id: str,
    *,
    kind: str,
    fallback_dirs: Sequence[Path] = (),
    fallback_patterns: Sequence[str] = (),
) -> tuple[Optional[Path], str]:
    """Like :func:`get_artifact_path`, but also report where the path came from.

    Returns ``(path, source)`` where source is one of:

    * ``"store"``    — registered against the benchmark's latest run. Trustworthy:
      the file belongs to that run.
    * ``"scratch"``  — found by globbing a hardcoded scratch dir. The file exists
      but nothing ties it to the current run; it is whatever survived the last
      reboot. Callers should say so rather than presenting it as current.
    * ``"missing"``  — neither. ``path`` is None.

    This distinction is why the Hardware Health panel could show five-day-old
    EMON data beside a fresh run with no indication they were unrelated.
    """
    store = _store()
    if store is not None:
        run_id = store.latest_run(benchmark_id=benchmark_id)
        if run_id:
            p = store.get_artifact_path(run_id, kind=kind)
            if p is not None:
                return p, "store"
    for d in fallback_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for pat in fallback_patterns:
            matches = sorted(d.glob(pat))
            if matches:
                log.debug(
                    "artifact %s/%s resolved from scratch dir %s, not the store; "
                    "it is not tied to any run",
                    benchmark_id, kind, d,
                )
                return matches[0], "scratch"
    return None, "missing"


__all__ = ["get_records", "latest_run_id", "serial_runs", "excluded_runs",
           "get_artifact_path", "artifact_source"]
