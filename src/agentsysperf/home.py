#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""AgentSysPerf home directory + result-store location.

Resolves where the result store lives and where per-run artifacts are kept.
This is the seam that lets the same code target a zero-config local file or a
shared server (via a DSN) with no caller change.

Resolution (highest priority first):
- ``AGENTSYSPERF_STORE_DSN`` / ``AGENTSYSPERF_STORE_URL`` — explicit backend URL:
  ``sqlite:////abs/path/results.db`` or ``postgresql://user:pass@host:5432/db``.
- ``AGENTSYSPERF_HOME`` — directory holding ``results.db`` + ``artifacts/``.
- default ``~/.agentsysperf`` (NOT ``/tmp`` — results must survive a reboot).

The home directory holds the bulk artifacts (EMON CSVs, plots) the store
references by path, whichever backend holds the rows.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_HOME = Path.home() / ".agentsysperf"


def agentsysperf_home() -> Path:
    """The AgentSysPerf home dir (``$AGENTSYSPERF_HOME`` or ``~/.agentsysperf``).

    Created on first use so callers can rely on it existing.
    """
    root = Path(os.environ.get("AGENTSYSPERF_HOME", str(DEFAULT_HOME))).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def default_db_path() -> Path:
    """Path to the single canonical SQLite store file."""
    return agentsysperf_home() / "results.db"


def runs_dir() -> Path:
    """Root for per-run bulk artifacts (EMON CSVs, plots), addressed by run_id.

    Artifacts live at ``runs_dir()/<run_id>/`` and are referenced from the DB by
    a relative path — never discovered by globbing scattered ``/tmp`` dirs.
    """
    d = agentsysperf_home() / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def store_dsn() -> str | None:
    """The configured backend DSN, if any (``AGENTSYSPERF_STORE_DSN``/``_URL``)."""
    return os.environ.get("AGENTSYSPERF_STORE_DSN") or os.environ.get("AGENTSYSPERF_STORE_URL")


def sqlite_store_path(dsn: str | None = None) -> Path | None:
    """The SQLite file the configured store is, or None when it is not SQLite.

    For scripts that read the file with ``sqlite3`` directly. Resolved as
    :func:`agentsysperf.storage.open_store` resolves it -- a ``sqlite:`` DSN or
    bare path, else ``$AGENTSYSPERF_HOME/results.db`` -- because a script that
    hardcodes ``~/.agentsysperf/results.db`` reads another store's rows, or an
    old run's, and prints a plausible table from them.
    """
    resolved = dsn if dsn is not None else store_dsn()
    if not resolved:
        return default_db_path()
    if "://" in resolved and not resolved.startswith("sqlite:"):
        return None
    from agentsysperf.storage.sqlite_store import SQLiteResultStore

    # The store's own parser, so sqlite:///rel vs sqlite:////abs cannot drift.
    return SQLiteResultStore.from_dsn(resolved, read_only=True).db_path


__all__ = ["agentsysperf_home", "default_db_path", "runs_dir", "sqlite_store_path",
           "store_dsn", "DEFAULT_HOME"]
