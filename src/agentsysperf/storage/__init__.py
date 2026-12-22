#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
AgentSysPerf storage backend plugins.

Result stores persist benchmark data for offline analysis and report
generation. Two backends ship, chosen by the DSN (see :func:`open_store`):

- :class:`SQLiteResultStore` — a local SQLite file, the zero-config default
  (``~/.agentsysperf/results.db``). No server, no credential.
- :class:`PostgresResultStore` — a PostgreSQL server addressed by a
  ``postgresql://`` DSN, for a store shared across nodes (the agent toolkit's
  deployment uses this).

External packages can ship alternative backends by implementing the
:class:`~agentsysperf.protocols.ResultStore` Protocol and registering via the
``agentsysperf.result_stores`` entry point.
"""

from __future__ import annotations

from typing import Optional

from agentsysperf.storage.errors import StoreError
from agentsysperf.storage.sqlite_store import SQLiteResultStore

__all__ = ["PostgresResultStore", "SQLiteResultStore", "open_store"]


def __getattr__(name: str):
    # Expose PostgresResultStore without importing psycopg at package import
    # time: the class module imports nothing at its top, and keeping this lazy
    # means `import agentsysperf.storage` never touches the driver unless
    # something actually asks for the class.
    if name == "PostgresResultStore":
        from agentsysperf.storage.postgres_store import PostgresResultStore

        return PostgresResultStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def open_store(dsn: Optional[str], *, read_only: bool = False):
    """Open the result store ``dsn`` names — the one construction seam for callers.

    - empty / ``None``: the local SQLite store at ``$AGENTSYSPERF_HOME/results.db``
      (default ``~/.agentsysperf/results.db``).
    - ``sqlite:///rel.db``, ``sqlite:////abs.db`` or a bare path: that SQLite file.
    - ``postgresql://`` / ``postgres://``: the PostgreSQL store.

    A Postgres DSN that is set but unusable (no ``psycopg``, server unreachable)
    raises :class:`StoreError`. It never falls back to SQLite: rows written to a
    local file nobody is reading are worse than a run that refuses to start.
    Any other scheme raises :class:`StoreError` too.
    """
    if not dsn:
        # Not SQLiteResultStore.open(): that re-reads the environment, so a
        # caller that passed None on purpose would get whatever DSN is exported.
        from agentsysperf.home import default_db_path

        return SQLiteResultStore(db_path=default_db_path(), read_only=read_only)

    if "://" in dsn:
        from urllib.parse import urlparse

        scheme = urlparse(dsn).scheme
    else:
        scheme = ""

    if scheme in ("postgresql", "postgres"):
        from agentsysperf.storage.postgres_store import PostgresResultStore

        return PostgresResultStore.from_dsn(dsn, read_only=read_only)

    if scheme in ("sqlite", ""):
        return SQLiteResultStore.from_dsn(dsn, read_only=read_only)

    raise StoreError(
        f"Unsupported result-store DSN scheme '{scheme}://'. Use 'sqlite:///...' "
        f"(or leave the DSN unset for ~/.agentsysperf/results.db) or 'postgresql://...'."
    )
