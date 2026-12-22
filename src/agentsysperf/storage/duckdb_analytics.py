#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""DuckDB read-side analytical accelerator (optional).

DuckDB is a columnar embedded engine that ATTACHes the results store directly —
the SQLite file or the Postgres server, whichever the DSN names (zero data
duplication) — and reads Parquet natively. It beats the row-oriented store on
wide cross-run / cross-sweep aggregation once row counts are large. The
crossover (~50x slower than SQLite at ~300 rows, DuckDB winning ~10x above
~10-15k rows) was measured against SQLite; over a network ATTACH to Postgres it
shifts and MUST be re-measured before the row-count gate is trusted. So this is
a READ-SIDE accelerator switched on by scale, NOT a replacement for the system
of record.

OPTIONAL: install with ``pip install agentsysperf[analytics]``. This module imports
cleanly without duckdb; the dependency is only required when a function is
actually called (clear message, not an ImportError traceback at import time).
Core and the dashboards never import this module.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from agentsysperf.home import default_db_path, store_dsn
from agentsysperf.storage.errors import StoreError
from agentsysperf.storage.postgres_store import redact_dsn
from agentsysperf.storage.sqlite_store import SQLiteResultStore

_INSTALL_HINT = (
    "DuckDB analytics requires the optional 'analytics' extra. Install it with:\n"
    "    pip install agentsysperf[analytics]"
)


def _duckdb():
    """Import duckdb lazily with a clear install hint if it's missing."""
    try:
        import duckdb  # noqa: F401
    except ImportError as e:
        raise ImportError(_INSTALL_HINT) from e
    return duckdb


def _proxy_for_duckdb() -> Optional[str]:
    """The proxy env var rewritten into the only form DuckDB accepts.

    DuckDB's ``http_proxy`` setting wants a bare ``host:port``. The environment
    conventionally holds a full URL, and DuckDB does not parse one — on a proxied
    corporate host `http_proxy=http://proxy.example.com:912/` fails every
    extension load with ``Failed to parse port from http_proxy``. Since DuckDB
    autoinstalls the sqlite extension on first LOAD, that aborts the connection
    before any query runs. Credentials in the URL are not forwarded (DuckDB takes
    those as separate settings).
    """
    raw = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    if not raw:
        return None
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    if not parsed.hostname:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return f"{parsed.hostname}:{port}"


def _connect():
    """A DuckDB connection with the proxy setting DuckDB can actually use."""
    duckdb = _duckdb()
    con = duckdb.connect()
    proxy = _proxy_for_duckdb()
    if proxy:
        con.execute("SET http_proxy = ?;", [proxy])
    return con


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_identifier(name: str, what: str) -> str:
    """Gate a bare SQL identifier. Neither table names nor COPY targets can be
    bound as parameters in DuckDB, so they have to be interpolated — which
    means the only safe interpolation is one that cannot contain a quote,
    semicolon, comment marker or whitespace in the first place.
    """
    if not _IDENT_RE.match(name or ""):
        raise ValueError(f"invalid {what}: {name!r}")
    return name


def _resolve_target(dsn: Optional[str]) -> Tuple[str, str]:
    """``(duckdb_type, attach_target)`` for the store: explicit arg, else the
    configured DSN, else the default SQLite file — the same resolution as
    :func:`agentsysperf.storage.open_store`."""
    resolved = dsn or store_dsn()
    if not resolved:
        return "sqlite", str(default_db_path())
    scheme = urlparse(resolved).scheme if "://" in resolved else ""
    if scheme in ("postgresql", "postgres"):
        return "postgres", resolved
    if scheme in ("sqlite", ""):
        # The store's own parser, so sqlite:///rel vs sqlite:////abs cannot drift.
        # read_only: constructs without touching the file.
        return "sqlite", str(SQLiteResultStore.from_dsn(resolved, read_only=True).db_path)
    raise StoreError(f"Unsupported result-store DSN scheme '{scheme}://' for DuckDB ATTACH.")


def attach(dsn: Optional[str] = None, *, alias: str = "perf"):
    """Open a DuckDB connection with the store ATTACHed read-only (zero copy).

    Returns a duckdb connection where the store's tables are reachable as
    ``{alias}.runs``, ``{alias}.measurements``, etc. The store stays the single
    source of truth — DuckDB only reads it.
    """
    duckdb = _duckdb()  # for duckdb.Error below
    # The alias is interpolated into ATTACH/DETACH and postgres_query(), none of
    # which take it as a bound parameter, so it has to be a bare identifier.
    _check_identifier(alias, "alias")
    kind, target = _resolve_target(dsn)
    quoted = target.replace("'", "''")  # a password may hold a quote
    # _connect(), not duckdb.connect(): INSTALL below downloads the extension
    # on first use, and that fails behind a proxy unless DuckDB is given the
    # proxy in the host:port form it parses.
    con = _connect()
    con.execute(f"INSTALL {kind}; LOAD {kind};")
    try:
        con.execute(f"ATTACH '{quoted}' AS {alias} (TYPE {kind}, READ_ONLY);")
        if kind == "postgres":
            # DuckDB resolves {alias}.<table> in "public" whatever search_path the DSN
            # pins, but the store's tables live in the session's current_schema().
            # `alias` passed _check_identifier above.
            (schema,) = con.execute(
                f"SELECT * FROM postgres_query('{alias}', 'SELECT current_schema()')"  # nosec B608
            ).fetchone()
            if schema and schema != "public":
                con.execute(f"DETACH {alias};")
                con.execute(f"ATTACH '{quoted}' AS {alias} "
                            f"(TYPE postgres, SCHEMA '{schema.replace(chr(39), chr(39) * 2)}', READ_ONLY);")
    except duckdb.Error as e:
        con.close()
        # DuckDB's error quotes the connection string, password and all.
        raise StoreError("DuckDB could not ATTACH the store: "
                         + str(e).replace(target, redact_dsn(target))) from None
    return con


def query(sql: str, *, dsn: Optional[str] = None, params: Sequence[Any] = ()) -> List[tuple]:
    """Run an analytical query over the ATTACHed store and return rows."""
    con = attach(dsn)
    try:
        return con.execute(sql, list(params)).fetchall()
    finally:
        con.close()


def measurement_count(*, dsn: Optional[str] = None) -> int:
    """Total measurement rows — handy for the row-count gate (store vs DuckDB)."""
    rows = query("SELECT count(*) FROM perf.measurements", dsn=dsn)
    return int(rows[0][0]) if rows else 0


def ipc_by_benchmark(*, dsn: Optional[str] = None) -> List[tuple]:
    """Example wide aggregation: mean IPC per benchmark across ALL runs.

    The kind of cross-run scan DuckDB's columnar layout accelerates — joins
    runs→measurements and groups, scanning only the columns referenced.
    """
    return query(
        """
        SELECT r.benchmark_id,
               count(DISTINCT m.run_id)               AS runs,
               round(avg(m.ipc), 3)                   AS avg_ipc,
               round(avg(m.cache_miss_pct), 2)        AS avg_cache_miss_pct
        FROM perf.measurements m
        JOIN perf.runs r ON r.run_id = m.run_id
        WHERE m.ipc IS NOT NULL
        GROUP BY r.benchmark_id
        ORDER BY avg_ipc DESC
        """,
        dsn=dsn,
    )


def export_parquet(out_path: Path, *, table: str = "measurements",
                   dsn: Optional[str] = None) -> Path:
    """Export a store table to a Parquet bundle (publishable / cold tier).

    Parquet is columnar, self-describing, and the lingua franca for sharing
    results across machines. Reads via the ATTACHed store (no copy).
    """
    _check_identifier(table, "table name")
    con = attach(dsn)
    try:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # `table` is validated above; the destination goes through DuckDB's own
        # single-quote escaping rather than raw f-string interpolation.
        dest = str(out_path).replace("'", "''")
        con.execute(
            f"COPY (SELECT * FROM perf.{table}) TO '{dest}' (FORMAT parquet);"  # nosec B608
        )
        return out_path
    finally:
        con.close()


def read_parquet(path: Path, *, limit: Optional[int] = None) -> List[tuple]:
    """Read a Parquet bundle back (cold-tier query in place, no ingestion)."""
    con = _connect()
    try:
        # read_parquet() is a table function, so its argument DOES bind as a
        # parameter — no interpolation needed here at all.
        if limit:
            return con.execute(
                "SELECT * FROM read_parquet(?) LIMIT ?", [str(Path(path)), int(limit)]
            ).fetchall()
        return con.execute(
            "SELECT * FROM read_parquet(?)", [str(Path(path))]
        ).fetchall()
    finally:
        con.close()


__all__ = [
    "attach", "query", "measurement_count", "ipc_by_benchmark",
    "export_parquet", "read_parquet",
]
