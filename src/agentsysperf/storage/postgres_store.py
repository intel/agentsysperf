#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
PostgreSQL-backed result store for AgentSysPerf benchmark data.

This module implements the :class:`~agentsysperf.protocols.ResultStore` Protocol
on PostgreSQL (via psycopg v3), as the shared-server backend that replaced the
former local file-based reference backend.

It is a faithful port of the former file-based store: same method surface, same semantics
(COALESCE-on-conflict upserts, the ``persist_run`` single-transaction discipline,
byte-equal JSON round-trip via ``text`` columns, the provisioning allow-list),
translated to PostgreSQL dialect (``%s`` params, ``EXCLUDED`` on conflict,
``information_schema`` for table probing).

``psycopg`` is imported lazily — inside ``from_dsn``/``__init__`` — so importing
this module (and the ``agentsysperf.storage`` package) never requires the driver
to be installed. A store is only constructed when a ``postgresql://`` DSN is in
play.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agentsysperf.protocols import AnalysisResult, MeasurementRecord
from agentsysperf.storage.errors import StoreError

log = logging.getLogger(__name__)

# The schema_pg.sql baseline this build writes and reads: the highest SQLite
# migration it reproduces. Bump it together with that file's
# schema_migrations INSERT (test_migration_numbering checks all three agree).
PG_BASELINE_VERSION = 14

#: The ONLY keys copied into ``environment_provisions.payload`` — an allow-list,
#: identical to the former backend's, so a field added upstream (e.g. a live
#: router bearer token) is dropped by default rather than leaking into a table
#: that ``agentsysperf export`` publishes.
_PROVISION_PAYLOAD_KEYS = frozenset({
    "namespace",
    "warmpool",
    "sandbox_name",
    "template",
    "provision_requested",
    "image_ready_timeout",
    "runtime_ready_timeout",
    "sandbox_ready_timeout",
    "node_requested",
    "runtime_class",
    "creation_timestamp",
    "claim_started_at",
    "attempts",
    "runtime_probe",         # held | poll: how runtime_ready was observed (none: rc4's poll)
    "pool_replicas_ready",
    "harbor_task_id",
    "docker_image",
    "force_build",
    "runtime_shim",
    "thread_env",            # the task's thread pools were sized to its CPU limit
    # The task container's observed affinity, read by the runtime-ready probe: the
    # CPUs and memory nodes it could use, which the pod spec does not show.
    "cpus_allowed_list",
    "cpus_allowed",
    "mems_allowed_list",
    # Image mode: the server packages the pod installed at boot, name to version, read
    # by the same probe. Which code served the task.
    "runtime_deps",
    # Image mode: the network the task was given beyond the cluster's, which changes
    # what it can reach and so its pass rate: the *_proxy names copied in, and the
    # resolvers it used instead of the cluster's.
    "proxy_env",
    "nameservers",
    # A sandbox restored from a checkpoint: its overlay, its idle policy and the idle
    # time before it applies, the checkpoint it came from, and the checks run after the
    # restore. Data only; no shipped backend writes them.
    "actor_overlay",
    "actor_policy",
    "actor_idle_s",
    "actor_golden",
    "restore_checks",
    # A pod started as one of a batch: its position in the batch, the wall time its
    # runtime first answered (the ready curve), and its final pod phase. Data only;
    # no shipped backend writes them.
    "fleet_index",
    "runtime_ready_at",
    "pod_phase",
})


def redact_dsn(dsn: str) -> str:
    """``dsn`` with any password masked — for anything a person or a log sees.

    The toolkit's DSN carries the shared pgvector password in the URL, and the
    launch page, ``db ls`` and several scripts print the store's identity.
    Masks both the ``user:pass@`` form and a ``password=`` query parameter.

    Not ``urlsplit``: libpq takes an unescaped ``#`` or ``?`` as part of the
    password, where ``urlsplit`` reads a fragment or query and finds no password
    at all — so a hand-typed ``u:pa#ss@h`` would print in clear. The mask runs
    from the user's ``:`` to the *last* ``@``, which is wider than libpq's own
    split at the first ``@``: in a malformed DSN the password may hold ``@`` or
    ``/`` too, and every reading of it must stay hidden. Over-masking a DSN with
    an ``@`` in its query costs only legibility.
    """
    dsn = re.sub(r"\A([A-Za-z][A-Za-z0-9+.-]*://[^:@/]*):.*@", r"\1:***@", dsn,
                 count=1, flags=re.S)
    return re.sub(r"(?i)([?&]password=)[^&]*", r"\1***", dsn)


def _reads(method):
    """End the transaction a read opened, unless ``persist_run`` owns it.

    psycopg 3 is not autocommit, so a successful ``SELECT`` leaves the session
    *idle in transaction*, holding ACCESS SHARE locks on every table it read
    until the store is closed or garbage-collected. Anything needing a stronger
    lock (``DROP SCHEMA``, ``ALTER TABLE``, a ``TRUNCATE``) then blocks behind
    it — forever, if the store object stays alive, which is how the test suite
    hung on a real server. Commit, not rollback: a read transaction has nothing
    to lose, and if some path ever did leave a write uncommitted this does not
    silently discard it.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            self._end_read()

    return wrapper


class PostgresResultStore:
    """PostgreSQL-backed result store for AgentSysPerf benchmark data.

    A shared-server backend that mirrors the former backend's method surface
    and semantics on PostgreSQL. Construct via :meth:`open` (resolves a
    ``postgresql://`` DSN from the arg or ``$AGENTSYSPERF_STORE_DSN``) or
    :meth:`from_dsn`.

    Foreign keys are always enforced in PostgreSQL, so there is no per-connection
    pragma to re-set; ``ON DELETE CASCADE`` in ``schema_pg.sql`` is live. As in
    the former backend, ``spans`` and ``sweep_points`` are pruned app-level in
    :meth:`delete_run` (they reference ``run_id`` without a cascade FK).
    """

    name: str = "postgres"

    def __init__(self, *, dsn: str, read_only: bool = False) -> None:
        """Initialize the Postgres store and connect.

        Args:
            dsn: A ``postgresql://`` / ``postgres://`` connection string.
            read_only: Open the session read-only and skip schema creation. Use
                for viewers (dashboards) that must never mutate or migrate.
        """
        self._dsn = dsn
        self.read_only = read_only
        self._psycopg = None  # set by _connect (the lazy import lives there)
        self._dict_row = None
        self._conn = None
        # When inside persist_run(), the individual store_* methods must NOT
        # commit — persist_run owns one transaction across all of them so a
        # crash mid-flush leaves nothing partially committed.
        self._in_transaction = False
        self._connect()
        if not read_only:
            self._ensure_schema()
        else:
            self._warn_on_schema_mismatch()

    # ── Connection / lifecycle ─────────────────────────────────────────

    def _connect(self) -> None:
        """Open the psycopg connection. ``psycopg`` is imported HERE (lazily) so
        the module stays importable without the driver installed; a missing
        driver or an unreachable server is wrapped as :class:`StoreError`."""
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as e:  # pragma: no cover - exercised only w/o driver
            raise StoreError(
                "psycopg (v3) is required for the PostgreSQL result store; "
                "install it with `pip install -e '.[postgres]'`."
            ) from e
        self._psycopg = psycopg
        self._dict_row = dict_row
        try:
            # Parsed on its own first: libpq's parse errors quote the offending
            # DSN text, which can be the password, so they are not passed on —
            # not in the message and not as __cause__ (``from None``).
            from psycopg.conninfo import conninfo_to_dict
            conninfo_to_dict(self._dsn)
        except psycopg.Error:
            raise StoreError(
                f"could not parse the PostgreSQL store DSN {redact_dsn(self._dsn)}; "
                f"percent-encode any reserved character in the password") from None
        try:
            # dict_row lets rows be accessed by column name:
            # dict(row) and row["col"] both work.
            conn = psycopg.connect(self._dsn, row_factory=dict_row)
            if self.read_only:
                # No transaction is open right after connect, so this applies to
                # every subsequent transaction (viewers never mutate/migrate).
                conn.read_only = True
        except psycopg.Error as e:
            raise StoreError(f"could not connect to PostgreSQL store: {e}") from e
        self._conn = conn

    def _get_connection(self):
        """Return the live connection, reconnecting if it was closed."""
        if self._conn is None or self._conn.closed:
            self._connect()
        return self._conn

    def _ensure_schema(self) -> None:
        """Apply ``schema_pg.sql`` once, when the schema is absent; refuse a schema
        that is not this build's baseline (see :meth:`_schema_problem`).

        The presence of ``schema_migrations`` is the sentinel; every statement in
        the file is idempotent, so a concurrent apply is harmless. There is no
        migration runner — the file is the single PostgreSQL baseline that
        defines every table, index, and constraint in one DDL."""
        conn = self._get_connection()
        try:
            problem = self._schema_problem(conn)
            if problem == "absent":
                schema_path = Path(__file__).parent / "schema_pg.sql"
                conn.execute(schema_path.read_text())
                conn.commit()
                return
            conn.rollback()
        except self._psycopg.Error as e:
            conn.rollback()
            raise StoreError(f"failed to initialize PostgreSQL schema: {e}") from e
        if problem is not None:
            raise StoreError(problem)

    def _warn_on_schema_mismatch(self) -> None:
        """Read-only opens do not refuse: a viewer can still show what it can read.
        They say so, because a mismatched schema can render plausible wrong rows."""
        conn = self._get_connection()
        try:
            problem = self._schema_problem(conn)
        except self._psycopg.Error as e:
            log.warning("could not read the PostgreSQL store's schema version: %s", e)
            problem = None
        finally:
            conn.rollback()
        if problem not in (None, "absent"):
            log.warning("%s", problem)

    def _schema_problem(self, conn) -> Optional[str]:
        """None when the schema is this build's baseline; "absent" when there is
        none yet; otherwise why this build must not write to it.

        The sentinel alone is not enough. A database created by an older build has
        the tables but no ``schema_migrations``; applying the baseline then skips
        every existing table (``CREATE TABLE IF NOT EXISTS``) and stamps the drifted
        schema as current. Observed on a shared store: ``warm_start`` was smallint,
        every persist of an older build failed, and the stamp hid why.
        """
        where = redact_dsn(self._dsn)
        if conn.execute("SELECT to_regclass('schema_migrations') AS reg").fetchone()["reg"] is None:
            if conn.execute("SELECT to_regclass('runs') AS reg").fetchone()["reg"] is None:
                return "absent"
            return (
                f"PostgreSQL store {where} has agentsysperf tables but no "
                f"schema_migrations: an older build created it, and its columns may "
                f"differ from this build's v{PG_BASELINE_VERSION} baseline "
                f"(schema_pg.sql). Refusing to stamp it. Bring it to the baseline "
                f"and insert version {PG_BASELINE_VERSION} into schema_migrations, "
                f"or point the DSN at a new database."
            )
        version = conn.execute(
            "SELECT max(version) AS v FROM schema_migrations"
        ).fetchone()["v"]
        if version == PG_BASELINE_VERSION:
            return None
        if version is not None and version > PG_BASELINE_VERSION:
            remedy = "upgrade agentsysperf to a build that knows it"
        else:
            remedy = ("migrate it to this build's schema_pg.sql first; the "
                      "PostgreSQL backend has no migration runner")
        return (
            f"PostgreSQL store {where} is at schema v{version}, but this build "
            f"reads and writes v{PG_BASELINE_VERSION}: {remedy}."
        )

    def _commit(self) -> None:
        """Commit unless inside a persist_run() transaction (then a no-op)."""
        if not self._in_transaction:
            self._get_connection().commit()

    def _end_read(self) -> None:
        """See :func:`_reads`. A no-op inside persist_run() or with no session."""
        conn = self._conn
        if self._in_transaction or conn is None or conn.closed:
            return
        status = conn.info.transaction_status
        if status == self._psycopg.pq.TransactionStatus.INTRANS:
            conn.commit()
        elif status == self._psycopg.pq.TransactionStatus.INERROR:
            conn.rollback()

    def _on_write_error(self, what: str, key: str, exc: Exception) -> None:
        """Handle a write error. Standalone calls log+rollback (degrade);
        inside persist_run() the error is RE-RAISED so the whole transaction
        rolls back (abort-don't-degrade — no half-written run)."""
        if self._in_transaction:
            raise exc
        log.warning("Failed to store %s for %s: %s", what, key, exc)
        self._get_connection().rollback()

    @_reads
    def ping(self) -> bool:
        """Lightweight liveness check — ``SELECT 1``. True if the store answers."""
        try:
            self._get_connection().execute("SELECT 1").fetchone()
            return True
        except self._psycopg.Error:
            self._get_connection().rollback()
            return False

    def connection_headroom(self) -> dict[str, int]:
        """The server's connection budget as this role sees it.

        ``max_connections``, the slots kept for superusers, and the client backends
        open now (this one included). Read so run-streams can refuse a rung the
        server cannot hold: past the limit a worker's connect fails mid-rung, long
        after the rung started.
        """
        conn = self._get_connection()
        try:
            limit = conn.execute("SHOW max_connections").fetchone()["max_connections"]
            reserved = conn.execute("SHOW superuser_reserved_connections").fetchone()
            in_use = conn.execute(
                "SELECT count(*) AS n FROM pg_stat_activity WHERE backend_type = 'client backend'"
            ).fetchone()["n"]
        finally:
            conn.rollback()  # end the read's transaction; nothing was written
        return {"max_connections": int(limit),
                "superuser_reserved": int(reserved["superuser_reserved_connections"]),
                "in_use": int(in_use)}

    def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __del__(self) -> None:
        """Ensure connection is closed on cleanup."""
        try:
            self.close()
        except Exception:  # pragma: no cover - best-effort on interpreter exit  # nosec B110
            pass

    @property
    def dsn(self) -> str:
        """The connection DSN this store is bound to (read-only), password
        included — for reconnecting, never for display (see :meth:`describe`)."""
        return self._dsn

    def describe(self) -> str:
        """A short human string identifying the store, e.g. ``postgres:<dsn>``,
        with any password masked (:func:`redact_dsn`). Used where the SQLite
        backend prints ``db_path``; use it, never :attr:`dsn`, for display."""
        return f"postgres:{redact_dsn(self._dsn)}"

    # ── Construction seam ──────────────────────────────────────────────

    @classmethod
    def open(
        cls,
        *,
        dsn: Optional[str] = None,
        read_only: bool = False,
    ) -> "PostgresResultStore":
        """Open the Postgres store from an explicit DSN or the environment.

        Resolution: explicit ``dsn`` arg > ``$AGENTSYSPERF_STORE_DSN`` /
        ``$AGENTSYSPERF_STORE_URL``. There is no
        zero-config default, so a bare ``open()`` with no DSN raises — which is
        what makes plugin discovery drop this backend on hosts that have not
        configured a server (``discover_result_stores`` swallows the error).
        """
        from agentsysperf.home import store_dsn

        dsn = dsn or store_dsn()
        if not dsn:
            raise StoreError(
                "PostgresResultStore requires a 'postgresql://' DSN — set "
                "$AGENTSYSPERF_STORE_DSN/$AGENTSYSPERF_STORE_URL or pass dsn=..."
            )
        return cls.from_dsn(dsn, read_only=read_only)

    @classmethod
    def from_dsn(cls, dsn: str, *, read_only: bool = False) -> "PostgresResultStore":
        """Construct from a DSN URL. Only ``postgresql:``/``postgres:`` schemes
        are handled here; any other scheme raises ``NotImplementedError`` with a
        clear message naming the supported scheme."""
        from urllib.parse import urlparse

        parsed = urlparse(dsn)
        if parsed.scheme not in ("postgresql", "postgres"):
            raise NotImplementedError(
                f"PostgresResultStore handles 'postgresql:'/'postgres:' only, not "
                f"'{parsed.scheme}://'. A '{parsed.scheme}' backend ships as a "
                f"separate agentsysperf.result_stores entry-point plugin."
            )
        return cls(dsn=dsn, read_only=read_only)

    # ── Benchmarks + run discovery ─────────────────────────────────────

    def store_benchmark(self, *, benchmark_id: str, metadata: Dict[str, Any]) -> None:
        """Upsert a benchmark (the top-level entity runs belong to)."""
        conn = self._get_connection()
        known = {"display_name", "version", "created_at"}
        extra = {k: v for k, v in metadata.items() if k not in known}
        try:
            conn.execute(
                """
                INSERT INTO benchmarks (benchmark_id, display_name, version, created_at, metadata)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT(benchmark_id) DO UPDATE SET
                    display_name = COALESCE(EXCLUDED.display_name, benchmarks.display_name),
                    version = COALESCE(EXCLUDED.version, benchmarks.version),
                    metadata = EXCLUDED.metadata
                """,
                (
                    benchmark_id,
                    metadata.get("display_name"),
                    metadata.get("version"),
                    metadata.get("created_at", 0),
                    json.dumps(extra),
                ),
            )
            conn.commit()
        except self._psycopg.Error as e:
            log.warning("Failed to store benchmark %s: %s", benchmark_id, e)
            conn.rollback()

    @_reads
    def list_benchmarks(self) -> List[Dict[str, Any]]:
        """List all known benchmarks (those registered + those runs reference).

        Rewritten for PostgreSQL: the aggregate GROUP BY names every selected
        column, and the UNION's bare NULLs are given explicit types
        (``NULL::text``, ``NULL::bigint``) so PostgreSQL accepts the branch. The
        returned dict shape (benchmark_id, display_name, version, created_at,
        run_count) is identical to the former backend's.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                """
                SELECT b.benchmark_id, b.display_name, b.version, b.created_at,
                       COUNT(r.run_id) AS run_count
                FROM benchmarks b
                LEFT JOIN runs r ON r.benchmark_id = b.benchmark_id
                GROUP BY b.benchmark_id, b.display_name, b.version, b.created_at
                UNION
                SELECT DISTINCT r.benchmark_id, NULL::text, NULL::text, NULL::bigint,
                       (SELECT COUNT(*) FROM runs r2 WHERE r2.benchmark_id = r.benchmark_id)
                FROM runs r
                WHERE r.benchmark_id IS NOT NULL
                  AND r.benchmark_id NOT IN (SELECT benchmark_id FROM benchmarks)
                ORDER BY benchmark_id
                """
            ).fetchall()
            return [dict(r) for r in rows]
        except self._psycopg.Error as e:
            log.warning("list_benchmarks failed: %s", e)
            conn.rollback()
            return []

    @_reads
    def list_runs(
        self, *, benchmark_id: Optional[str] = None, owner_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """List runs newest-first (by start_time), optionally filtered.

        ``owner_id=None`` returns everyone's runs (the shared/leaderboard view);
        a value scopes to one owner (the "my experiments" view).
        """
        conn = self._get_connection()
        sql = "SELECT * FROM runs WHERE 1=1"
        params: List[Any] = []
        if benchmark_id is not None:
            sql += " AND benchmark_id = %s"
            params.append(benchmark_id)
        if owner_id is not None:
            sql += " AND owner_id = %s"
            params.append(owner_id)
        sql += " ORDER BY start_time DESC, run_id DESC LIMIT %s"
        params.append(limit)
        try:
            rows = conn.execute(sql, params).fetchall()
        except self._psycopg.Error as e:
            log.warning("list_runs failed: %s", e)
            conn.rollback()
            return []
        return [self._decode_run_row(r) for r in rows]

    @_reads
    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Fetch one run's full row (metadata JSON decoded), or None."""
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT * FROM runs WHERE run_id = %s", (run_id,)).fetchone()
        except self._psycopg.Error as e:
            log.warning("get_run failed for %s: %s", run_id, e)
            conn.rollback()
            return None
        return self._decode_run_row(row) if row else None

    def latest_run(self, *, benchmark_id: str) -> Optional[str]:
        """Most-recent run_id for a benchmark (newest start_time), or None."""
        runs = self.list_runs(benchmark_id=benchmark_id, limit=1)
        return runs[0]["run_id"] if runs else None

    @staticmethod
    def _decode_run_row(row: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(row)
        if d.get("metadata"):
            try:
                d["metadata"] = json.loads(d["metadata"])
            except (ValueError, TypeError):
                pass
        return d

    # ── Deletion ───────────────────────────────────────────────────────

    def delete_run(self, run_id: str, *, prune_sweep_point: bool = True) -> int:
        """Delete a run and cascade its children. Returns rows deleted (0/1).

        measurements/task_results/analyzer_verdicts/environment_provisions cascade
        via ON DELETE CASCADE (always enforced in PostgreSQL). spans + sweep_points
        reference run_id WITHOUT a cascade FK, so they are pruned app-level here.
        """
        conn = self._get_connection()
        try:
            conn.execute("DELETE FROM spans WHERE run_id = %s", (run_id,))
            if prune_sweep_point:
                conn.execute("DELETE FROM sweep_points WHERE run_id = %s", (run_id,))
            cur = conn.execute("DELETE FROM runs WHERE run_id = %s", (run_id,))
            conn.commit()
            return cur.rowcount
        except self._psycopg.Error as e:
            log.warning("delete_run failed for %s: %s", run_id, e)
            conn.rollback()
            return 0

    def delete_benchmark(self, benchmark_id: str) -> int:
        """Delete a benchmark and all its runs (+ their children). Returns # runs deleted."""
        conn = self._get_connection()
        try:
            run_ids = [r["run_id"] for r in conn.execute(
                "SELECT run_id FROM runs WHERE benchmark_id = %s", (benchmark_id,)
            ).fetchall()]
            n = 0
            for rid in run_ids:
                n += self.delete_run(rid)
            conn.execute("DELETE FROM benchmarks WHERE benchmark_id = %s", (benchmark_id,))
            conn.commit()
            return n
        except self._psycopg.Error as e:
            log.warning("delete_benchmark failed for %s: %s", benchmark_id, e)
            conn.rollback()
            return 0

    def delete_sweep(self, sweep_id: str, *, cascade_runs: bool = True) -> int:
        """Delete a sweep (+ its points). With cascade_runs, also delete the cell
        runs and the sweep_id run row. Returns # cell runs deleted."""
        conn = self._get_connection()
        try:
            cell_run_ids = [r["run_id"] for r in conn.execute(
                "SELECT DISTINCT run_id FROM sweep_points WHERE sweep_id = %s", (sweep_id,)
            ).fetchall()]
            conn.execute("DELETE FROM sweep_points WHERE sweep_id = %s", (sweep_id,))
            conn.execute("DELETE FROM sweeps WHERE sweep_id = %s", (sweep_id,))
            conn.commit()
            n = 0
            if cascade_runs:
                for rid in cell_run_ids:
                    n += self.delete_run(rid)
                # the sweep_id itself is also a runs row (the verdict's parent)
                n += self.delete_run(sweep_id)
            return n
        except self._psycopg.Error as e:
            log.warning("delete_sweep failed for %s: %s", sweep_id, e)
            conn.rollback()
            return 0

    # ── Artifacts (bulk per-run files, addressed by run_id) ────────────

    def store_artifact(self, *, run_id: str, kind: str, name: str, path: Path) -> None:
        """Register an on-disk artifact (EMON CSV, scaling PNG, ...) for a run.

        Stores a resolvable filesystem path; the file itself stays on disk (the
        store never blobs it). Upserts on (run_id, kind, name).
        """
        conn = self._get_connection()
        try:
            conn.execute(
                """
                INSERT INTO artifacts (run_id, kind, name, path, created_at, metadata)
                VALUES (%s, %s, %s, %s, 0, NULL)
                ON CONFLICT(run_id, kind, name) DO UPDATE SET path = EXCLUDED.path
                """,
                (run_id, kind, name, str(path)),
            )
            self._commit()
        except self._psycopg.Error as e:
            self._on_write_error("artifact", f"{run_id}/{kind}/{name}", e)

    @_reads
    def get_artifact_path(
        self, run_id: str, *, kind: Optional[str] = None, name: Optional[str] = None
    ) -> Optional[Path]:
        """Resolve a registered artifact back to a filesystem Path, or None.

        Returns the first match (most recent by artifact_id) whose file still
        exists on disk — callers (EmonAnalyzer, st.image) need a real path.
        """
        conn = self._get_connection()
        sql = "SELECT path FROM artifacts WHERE run_id = %s"
        params: List[Any] = [run_id]
        if kind is not None:
            sql += " AND kind = %s"
            params.append(kind)
        if name is not None:
            sql += " AND name = %s"
            params.append(name)
        sql += " ORDER BY artifact_id DESC"
        try:
            for row in conn.execute(sql, params).fetchall():
                p = Path(row["path"])
                if p.exists():
                    return p
        except self._psycopg.Error as e:
            log.warning("get_artifact_path failed for %s: %s", run_id, e)
            conn.rollback()
        return None

    @_reads
    def list_artifacts(self, run_id: str, *, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """List registered artifacts for a run, optionally filtered by kind."""
        conn = self._get_connection()
        sql = "SELECT run_id, kind, name, path FROM artifacts WHERE run_id = %s"
        params: List[Any] = [run_id]
        if kind is not None:
            sql += " AND kind = %s"
            params.append(kind)
        sql += " ORDER BY artifact_id"
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        except self._psycopg.Error as e:
            log.warning("list_artifacts failed for %s: %s", run_id, e)
            conn.rollback()
            return []

    def store_run_metadata(self, *, run_id: str, metadata: Dict[str, Any]) -> None:
        """Record run-level metadata (hardware SKU, model, start time, etc.).

        Promoted columns (incl. provenance/owner/dataset/agent) are pulled out;
        anything else is preserved in the ``metadata`` JSON blob. Upserts on
        run_id, COALESCE-ing each promoted column so a partial update never
        nulls a previously-recorded value.
        """
        conn = self._get_connection()
        try:
            known_fields = {
                "start_time", "end_time", "hardware_sku", "model",
                "total_tasks", "passed_tasks",
                "benchmark_id", "optimization_profile", "numa_policy",
                "agentsysperf_version", "result_digest",
                "owner_id", "owner_kind", "host_id", "status",
                "dataset_name", "dataset_ref", "dataset_resolved_ref",
                "dataset_tasks_skipped",
                "agent", "agent_execution_locus",
            }
            extra_metadata = {k: v for k, v in metadata.items() if k not in known_fields}

            cur = conn.execute(
                """
                INSERT INTO runs (
                    run_id, start_time, end_time, hardware_sku, model,
                    total_tasks, passed_tasks, benchmark_id, optimization_profile,
                    numa_policy, agentsysperf_version, result_digest,
                    owner_id, owner_kind, host_id, status, metadata,
                    dataset_name, dataset_ref, dataset_resolved_ref,
                    dataset_tasks_skipped, agent, agent_execution_locus
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(run_id) DO UPDATE SET
                    end_time = COALESCE(EXCLUDED.end_time, runs.end_time),
                    hardware_sku = COALESCE(EXCLUDED.hardware_sku, runs.hardware_sku),
                    model = COALESCE(EXCLUDED.model, runs.model),
                    total_tasks = COALESCE(EXCLUDED.total_tasks, runs.total_tasks),
                    passed_tasks = COALESCE(EXCLUDED.passed_tasks, runs.passed_tasks),
                    benchmark_id = COALESCE(EXCLUDED.benchmark_id, runs.benchmark_id),
                    optimization_profile = COALESCE(EXCLUDED.optimization_profile, runs.optimization_profile),
                    numa_policy = COALESCE(EXCLUDED.numa_policy, runs.numa_policy),
                    agentsysperf_version = COALESCE(EXCLUDED.agentsysperf_version, runs.agentsysperf_version),
                    result_digest = COALESCE(EXCLUDED.result_digest, runs.result_digest),
                    owner_id = COALESCE(EXCLUDED.owner_id, runs.owner_id),
                    owner_kind = COALESCE(EXCLUDED.owner_kind, runs.owner_kind),
                    host_id = COALESCE(EXCLUDED.host_id, runs.host_id),
                    status = COALESCE(EXCLUDED.status, runs.status),
                    dataset_name = COALESCE(EXCLUDED.dataset_name, runs.dataset_name),
                    dataset_ref = COALESCE(EXCLUDED.dataset_ref, runs.dataset_ref),
                    dataset_resolved_ref = COALESCE(EXCLUDED.dataset_resolved_ref, runs.dataset_resolved_ref),
                    dataset_tasks_skipped = COALESCE(EXCLUDED.dataset_tasks_skipped, runs.dataset_tasks_skipped),
                    agent = COALESCE(EXCLUDED.agent, runs.agent),
                    agent_execution_locus = COALESCE(
                        EXCLUDED.agent_execution_locus, runs.agent_execution_locus),
                    metadata = EXCLUDED.metadata
                WHERE runs.host_id IS NULL OR EXCLUDED.host_id IS NULL
                   OR runs.host_id = EXCLUDED.host_id
                """,
                (
                    run_id,
                    metadata.get("start_time", 0),
                    metadata.get("end_time"),
                    metadata.get("hardware_sku"),
                    metadata.get("model"),
                    metadata.get("total_tasks"),
                    metadata.get("passed_tasks"),
                    metadata.get("benchmark_id"),
                    metadata.get("optimization_profile"),
                    metadata.get("numa_policy"),
                    metadata.get("agentsysperf_version"),
                    metadata.get("result_digest"),
                    metadata.get("owner_id"),
                    metadata.get("owner_kind"),
                    metadata.get("host_id"),
                    metadata.get("status"),
                    json.dumps(extra_metadata),
                    metadata.get("dataset_name"),
                    metadata.get("dataset_ref"),
                    metadata.get("dataset_resolved_ref"),
                    metadata.get("dataset_tasks_skipped"),
                    metadata.get("agent"),
                    metadata.get("agent_execution_locus"),
                ),
            )
            if cur.rowcount == 0:
                self._refuse_foreign_run(run_id, metadata.get("host_id"))
            self._commit()
        except self._psycopg.Error as e:
            self._on_write_error("run metadata", run_id, e)

    def _refuse_foreign_run(self, run_id: str, incoming_host: Optional[str]) -> None:
        """Raise because *run_id* is already another host's run.

        Every write here upserts on natural keys, so without this a second node that
        minted the same run_id silently replaced the first node's run row, task
        results and measurements — the normal case on a shared server, not an edge
        case. The ``DO UPDATE ... WHERE`` that detects it runs under the conflict
        row's lock, so two racing nodes cannot both pass. Raised even outside
        persist_run(): a caller that went on to store_task_result would otherwise
        overwrite the other host's rows anyway.
        """
        conn = self._get_connection()
        row = conn.execute("SELECT host_id FROM runs WHERE run_id = %s", (run_id,)).fetchone()
        if not self._in_transaction:
            conn.rollback()
        raise StoreError(
            f"run_id {run_id!r} is already recorded by host {row['host_id']!r}; refusing "
            f"to overwrite it with a run from host {incoming_host!r}. Give each driver a "
            f"distinct --run-id, or delete the old run first (agentsysperf db rm)."
        )

    def store_task_result(
        self, *, run_id: str, task_id: str, result: Dict[str, Any]
    ) -> None:
        """Record the result of one task (pass/fail, timing, turns, reward, etc.).

        ``error`` is intentionally NOT COALESCE-d on update: a re-run that
        succeeds must clear a prior error message, or a stale failure outlives
        the run it named.
        """
        conn = self._get_connection()
        try:
            # logical_task_key = "{benchmark_id}::{task_id}" is the cross-run
            # aggregation key. The run's benchmark_id is the source of truth; look
            # it up so the key is correct even when the caller doesn't pass it.
            row = conn.execute(
                "SELECT benchmark_id FROM runs WHERE run_id = %s", (run_id,)
            ).fetchone()
            benchmark_id = row["benchmark_id"] if row else None
            logical_task_key = f"{benchmark_id}::{task_id}" if benchmark_id else None

            conn.execute(
                """
                INSERT INTO task_results
                    (run_id, task_id, logical_task_key, workload_type, passed, duration_s, elapsed_s, num_turns, num_commands, reward, status, error)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(run_id, task_id) DO UPDATE SET
                    logical_task_key = COALESCE(EXCLUDED.logical_task_key, task_results.logical_task_key),
                    passed = EXCLUDED.passed,
                    workload_type = COALESCE(EXCLUDED.workload_type, task_results.workload_type),
                    duration_s = COALESCE(EXCLUDED.duration_s, task_results.duration_s),
                    elapsed_s = COALESCE(EXCLUDED.elapsed_s, task_results.elapsed_s),
                    num_turns = COALESCE(EXCLUDED.num_turns, task_results.num_turns),
                    num_commands = COALESCE(EXCLUDED.num_commands, task_results.num_commands),
                    reward = COALESCE(EXCLUDED.reward, task_results.reward),
                    status = COALESCE(EXCLUDED.status, task_results.status),
                    -- NOT COALESCE: a re-run that SUCCEEDS must clear the prior
                    -- error, or a stale message outlives the failure it names.
                    error = EXCLUDED.error
                """,
                (
                    run_id,
                    task_id,
                    logical_task_key,
                    result.get("workload_type"),
                    result.get("passed", False),
                    result.get("duration_s"),
                    result.get("elapsed_s"),
                    result.get("num_turns"),
                    result.get("num_commands"),
                    result.get("reward"),
                    result.get("status"),
                    result.get("error"),
                ),
            )
            self._commit()
        except self._psycopg.Error as e:
            self._on_write_error("task result", task_id, e)

    # Keys promoted from the free-form payload into typed columns. The rest of
    # the payload (perfspect TMA, raw events, future keys) stays in the JSON
    # blob. Kept as a tuple so store/query agree on the promoted set.
    _PROMOTED_MEASUREMENT_KEYS = (
        "duration_us",
        "cpu_time_s",
        "cpu_pct_mean",
        "rss_kb_peak",
        "ipc",
        "cache_miss_pct",
    )

    @staticmethod
    def _measurement_task_id(span_id: str) -> str:
        """Derive task_id from span_id.

        Matches the Prometheus exporter's rule verbatim:
        ``span_id.split('::')[-1]`` when a ``::`` is present, else the whole
        span_id. Keeping these identical means a store-backed exporter produces
        the same task_id label set.
        """
        return span_id.split("::")[-1] if "::" in span_id else span_id

    def store_measurements(
        self, *, run_id: str, records: Sequence[MeasurementRecord]
    ) -> None:
        """Persist measurement records (L1/L3/L5/perfspect) for a run.

        The six promoted hot keys go to typed columns (omitted keys stay NULL,
        never 0); the full payload is preserved as JSON text so it round-trips
        byte-equal. Idempotent: upserts on ``(run_id, span_id, layer)``. ``seq``
        records original insertion order and continues past any rows already
        stored for this run.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), -1) AS max_seq FROM measurements WHERE run_id = %s",
                (run_id,),
            ).fetchone()
            seq = (row["max_seq"] if row else -1) + 1

            for rec in records:
                payload = dict(rec.payload)
                promoted = [payload.get(k) for k in self._PROMOTED_MEASUREMENT_KEYS]
                conn.execute(
                    """
                    INSERT INTO measurements (
                        run_id, span_id, layer, task_id,
                        duration_us, cpu_time_s, cpu_pct_mean,
                        rss_kb_peak, ipc, cache_miss_pct,
                        payload, seq
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT(run_id, span_id, layer) DO UPDATE SET
                        task_id=EXCLUDED.task_id,
                        duration_us=EXCLUDED.duration_us,
                        cpu_time_s=EXCLUDED.cpu_time_s,
                        cpu_pct_mean=EXCLUDED.cpu_pct_mean,
                        rss_kb_peak=EXCLUDED.rss_kb_peak,
                        ipc=EXCLUDED.ipc,
                        cache_miss_pct=EXCLUDED.cache_miss_pct,
                        payload=EXCLUDED.payload,
                        seq=EXCLUDED.seq
                    """,
                    (
                        run_id,
                        rec.span_id,
                        rec.layer,
                        self._measurement_task_id(rec.span_id),
                        *promoted,
                        json.dumps(payload),
                        seq,
                    ),
                )
                seq += 1
            self._commit()
        except self._psycopg.Error as e:
            self._on_write_error("measurements", run_id, e)

    @_reads
    def query_measurements(
        self,
        run_id: str,
        *,
        layer: Optional[str] = None,
        span_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch measurement records for a run, optionally filtered.

        Returns rows ordered by ``seq`` (original insertion order), each a dict
        with ``span_id``, ``layer``, ``task_id`` and ``payload`` (decoded from
        JSON). The payload round-trips byte-equal to what was stored.
        """
        conn = self._get_connection()
        sql = "SELECT span_id, layer, task_id, payload FROM measurements WHERE run_id = %s"
        params: List[Any] = [run_id]
        if layer is not None:
            sql += " AND layer = %s"
            params.append(layer)
        if span_id is not None:
            sql += " AND span_id = %s"
            params.append(span_id)
        if task_id is not None:
            sql += " AND task_id = %s"
            params.append(task_id)
        sql += " ORDER BY seq"
        try:
            rows = conn.execute(sql, params).fetchall()
        except self._psycopg.Error as e:
            log.warning("query_measurements failed for %s: %s", run_id, e)
            conn.rollback()
            return []
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d["payload"])
            except (ValueError, TypeError):
                d["payload"] = {}
            out.append(d)
        return out

    def store_spans(self, *, run_id: str, spans: Sequence[Any]) -> None:
        """Persist StepTrace rows (step-level execution trace) for a run.

        Idempotent: upserts on the ``(run_id, span_id)`` primary key so a
        re-run of the same task overwrites rather than duplicates.
        """
        conn = self._get_connection()
        try:
            for s in spans:
                kind = getattr(s.span_kind, "value", s.span_kind)
                # task_id is the parent for child rows, else the span itself.
                task_id = s.parent_span_id or s.span_id
                conn.execute(
                    """
                    INSERT INTO spans (
                        span_id, run_id, parent_span_id, task_id, span_kind,
                        node_id, start_ts_us, end_ts_us, duration_us,
                        model_id, tokens_in, tokens_out, cost_usd,
                        tool_name, resource_tier, status, error, extra,
                        schema_version
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT(run_id, span_id) DO UPDATE SET
                        parent_span_id=EXCLUDED.parent_span_id,
                        task_id=EXCLUDED.task_id,
                        span_kind=EXCLUDED.span_kind,
                        node_id=EXCLUDED.node_id,
                        start_ts_us=EXCLUDED.start_ts_us,
                        end_ts_us=EXCLUDED.end_ts_us,
                        duration_us=EXCLUDED.duration_us,
                        model_id=EXCLUDED.model_id,
                        tokens_in=EXCLUDED.tokens_in,
                        tokens_out=EXCLUDED.tokens_out,
                        cost_usd=EXCLUDED.cost_usd,
                        tool_name=EXCLUDED.tool_name,
                        resource_tier=EXCLUDED.resource_tier,
                        status=EXCLUDED.status,
                        error=EXCLUDED.error,
                        extra=EXCLUDED.extra
                    """,
                    (
                        s.span_id, run_id, s.parent_span_id, task_id, kind,
                        s.node_id, s.start_ts_us, s.end_ts_us, s.duration_us,
                        s.model_id, s.tokens_in, s.tokens_out, s.cost_usd,
                        s.tool_name, s.resource_tier, s.status, s.error,
                        json.dumps(dict(s.extra or {})), s.schema_version,
                    ),
                )
            self._commit()
            log.debug("Stored %d spans for run %s", len(list(spans)), run_id)
        except self._psycopg.Error as e:
            self._on_write_error("spans", run_id, e)

    @_reads
    def query_spans(
        self,
        run_id: str,
        task_id: Optional[str] = None,
        span_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch step-trace rows for a run, optionally filtered.

        Returns rows in the order the spans actually started
        (``ORDER BY start_ts_us, span_id``), as dicts with ``extra`` decoded from
        JSON. ``span_id`` is the tiebreak so ties do not reorder between calls.
        """
        conn = self._get_connection()
        sql = "SELECT * FROM spans WHERE run_id = %s"
        params: List[Any] = [run_id]
        if task_id is not None:
            sql += " AND task_id = %s"
            params.append(task_id)
        if span_kind is not None:
            sql += " AND span_kind = %s"
            params.append(span_kind)
        sql += " ORDER BY start_ts_us, span_id"
        try:
            rows = conn.execute(sql, params).fetchall()
        except self._psycopg.Error as e:
            log.warning("query_spans failed for %s: %s", run_id, e)
            conn.rollback()
            return []
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d.get("extra"):
                try:
                    d["extra"] = json.loads(d["extra"])
                except (ValueError, TypeError):
                    pass
            out.append(d)
        return out

    # ── Provisioning telemetry (migration 0013) ────────────────────────

    @_reads
    def has_provisioning_tables(self) -> bool:
        """Whether this store can record provisioning telemetry.

        Probes for ``environment_provisions`` with ``to_regclass``, which
        resolves against the connection's ``search_path`` and returns NULL when
        the table is not visible — so it does not falsely match a same-named
        table in another schema. Consumers need this because "recorded" and
        "inferred from magnitude" are different claims, and one must not be
        published as the other.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT to_regclass('environment_provisions') AS t"
            ).fetchone()
        except self._psycopg.Error:
            conn.rollback()
            return False
        return row is not None and row["t"] is not None

    def store_provisions(
        self, *, run_id: str, provisions: Sequence[Tuple[Optional[str], Any]]
    ) -> None:
        """Persist how each task environment was built.

        ``provisions`` is a sequence of ``(task_id, facts)`` pairs. Idempotent on
        ``(run_id, COALESCE(task_id, ''), op, attempt)`` — the expression unique
        index (``idx_provisions_key``), because NULL task_id (a run-level
        environment) is distinct in a plain unique index and would append a
        duplicate instead of updating. ``duration_us`` is written through
        unchanged, including None: a 0 there would read as a free provision.
        """
        conn = self._get_connection()
        try:
            for task_id, f in provisions:
                payload = {
                    k: v for k, v in dict(getattr(f, "payload", None) or {}).items()
                    if k in _PROVISION_PAYLOAD_KEYS
                }
                warm = getattr(f, "warm_start", None)
                cur = conn.execute(
                    """
                    INSERT INTO environment_provisions (
                        run_id, task_id, op, attempt,
                        backend, mode, warm_start,
                        runtime, runtime_version, runtime_binary,
                        outcome, duration_us, timeout_kind, timeout_s,
                        error_kind, error_text, ready_gate,
                        node, image, cpus_requested, memory_mb_requested,
                        payload, seq
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (run_id, COALESCE(task_id, ''), op, attempt) DO UPDATE SET
                        backend=EXCLUDED.backend,
                        mode=EXCLUDED.mode,
                        warm_start=EXCLUDED.warm_start,
                        runtime=EXCLUDED.runtime,
                        runtime_version=EXCLUDED.runtime_version,
                        runtime_binary=EXCLUDED.runtime_binary,
                        outcome=EXCLUDED.outcome,
                        duration_us=EXCLUDED.duration_us,
                        timeout_kind=EXCLUDED.timeout_kind,
                        timeout_s=EXCLUDED.timeout_s,
                        error_kind=EXCLUDED.error_kind,
                        error_text=EXCLUDED.error_text,
                        ready_gate=EXCLUDED.ready_gate,
                        node=EXCLUDED.node,
                        image=EXCLUDED.image,
                        cpus_requested=EXCLUDED.cpus_requested,
                        memory_mb_requested=EXCLUDED.memory_mb_requested,
                        payload=EXCLUDED.payload,
                        seq=EXCLUDED.seq
                    RETURNING provision_id
                    """,
                    (
                        run_id, task_id,
                        getattr(f, "op", "provision"), getattr(f, "attempt", 1),
                        f.backend, getattr(f, "mode", None),
                        None if warm is None else bool(warm),
                        getattr(f, "runtime", None),
                        getattr(f, "runtime_version", None),
                        getattr(f, "runtime_binary", None),
                        f.outcome, getattr(f, "duration_us", None),
                        getattr(f, "timeout_kind", None),
                        getattr(f, "timeout_s", None),
                        getattr(f, "error_kind", None),
                        getattr(f, "error_text", None),
                        getattr(f, "ready_gate", None),
                        getattr(f, "node", None), getattr(f, "image", None),
                        getattr(f, "cpus_requested", None),
                        getattr(f, "memory_mb_requested", None),
                        json.dumps(payload), getattr(f, "seq", None),
                    ),
                )
                fetched = cur.fetchone()
                provision_id = fetched["provision_id"] if fetched else None
                if provision_id is None:
                    continue
                # Replace this provision's stages wholesale — an upsert would
                # leave a stale stage behind from a previous shape.
                conn.execute(
                    "DELETE FROM environment_provision_stages WHERE provision_id = %s",
                    (provision_id,),
                )
                for ordinal, st in enumerate(getattr(f, "stages", ()) or ()):
                    conn.execute(
                        """
                        INSERT INTO environment_provision_stages (
                            provision_id, ordinal, name, outcome,
                            duration_us, source, resolution_us, attributes
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                        """,
                        (
                            provision_id, ordinal, st.name, st.outcome,
                            getattr(st, "duration_us", None),
                            st.source, st.resolution_us,
                            json.dumps(dict(getattr(st, "attributes", None) or {})),
                        ),
                    )
            self._commit()
            log.debug(
                "Stored %d environment provisions for run %s", len(provisions), run_id
            )
        except self._psycopg.Error as e:
            self._on_write_error("environment provisions", run_id, e)

    @_reads
    def latest_provision_per_node(self, key: str) -> Dict[str, Dict[str, Any]]:
        """``{node: {"run_id", "payload"}}`` — each node's newest provision whose payload
        records *key*. See the SQLite store's twin."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT p.node, p.run_id, p.payload FROM environment_provisions p JOIN ("
                " SELECT node, MAX(provision_id) AS pid FROM environment_provisions"
                " WHERE op = 'provision' AND node IS NOT NULL AND payload LIKE %s"
                " GROUP BY node) l ON l.pid = p.provision_id",
                (f'%"{key}"%',),
            ).fetchall()
        except self._psycopg.Error as e:
            conn.rollback()
            log.debug("latest_provision_per_node unavailable: %s", e)
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            try:
                out[r["node"]] = {"run_id": r["run_id"], "payload": json.loads(r["payload"] or "{}")}
            except (ValueError, TypeError):
                continue
        return out

    @_reads
    def query_provisions(self, run_id: str) -> List[Dict[str, Any]]:
        """Fetch provisioning rows for a run, each with its ``stages`` list.

        Returns [] — not a raised error — when the provisioning tables are
        absent, so a consumer written against them keeps working and falls back
        rather than crashing. ``payload`` and each stage's ``attributes`` come
        back decoded.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM environment_provisions WHERE run_id = %s "
                "ORDER BY COALESCE(seq, provision_id)",
                (run_id,),
            ).fetchall()
        except self._psycopg.Error as e:
            log.debug("query_provisions unavailable for %s: %s", run_id, e)
            conn.rollback()
            return []
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d["payload"]) if d.get("payload") else {}
            except (ValueError, TypeError):
                d["payload"] = {}
            if d.get("warm_start") is not None:
                d["warm_start"] = bool(d["warm_start"])
            d["stages"] = self._query_provision_stages(conn, d["provision_id"])
            out.append(d)
        return out

    @staticmethod
    def _query_provision_stages(conn: Any, provision_id: int) -> List[Dict[str, Any]]:
        try:
            rows = conn.execute(
                "SELECT * FROM environment_provision_stages "
                "WHERE provision_id = %s ORDER BY ordinal",
                (provision_id,),
            ).fetchall()
        except Exception:
            conn.rollback()
            return []
        stages: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["attributes"] = (
                    json.loads(d["attributes"]) if d.get("attributes") else {}
                )
            except (ValueError, TypeError):
                d["attributes"] = {}
            stages.append(d)
        return stages

    def store_analysis_results(
        self, *, run_id: str, results: Sequence[AnalysisResult]
    ) -> None:
        """Persist analyzer verdicts and recommendations.

        Idempotent: upserts on ``(run_id, task_id, analyzer_name)`` so re-running
        analyzers overwrites rather than multiplies verdict rows.
        """
        conn = self._get_connection()
        try:
            for result in results:
                # Extract task_id from span_id if present (assumes span_id == task_id)
                task_id = result.span_id or "unknown"

                conn.execute(
                    """
                    INSERT INTO analyzer_verdicts (run_id, task_id, analyzer_name, verdict, confidence, evidence, recommendations)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(run_id, task_id, analyzer_name) DO UPDATE SET
                        verdict = EXCLUDED.verdict,
                        confidence = EXCLUDED.confidence,
                        evidence = EXCLUDED.evidence,
                        recommendations = EXCLUDED.recommendations
                    """,
                    (
                        run_id,
                        task_id,
                        result.analyzer_name,
                        result.verdict,
                        result.confidence,
                        json.dumps(dict(result.evidence)),
                        json.dumps(list(result.recommendations)),
                    ),
                )
            self._commit()
        except self._psycopg.Error as e:
            self._on_write_error("analysis results", run_id, e)

    def persist_run(
        self,
        *,
        run_id: str,
        metadata: Dict[str, Any],
        task_results: Sequence[Tuple[str, Dict[str, Any]]] = (),
        records: Sequence[MeasurementRecord] = (),
        spans: Sequence[Any] = (),
        verdicts: Sequence[AnalysisResult] = (),
        artifacts: Sequence[Dict[str, Any]] = (),
        provisions: Sequence[Tuple[Optional[str], Any]] = (),
    ) -> None:
        """Atomically flush an entire run in ONE transaction.

        Wraps run metadata + task results + measurements + spans + verdicts +
        artifacts + provisions so a crash mid-flush leaves NOTHING partially
        committed (abort-don't-degrade). Run metadata is stored first so
        task_results' logical_task_key lookup (and the artifacts FK parent) see
        the run row.
        """
        conn = self._get_connection()
        self._in_transaction = True
        try:
            self.store_run_metadata(run_id=run_id, metadata=metadata)
            for task_id, result in task_results:
                self.store_task_result(run_id=run_id, task_id=task_id, result=result)
            if records:
                self.store_measurements(run_id=run_id, records=records)
            if spans:
                self.store_spans(run_id=run_id, spans=spans)
            if verdicts:
                self.store_analysis_results(run_id=run_id, results=verdicts)
            if provisions:
                self.store_provisions(run_id=run_id, provisions=provisions)
            for art in artifacts:
                self.store_artifact(
                    run_id=run_id, kind=art["kind"],
                    name=art["name"], path=Path(art["path"]),
                )
            conn.commit()
        except Exception as e:
            conn.rollback()
            log.warning("persist_run failed for %s (rolled back): %s", run_id, e)
            raise
        finally:
            self._in_transaction = False

    @_reads
    def query_tasks(
        self, run_id: str, workload_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Fetch task results for a run, optionally filtered by workload type."""
        conn = self._get_connection()
        try:
            if workload_type:
                cursor = conn.execute(
                    """
                    SELECT *
                    FROM task_results
                    WHERE run_id = %s AND workload_type = %s
                    ORDER BY task_id
                    """,
                    (run_id, workload_type),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT *
                    FROM task_results
                    WHERE run_id = %s
                    ORDER BY task_id
                    """,
                    (run_id,),
                )

            # SELECT * so reward/status/error (migration 0012) come back when the
            # store has them and an older read-only (unmigrated) store still reads.
            return [{k: v for k, v in dict(row).items() if k not in ("run_id", "logical_task_key")}
                    for row in cursor.fetchall()]
        except self._psycopg.Error as e:
            log.warning("Failed to query tasks for %s: %s", run_id, e)
            conn.rollback()
            return []

    # ── Concurrency-scaling sweeps ────────────────────────────────────

    def store_sweep_metadata(self, *, sweep_id: str, metadata: Dict[str, Any]) -> None:
        """Record sweep-level metadata (one row per concurrency sweep)."""
        conn = self._get_connection()
        known = {
            "created_at", "hardware_sku", "vcpu_basis", "vcpu_basis_kind",
            "numa_policy", "model", "replay_fixture", "benchmark",
        }
        extra = {k: v for k, v in metadata.items() if k not in known}
        try:
            conn.execute(
                """
                INSERT INTO sweeps (sweep_id, created_at, hardware_sku, vcpu_basis,
                    vcpu_basis_kind, numa_policy, model, replay_fixture, benchmark, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(sweep_id) DO UPDATE SET
                    hardware_sku = COALESCE(EXCLUDED.hardware_sku, sweeps.hardware_sku),
                    vcpu_basis = COALESCE(EXCLUDED.vcpu_basis, sweeps.vcpu_basis),
                    vcpu_basis_kind = COALESCE(EXCLUDED.vcpu_basis_kind, sweeps.vcpu_basis_kind),
                    numa_policy = COALESCE(EXCLUDED.numa_policy, sweeps.numa_policy),
                    model = COALESCE(EXCLUDED.model, sweeps.model),
                    replay_fixture = COALESCE(EXCLUDED.replay_fixture, sweeps.replay_fixture),
                    benchmark = COALESCE(EXCLUDED.benchmark, sweeps.benchmark),
                    metadata = EXCLUDED.metadata
                """,
                (
                    sweep_id,
                    metadata.get("created_at", 0),
                    metadata.get("hardware_sku"),
                    metadata.get("vcpu_basis"),
                    metadata.get("vcpu_basis_kind"),
                    metadata.get("numa_policy"),
                    metadata.get("model"),
                    metadata.get("replay_fixture"),
                    metadata.get("benchmark"),
                    json.dumps(extra),
                ),
            )
            conn.commit()
        except self._psycopg.Error as e:
            log.warning("Failed to store sweep metadata for %s: %s", sweep_id, e)
            conn.rollback()

    def store_sweep_point(self, *, sweep_id: str, point: Dict[str, Any]) -> None:
        """Record one density cell's rollup (upsert on (sweep_id, run_id))."""
        conn = self._get_connection()
        known = {
            "run_id", "density", "concurrency", "replicate", "elapsed_s",
            "throughput_per_min", "completed_trials", "p95_trial_latency_s",
            "cpu_avg", "cpu_p95", "cpu_peak", "runqueue_max", "ctx_sw_per_s",
            "mem_avail_mb_min", "iowait_pct_avg",
        }
        extra = {k: v for k, v in point.items() if k not in known}
        try:
            conn.execute(
                """
                INSERT INTO sweep_points (sweep_id, run_id, density, concurrency,
                    replicate, elapsed_s, throughput_per_min, completed_trials,
                    p95_trial_latency_s, cpu_avg, cpu_p95, cpu_peak, runqueue_max,
                    ctx_sw_per_s, mem_avail_mb_min, iowait_pct_avg, metadata)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(sweep_id, run_id) DO UPDATE SET
                    density=EXCLUDED.density, concurrency=EXCLUDED.concurrency,
                    replicate=EXCLUDED.replicate, elapsed_s=EXCLUDED.elapsed_s,
                    throughput_per_min=EXCLUDED.throughput_per_min,
                    completed_trials=EXCLUDED.completed_trials,
                    p95_trial_latency_s=EXCLUDED.p95_trial_latency_s,
                    cpu_avg=EXCLUDED.cpu_avg, cpu_p95=EXCLUDED.cpu_p95,
                    cpu_peak=EXCLUDED.cpu_peak, runqueue_max=EXCLUDED.runqueue_max,
                    ctx_sw_per_s=EXCLUDED.ctx_sw_per_s,
                    mem_avail_mb_min=EXCLUDED.mem_avail_mb_min,
                    iowait_pct_avg=EXCLUDED.iowait_pct_avg, metadata=EXCLUDED.metadata
                """,
                (
                    sweep_id, point.get("run_id"), point.get("density"),
                    point.get("concurrency"), point.get("replicate"),
                    point.get("elapsed_s"), point.get("throughput_per_min"),
                    point.get("completed_trials"), point.get("p95_trial_latency_s"),
                    point.get("cpu_avg"), point.get("cpu_p95"), point.get("cpu_peak"),
                    point.get("runqueue_max"), point.get("ctx_sw_per_s"),
                    point.get("mem_avail_mb_min"), point.get("iowait_pct_avg"),
                    json.dumps(extra),
                ),
            )
            conn.commit()
        except self._psycopg.Error as e:
            log.warning("Failed to store sweep point for %s: %s", sweep_id, e)
            conn.rollback()

    @_reads
    def query_sweeps(self) -> List[Dict[str, Any]]:
        """List all sweeps (most recent first)."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM sweeps ORDER BY created_at DESC"
            ).fetchall()
        except self._psycopg.Error as e:
            log.warning("query_sweeps failed: %s", e)
            conn.rollback()
            return []
        out = []
        for r in rows:
            d = dict(r)
            if d.get("metadata"):
                try:
                    d["metadata"] = json.loads(d["metadata"])
                except (ValueError, TypeError):
                    pass
            out.append(d)
        return out

    @_reads
    def query_sweep_points(self, sweep_id: str) -> List[Dict[str, Any]]:
        """Fetch all density-cell rollups for a sweep, ordered by density."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM sweep_points WHERE sweep_id = %s ORDER BY density, replicate",
                (sweep_id,),
            ).fetchall()
        except self._psycopg.Error as e:
            log.warning("query_sweep_points failed for %s: %s", sweep_id, e)
            conn.rollback()
            return []
        out = []
        for r in rows:
            d = dict(r)
            if d.get("metadata"):
                try:
                    d["metadata"] = json.loads(d["metadata"])
                except (ValueError, TypeError):
                    pass
            out.append(d)
        return out

    # ── Multi-node sweep groups (migration 0010) ───────────────────────

    def store_sweep_group(
        self, *, group_id: str, label: str, scenario: str,
        created_at: int, spec: Dict[str, Any],
    ) -> None:
        """Upsert a multi-node experiment group row. Idempotent — safe to call
        from every node. Fail-loud: a write failure raises :class:`StoreError`
        rather than leaving the experiment unrecorded."""
        conn = self._get_connection()
        try:
            conn.execute(
                """
                INSERT INTO sweep_groups (group_id, label, scenario, created_at,
                                          spec_json, metadata)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT(group_id) DO UPDATE SET
                    label = COALESCE(EXCLUDED.label, sweep_groups.label),
                    scenario = COALESCE(EXCLUDED.scenario, sweep_groups.scenario),
                    spec_json = COALESCE(EXCLUDED.spec_json, sweep_groups.spec_json)
                """,
                (
                    group_id, label, scenario, created_at,
                    json.dumps(spec), json.dumps({}),
                ),
            )
            conn.commit()
        except self._psycopg.Error as e:
            conn.rollback()
            raise StoreError(f"store_sweep_group failed for {group_id}: {e}") from e

    def store_sweep_group_node(
        self, *, group_id: str, row: Dict[str, Any], sweep_id: Optional[str] = None,
    ) -> None:
        """Record one node's provenance in a group, and link its sweep.

        ``row`` is a :meth:`NodeIdentity.to_row` dict. Fail-loud: provenance is
        what makes the cross-node comparison defensible, so a write failure
        raises :class:`StoreError` rather than leaving a node unattributed.
        """
        conn = self._get_connection()
        try:
            conn.execute(
                """
                INSERT INTO sweep_group_nodes (
                    group_id, host_id, sweep_id, platform_json, cpu_model,
                    physical_cores, logical_cpus, numa_nodes, mem_total_mb,
                    kernel, microcode, governor, thp, captured_at, metadata)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(group_id, host_id) DO UPDATE SET
                    sweep_id = COALESCE(EXCLUDED.sweep_id, sweep_group_nodes.sweep_id),
                    platform_json = EXCLUDED.platform_json,
                    cpu_model = EXCLUDED.cpu_model,
                    physical_cores = EXCLUDED.physical_cores,
                    logical_cpus = EXCLUDED.logical_cpus,
                    numa_nodes = EXCLUDED.numa_nodes,
                    mem_total_mb = EXCLUDED.mem_total_mb,
                    kernel = EXCLUDED.kernel,
                    microcode = EXCLUDED.microcode,
                    governor = EXCLUDED.governor,
                    thp = EXCLUDED.thp,
                    captured_at = EXCLUDED.captured_at,
                    metadata = EXCLUDED.metadata
                """,
                (
                    group_id, row["host_id"], sweep_id, row["platform_json"],
                    row["cpu_model"], row["physical_cores"], row["logical_cpus"],
                    row["numa_nodes"], row["mem_total_mb"], row["kernel"],
                    row["microcode"], row["governor"], row["thp"],
                    row["captured_at"], row["metadata"],
                ),
            )
            if sweep_id:
                conn.execute(
                    "UPDATE sweeps SET sweep_group_id = %s, host_id = %s WHERE sweep_id = %s",
                    (group_id, row["host_id"], sweep_id),
                )
            conn.commit()
        except self._psycopg.Error as e:
            conn.rollback()
            raise StoreError(
                f"store_sweep_group_node failed for {group_id}/{row['host_id']}: {e}"
            ) from e

    @_reads
    def query_sweep_group_nodes(self, group_id: str) -> List[Dict[str, Any]]:
        """All node rows for a group, ordered by hostname. [] on error."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM sweep_group_nodes WHERE group_id = %s ORDER BY host_id",
                (group_id,),
            ).fetchall()
        except self._psycopg.Error as e:
            log.warning("query_sweep_group_nodes failed for %s: %s", group_id, e)
            conn.rollback()
            return []
        return [dict(r) for r in rows]

    @_reads
    def query_sweep_groups(self, group_id: str) -> List[Dict[str, Any]]:
        """All sweeps belonging to a group, with their host attribution, ordered
        by host then creation. ``metadata`` is decoded from JSON. [] on error."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM sweeps WHERE sweep_group_id = %s ORDER BY host_id, created_at",
                (group_id,),
            ).fetchall()
        except self._psycopg.Error as e:
            log.warning("query_sweep_groups failed for %s: %s", group_id, e)
            conn.rollback()
            return []
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d.get("metadata"):
                try:
                    d["metadata"] = json.loads(d["metadata"])
                except (ValueError, TypeError):
                    pass
            out.append(d)
        return out

    #: Tables ``count_rows`` will count — an allow-list, because the table name is
    #: interpolated into the SQL and must never come from an untrusted caller.
    _COUNTABLE_TABLES = frozenset({
        "runs", "task_results", "measurements",
        "environment_provisions", "environment_provision_stages",
    })

    @_reads
    def count_rows(self, table: str) -> Optional[int]:
        """Row count for one allow-listed table, or None if it can't be read.

        Used by the launcher's pre/post census to prove a launch wrote across the
        whole measurement substrate. None (not 0) on an unknown table or error, so
        "couldn't read" is never displayed as "zero rows".
        """
        if table not in self._COUNTABLE_TABLES:
            return None
        conn = self._get_connection()
        try:
            # allowlisted above, so the identifier is one of ours
            row = conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()  # nosec B608
            return row["n"] if row else None
        except self._psycopg.Error as e:
            log.warning("count_rows failed for %s: %s", table, e)
            conn.rollback()
            return None

    @_reads
    def query_verdicts(
        self, run_id: str, analyzer_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Fetch analyzer verdicts for a run, optionally filtered by analyzer.

        ``evidence`` is decoded from JSON; ``recommendations`` decoded to a list
        (or [] when NULL).
        """
        conn = self._get_connection()
        try:
            if analyzer_name:
                cursor = conn.execute(
                    """
                    SELECT verdict_id, task_id, analyzer_name, verdict, confidence, evidence, recommendations
                    FROM analyzer_verdicts
                    WHERE run_id = %s AND analyzer_name = %s
                    ORDER BY verdict_id
                    """,
                    (run_id, analyzer_name),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT verdict_id, task_id, analyzer_name, verdict, confidence, evidence, recommendations
                    FROM analyzer_verdicts
                    WHERE run_id = %s
                    ORDER BY verdict_id
                    """,
                    (run_id,),
                )

            results = []
            for row in cursor.fetchall():
                row_dict = dict(row)
                # Parse JSON fields
                row_dict["evidence"] = json.loads(row_dict["evidence"])
                row_dict["recommendations"] = (
                    json.loads(row_dict["recommendations"])
                    if row_dict["recommendations"]
                    else []
                )
                results.append(row_dict)
            return results
        except self._psycopg.Error as e:
            log.warning("Failed to query verdicts for %s: %s", run_id, e)
            conn.rollback()
            return []
