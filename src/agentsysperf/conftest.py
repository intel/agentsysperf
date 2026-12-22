#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Shared pytest fixtures for the AgentSysPerf suite: the ``store`` fixtures, and a
node-layer lease and temp directories private to the session (``_private_node_lease``
and ``_private_temp_dirs``, below).

Tests that need a result store take ``store`` (or ``store_factory`` /
``module_store_factory``) from here instead of constructing one, so the same
tests run against either backend:

* **SQLite (default).** Each store is a fresh file under the test's tmp dir.
  Needs nothing installed, so a plain ``pytest`` exercises every store test.
* **PostgreSQL**, when ``$AGENTSYSPERF_TEST_DSN`` is set (e.g.
  ``postgresql:///agentsysperf_test``). Isolation is schema-per-store, below. If
  psycopg is missing or the server does not answer, the store tests *skip*
  rather than error, and the reason says which.

Isolation strategy (PostgreSQL) — schema-per-test
-------------------------------------------------
Every store gets a fresh, uniquely-named PostgreSQL *schema*. The store's DSN
pins ``search_path`` to that schema (libpq ``options=-csearch_path=<schema>``),
so:

* the store's own ``_ensure_schema`` finds no ``schema_migrations`` in the fresh
  schema and applies ``schema_pg.sql`` into it on first connect, and
* every table the test writes lives inside that schema.

Teardown drops the schema ``CASCADE``. This keeps tests independent (safe even
under ``pytest-xdist``) without needing a separate database per worker or any
between-test ``TRUNCATE`` bookkeeping.
"""
from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import pytest

from agentsysperf.measurements._node_lease import LOCK_PATH_ENV
from agentsysperf.storage import open_store

# The suite asserts on the CLI's help and error text. Typer forces Rich into terminal
# mode when GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS is set, and the text then carries
# bold escape codes (NO_COLOR drops colour, not bold) that split the words the tests look
# for: every such test failed on GitHub Actions runners. Typer reads this switch when
# typer.rich_utils is first imported, which is after this module; a caller that sets it
# keeps its own value.
os.environ.setdefault("_TYPER_FORCE_DISABLE_TERMINAL", "1")


@pytest.fixture(scope="session", autouse=True)
def _private_node_lease(tmp_path_factory):
    """Point the node-layer lease at a file only this pytest session uses.

    The lease is node-global by default (``/tmp/agentsysperf-node-layers.lock``),
    so any other agentsysperf process on the host, a benchmark or a second
    pytest, would make this suite's node-scoped layers stand down, and results
    would depend on what else runs on the box.

    Session scope, not per test: ``test_run_integration.synthetic_run`` is a
    module-scoped fixture that runs a real benchmark, and pytest sets it up
    before any function-scoped fixture, so a per-test path would not reach the
    run whose L3 verdict needs the node layers most. A test that needs its own
    path still sets ``LOCK_PATH_ENV`` with ``monkeypatch``.
    """
    lock = tmp_path_factory.mktemp("node-lease") / "node-layers.lock"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(LOCK_PATH_ENV, str(lock))
        yield


@pytest.fixture(scope="session", autouse=True)
def _private_temp_dirs(tmp_path_factory):
    """Keep the suite's temp directories, default store and DuckDB's extensions inside
    pytest's basetemp.

    Without this a run left mkdtemp() directories in the shared ``$TMPDIR`` (Harbor's
    ``tb_t_*``, ``tbench_*``, ``agentsysperf_perfspect_*``), wrote about 30 fixed-name
    run directories (``a``, ``r2``, ``cancel-1`` ...) into
    ``$TMPDIR/agentsysperf_scratch``, where concurrent runs on one host rewrote each
    other's, had DuckDB install its sqlite and postgres extensions (~110 MB) into
    ``~/.duckdb``, and, with ``AGENTSYSPERF_HOME`` unset, stored a run in the developer's
    own ``~/.agentsysperf/results.db``.

    * ``tempfile.tempdir`` and ``$TMPDIR`` (for subprocesses) point at a session dir.
    * ``AGENTSYSPERF_HOME`` (the default store and artifacts root) points at another,
      and a store DSN exported in the developer's shell is dropped, so a test that names
      no store writes neither into the real one nor into a shared PostgreSQL. A test
      that needs a store takes the ``store`` fixture (``AGENTSYSPERF_TEST_DSN`` for
      PostgreSQL).
    * Modules already imported when this runs (test modules import them at collection)
      captured ``gettempdir()`` in a module-level ``_TMP`` for their scratch and output
      defaults (``runner``, ``run_driver``, ...); each such ``_TMP`` is repointed too.
    * Every DuckDB connection the package opens goes through
      ``duckdb_analytics._connect``, which gets its own ``extension_directory``. The
      extensions are therefore fetched once per session, and the DuckDB tests skip when
      they cannot be (no egress), as they always have.
    """
    import sys
    import tempfile

    from agentsysperf.storage import duckdb_analytics

    shared = tempfile.gettempdir()
    temp = str(tmp_path_factory.mktemp("tmp"))
    extensions = str(tmp_path_factory.mktemp("duckdb-extensions"))
    connect = duckdb_analytics._connect

    def _connect():
        con = connect()
        con.execute("SET extension_directory = ?;", [extensions])
        return con

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tempfile, "tempdir", temp)
        mp.setenv("TMPDIR", temp)
        mp.setenv("AGENTSYSPERF_HOME", str(tmp_path_factory.mktemp("agentsysperf-home")))
        mp.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
        mp.delenv("AGENTSYSPERF_STORE_URL", raising=False)
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] == "agentsysperf" and getattr(module, "_TMP", None) == shared:
                mp.setattr(module, "_TMP", temp)
        mp.setattr(duckdb_analytics, "_connect", _connect)
        yield


def _base_dsn() -> str:
    """Base DSN of the PostgreSQL test server; empty means test on SQLite."""
    return os.environ.get("AGENTSYSPERF_TEST_DSN", "")


def _scoped_dsn(base: str, schema: str) -> str:
    """Return ``base`` with a libpq ``options`` param pinning ``search_path``.

    The param is appended to the DSN string verbatim (rather than round-tripping
    through urlparse/urlunparse, which drops the ``//`` of a hostless
    ``postgresql:///db`` DSN). Pinning to *only* the test schema (not ``public``)
    is what makes the store's ``to_regclass('schema_migrations')`` sentinel come
    back empty for a fresh schema, so ``schema_pg.sql`` is applied into it.
    """
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}options={quote(f'-csearch_path={schema}')}"


@pytest.fixture(scope="session")
def _pg_admin():
    """One autocommit admin connection for CREATE/DROP SCHEMA; ``None`` on SQLite.

    With ``$AGENTSYSPERF_TEST_DSN`` set, skips the store-backed suite (rather
    than erroring) when psycopg is absent or no server answers.
    """
    if not _base_dsn():
        yield None
        return
    try:
        import psycopg
    except ImportError:
        pytest.skip(
            "requires psycopg v3 (pip install 'psycopg[binary]') and a "
            "PostgreSQL test server: set AGENTSYSPERF_TEST_DSN"
        )
    try:
        conn = psycopg.connect(_base_dsn(), autocommit=True)
    except psycopg.Error as exc:  # unreachable server, bad DSN, auth, ...
        pytest.skip(
            f"requires a PostgreSQL test server: set AGENTSYSPERF_TEST_DSN ({exc})"
        )
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _sqlite_store_factory(root: Path):
    """Yield a callable that creates independent SQLite stores under ``root``.

    ``read_only=True`` returns a viewer store over an already-migrated file: a
    read-only open neither creates nor migrates, the same as for Postgres.
    """
    created = []

    def _make(*, read_only: bool = False):
        path = str(root / f"store-{uuid.uuid4().hex}.db")
        if read_only:
            open_store(path).close()
        store = open_store(path, read_only=read_only)
        created.append(store)
        return store

    try:
        yield _make
    finally:
        for store in created:
            try:
                store.close()
            except Exception:  # pragma: no cover - best-effort teardown  # nosec B110
                pass


@contextmanager
def _store_factory(admin):
    """Yield a callable that creates independent, schema-isolated stores.

    ``read_only=True`` returns a viewer store: the baseline schema is applied
    first via a throwaway writable store (a read-only session runs no DDL), then
    the read-only store is opened against the now-populated schema. Every store
    and its schema are dropped when the context exits.
    """
    created = []  # list[(schema, store)]

    def _make(*, read_only: bool = False):
        schema = f"asp_test_{uuid.uuid4().hex}"
        admin.execute(f'CREATE SCHEMA "{schema}"')
        dsn = _scoped_dsn(_base_dsn(), schema)
        if read_only:
            # Apply schema_pg.sql into the schema before opening it read-only.
            open_store(dsn).close()
        store = open_store(dsn, read_only=read_only)
        created.append((schema, store))
        return store

    try:
        yield _make
    finally:
        for schema, store in created:
            try:
                store.close()
            except Exception:  # pragma: no cover - best-effort teardown  # nosec B110
                pass
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


@pytest.fixture
def store_factory(_pg_admin, tmp_path):
    """Per-test factory of independent stores, on the backend chosen above.

    Call it once per store a test needs (most tests need one — see the ``store``
    fixture). Every store is its own file or schema, all torn down at test end.
    """
    if _pg_admin is None:
        with _sqlite_store_factory(tmp_path) as make:
            yield make
        return
    with _store_factory(_pg_admin) as make:
        yield make


@pytest.fixture(scope="module")
def module_store_factory(_pg_admin, tmp_path_factory):
    """Module-scoped variant of :func:`store_factory`.

    For a fixture that builds one expensive run to share across a module's tests
    (a function-scoped fixture cannot be used from a module-scoped one).
    """
    if _pg_admin is None:
        with _sqlite_store_factory(tmp_path_factory.mktemp("stores")) as make:
            yield make
        return
    with _store_factory(_pg_admin) as make:
        yield make


@pytest.fixture
def store(store_factory):
    """A fresh, isolated result store for one test — SQLite unless
    ``$AGENTSYSPERF_TEST_DSN`` names a Postgres server. See the module docstring.
    """
    return store_factory()


@pytest.fixture
def no_cluster(tmp_path, monkeypatch):
    """No Kubernetes cluster for a dashboard render.

    ``multinode_demo.py`` discovers nodes with ``kubectl get nodes`` and then the
    Kubernetes API, so an AppTest render on a developer machine queried whatever cluster
    the kubeconfig named (15 s timeout) and wrote ``~/.kube/cache``. Here ``kubectl`` on
    PATH fails without contacting anything and the client finds no kubeconfig, so the
    page falls back to the local host.
    """
    bin_dir = tmp_path / "no-cluster-bin"
    bin_dir.mkdir()
    kubectl = bin_dir / "kubectl"
    kubectl.write_text("#!/bin/sh\necho 'kubectl: no cluster in tests' >&2\nexit 1\n")
    kubectl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "no-kubeconfig"))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    return bin_dir
