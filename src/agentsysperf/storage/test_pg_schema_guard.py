#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The Postgres store refuses a schema it did not create, instead of stamping it.

No server needed: a stub connection answers the three catalogue queries
``_schema_problem`` makes.
"""
from __future__ import annotations

import logging

import pytest

from agentsysperf.storage.errors import StoreError
from agentsysperf.storage.postgres_store import PG_BASELINE_VERSION, PostgresResultStore

# The stub replaces the connection, not the driver: PostgresResultStore still imports
# psycopg, which only the `postgres` extra installs.
pytest.importorskip("psycopg")


class _Row(dict):
    pass


class _Conn:
    closed = False

    def __init__(self, *, sentinel, runs, version=None):
        self.answers = {"schema_migrations') AS reg": _Row(reg="schema_migrations" if sentinel else None),
                        "runs') AS reg": _Row(reg="runs" if runs else None),
                        "max(version)": _Row(v=version)}
        self.executed = []
        self.commits = self.rollbacks = 0

    def execute(self, sql):
        self.executed.append(sql)
        for key, row in self.answers.items():
            if key in sql:
                return type("Cur", (), {"fetchone": staticmethod(lambda row=row: row)})()
        return type("Cur", (), {"fetchone": staticmethod(lambda: None)})()

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _store(conn):
    import psycopg

    store = object.__new__(PostgresResultStore)
    store._dsn = "postgresql://u:secret@db.example:5432/aspdb"
    store._conn = conn
    store._psycopg = psycopg
    store.read_only = False
    store._in_transaction = False
    return store


def test_an_empty_database_gets_the_baseline():
    conn = _Conn(sentinel=False, runs=False)
    _store(conn)._ensure_schema()
    assert conn.commits == 1
    assert any("CREATE TABLE IF NOT EXISTS runs" in sql for sql in conn.executed)


def test_tables_without_the_sentinel_are_refused_not_stamped():
    conn = _Conn(sentinel=False, runs=True)
    with pytest.raises(StoreError, match="no schema_migrations") as e:
        _store(conn)._ensure_schema()
    assert conn.commits == 0
    assert not any("CREATE TABLE" in sql for sql in conn.executed)
    assert "secret" not in str(e.value)


@pytest.mark.parametrize("version, remedy", [
    (PG_BASELINE_VERSION - 1, "no migration runner"),
    (PG_BASELINE_VERSION + 1, "upgrade agentsysperf"),
])
def test_another_schema_version_is_refused(version, remedy):
    with pytest.raises(StoreError, match=remedy):
        _store(_Conn(sentinel=True, runs=True, version=version))._ensure_schema()


def test_the_baseline_version_opens():
    conn = _Conn(sentinel=True, runs=True, version=PG_BASELINE_VERSION)
    _store(conn)._ensure_schema()
    assert conn.commits == 0


def test_a_read_only_viewer_warns_instead_of_refusing(caplog):
    store = _store(_Conn(sentinel=True, runs=True, version=PG_BASELINE_VERSION - 1))
    with caplog.at_level(logging.WARNING, logger="agentsysperf.storage.postgres_store"):
        store._warn_on_schema_mismatch()
    assert "no migration runner" in caplog.text
