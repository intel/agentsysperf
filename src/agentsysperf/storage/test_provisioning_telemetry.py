#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Migration 0013 — the provisioning-telemetry store seam.

These tests defend the four properties the schema exists to guarantee, each of
which was a real defect in the design's first draft:

1. ``duration_us`` survives as NULL. The failed and timed-out provisions are the
   rows this table exists for, and the original instruction would have written 0
   into every one of them — reading as a free provision.
2. An unobservable stage has no row, so it can never be averaged in as "instant".
3. The natural key deduplicates run-level rows (``task_id IS NULL``). SQLite
   treats NULLs as distinct in a unique index, so the obvious inline
   ``UNIQUE(run_id, task_id, op, attempt)`` silently appends duplicates instead
   of upserting.
4. ``payload`` is allow-listed, so a live router bearer token cannot reach a
   table ``agentsysperf export`` publishes.

Run: pytest src/agentsysperf/storage/test_provisioning_telemetry.py -q
"""
from __future__ import annotations

from agentsysperf.benchmarks.environments.base import ProvisionFacts, ProvisionStage
from agentsysperf.storage.sqlite_store import SQLiteResultStore


def _store(store_factory):
    s = store_factory()
    s.store_run_metadata(run_id="r", metadata={"start_time": 1})
    return s


def test_migration_applies_and_bumps_user_version(tmp_path):
    s = SQLiteResultStore(tmp_path)
    version = s._get_connection().execute("PRAGMA user_version").fetchone()[0]
    assert version >= 13, "migration 0013 did not apply to a fresh store"
    assert s.has_provisioning_tables()


def test_fresh_store_has_provisioning_tables(store_factory):
    # The single Postgres baseline (schema_pg.sql) ships the provisioning tables;
    # there is no numbered-migration/user_version machinery to check.
    s = store_factory()
    assert s.has_provisioning_tables()


def test_ok_provision_roundtrips_with_stages(store_factory):
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t1",
        ProvisionFacts(
            backend="k8s_sandbox", outcome="ok", mode="pool", warm_start=True,
            runtime="containerd", runtime_version="1.7.24", duration_us=84_000,
            ready_gate="sandbox_ready_condition", node="worker1",
            cpus_requested=1.0, memory_mb_requested=1024,
            stages=(
                ProvisionStage(name="claim", outcome="ok", source="driver_clock",
                               resolution_us=1, duration_us=84_000),
            ),
            payload={"namespace": "agent-sandboxes", "warmpool": "python-pool"},
        ),
    )])
    rows = s.query_provisions("r")
    assert len(rows) == 1
    row = rows[0]
    assert row["task_id"] == "t1"
    assert row["mode"] == "pool"
    assert row["warm_start"] is True
    assert row["duration_us"] == 84_000
    assert row["node"] == "worker1"
    assert row["payload"]["warmpool"] == "python-pool"
    assert [st["name"] for st in row["stages"]] == ["claim"]
    assert row["stages"][0]["resolution_us"] == 1


def test_deadline_with_uncaptured_clock_stores_null_not_zero(store_factory):
    """The regression this table exists to prevent.

    A provision that expired without its wall clock being captured must store
    NULL. A 0 would be indistinguishable from an instantaneous provision, and it
    is the timed-out rows a reader most needs to trust.
    """
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t2",
        ProvisionFacts(
            backend="k8s_sandbox", outcome="deadline", mode="image",
            warm_start=False, timeout_kind="image_ready", timeout_s=300.0,
            error_kind="TimeoutError", duration_us=None,
        ),
    )])
    raw = s._get_connection().execute(
        "SELECT duration_us, outcome, timeout_kind FROM environment_provisions"
    ).fetchone()
    assert raw["duration_us"] is None, "an uncaptured duration was coerced to a number"
    assert (raw["outcome"], raw["timeout_kind"]) == ("deadline", "image_ready")


def test_unobservable_stage_has_no_row(store_factory):
    """No stages reported -> no stage rows. Not a row with duration 0."""
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t3", ProvisionFacts(backend="harbor", outcome="ok", mode="prebuilt",
                             warm_start=False, duration_us=180_000),
    )])
    assert s.query_provisions("r")[0]["stages"] == []
    assert s._get_connection().execute(
        "SELECT count(*) AS n FROM environment_provision_stages"
    ).fetchone()["n"] == 0


def test_reflush_updates_rather_than_duplicates_including_null_task_id(store_factory):
    s = _store(store_factory)
    for node in ("worker1", "worker2"):
        s.store_provisions(run_id="r", provisions=[
            ("t1", ProvisionFacts(backend="k8s_sandbox", outcome="ok", node=node)),
            (None, ProvisionFacts(backend="k8s_sandbox", outcome="ok", node=node)),
        ])
    rows = s.query_provisions("r")
    assert len(rows) == 2, f"re-flush duplicated rows: {[r['task_id'] for r in rows]}"
    assert {r["node"] for r in rows} == {"worker2"}


def test_retry_is_a_new_attempt_not_an_overwrite(store_factory):
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[
        ("t1", ProvisionFacts(backend="k8s_sandbox", outcome="deadline", attempt=1,
                              timeout_kind="image_ready", timeout_s=300.0)),
        ("t1", ProvisionFacts(backend="k8s_sandbox", outcome="ok", attempt=2,
                              duration_us=12_000)),
    ])
    rows = s.query_provisions("r")
    assert [(r["attempt"], r["outcome"]) for r in rows] == [(1, "deadline"), (2, "ok")]


def test_stages_are_replaced_not_merged(store_factory):
    """A stale stage from a previous shape is worse than none — a reader cannot
    tell a leftover from an observation."""
    s = _store(store_factory)
    common = dict(backend="k8s_sandbox", outcome="ok", duration_us=1_000)
    s.store_provisions(run_id="r", provisions=[("t1", ProvisionFacts(
        stages=(ProvisionStage(name="cr_create", outcome="ok",
                               source="driver_clock", resolution_us=1),), **common))])
    s.store_provisions(run_id="r", provisions=[("t1", ProvisionFacts(
        stages=(ProvisionStage(name="claim", outcome="ok",
                               source="driver_clock", resolution_us=1),), **common))])
    assert [st["name"] for st in s.query_provisions("r")[0]["stages"]] == ["claim"]


def test_payload_is_allow_listed(store_factory):
    """A router bearer token must not reach a table `agentsysperf export` ships."""
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t1",
        ProvisionFacts(backend="k8s_sandbox", outcome="ok", payload={
            "namespace": "agent-sandboxes",
            "router_token": "SECRET-BEARER-TOKEN",
            "router_url": "http://192.0.2.1:80",
        }),
    )])
    payload = s.query_provisions("r")[0]["payload"]
    assert payload == {"namespace": "agent-sandboxes"}
    blob = s._get_connection().execute(
        "SELECT payload FROM environment_provisions"
    ).fetchone()["payload"]
    assert "SECRET-BEARER-TOKEN" not in blob


def test_persist_run_flushes_provisions_in_the_same_transaction(store_factory):
    s = store_factory()
    s.persist_run(
        run_id="r",
        metadata={"start_time": 1, "benchmark_id": "terminal-bench"},
        task_results=[("t1", {"passed": True, "duration_s": 2.0})],
        provisions=[("t1", ProvisionFacts(backend="k8s_sandbox", outcome="ok",
                                          mode="pool", duration_us=84_000))],
    )
    assert len(s.query_provisions("r")) == 1


def test_query_provisions_is_empty_not_fatal_without_the_tables(store_factory):
    """A consumer written against 0013 must still read the pre-0013 runs."""
    s = _store(store_factory)
    conn = s._get_connection()
    conn.execute("DROP TABLE environment_provision_stages")
    conn.execute("DROP TABLE environment_provisions")
    # PostgreSQL DDL is transactional: commit the drops so the store's own
    # error-path rollback (query_provisions rolls back when the table is gone)
    # can't resurrect them. Under the former backend DDL auto-committed.
    conn.commit()
    assert s.query_provisions("r") == []
    assert s.has_provisioning_tables() is False


def test_outcome_and_source_vocabularies_are_enforced(store_factory):
    """The CHECK constraints are the contract; a typo'd outcome must not land."""
    s = _store(store_factory)
    conn = s._get_connection()
    if s.name == "sqlite":
        import sqlite3
        integrity_error, ph = sqlite3.IntegrityError, "?"
    else:
        import psycopg
        integrity_error, ph = psycopg.errors.IntegrityError, "%s"

    for bad in ("success", "timeout", "OK"):
        try:
            conn.execute(
                "INSERT INTO environment_provisions (run_id, backend, outcome, payload) "
                f"VALUES ('r', 'k8s_sandbox', {ph}, '{{}}')", (bad,),
            )
        except integrity_error:
            # A failed statement aborts the current transaction; reset it before
            # the next INSERT so the loop keeps probing.
            conn.rollback()
            continue
        raise AssertionError(f"outcome {bad!r} was accepted")


def test_the_thread_count_a_task_ran_with_is_kept(store_factory):
    # The sandbox records thread_env so two runs' task CPU can be compared; the
    # payload allow-list dropped it, and 200 provisions at N=64 read None while every
    # task pod ran with OMP_NUM_THREADS=1.
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t1",
        ProvisionFacts(backend="k8s_sandbox", outcome="ok", mode="image", node="worker1",
                       payload={"namespace": "agent-sandbox-system", "thread_env": 1,
                                "a_secret_nobody_listed": "x"}),
    )])
    payload = s.query_provisions("r")[0]["payload"]
    assert payload["thread_env"] == 1
    assert "a_secret_nobody_listed" not in payload   # still an allow-list


def test_the_runtime_packages_a_pod_served_with_are_kept(store_factory):
    # Read by the runtime-ready probe; an allow-list drops what it does not name.
    deps = {"fastapi": "0.166.0", "opentelemetry-api": "1.45.3"}
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t1",
        ProvisionFacts(backend="k8s_sandbox", outcome="ok", mode="image", node="n1",
                       payload={"namespace": "agent-sandbox-system", "runtime_deps": deps}),
    )])
    assert s.query_provisions("r")[0]["payload"]["runtime_deps"] == deps


def test_the_network_a_task_pod_was_given_is_kept(store_factory):
    # The sandbox records both, and the docs say so; the allow-lists dropped them.
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t1",
        ProvisionFacts(backend="k8s_sandbox", outcome="ok", mode="image", node="n1",
                       payload={"namespace": "agent-sandbox-system",
                                "proxy_env": ["HTTPS_PROXY", "NO_PROXY"],
                                "nameservers": ["192.0.2.53"]}),
    )])
    payload = s.query_provisions("r")[0]["payload"]
    assert payload["proxy_env"] == ["HTTPS_PROXY", "NO_PROXY"]
    assert payload["nameservers"] == ["192.0.2.53"]


def test_how_runtime_ready_was_observed_is_kept(store_factory):
    # held or poll: one boot reads about a second apart between them, so a row has
    # to say which (rc4's rows carry no key and polled).
    s = _store(store_factory)
    s.store_provisions(run_id="r", provisions=[(
        "t1",
        ProvisionFacts(backend="k8s_sandbox", outcome="ok", mode="image", node="n1",
                       payload={"namespace": "agent-sandbox-system",
                                "runtime_probe": "held", "attempts": 1}),
    )])
    payload = s.query_provisions("r")[0]["payload"]
    assert (payload["runtime_probe"], payload["attempts"]) == ("held", 1)


def test_both_stores_keep_the_same_provision_payload_keys():
    from agentsysperf.storage import postgres_store, sqlite_store

    assert sqlite_store._PROVISION_PAYLOAD_KEYS == postgres_store._PROVISION_PAYLOAD_KEYS
