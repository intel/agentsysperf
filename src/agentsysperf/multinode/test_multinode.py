#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for the multi-node sweep base layer (migration 0010 + aggregation).

Covers the three things that were genuinely missing before this package: run
identity (which sweeps form one experiment), node provenance (are the nodes
comparable), and cross-node aggregation (per-node knees side by side).

Run: pytest src/agentsysperf/multinode/test_multinode.py -q
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.multinode import (
    NodeIdentity,
    SweepGroup,
    aggregate_group,
    capture_node_identity,
    compare_nodes,
    register_group,
    register_node,
)
from agentsysperf.multinode.group import compare_figure_payload, query_group_nodes
from agentsysperf.storage.sqlite_store import SQLiteResultStore

DENSITIES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def _identity(host, *, phys=96, logical=192, numa=3, governor="performance",
              cpu="Xeon test-sku", kernel="6.19.11"):
    return NodeIdentity(
        host_id=host, captured_at=1_700_000_000, cpu_model=cpu,
        physical_cores=phys, logical_cpus=logical, numa_nodes=numa,
        mem_total_mb=773768, kernel=kernel, microcode="0x110003c1",
        governor=governor, thp="madvise",
    )


def _write_sweep(store, group_id, ident, *, knee, runqueue_tracks_concurrency=True):
    """Write one node's ladder with a knee planted at ``knee`` density."""
    sweep_id = f"{group_id}--{ident.host_id}"
    store.store_sweep_metadata(sweep_id=sweep_id, metadata={
        "created_at": 1_700_000_000, "hardware_sku": ident.cpu_model,
        "vcpu_basis": ident.physical_cores, "vcpu_basis_kind": "physical_cores",
        "numa_policy": "unpinned", "benchmark": "tb2",
    })
    peak = ident.physical_cores * 4.0
    for d in DENSITIES:
        conc = round(d * ident.physical_cores)
        thr = peak * (d / knee) if d <= knee else peak * (1.0 - 0.2 * (d - knee) / knee)
        store.store_sweep_point(sweep_id=sweep_id, point={
            "run_id": f"{sweep_id}-d{d}", "density": d, "concurrency": conc,
            "replicate": 0, "elapsed_s": 60.0, "throughput_per_min": thr,
            "completed_trials": int(thr),
            "p95_trial_latency_s": 1.0 + max(0.0, d - knee) * 3.0,
            "cpu_avg": min(99.0, d * 55.0), "cpu_p95": min(99.5, d * 60.0),
            "cpu_peak": min(100.0, d * 65.0),
            "runqueue_max": float(conc) if runqueue_tracks_concurrency else 8.0,
            "ctx_sw_per_s": 20000.0 * d, "mem_avail_mb_min": 400000.0,
            "iowait_pct_avg": 0.4,
        })
    register_node(store, group_id=group_id, identity=ident, sweep_id=sweep_id)
    return sweep_id


# ── schema baseline ─────────────────────────────────────────────────────────

def test_migration_creates_group_tables_and_sweep_columns(tmp_path):
    store = SQLiteResultStore(db_path=tmp_path / "r.db")
    conn = store._get_connection()
    assert conn.execute("PRAGMA user_version").fetchone()[0] >= 8
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"sweep_groups", "sweep_group_nodes"} <= tables
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sweeps)")}
    # The group attaches to `sweeps`, NOT `runs` — `sweeps` already owns a
    # node's density ladder.
    assert {"sweep_group_id", "host_id"} <= cols


def test_group_tables_and_sweep_columns_exist(store):
    # Both backends ship the group tables and the group columns on `sweeps`:
    # SQLite via migration 0010, Postgres in its single baseline (schema_pg.sql).
    conn = store._get_connection()
    if store.name == "sqlite":
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        cols = {r[1] for r in conn.execute("PRAGMA table_info(sweeps)")}
    else:
        tables = {r["table_name"] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema()").fetchall()}
        cols = {r["column_name"] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'sweeps' AND table_schema = current_schema()").fetchall()}
    assert {"sweep_groups", "sweep_group_nodes"} <= tables
    # The group attaches to `sweeps`, NOT `runs` — `sweeps` already owns a
    # node's density ladder.
    assert {"sweep_group_id", "host_id"} <= cols


def test_register_group_is_idempotent(store):
    """Every node calls register_group; the Nth call must not duplicate or wipe."""
    g = SweepGroup(group_id="g1", label="first", scenario="s1_density",
                   spec={"densities": DENSITIES})
    register_group(store, g)
    register_group(store, g)
    register_group(store, SweepGroup(group_id="g1", label="second",
                                     scenario="s2_oversubscription"))
    rows = store._get_connection().execute(
        "SELECT group_id, label, scenario FROM sweep_groups").fetchall()
    assert len(rows) == 1
    assert rows[0]["label"] == "second"


def test_register_node_links_sweep_to_group(store):
    register_group(store, SweepGroup(group_id="g1"))
    ident = _identity("node-a")
    _write_sweep(store, "g1", ident, knee=1.5)
    ph = "?" if store.name == "sqlite" else "%s"  # sqlite3 / psycopg paramstyle
    row = store._get_connection().execute(
        f"SELECT sweep_group_id, host_id FROM sweeps WHERE sweep_id = {ph}",
        ("g1--node-a",)).fetchone()
    assert row["sweep_group_id"] == "g1"
    assert row["host_id"] == "node-a"
    nodes = query_group_nodes(store, "g1")
    assert len(nodes) == 1 and nodes[0]["logical_cpus"] == 192


def test_register_node_upsert_preserves_sweep_id(store):
    """Re-registering provenance without a sweep_id must not unlink the sweep."""
    register_group(store, SweepGroup(group_id="g1"))
    ident = _identity("node-a")
    _write_sweep(store, "g1", ident, knee=1.5)
    register_node(store, group_id="g1", identity=ident)  # no sweep_id
    assert query_group_nodes(store, "g1")[0]["sweep_id"] == "g1--node-a"


# ── provenance / comparability ────────────────────────────────────────────

def test_capture_node_identity_reads_this_box():
    ident = capture_node_identity()
    assert ident.host_id
    assert ident.logical_cpus > 0
    assert ident.captured_at > 0


def test_capture_node_identity_honors_host_override():
    assert capture_node_identity(host_id="override").host_id == "override"


def test_single_node_is_trivially_comparable():
    r = compare_nodes([_identity("a")])
    assert r["comparable"] is True


def test_governor_drift_makes_nodes_incomparable():
    r = compare_nodes([_identity("a"), _identity("b", governor="powersave")])
    assert r["comparable"] is False
    assert "governor" in r["config_drift"]
    assert any("CONFOUNDED" in f for f in r["findings"])


def test_hardware_difference_alone_stays_comparable():
    """Differing SKUs is the experiment, not a confounder."""
    r = compare_nodes([_identity("a"), _identity("b", phys=86, logical=172,
                                                  numa=1, cpu="Xeon 6787P")])
    assert r["comparable"] is True
    assert "physical_cores" in r["hardware_differs"]


def test_identical_hardware_reported_as_reproducibility():
    r = compare_nodes([_identity("a"), _identity("b")])
    assert r["hardware_differs"] == []
    assert any("reproducibility" in f for f in r["findings"])


def test_mixed_governor_within_node_is_flagged():
    r = compare_nodes([_identity("a", governor="mixed:performance,powersave"),
                       _identity("b", governor="mixed:performance,powersave")])
    assert any("not uniform within the node" in f for f in r["findings"])


# ── aggregation ───────────────────────────────────────────────────────────

def test_aggregate_group_recovers_planted_knees(store):
    register_group(store, SweepGroup(group_id="g1"))
    _write_sweep(store, "g1", _identity("gnr-a"), knee=1.5)
    _write_sweep(store, "g1", _identity("emr-c", phys=86, logical=172, numa=1,
                                        cpu="Xeon 6787P"), knee=2.0)
    agg = aggregate_group(store, "g1")
    assert agg["n_nodes"] == 2 and agg["n_sweeps"] == 2
    knees = {p["host_id"]: p["knee_density"] for p in agg["per_node"]}
    assert knees == {"gnr-a": 1.5, "emr-c": 2.0}
    assert agg["knee_spread"]["knee_density_spread"] == pytest.approx(0.5)
    assert agg["knee_spread"]["density_normalization_holds"] is True


def test_aggregate_group_uses_per_node_logical_cpus(store):
    """A single global logical_cpus would misclassify every node but one."""
    register_group(store, SweepGroup(group_id="g1"))
    _write_sweep(store, "g1", _identity("big", phys=96, logical=192), knee=1.5)
    _write_sweep(store, "g1", _identity("small", phys=96, logical=8), knee=1.5)
    per = {p["host_id"]: p for p in aggregate_group(store, "g1")["per_node"]}
    assert per["big"]["logical_cpus"] == 192
    assert per["small"]["logical_cpus"] == 8
    # Same runqueue (144 at the knee) vs different logical CPUs → different
    # verdicts. 144 > 1.5*8 but 144 < 1.5*192.
    assert per["small"]["bottleneck"] == "scheduler_oversubscription"
    assert per["big"]["bottleneck"] != "scheduler_oversubscription"


def test_oversubscription_bottleneck_is_reachable(store):
    """The scheduler_oversubscription classifier must actually be drivable."""
    register_group(store, SweepGroup(group_id="g1", scenario="s2_oversubscription"))
    # logical=48 with a knee at density 1.5 → runqueue 144 > 1.5*48=72.
    _write_sweep(store, "g1", _identity("n", phys=96, logical=48), knee=1.5)
    p = aggregate_group(store, "g1")["per_node"][0]
    assert p["bottleneck"] == "scheduler_oversubscription"


def test_diverging_knees_fail_density_normalization(store):
    register_group(store, SweepGroup(group_id="g1"))
    _write_sweep(store, "g1", _identity("a"), knee=0.5)
    _write_sweep(store, "g1", _identity("b"), knee=2.0)
    spread = aggregate_group(store, "g1")["knee_spread"]
    # 0.5 vs 2.0 → spread 1.5 > 0.5 * 2.0
    assert spread["density_normalization_holds"] is False


def test_knee_at_last_rung_is_undetectable(store):
    """A knee at the TOP of the ladder cannot be found — the ladder must extend
    past it. ``_kneedle`` only searches interior indices (``range(1, n-1)``), so
    a curve still rising at the final density yields ``knee=None``. This is why
    every ladder in ``multinode_node_sweep.py`` runs well past the expected knee.
    """
    register_group(store, SweepGroup(group_id="g1"))
    _write_sweep(store, "g1", _identity("a"), knee=max(DENSITIES))
    p = aggregate_group(store, "g1")["per_node"][0]
    assert p["knee_density"] is None
    assert p["verdict"] is not None  # still classified, just no knee


def test_aggregate_reports_sweep_with_no_points(store):
    """A registered-but-empty sweep must surface as an error row, not vanish."""
    register_group(store, SweepGroup(group_id="g1"))
    ident = _identity("empty")
    store.store_sweep_metadata(sweep_id="g1--empty", metadata={"created_at": 1})
    register_node(store, group_id="g1", identity=ident, sweep_id="g1--empty")
    per = aggregate_group(store, "g1")["per_node"]
    assert len(per) == 1 and "no sweep_points" in per[0]["error"]


def test_aggregate_empty_group_is_not_an_error(store):
    agg = aggregate_group(store, "nope")
    assert agg["n_nodes"] == 0 and agg["per_node"] == []
    assert agg["knee_spread"]["n_nodes_with_knee"] == 0


# ── figure adapter ────────────────────────────────────────────────────────

def test_compare_figure_payload_renders_real_traces(store):
    """Regression: the curve key is `throughput`, but _avg_by_density reads
    `throughput_per_min`. Unadapted, the figures render ZERO traces silently.
    """
    from agentsysperf.dashboard.scaling_views import (
        efficiency_compare_figure, throughput_compare_figure,
    )

    register_group(store, SweepGroup(group_id="g1"))
    _write_sweep(store, "g1", _identity("gnr-a"), knee=1.5)
    _write_sweep(store, "g1", _identity("emr-c", phys=86, logical=172, numa=1),
                 knee=2.0)
    payload = compare_figure_payload(aggregate_group(store, "g1"))

    assert len(payload) == 2
    assert all(e["points"] for e in payload)
    assert all(p.get("throughput_per_min") is not None
               for e in payload for p in e["points"])
    # Per-node basis is required or the "per core" axis is off by the core count.
    assert {e["vcpu_basis"] for e in payload} == {96, 86}

    thr = throughput_compare_figure(payload)
    assert len(thr.data) == 2, "figure silently dropped every point"
    assert {t.name for t in thr.data} == {"gnr-a", "emr-c"}
    eff = efficiency_compare_figure(payload)
    assert len(eff.data) == 2
    # peak was planted at physical_cores * 4.0, so throughput/core peaks at 4.0
    assert max(eff.data[0].y) == pytest.approx(4.0, rel=1e-6)


def test_compare_figure_payload_skips_error_nodes(store):
    register_group(store, SweepGroup(group_id="g1"))
    _write_sweep(store, "g1", _identity("ok"), knee=1.5)
    store.store_sweep_metadata(sweep_id="g1--bad", metadata={"created_at": 1})
    register_node(store, group_id="g1", identity=_identity("bad"),
                  sweep_id="g1--bad")
    payload = compare_figure_payload(aggregate_group(store, "g1"))
    assert [e["label"] for e in payload] == ["ok"]


def _load_script(name):
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_node_sweep_dry_run_stays_out_of_the_canonical_store(tmp_path, monkeypatch):
    """With no DSN the node runner registers into a private per-group DB, so
    "--dry-run is safe anywhere" holds; the coordinator reads it back by --db."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    sweep, agg = _load_script("multinode_node_sweep"), _load_script("multinode_aggregate")

    assert sweep.main(["--group", "g1", "--host-id", "a", "--dry-run"]) == 0
    assert (tmp_path / "multinode_g1.db").exists()
    assert not (tmp_path / "home").exists(), "dry-run touched the canonical store"
    assert agg.main(["--db", "multinode_g1.db", "--group", "g1"]) == 0
    assert agg.main(["--db", "missing.db", "--group", "g1"]) == 2
