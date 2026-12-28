#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep must leave NO dangling run_id FKs, so that the schema's
ON DELETE CASCADE + foreign_keys=ON do not reject sweep_point / verdict rows.

Run: pytest src/agentsysperf/sweep/test_sweep_run_rows.py -q
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import SweepSpec


def _dry_sweep(tmp_path: Path, store):
    spec = SweepSpec(
        output_dir=tmp_path,
        densities=[0.25, 0.5, 1.0],
        replicates=1,
        benchmark="terminal-bench",
        tasks=["terminal-bench/hello-world"],
        # attempts unset: sized per cell. A fixed attempts=1 over one task is
        # refused at any concurrency above 1 (SweepSpec.check_cells_fill).
        llm_mode="off",  # dry_run synthesizes cells; no fixture/proxy needed
    )
    sweep = HarborSweep(spec, store=store)
    sweep_id = sweep.run(dry_run=True)
    return store, sweep_id


def test_sweep_creates_run_rows_for_sweep_id_and_cells(tmp_path, store):
    store, sweep_id = _dry_sweep(tmp_path, store)
    conn = store._get_connection()
    run_ids = {r["run_id"] for r in conn.execute("SELECT run_id FROM runs").fetchall()}
    # sweep_id itself has a run row (the scaling verdict is filed under it)
    assert sweep_id in run_ids, "no runs row for sweep_id — verdict FK would dangle"
    # every sweep_point cell has a run row
    cell_ids = {r["run_id"] for r in conn.execute("SELECT run_id FROM sweep_points").fetchall()}
    assert cell_ids, "no sweep_points stored"
    assert cell_ids <= run_ids, f"cell run_ids without a runs row: {cell_ids - run_ids}"


def test_no_dangling_run_id_fks(tmp_path, store):
    store, _ = _dry_sweep(tmp_path, store)
    conn = store._get_connection()
    # The two tables that reference runs(run_id) via run_id today.
    dangling_points = conn.execute(
        "SELECT count(*) AS n FROM sweep_points sp "
        "WHERE NOT EXISTS (SELECT 1 FROM runs r WHERE r.run_id = sp.run_id)"
    ).fetchone()["n"]
    dangling_verdicts = conn.execute(
        "SELECT count(*) AS n FROM analyzer_verdicts v "
        "WHERE NOT EXISTS (SELECT 1 FROM runs r WHERE r.run_id = v.run_id)"
    ).fetchone()["n"]
    assert dangling_points == 0, "sweep_points reference a missing runs row"
    assert dangling_verdicts == 0, "scaling verdict references a missing runs row"


def test_sweep_hardware_sku_not_literal(tmp_path, store):
    store, sweep_id = _dry_sweep(tmp_path, store)
    conn = store._get_connection()
    ph = "?" if store.name == "sqlite" else "%s"  # sqlite3 / psycopg paramstyle
    sku = conn.execute(
        f"SELECT hardware_sku FROM runs WHERE run_id = {ph}", (sweep_id,)
    ).fetchone()["hardware_sku"]
    # must come from detect_platform(), never the old '8592+' literal
    assert sku and "8592+ (Emerald Rapids)" not in (sku or ""), \
        f"hardware_sku looks like a hardcoded literal: {sku!r}"


def test_two_sweeps_in_the_same_second_get_different_default_ids(tmp_path, store, monkeypatch):
    """The default id was ``sweep_<epoch>``, so two sweeps started in one second wrote
    their cells and verdicts under one id in a shared store."""
    import agentsysperf.sweep.harbor_sweep as hs

    monkeypatch.setattr(hs.time, "time", lambda: 1_792_868_842.0)
    _, first = _dry_sweep(tmp_path / "a", store)
    _, second = _dry_sweep(tmp_path / "b", store)
    assert first != second
    assert first.startswith("sweep_1792868842_") and second.startswith("sweep_1792868842_")


@pytest.mark.parametrize("field,value", [("command_wait", "complete"),
                                         ("command_wait", "agent"),
                                         ("on_divergence", "ignore")])
def test_bad_replay_options_fail_before_any_cell_starts(tmp_path, store, field, value):
    """A typo must fail at the top of run(), not after the proxy/EMON start."""
    spec = SweepSpec(output_dir=tmp_path, densities=[1.0], tasks=["t"],
                     llm_mode="off", **{field: value})
    with pytest.raises(ValueError):
        HarborSweep(spec, store=store).run(dry_run=True)
    assert not list(tmp_path.glob("**/cell*"))
