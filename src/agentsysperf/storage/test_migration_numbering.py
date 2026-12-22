#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Migration filenames must carry unique, parseable version numbers.

Why this test exists: ``_apply_migrations`` versions the DB with SQLite's
``user_version`` and skips any migration whose number is ``<= current``
(``sqlite_store.py``). Two files sharing a leading integer therefore do not
collide loudly — the second one is **silently skipped**, on a fresh store as
much as a populated one, and the tables it was supposed to create simply never
exist. Nothing raises; the failure surfaces later as a missing-table error far
from its cause.

This is not hypothetical. ``0008_sweep_groups.sql`` (multi-node) and
``0008_drop_hardware_sku_default.sql`` (main) were developed on separate
branches and both claimed 0008; merging them produced a tree where
``sweep_groups`` was never created. The multi-node one was renumbered to 0010.
Three design docs independently claimed 0008 as well, so the collision is a
recurring failure mode of parallel branches, not a one-off slip — hence a test
rather than a note.

Run: pytest src/agentsysperf/storage/test_migration_numbering.py -q
"""
from __future__ import annotations

from collections import defaultdict

from agentsysperf.storage.sqlite_store import SQLiteResultStore


def _migration_paths():
    """The same glob and sort the migration runner uses."""
    return sorted(SQLiteResultStore._MIGRATIONS_DIR.glob("[0-9]*.sql"))


def test_migration_versions_are_unique():
    by_version = defaultdict(list)
    for path in _migration_paths():
        by_version[int(path.name.split("_", 1)[0])].append(path.name)

    duplicates = {v: names for v, names in by_version.items() if len(names) > 1}
    assert not duplicates, (
        "duplicate migration version(s) — the runner applies the first and "
        f"SILENTLY SKIPS the rest: {duplicates}. Renumber to the next free "
        "version above the highest existing one."
    )


def test_migration_filenames_have_parseable_versions():
    """A stem the runner cannot parse to an int is warned about and skipped."""
    unparseable = [
        p.name for p in _migration_paths()
        if not p.name.split("_", 1)[0].isdigit()
    ]
    assert not unparseable, (
        f"migration filename(s) with an unparseable version: {unparseable}. "
        "The runner logs a warning and skips them, so their DDL never applies."
    )


def test_migration_versions_have_no_gaps_below_the_max():
    """A gap means a migration was deleted or never landed.

    ``user_version`` is a high-water mark, so a DB that has passed version N
    will never revisit a file numbered below N. Filling a gap later is
    therefore a no-op on every existing store — the new file must always take
    the next number ABOVE the maximum.
    """
    versions = sorted(int(p.name.split("_", 1)[0]) for p in _migration_paths())
    assert versions, "no migrations found — the glob or the directory moved"
    expected = list(range(versions[0], versions[-1] + 1))
    assert versions == expected, (
        f"missing migration version(s): {sorted(set(expected) - set(versions))}. "
        "A file numbered into a gap would be skipped on any store already past "
        "it; number the next migration above the current maximum instead."
    )


def test_fresh_store_reaches_the_highest_migration_version(tmp_path):
    """End-to-end: every migration on disk actually applied.

    This is the assertion the 0008 collision would have failed — with two
    0008 files a fresh store still reported the max version while one
    migration's tables were absent, so the numbering check above and this
    check are both needed.
    """
    store = SQLiteResultStore(db_path=tmp_path / "fresh.db")
    highest = max(int(p.name.split("_", 1)[0]) for p in _migration_paths())
    actual = store._get_connection().execute("PRAGMA user_version").fetchone()[0]
    assert actual == highest, (
        f"fresh store is at user_version={actual} but the highest migration on "
        f"disk is {highest} — a migration did not apply"
    )


def test_postgres_baseline_matches_the_highest_migration():
    """schema_pg.sql is one baseline reproducing the SQLite end state, and the
    Postgres store refuses any database not at PG_BASELINE_VERSION. A SQLite
    migration added without bumping both would make every Postgres store refuse
    to open — or, worse, accept a baseline that lacks the new migration."""
    import re
    from pathlib import Path

    from agentsysperf.storage.postgres_store import PG_BASELINE_VERSION

    highest = max(int(p.name.split("_", 1)[0]) for p in _migration_paths())
    sql = (Path(SQLiteResultStore._MIGRATIONS_DIR).parent / "schema_pg.sql").read_text()
    stamped = re.search(
        r"INSERT INTO schema_migrations \(version, applied_at\)\s*VALUES \((\d+),", sql)
    assert stamped, "schema_pg.sql no longer stamps schema_migrations"
    assert int(stamped.group(1)) == PG_BASELINE_VERSION == highest, (
        f"schema_pg.sql stamps v{stamped.group(1)}, PG_BASELINE_VERSION is "
        f"{PG_BASELINE_VERSION}, the highest SQLite migration is {highest}: "
        "bring schema_pg.sql to the new end state and bump both"
    )
