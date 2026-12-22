#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Bring per-node ``run-streams`` rows home into this host's canonical store.

    scripts/run-streams/merge_stores.py worker1 worker2
    scripts/run-streams/merge_stores.py --dry-run worker1

WHY THIS EXISTS
A multinode container run is N single-node runs: the Docker/nerdctl backend is
local-only by construction and nerdctl cannot address a remote node (its
``-H/--host`` is the containerd *socket path*, not a remote endpoint). So each node
writes its own ``~/.agentsysperf/results.db`` and the rows have to be merged before
anything can read one curve across nodes.

THE TWO THINGS THAT MAKE THIS MORE THAN `INSERT ... SELECT`

* ``measurements`` is ``UNIQUE(run_id, span_id, layer)`` with **no host column**.
  Two nodes measuring the same span under the same run id collide, and the second
  one loses silently. Per-node run-id prefixes are what avoid it — so a run id
  arriving from a second host is treated as a collision and **refused**, not
  overwritten. That refusal is the guard; the naming convention is only the habit.
* ``environment_provisions.provision_id`` is an autoincrement key that
  ``environment_provision_stages`` points at. Copying the source ids would either
  collide with local ones or, worse, silently re-parent a node's provisioning
  stages onto an unrelated local provision. Ids are therefore reassigned and the
  stages remapped.

Autoincrement keys (``measurement_id``, ``verdict_id``, ``stage_id``,
``artifact_id``) are never copied; the natural keys (``run_id`` + span/task/layer)
are what identity means here.

Idempotent: a run already present with the same ``host_id`` is skipped, so
re-running after adding a rung merges only the new rungs.
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: The merge target: the store the CLI writes here. Resolved in main(), not at
#: import, because it reads the environment.
LOCAL_DB: Path
#: Written with ``$HOME`` rather than ``~`` because it is passed to the remote shell
#: inside double quotes: ``~`` does not expand when quoted, and quoting it with
#: shlex made every fetch fail with "No such file or directory" on a path that
#: plainly existed. Expanded by the node's shell, so a node that sets
#: AGENTSYSPERF_HOME for non-interactive ssh is read where it writes.
REMOTE_DB = "${AGENTSYSPERF_HOME:-$HOME/.agentsysperf}/results.db"

#: Tables keyed only by run_id, in an order that satisfies the FKs. `runs` first;
#: `environment_provision_stages` is absent because it needs the id remap below.
RUN_SCOPED = (
    "task_results",
    "spans",
    "measurements",
    "analyzer_verdicts",
)

#: Autoincrement primary keys, never carried across. Identity is the natural key.
SURROGATE_PK = {
    "measurements": "measurement_id",
    "analyzer_verdicts": "verdict_id",
    "environment_provisions": "provision_id",
    "environment_provision_stages": "stage_id",
    "artifacts": "artifact_id",
}


def _columns(con: sqlite3.Connection, table: str, *, schema: str = "main") -> List[str]:
    return [r[1] for r in con.execute(f'PRAGMA {schema}.table_info("{table}")')]


def _fetch_remote_db(node: str) -> Path:
    """Copy *node*'s store to a local temp file.

    `cat` over ssh rather than scp: sqlite is a single file, this needs no remote
    write permission, and it fails loudly on a missing file instead of leaving a
    zero-byte db that would read as "the node ran nothing".
    """
    tmp = Path(tempfile.mkdtemp(prefix=f"asp-merge-{node}-")) / "results.db"
    with tmp.open("wb") as handle:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", node, f'cat "{REMOTE_DB}"'],
            stdout=handle, stderr=subprocess.PIPE, timeout=600,
        )
    if proc.returncode != 0 or not tmp.stat().st_size:
        raise SystemExit(
            f"{node}: could not read {REMOTE_DB} "
            f"({proc.stderr.decode().strip() or 'empty file'})"
        )
    return tmp


def _classify(
    local: sqlite3.Connection, node: str
) -> Tuple[List[str], List[str], List[Tuple[str, str, str]]]:
    """Split the source's runs into (new, already-present, colliding)."""
    new: List[str] = []
    present: List[str] = []
    collisions: List[Tuple[str, str, str]] = []
    for run_id, host_id in local.execute("SELECT run_id, host_id FROM src.runs"):
        row = local.execute(
            "SELECT host_id FROM main.runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            new.append(run_id)
        elif (row[0] or "") == (host_id or ""):
            present.append(run_id)
        else:
            collisions.append((run_id, row[0] or "(unrecorded)", host_id or "(unrecorded)"))
    return new, present, collisions


def _copy_run_scoped(local: sqlite3.Connection, table: str, runs: List[str]) -> int:
    cols = [c for c in _columns(local, table) if c != SURROGATE_PK.get(table)]
    src_cols = set(_columns(local, table, schema="src"))
    missing = [c for c in cols if c not in src_cols]
    if missing:
        # A node on an older schema. Named rather than papered over: a NULL where a
        # measurement should be is the failure this project keeps refusing.
        print(f"    ! {table}: source lacks {missing} — those arrive NULL")
        cols = [c for c in cols if c in src_cols]
    quoted = ", ".join(f'"{c}"' for c in cols)
    marks = ",".join("?" * len(runs))
    # B608: `table` is one of this file's RUN_SCOPED literals, `quoted` comes from
    # PRAGMA table_info of the local store, `marks` is a "?" list; the run ids
    # are bound.
    cur = local.execute(
        f'INSERT OR IGNORE INTO main."{table}" ({quoted}) '  # nosec B608
        f'SELECT {quoted} FROM src."{table}" WHERE run_id IN ({marks})',
        runs,
    )
    return cur.rowcount


def _copy_provisions(local: sqlite3.Connection, runs: List[str]) -> Tuple[int, int]:
    """Provisions with fresh ids, then their stages remapped onto them."""
    prov_cols = [c for c in _columns(local, "environment_provisions")
                 if c != "provision_id"]
    stage_cols = [c for c in _columns(local, "environment_provision_stages")
                  if c != "stage_id"]
    marks = ",".join("?" * len(runs))
    remap: Dict[int, int] = {}
    # B608 in this function: column names come from PRAGMA table_info of the local
    # store and the placeholders are "?" lists; every value is bound.
    rows = local.execute(
        f'SELECT provision_id, {", ".join(prov_cols)} FROM src.environment_provisions '  # nosec B608
        f"WHERE run_id IN ({marks})",
        runs,
    ).fetchall()
    for row in rows:
        cur = local.execute(
            f'INSERT INTO main.environment_provisions ({", ".join(prov_cols)}) '  # nosec B608
            f'VALUES ({",".join("?" * len(prov_cols))})',
            row[1:],
        )
        remap[row[0]] = cur.lastrowid

    stages = 0
    if remap:
        src_marks = ",".join("?" * len(remap))
        for row in local.execute(
            f'SELECT {", ".join(stage_cols)} FROM src.environment_provision_stages '  # nosec B608
            f"WHERE provision_id IN ({src_marks})",
            list(remap),
        ).fetchall():
            values = list(row)
            values[stage_cols.index("provision_id")] = remap[
                row[stage_cols.index("provision_id")]
            ]
            local.execute(
                f'INSERT OR IGNORE INTO main.environment_provision_stages '
                f'({", ".join(stage_cols)}) VALUES ({",".join("?" * len(stage_cols))})',
                values,
            )
            stages += 1
    return len(remap), stages


def merge(node: str, *, dry_run: bool) -> int:
    remote = _fetch_remote_db(node)
    local = sqlite3.connect(LOCAL_DB)
    local.execute("PRAGMA foreign_keys = ON")
    local.execute("ATTACH DATABASE ? AS src", (str(remote),))
    try:
        new, present, collisions = _classify(local, node)
        print(f"\n== {node}: {len(new)} new run(s), {len(present)} already here, "
              f"{len(collisions)} collision(s)")
        for run_id, mine, theirs in collisions:
            print(f"    REFUSED {run_id}: here host_id={mine}, on {node} host_id={theirs}. "
                  f"Same run id from two hosts — measurements are "
                  f"UNIQUE(run_id, span_id, layer) with no host column, so merging "
                  f"would drop one silently. Re-run with a node-specific --run-id.")
        if collisions:
            return 1
        if not new:
            print("    nothing to do")
            return 0
        if dry_run:
            for run_id in sorted(new):
                print(f"    would merge {run_id}")
            return 0

        # B608 in this block: only "?" placeholder lists and column names read
        # from the local store's own schema are spliced; the run ids are bound.
        artifacts = local.execute(
            f"SELECT COUNT(*) FROM src.artifacts WHERE run_id IN "  # nosec B608
            f"({','.join('?' * len(new))})", new
        ).fetchone()[0]
        if artifacts:
            print(f"    ! {artifacts} artifact row(s) point at paths on {node}; "
                  f"their files are NOT copied")

        marks = ",".join("?" * len(new))
        run_cols = _columns(local, "runs")
        quoted = ", ".join(f'"{c}"' for c in run_cols)
        local.execute(
            f"INSERT INTO main.runs ({quoted}) SELECT {quoted} FROM src.runs "  # nosec B608
            f"WHERE run_id IN ({marks})", new
        )
        print(f"    runs                          {len(new)}")
        for table in RUN_SCOPED:
            print(f"    {table:30s}{_copy_run_scoped(local, table, new)}")
        provisions, stages = _copy_provisions(local, new)
        print(f"    {'environment_provisions':30s}{provisions}")
        print(f"    {'  └ stages (remapped)':30s}{stages}")
        local.execute(
            f"INSERT OR IGNORE INTO main.artifacts "  # nosec B608
            f"({', '.join(c for c in _columns(local, 'artifacts') if c != 'artifact_id')}) "
            f"SELECT {', '.join(c for c in _columns(local, 'artifacts') if c != 'artifact_id')} "
            f"FROM src.artifacts WHERE run_id IN ({marks})", new
        )
        local.commit()
        return 0
    finally:
        local.execute("DETACH DATABASE src")
        local.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", nargs="+", help="ssh targets to pull from")
    parser.add_argument("--dry-run", action="store_true",
                        help="classify and report; write nothing")
    args = parser.parse_args()
    from agentsysperf.home import sqlite_store_path

    global LOCAL_DB
    local_db = sqlite_store_path()
    if local_db is None:
        # With a shared Postgres store every node already writes there; merging
        # node files into a local file would put rows where no reader looks.
        print("AGENTSYSPERF_STORE_DSN is a Postgres store: nodes write to it directly, "
              "so there is nothing to merge into a local file. Refusing.", file=sys.stderr)
        return 2
    LOCAL_DB = local_db
    if not LOCAL_DB.exists():
        print(f"no local store at {LOCAL_DB}", file=sys.stderr)
        return 1
    return max(merge(node, dry_run=args.dry_run) for node in args.nodes)


if __name__ == "__main__":
    sys.exit(main())
