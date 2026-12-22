#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""scripts/run-streams read the store the CLI wrote, not a hardcoded file.

summarize.py and merge_stores.py each opened
``~/.agentsysperf/results.db`` whatever ``AGENTSYSPERF_HOME`` said, so a ladder
run under another home was summarized from some older run's rows -- a plausible
table for the wrong data. summarize.py also scaled node CPU% by a hardcoded 384
logical CPUs whenever the probe had not recorded the count.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from agentsysperf.home import sqlite_store_path
from agentsysperf.storage.sqlite_store import SQLiteResultStore

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/run-streams"   # repo root (src/agentsysperf/..)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    return tmp_path / "home"


def test_the_store_path_is_the_one_the_cli_writes(home, tmp_path):
    assert sqlite_store_path() == home / "results.db"
    assert sqlite_store_path(f"sqlite:///{tmp_path}/x.db") == tmp_path / "x.db"
    assert sqlite_store_path(str(tmp_path / "bare.db")) == tmp_path / "bare.db"
    assert sqlite_store_path("postgresql://u:p@h/db") is None


def _script(name: str, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / name), *args],
                          env={**os.environ, **env}, capture_output=True, text=True,
                          timeout=60)


def test_summarize_reads_agentsysperf_home(home):
    out = _script("summarize.py")
    assert out.returncode == 1
    assert f"no store at {home / 'results.db'}" in out.stderr


def test_merge_reads_agentsysperf_home(home):
    out = _script("merge_stores.py", "node-a", "--dry-run")
    assert out.returncode == 1
    assert f"no local store at {home / 'results.db'}" in out.stderr


@pytest.mark.parametrize("name,args", [("summarize.py", ()),
                                       ("merge_stores.py", ("node-a",))])
def test_a_postgres_store_is_refused_without_echoing_the_dsn(home, name, args):
    out = _script(name, *args, AGENTSYSPERF_STORE_DSN="postgresql://u:hunter2@h/db")
    assert out.returncode == 2
    assert "hunter2" not in out.stdout + out.stderr


def test_an_unrecorded_cpu_count_is_not_guessed(home):
    home.mkdir(parents=True)
    db = home / "results.db"
    SQLiteResultStore(db_path=db).store_run_metadata(
        run_id="w0_n2_s0_fix-git", metadata={"start_time": 1, "end_time": 11})
    c = sqlite3.connect(db)
    c.execute("INSERT INTO measurements (run_id, span_id, layer, payload) "
              "VALUES ('w0_n2_s0_fix-git', 'tb/fix-git', 'l1_system', ?)",
              (json.dumps({"cpu_avg": 10.0, "cpu_peak": 20.0}),))
    c.commit()
    c.close()

    out = _script("summarize.py")

    assert out.returncode == 0, out.stderr
    row = next(line for line in out.stdout.splitlines() if line.split()[:1] == ["2"])
    assert "nan" in row.split()
    assert "38.4" not in row   # 10% of the old hardcoded 384
