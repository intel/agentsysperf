#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Partition math of time_split.py on a tiny in-memory store.

    nice -n 19 .venv/bin/python -m pytest -q -p no:cacheprovider scripts/run-streams/test_time_split.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("time_split", Path(__file__).with_name("time_split.py"))
ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ts)

# One task, seconds: T=20 = A 2 + G 6 + C 10 + 2 s of task glue; inside G two
# ok execs (1.0, 0.5), one timed-out exec (3.0) and two model calls (0.25 each).
TASK = {"": 20.0, "/admit": 2.0, "/admit/provision": 1.5, "/agent": 6.0,
        "/turn_0_llm": 0.25, "/turn_0_cmd": 1.0, "/turn_1_llm": 0.25, "/turn_1_cmd": 0.5,
        "/turn_2_cmd": 3.0, "/commit": 10.0, "/commit/stage": 0.5}
CODES = {"/turn_0_cmd": 0, "/turn_1_cmd": 1, "/turn_2_cmd": -1}


def _store(runs: dict[str, dict[str, tuple[dict, dict]]]):
    """runs: run_id -> task_id -> (relative span seconds, exit codes)."""
    con = sqlite3.connect(":memory:")
    con.executescript(
        "CREATE TABLE runs (run_id TEXT, model TEXT);"
        "CREATE TABLE task_results (run_id TEXT, task_id TEXT);"
        "CREATE TABLE measurements (run_id TEXT, span_id TEXT, layer TEXT, duration_us INTEGER);"
        "CREATE TABLE spans (run_id TEXT, span_id TEXT, span_kind TEXT, extra JSON);")
    for rid, tasks in runs.items():
        con.execute("INSERT INTO runs VALUES (?, ?)", (rid, ts.REPLAY_MODEL))
        for tid, (spans, codes) in tasks.items():
            con.execute("INSERT INTO task_results VALUES (?, ?)", (rid, tid))
            for rel, sec in spans.items():
                con.execute("INSERT INTO measurements VALUES (?, ?, 'l1', ?)",
                            (rid, tid + rel, round(sec * 1e6)))
            for rel, code in codes.items():
                con.execute("INSERT INTO spans VALUES (?, ?, 'tool_call', ?)",
                            (rid, tid + rel, json.dumps({"command": f"c{rel}", "exit_code": code})))
    return con


def test_partition_buckets_and_sum():
    (r,), skipped = ts.load_tasks(_store({"x_n1_s0_a": {"terminal-bench/a": (TASK, CODES)}}),
                                  ["x_n1_s0_a"])
    assert not skipped
    assert r["E"] == pytest.approx(1.5) and r["n_cmd_ok"] == 2
    assert (r["F_n"], r["F_s"]) == (1, pytest.approx(3.0))
    assert r["V"] == pytest.approx(9.5)
    assert r["M"] == pytest.approx(0.5)
    # A 2 + agent glue (6 - 4.5 - 0.5) 1 + task glue 2 + Cst 0.5
    assert r["O"] == pytest.approx(5.5)
    assert r["O"] + r["E"] + r["F_s"] + r["V"] + r["M"] == pytest.approx(r["T"])
    assert r["cmd_min"] == pytest.approx(0.5)  # the timed-out exec is not a floor candidate


def test_task_without_commit_is_skipped():
    admit_only = {k: v for k, v in TASK.items() if k in ("", "/admit", "/admit/provision")}
    rows, skipped = ts.load_tasks(_store({"r": {"terminal-bench/a": (admit_only, {})}}), ["r"])
    assert rows == [] and len(skipped) == 1


def test_serial_run_keys_tasks_by_task_id_prefix():
    # fix-git must not swallow fix-git-x's spans: prefix is task_id + "/".
    other = {**TASK, "/turn_0_cmd": 2.0}
    con = _store({"serial": {"terminal-bench/fix-git": (TASK, CODES),
                             "terminal-bench/fix-git-x": (other, {})}})
    rows, _ = ts.load_tasks(con, ["serial"])
    by = {r["task"]: r for r in rows}
    assert by["fix-git"]["E"] == pytest.approx(1.5)
    assert by["fix-git-x"]["E"] == pytest.approx(2.0 + 0.5 + 3.0)  # no exit codes: all ok
    assert all(abs(r["resid"]) < 1e-9 for r in rows)


def test_aggregate_is_ratio_of_sums_with_projection():
    con = _store({"r1": {"terminal-bench/a": (TASK, CODES)},
                  "r2": {"terminal-bench/b": ({**TASK, "/turn_0_cmd": 4.0}, CODES)}})
    rows, _ = ts.load_tasks(con, ["r1", "r2"])
    ts._finish(rows, 0.1, {"a": "ta", "b": "tb"}, {"ta": 10.0, "tb": 30.0})
    g = ts.aggregate(rows)
    so, se = sum(r["O"] for r in rows), sum(r["E"] for r in rows)
    assert g["R"] == pytest.approx(so / se)
    assert g["R"] != pytest.approx(sum(r["R"] for r in rows) / 2)  # not a mean of ratios
    assert g["E_net"] == pytest.approx(se - 4 * 0.1)
    assert g["R_live_est"] == pytest.approx(so / (se + 40.0))
    assert g["O_share_live_est"] == pytest.approx(so / (so + se + g["V"] + 40.0))


def test_projection_refused_without_recorded_latency():
    rows, _ = ts.load_tasks(_store({"r": {"terminal-bench/a": (TASK, CODES)}}), ["r"])
    ts._finish(rows, 0.1, {}, {})
    assert math.isnan(ts.aggregate(rows)["R_live_est"])


def test_rung_under_two_prefixes_is_refused():
    con = _store({"p1_n4_s0_a": {}, "p2_n4_s0_a": {}, "p2_n8_s0_a": {}})
    with pytest.raises(SystemExit, match="N=4"):
        ts._ladder(con, "p1,p2")
    assert sorted(ts._ladder(con, "p2")) == [4, 8]
