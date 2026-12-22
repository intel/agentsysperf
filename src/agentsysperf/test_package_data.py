#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Data files ship in the package, and the Terminal-Bench 2 screen agrees with the
task lists built from it.

A file under ``src/agentsysperf/data`` that ``[tool.setuptools.package-data]`` does not
cover is present in a checkout and absent from the wheel and both images, so it reads
fine in every editable test run and fails only after a real install.
"""
from __future__ import annotations

import fnmatch
import json
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

import agentsysperf
from agentsysperf.launch.packages import SCREENED_TASKS

PACKAGE = Path(agentsysperf.__file__).resolve().parent
ROOT = PACKAGE.parents[1]


def _screen() -> dict:
    return json.loads(files("agentsysperf").joinpath("data/tb2_screen.json")
                      .read_text(encoding="utf-8"))


@pytest.mark.skipif(not (ROOT / "pyproject.toml").exists(),
                    reason="agentsysperf is imported from an installed package, not a checkout")
def test_every_data_file_is_in_package_data():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    globs = pyproject["tool"]["setuptools"]["package-data"]["agentsysperf"]
    shipped = [f"data/{f.name}" for f in (PACKAGE / "data").iterdir() if f.is_file()]
    assert "data/tb2_screen.json" in shipped
    missing = [rel for rel in shipped if not any(fnmatch.fnmatch(rel, g) for g in globs)]
    assert not missing, f"not in [tool.setuptools.package-data]: {missing}"


def test_the_screen_reads_from_the_package_and_covers_every_task_once():
    screen = _screen()
    assert screen["dataset"] == "terminal-bench/terminal-bench-2"
    names = [t["task"] for t in screen["tasks"]]
    assert len(names) == len(set(names)) == 89
    for t in screen["tasks"]:
        assert t["screen"] in ("OK", "NOPY", "NOPIP") or t["screen"].startswith("FAIL("), t
        assert t["cpus"] > 0 and t["memory_mb"] > 0 and t["agent_timeout_sec"] > 0, t


def test_the_launcher_offers_exactly_the_tasks_the_screen_passed():
    ok = {t["task"] for t in _screen()["tasks"] if t["screen"] == "OK"}
    assert len(SCREENED_TASKS) == len(set(SCREENED_TASKS)) == len(ok) == 54
    assert set(SCREENED_TASKS) == ok
