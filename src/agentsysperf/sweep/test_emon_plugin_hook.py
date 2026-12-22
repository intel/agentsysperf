#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""HarborSweep's EMON collection is a plugin hook, not a core dependency.

EMON left the vendor-neutral core; the separate Intel-only ``agentsysperf-emon``
plugin registers an ``emon`` measurement. ``SweepSpec.emon`` asks for it per
cell. Without the plugin the sweep says so once and runs without EMON; with it,
the plugin owns collection and post-processing, and its CSV path reaches the
stored sweep point.

Run: pytest src/agentsysperf/sweep/test_emon_plugin_hook.py -q
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from agentsysperf.protocols import MeasurementRecord, NullMeasurement
from agentsysperf.sweep import harbor_sweep as hs
from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import SweepSpec


class _StubProxy:
    """Stands in for ReplayProxy: no subprocess, same env contract."""

    env = {"OPENAI_API_BASE": "http://127.0.0.1:4001/v1"}

    def __init__(self, **kwargs) -> None:
        pass

    def __enter__(self) -> "_StubProxy":
        return self

    def __exit__(self, *exc) -> bool:
        return False


class _FakeEmon(NullMeasurement):
    name = "emon"
    layer = "emon"

    def __init__(self, csv: Path) -> None:
        self.csv = csv
        self.started: list = []

    def start(self, *, run_id, output_dir) -> None:
        self.started.append((run_id, Path(output_dir)))

    def stop(self):
        return [MeasurementRecord(span_id="x::emon_run", layer="emon",
                                  payload={"csv_path": str(self.csv)})]


def _spec(tmp_path: Path, *, emon: bool) -> SweepSpec:
    return SweepSpec(
        output_dir=tmp_path, densities=[1.0], replicates=1,
        benchmark="terminal-bench", tasks=["terminal-bench/hello-world"],
        attempts=1, llm_mode="off", emon=emon,
    )


def _one_trial(jobs_dir: Path, concurrency, proxy_env) -> int:
    trial = jobs_dir / "job-0" / "hello-world.1"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({
        "task_name": "terminal-bench/hello-world",
        "agent_execution": {"duration_s": 1.0, "total_turns": 1},
        "verifier_result": {"rewards": {"reward": 1.0}},
    }))
    return 0


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    monkeypatch.setattr(hs, "ReplayProxy", _StubProxy)


def test_without_the_plugin_the_sweep_says_so_and_runs_without_emon(
        tmp_path, monkeypatch, store, caplog):
    monkeypatch.setattr(hs, "discover_measurements", lambda: {})
    with caplog.at_level(logging.WARNING, logger=hs.logger.name):
        sweep = HarborSweep(_spec(tmp_path, emon=True), store=store)
    assert sweep._emon is None
    assert "agentsysperf-emon" in caplog.text and "WITHOUT EMON" in caplog.text

    monkeypatch.setattr(sweep, "_harbor_run", _one_trial)
    point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert point["emon_csv"] is None


def test_the_plugin_collects_each_cell_and_its_csv_reaches_the_point(
        tmp_path, monkeypatch, store):
    fake = _FakeEmon(tmp_path / "emon_run_system_view_details.csv")
    monkeypatch.setattr(hs, "discover_measurements", lambda: {"emon": fake})
    sweep = HarborSweep(_spec(tmp_path, emon=True), store=store)
    assert sweep._emon is fake

    monkeypatch.setattr(sweep, "_harbor_run", _one_trial)
    point, _ = sweep._run_cell("sweep-x", 1.0, 4, 0)
    assert fake.started == [("sweep-x::d1_r0", tmp_path / "d1_r0")]
    assert point["emon_csv"] == str(fake.csv)


def test_emon_off_never_looks_for_the_plugin(tmp_path, monkeypatch, store):
    def _boom():
        raise AssertionError("plugin lookup with spec.emon=False")

    monkeypatch.setattr(hs, "discover_measurements", _boom)
    assert HarborSweep(_spec(tmp_path, emon=False), store=store)._emon is None
