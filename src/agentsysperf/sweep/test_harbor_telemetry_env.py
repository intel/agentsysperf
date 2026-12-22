#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`harbor run` is launched with HARBOR_TELEMETRY off unless the caller set it.

The harbor CLI sends usage telemetry by default. The sweep's subprocess env
defaults it to "0" and leaves an explicit value alone, so a user can still opt
in. subprocess.run is faked; what is under test is the env the sweep builds,
and that the command is handed over as an argv list rather than to a shell.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentsysperf.sweep import harbor_sweep
from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import SweepSpec


def _harbor_env(tmp_path, monkeypatch, store) -> dict:
    """Run HarborSweep._harbor_run with a fake subprocess.run; return its env."""
    spec = SweepSpec(
        output_dir=tmp_path,
        tasks=["terminal-bench/hello-world"],
        llm_mode="off",
    )
    sweep = HarborSweep(spec, store=store)

    seen = {}

    def fake_run(argv, *, env, **_kwargs):
        seen["argv"] = argv
        seen["env"] = env
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(harbor_sweep.subprocess, "run", fake_run)
    jobs_dir = tmp_path / "cell" / "jobs"
    jobs_dir.mkdir(parents=True)
    rc = sweep._harbor_run(jobs_dir, 1, {"OPENAI_API_BASE": "http://127.0.0.1:4001/v1"})

    assert rc == 0
    # An argv list, not a shell string: task names and paths are not metacharacters.
    assert isinstance(seen["argv"], list) and seen["argv"][:2] == ["harbor", "run"]
    return seen["env"]


def test_telemetry_defaults_off(tmp_path, monkeypatch, store):
    monkeypatch.delenv("HARBOR_TELEMETRY", raising=False)
    assert _harbor_env(tmp_path, monkeypatch, store)["HARBOR_TELEMETRY"] == "0"


@pytest.mark.parametrize("value", ["1", "true"])
def test_explicit_setting_is_kept(tmp_path, monkeypatch, store, value):
    monkeypatch.setenv("HARBOR_TELEMETRY", value)
    assert _harbor_env(tmp_path, monkeypatch, store)["HARBOR_TELEMETRY"] == value


def test_litellm_reads_its_packaged_cost_map_by_default(tmp_path, monkeypatch, store):
    """Under NO_PROXY=* litellm's GitHub fetch of the map hangs about 20 s per cell."""
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    env = _harbor_env(tmp_path, monkeypatch, store)
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


def test_an_explicit_cost_map_setting_is_kept(tmp_path, monkeypatch, store):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "False")
    env = _harbor_env(tmp_path, monkeypatch, store)
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "False"
