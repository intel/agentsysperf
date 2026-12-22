#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The run-streams scripts name their engine the 2.0 way, AGENTSYSPERF_ENGINE.

They exported the pre-2.0 AGENTSYSPERF_STREAM_BACKEND, which run-streams still reads
and records as how the engine was selected. They now export AGENTSYSPERF_ENGINE and
unset the old variable first: one left in the caller's shell naming the other engine
would otherwise be refused as a conflicting selection.

Run: python -m pytest scripts/run-streams/test_engine_env.py -q
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsysperf.engines import resolve_engine

HERE = Path(__file__).resolve().parent
SCRIPTS = ("_env.sh", "ladder.sh", "backend_ladder.sh")


@pytest.mark.parametrize("script", SCRIPTS)
def test_each_script_selects_its_engine_with_agentsysperf_engine(script):
    text = (HERE / script).read_text()
    exports = re.findall(r"^\s*export\s+(.*)$", text, re.M)
    assert not [e for e in exports if "AGENTSYSPERF_STREAM_BACKEND" in e]
    engines = re.findall(r"AGENTSYSPERF_ENGINE=(\S+)", " ".join(exports))
    assert engines and set(engines) <= {"docker", "k8s-sandbox"}, engines
    assert text.index("unset AGENTSYSPERF_STREAM_BACKEND") < text.index("AGENTSYSPERF_ENGINE=")


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_sourcing_the_shared_env_over_a_stale_legacy_variable_selects_k8s_sandbox(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kubectl = bin_dir / "kubectl"
    kubectl.write_text('#!/usr/bin/env bash\ncase " $* " in *" secret "*) echo dG9rZW4= ;;'
                       ' *) echo 10.0.0.1 ;; esac\n')        # the router token, its ClusterIP
    kubectl.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "NODE": "node-a",
           "AGENTSYSPERF_STREAM_BACKEND": "docker"}
    env.pop("AGENTSYSPERF_ENGINE", None)
    out = subprocess.run(["bash", "-c", f"source {HERE / '_env.sh'} >/dev/null 2>&1; env -0"],
                         env=env, capture_output=True, timeout=60)
    assert out.returncode == 0, out.stderr
    sourced = dict(kv.split("=", 1) for kv in out.stdout.decode().split("\0") if "=" in kv)
    assert "AGENTSYSPERF_STREAM_BACKEND" not in sourced
    choice = resolve_engine("run-streams", environ=sourced)
    assert (choice.name, choice.source) == ("k8s-sandbox", "AGENTSYSPERF_ENGINE")
