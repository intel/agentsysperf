#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The bracket tool, as a single file under ``python -I`` and as ``-m``."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from agentsysperf.measurements.vllm_serving.conftest import bump, fixture_text

HERE = Path(__file__).parent
SCRAPE = HERE / "scrape.py"
GPU = fixture_text("vllm_gpu_synthetic.metrics.txt")


def _run(args, *, cwd, module=False, timeout=60):
    head = ([sys.executable, "-m", "agentsysperf.measurements.vllm_serving"] if module
            else [sys.executable, "-I", str(SCRAPE)])
    return subprocess.run(head + args, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def test_single_file_bracket_writes_the_window(metrics_server, tmp_path):
    srv = metrics_server
    srv.bodies = {"/metrics": GPU}
    out = tmp_path / "window.json"
    marker = tmp_path / "ran"
    # -I and a cwd outside the package: nothing of agentsysperf is importable.
    r = _run(["--vllm", f"primary={srv.url('/metrics')}", "--sample", "0.05",
              "--raw-dir", str(tmp_path / "raw"), "--out", str(out), "--",
              sys.executable, "-c", f"import pathlib,time; time.sleep(0.2); "
                                    f"pathlib.Path({str(marker)!r}).write_text('x')"],
             cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert marker.exists()
    w = json.loads(out.read_text())
    assert w["schema"] == "vllm-serving-window/v1"
    assert w["endpoint"]["name"] == "primary" and w["deltas"]["prompt_tokens"] == 0
    assert w["bracket"]["exit_code"] == 0 and w["bracket"]["command"][0] == sys.executable
    assert w["gauges"]["kv_cache_usage_perc"]["n"] >= 2
    assert "127.0.0.1" not in out.read_text()
    assert (tmp_path / "raw" / "primary.before.txt").exists()
    assert set(srv.methods) == {"GET"}


def test_the_commands_exit_code_is_passed_through(metrics_server, tmp_path):
    metrics_server.bodies = {"/metrics": GPU}
    out = tmp_path / "w.json"
    r = _run(["--vllm", f"p={metrics_server.url('/metrics')}", "--sample", "0", "--out", str(out),
              "--", sys.executable, "-c", "raise SystemExit(7)"], cwd=tmp_path)
    assert r.returncode == 7
    assert json.loads(out.read_text())["bracket"]["exit_code"] == 7


def test_require_idle_refuses_a_busy_server(metrics_server, tmp_path):
    metrics_server.bodies = {"/metrics": bump(GPU, "vllm:num_requests_running", 3)}
    marker = tmp_path / "ran"
    r = _run(["--vllm", f"p={metrics_server.url('/metrics')}", "--require-idle",
              "--out", str(tmp_path / "w.json"), "--",
              sys.executable, "-c", f"open({str(marker)!r}, 'w')"], cwd=tmp_path)
    assert r.returncode == 3 and "refusing" in r.stderr
    assert not marker.exists() and not (tmp_path / "w.json").exists()


def test_max_time_is_honoured(metrics_server, tmp_path):
    metrics_server.bodies = {"/metrics": GPU}
    metrics_server.delay_s = 3.0
    t0 = time.monotonic()
    r = _run(["--vllm", f"p={metrics_server.url('/metrics')}", "--max-time", "0.3",
              "--out", str(tmp_path / "w.json"), "--duration", "0"], cwd=tmp_path)
    assert r.returncode == 1 and "timed out" in r.stderr.lower()
    assert time.monotonic() - t0 < 2.5


def test_module_entry_and_passive_duration(metrics_server, tmp_path):
    srv = metrics_server
    srv.bodies = {"/metrics": GPU, "/dcgm": fixture_text("dcgm_synthetic.metrics.txt")}
    out = tmp_path / "w.json"
    # The directory holding the agentsysperf package (src/ in a checkout): -m
    # resolves from there whether or not the package is installed.
    pkg_root = HERE.parents[2]
    r = _run(["--vllm", f"a={srv.url('/metrics')}", "--vllm", f"b={srv.url('/metrics')}",
              "--dcgm", srv.url("/dcgm"), "--dcgm-pod", "serving/vllm-0",
              "--sample", "0.05", "--duration", "0.2", "--out", str(out)],
             cwd=pkg_root, module=True)
    assert r.returncode == 0, r.stderr
    ws = json.loads(out.read_text())
    assert [w["endpoint"]["name"] for w in ws] == ["a", "b"]
    assert [g["gpu"] for g in ws[0]["dcgm"]["gpus"]] == ["2", "3", "4", "5"]
    assert ws[0]["bracket"]["command"] is None and ws[0]["bracket"]["duration_s"] == 0.2


def test_dcgm_without_a_filter_is_a_usage_error(metrics_server, tmp_path):
    r = _run(["--vllm", "p=http://127.0.0.1:9/metrics", "--dcgm", "http://127.0.0.1:9/x",
              "--out", str(tmp_path / "w.json"), "--duration", "0"], cwd=tmp_path)
    assert r.returncode == 2
