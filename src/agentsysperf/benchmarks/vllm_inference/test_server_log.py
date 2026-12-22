#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A ``mode="process"`` vLLM server's output goes to a file, never to a pipe nothing reads.

The adapter started the server with stdout and stderr on ``subprocess.PIPE`` and read
neither, so once about 64 KiB of the server's logging had built up it blocked in
``write()``: before it was ready if its start-up logging was that long, else part-way
through the tasks.

These start a fake server through the adapter's own command line: a stand-in
``vllm.entrypoints.openai.api_server`` module that serves ``/health`` and a streamed
``/v1/completions``, and logs far more than a pipe holds.
"""
from __future__ import annotations

import logging
import socket
import sys
import time
from pathlib import Path

import pytest

from agentsysperf.benchmarks.vllm_inference import VLLMInferenceAdapter
from agentsysperf.testing.noop_invoker import NoOpAgentInvoker

_FAKE_SERVER = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LINE = b"x" * 1023 + b"\n"

def log(kib, tag):
    """``kib`` KiB to stdout and as much to stderr, unbuffered, as vLLM's logging is."""
    os.write(1, tag.encode() + b"\n")
    for _ in range(kib):
        os.write(1, LINE)
        os.write(2, LINE)

if os.environ.get("FAKE_VLLM_EXIT"):
    log(200, "LOADING")
    os.write(2, b"RuntimeError: no model weights at /models/stub\n")
    sys.exit(1)

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        log(4, "HEALTH")
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("content-length", "0")
        self.end_headers()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0) or 0))
        log(16, "COMPLETION")
        chunk = {"choices": [{"index": 0, "text": "tok"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": 4}}
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in [chunk] * 4 + [usage])
        body = (body + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

srv = ThreadingHTTPServer(("127.0.0.1", int(os.environ["FAKE_VLLM_PORT"])), H)
log(256, "LOADED " + " ".join(sys.argv[1:]))      # model loading: 512 KiB before ready
srv.serve_forever()
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def fake_vllm(tmp_path, monkeypatch) -> int:
    """Put the fake server where ``python -m vllm.entrypoints.openai.api_server``
    finds it; return its port."""
    pkg = tmp_path / "fake" / "vllm" / "entrypoints" / "openai"
    pkg.mkdir(parents=True)
    for d in (pkg, pkg.parent, pkg.parent.parent):
        (d / "__init__.py").write_text("")
    (pkg / "api_server.py").write_text(_FAKE_SERVER)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "python"                   # the adapter runs plain `python`
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    port = _free_port()
    monkeypatch.setenv("FAKE_VLLM_PORT", str(port))
    return port


def _adapter(port: int, output_dir) -> VLLMInferenceAdapter:
    ad = VLLMInferenceAdapter(mode="process", model="stub-model",
                              server_url=f"http://127.0.0.1:{port}", output_dir=output_dir)
    # A server stalled on a full pipe never answers /health: give up after 30 s,
    # not run_task's 120.
    wait = ad._wait_for_server
    ad._wait_for_server = lambda timeout=120: wait(timeout=30)  # type: ignore[method-assign]
    return ad


@pytest.mark.parametrize("named", [True, False], ids=["output_dir", "no_output_dir"])
def test_a_server_that_logs_more_than_a_pipe_holds_keeps_serving(fake_vllm, tmp_path, named):
    out = tmp_path / "out" if named else None
    ad = _adapter(fake_vllm, out)
    tasks = list(ad.list_tasks(limit=2))
    try:
        results = [ad.run_task(task, agent_invoker=NoOpAgentInvoker()) for task in tasks]
    finally:
        ad.teardown()
    for task, result in zip(tasks, results):
        assert result.passed, result.error
        kpis = result.extra["kpis"]
        assert kpis["successful_requests"] == kpis["total_requests"] == task.extra["num_requests"]
    if named:
        log = (out / "vllm_server.log").read_bytes()
        # 512 KiB at start-up and 32 KiB per completion call (3 warm-up calls a task).
        calls = sum(t.extra["num_requests"] + 3 for t in tasks)
        assert log.count(b"COMPLETION\n") == calls
        assert len(log) > (512 + 32 * calls) * 1024
        assert b"LOADED --model stub-model" in log
    else:
        assert ad.server_log_path is None
        assert sorted(p.name for p in tmp_path.iterdir()) == ["bin", "fake"]


def test_a_server_that_exits_at_start_up_names_its_log_and_the_tail_is_logged(
        fake_vllm, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FAKE_VLLM_EXIT", "1")
    ad = _adapter(fake_vllm, tmp_path / "out")
    task = next(iter(ad.list_tasks(limit=1)))
    t0 = time.monotonic()
    try:
        with caplog.at_level(logging.ERROR):
            result = ad.run_task(task, agent_invoker=NoOpAgentInvoker())
    finally:
        ad.teardown()
    assert time.monotonic() - t0 < 25                 # seen exiting, not waited out
    log_path = tmp_path / "out" / "vllm_server.log"
    assert not result.passed
    assert result.error == (f"vLLM server exited with code 1 before it was ready "
                            f"(server log: {log_path})")
    assert "RuntimeError: no model weights at /models/stub" in caplog.text
    assert Path(log_path).read_bytes().endswith(b"no model weights at /models/stub\n")
