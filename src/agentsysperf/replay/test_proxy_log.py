#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The replay proxy's output goes to a file, never to a pipe that nothing reads.

The manager started the proxy with stdout and stderr on ``subprocess.PIPE`` and read
neither while the run went on. The proxy logs a line per call, so once about 64 KiB
had built up (some 850 replayed calls) it blocked in ``write()`` and the agent's next
call waited on it for litellm's 6000 s timeout: ``run --replay`` over six 200-turn tasks
hung after about 846 calls, and a ``--record`` run after 351.

These drive the real proxy subprocess.
"""
from __future__ import annotations

import json
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentsysperf.replay.manager import ReplayProxy

_MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "do x"}]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(autouse=True)
def _localhost_is_never_proxied(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


@pytest.fixture
def fixture(tmp_path) -> Path:
    """A one-entry fixture for ``_MESSAGES``, recorded through the real proxy so the
    trial key is the proxy's own."""
    reply = json.dumps({
        "id": "c", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }).encode()

    class _H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802  (http.server's spelling)
            self.rfile.read(int(self.headers.get("content-length", 0) or 0))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    path = tmp_path / "fixture.jsonl"
    try:
        with ReplayProxy(mode="record", fixture=path, port=_free_port(),
                         upstream=f"http://127.0.0.1:{srv.server_address[1]}") as proxy:
            r = httpx.post(f"{proxy.base_url}/chat/completions", trust_env=False,
                           json={"model": "m", "messages": _MESSAGES}, timeout=30)
            assert r.status_code == 200, r.text
    finally:
        srv.shutdown()
    return path


def _replay_calls(proxy: ReplayProxy, n: int) -> int:
    """Send ``n`` calls; return how many were answered. A call the proxy cannot answer
    within 10 s is where it stalled."""
    with httpx.Client(trust_env=False, timeout=10) as client:
        for i in range(n):
            try:
                r = client.post(f"{proxy.base_url}/chat/completions",
                                json={"model": "m", "messages": _MESSAGES})
            except httpx.TimeoutException:
                return i
            assert r.status_code == 200, r.text
    return n


def test_more_calls_than_a_pipe_holds_are_all_answered(fixture):
    """1200 calls log well over 64 KiB; the old manager stalled before 900."""
    with ReplayProxy(mode="replay", fixture=fixture, port=_free_port()) as proxy:
        assert _replay_calls(proxy, 1200) == 1200


def test_the_proxy_log_is_kept_at_log_path(fixture, tmp_path):
    log_path = tmp_path / "out" / "replay_proxy.log"
    with ReplayProxy(mode="replay", fixture=fixture, port=_free_port(),
                     log_path=log_path) as proxy:
        assert _replay_calls(proxy, 5) == 5
    assert log_path.read_text().count("REPLAY trial=") == 5


def test_a_proxy_that_cannot_start_names_its_log_and_wrote_why(fixture, tmp_path):
    log_path = tmp_path / "replay_proxy.log"
    with socket.socket() as holder:            # takes the port and never answers
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        proxy = ReplayProxy(mode="replay", fixture=fixture, port=port,
                            log_path=log_path, startup_timeout_s=10)
        with pytest.raises(RuntimeError, match=re.escape(f"proxy log: {log_path}")):
            proxy.start()
    assert "address already in use" in log_path.read_text()
