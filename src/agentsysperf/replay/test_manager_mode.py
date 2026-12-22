#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""ReplayProxy must not adopt a different proxy that already owns its port.

Measured on a lab node: orphaned replay proxies from a killed run-streams point kept
ports 4001-4064. A later `agentsysperf run --record` started its record proxy on
4001; the bind failed, but before that process exited the health probe reached the
orphan, got 200 with mode=replay, and the "live" run was served the replay fixture
-- 99 calls at 0.02 s, scored like the replay ladder, and recorded nothing.

Checking the mode was not enough: two `run --record` runs started a second apart both
took 4001, and the second adopted the first's record proxy. Its model calls went to
the other run's upstream and fixture, it wrote no fixture of its own, and it stored
"2/2 passed" against an endpoint that had received nothing. `run` now takes a free
port, and /healthz must echo the instance value of the process just started.
"""
from __future__ import annotations

import json
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import httpx
import pytest

from agentsysperf.replay import manager
from agentsysperf.replay.manager import ReplayProxy


class _ReplayHealth(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        body = json.dumps({"mode": "replay", "fixture_trials": 26}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence the test output
        pass


@pytest.fixture
def squatter():
    """A stand-in replay proxy holding a loopback port."""
    srv = HTTPServer(("127.0.0.1", 0), _ReplayHealth)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def test_record_start_refuses_a_replay_proxy_on_its_port(squatter):
    proxy = ReplayProxy(mode="record", upstream="http://127.0.0.1:9/v1",
                        port=squatter, host="127.0.0.1", startup_timeout_s=5)
    with pytest.raises(RuntimeError, match="failed health check"):
        proxy.start()
    # The squatter is untouched: refusing must not kill someone else's process.
    with socket.create_connection(("127.0.0.1", squatter), timeout=2):
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _health(port: int) -> dict:
    return httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=10, trust_env=False).json()


def test_a_second_record_proxy_on_the_same_port_is_refused(tmp_path):
    """Same mode, same port: the second run must not take the first run's proxy."""
    port = _free_port()
    with ReplayProxy(mode="record", fixture=tmp_path / "a.jsonl", port=port,
                     upstream="http://127.0.0.1:9/run-a"):
        second = ReplayProxy(mode="record", fixture=tmp_path / "b.jsonl", port=port,
                             upstream="http://127.0.0.1:9/run-b", startup_timeout_s=10)
        try:
            with pytest.raises(RuntimeError, match="answered by another record proxy, "
                                                   "not the one just started"):
                second.start()
        finally:
            # Where start() adopts the first proxy, its own process would outlive the
            # test and take the port once the first one stops.
            second.stop()
        # The first run's proxy is untouched and still its own.
        assert _health(port)["upstream"] == "http://127.0.0.1:9/run-a"


def test_without_a_port_each_proxy_takes_a_free_one(tmp_path):
    with ReplayProxy(mode="record", fixture=tmp_path / "a.jsonl",
                     upstream="http://127.0.0.1:9/run-a") as a, \
         ReplayProxy(mode="record", fixture=tmp_path / "b.jsonl",
                     upstream="http://127.0.0.1:9/run-b") as b:
        assert a.port != b.port
        assert f":{a.port}/v1" in a.env["OPENAI_BASE_URL"]
        assert _health(a.port)["upstream"] == "http://127.0.0.1:9/run-a"
        assert _health(b.port)["upstream"] == "http://127.0.0.1:9/run-b"


def test_a_proxy_that_has_exited_is_not_taken_for_the_one_that_answered(
        tmp_path, monkeypatch):
    """Even an answer that carries the right instance value is refused once the process
    just started has exited: it cannot have been the one that answered."""
    monkeypatch.setattr(manager.secrets, "token_hex", lambda _n: "known")
    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def popen(*a, **kw):
        started.append(real_popen(*a, **kw))
        return started[-1]

    monkeypatch.setattr(manager.subprocess, "Popen", popen)

    class _AnswersOnceTheProxyExited(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            started[0].wait(timeout=20)        # the proxy fails to bind and exits
            body = json.dumps({"mode": "record", "instance": "known"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AnswersOnceTheProxyExited)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        proxy = ReplayProxy(mode="record", fixture=tmp_path / "a.jsonl",
                            port=srv.server_address[1], upstream="http://127.0.0.1:9/v1",
                            startup_timeout_s=30)
        with pytest.raises(RuntimeError, match="the proxy exited during startup"):
            proxy.start()
    finally:
        srv.shutdown()
