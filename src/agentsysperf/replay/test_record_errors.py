#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The record proxy answers an upstream error with the upstream's status, and journals
nothing for it.

The agent decides from the status whether a failed call was the endpoint's failure or
the model's own limit, so a record run must see what a live run sees. The proxy used to
turn every upstream error into a 500.
"""
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from agentsysperf.replay.manager import ReplayProxy


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(autouse=True)
def _localhost_is_never_proxied(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def _upstream(status: int, body: bytes, content_type: str):
    class _H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802  (http.server's spelling)
            self.rfile.read(int(self.headers.get("content-length", 0) or 0))
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.send_header("retry-after", "7")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


@pytest.mark.parametrize("status,body,content_type,expected", [
    (400, json.dumps({"error": {"message": "maximum context length", "code": 400}}).encode(),
     "application/json", {"error": {"message": "maximum context length", "code": 400}}),
    (401, json.dumps({"error": {"message": "invalid api key"}}).encode(),
     "application/json", {"error": {"message": "invalid api key"}}),
    (502, b"<html>Bad Gateway</html>", "text/html",
     {"error": {"message": "<html>Bad Gateway</html>", "code": 502}}),
], ids=["400-json", "401-json", "502-html"])
def test_an_upstream_error_keeps_its_status_and_body_and_is_not_recorded(
        tmp_path, status, body, content_type, expected):
    fixture = tmp_path / "rec.jsonl"
    srv, upstream = _upstream(status, body, content_type)
    try:
        with ReplayProxy(mode="record", fixture=fixture, upstream=upstream,
                         port=_free_port()) as proxy:
            r = httpx.post(f"{proxy.base_url}/chat/completions", timeout=60, trust_env=False,
                           json={"model": "m", "messages": [{"role": "user", "content": "x"}]})
    finally:
        srv.shutdown()

    assert (r.status_code, r.json()) == (status, expected)
    assert r.headers.get("retry-after") == "7"
    assert not fixture.exists() or fixture.read_text() == ""
