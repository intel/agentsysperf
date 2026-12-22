#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Fixtures for the vllm_serving tests: synthetic /metrics expositions (see
``testdata/MANIFEST.json``) and a local GET-only exposition server (no network
beyond 127.0.0.1)."""

from __future__ import annotations

import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

import pytest

TESTDATA = Path(__file__).parent / "testdata"


def fixture_text(name: str) -> str:
    return (TESTDATA / name).read_text()


def bump(text: str, metric: str, delta: float, *, label: str = "") -> str:
    """Add *delta* to every sample of *metric* (optionally only lines containing
    *label*), keeping the exposition otherwise byte-identical."""
    pat = re.compile(rf"^({re.escape(metric)}(?:\{{[^\n]*\}})?) (\S+)$", re.M)

    def sub(m: "re.Match[str]") -> str:
        if label and label not in m.group(1):
            return m.group(0)
        return f"{m.group(1)} {float(m.group(2)) + delta!r}"

    return pat.sub(sub, text)


def drop(text: str, metric: str) -> str:
    """Remove every sample line of *metric* (and its HELP/TYPE lines)."""
    keep = [ln for ln in text.splitlines(keepends=True)
            if not re.match(rf"^(# (HELP|TYPE) )?{re.escape(metric)}[ {{]", ln)]
    return "".join(keep)


class MetricsServer:
    """Serves ``self.bodies[path]`` on GET; records every request method."""

    def __init__(self) -> None:
        self.bodies: Dict[str, str] = {}
        self.methods: List[str] = []
        self.delay_s = 0.0
        outer = self

        class H(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                outer.methods.append(self.command)
                if outer.delay_s:
                    import time
                    time.sleep(outer.delay_s)
                body = outer.bodies.get(self.path)
                if self.command != "GET" or body is None:
                    self.send_response(405 if self.command != "GET" else 404)
                    self.end_headers()
                    return
                data = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = _serve

            def log_message(self, *a):  # quiet
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}{path}"

    def __enter__(self) -> "MetricsServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def metrics_server():
    with MetricsServer() as srv:
        yield srv
