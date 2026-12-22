#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Both transports must be indistinguishable to the pod and to the result table.

Every test here runs against a real HTTP server (``asyncio.start_server`` on
127.0.0.1) rather than a mocked client, because the two claims being defended are
wire-level: what bytes the pod receives, and how many TCP connections the driver
opens to deliver them. A mock of ``session.post`` would assert neither.
"""

from __future__ import annotations

import asyncio
import json

import aiohttp
import httpx
import pytest

from agentsysperf.benchmarks.environments import exec_client, sandbox
from agentsysperf.benchmarks.environments.exec_client import (
    ExecResult,
    close_session,
    exec_once,
    open_session,
    transport_available,
)

TRANSPORTS = ("aiohttp", "httpx")

OK_BODY = '{"stdout":"/app\\n","stderr":"","exit_code":0}'

#: Headers that decide what runs and where. A difference in any of these between
#: transports means a transport switch changed the experiment.
SEMANTIC_HEADERS = (
    "host",
    "content-type",
    "content-length",
    "x-sandbox-id",
    "x-sandbox-namespace",
    "x-sandbox-port",
    "authorization",
)

#: The only headers the two libraries are allowed to disagree on: their own
#: identification, and a keep-alive declaration that is the HTTP/1.1 default
#: anyway. Anything else appearing here is a regression.
COSMETIC_HEADERS = {"user-agent", "connection"}


class Echo:
    """A keep-alive HTTP/1.1 server that records the raw request bytes.

    ``hang=True`` reads the request and never answers, which is the only faithful
    way to reach the 124 branch: a closed socket produces a connection error
    (rc 1), not a timeout.
    """

    def __init__(self, status: int = 200, body: str = OK_BODY, hang: bool = False):
        self.status, self.body, self.hang = status, body, hang
        self.requests: list[bytes] = []
        self.connections = 0
        self._release: asyncio.Event | None = None
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> str:
        self._release = asyncio.Event()
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def stop(self) -> None:
        """Deliberately does NOT await ``wait_closed()``.

        On 3.12 that waits for every connection handler to finish, so a client
        this module failed to close would turn a red test into a hang — worse than
        the failure it is hiding. ``asyncio.run`` cancels the handlers at loop
        exit; one zero-sleep lets a released hung handler unwind first.
        """
        self._release.set()
        self._server.close()
        await asyncio.sleep(0)

    async def _handle(self, reader, writer) -> None:
        self.connections += 1
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = 0
                for line in head.decode().split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        length = int(line.split(":", 1)[1])
                self.requests.append(head + await reader.readexactly(length))
                if self.hang:
                    await self._release.wait()
                    return
                payload = self.body.encode()
                writer.write(
                    f"HTTP/1.1 {self.status} X\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, OSError):
            pass
        finally:
            writer.close()


def parse(raw: bytes) -> tuple[str, dict[str, str], bytes]:
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    return lines[0], headers, body


async def _one(url: str, transport: str, command: str = "pwd",
               timeout_s: float = 30.0) -> ExecResult:
    session = await open_session(transport, timeout_s)
    try:
        return await exec_once(
            session, transport, url, "tok", "sb-1", "agent-sandbox-system", 8000,
            command, timeout_s,
        )
    finally:
        await close_session(session)


async def _both(echo: Echo, **kw) -> tuple[ExecResult, ExecResult]:
    """Both transports through the SAME server, so even ``Host`` is comparable."""
    url = await echo.start()
    results = [await _one(url, t, **kw) for t in TRANSPORTS]
    await echo.stop()
    return results[0], results[1]


def fields(r: ExecResult) -> tuple:
    """Everything except the wall clock, which cannot be equal by construction."""
    return (r.return_code, r.stdout, r.stderr)


# --------------------------------------------------------------- wire identity


def test_transports_send_identical_requests():
    echo = Echo()
    asyncio.run(_both(echo, command="ls -a /tmp"))

    (line_a, head_a, body_a), (line_b, head_b, body_b) = map(parse, echo.requests)
    assert line_a == line_b == "POST /execute HTTP/1.1"
    assert body_a == body_b == b'{"command":"bash -c \'ls -a /tmp\'"}'
    assert {k: head_a[k] for k in SEMANTIC_HEADERS} == {
        k: head_b[k] for k in SEMANTIC_HEADERS
    }
    differing = {
        k for k in set(head_a) | set(head_b) if head_a.get(k) != head_b.get(k)
    }
    assert differing <= COSMETIC_HEADERS, differing


def test_body_matches_what_httpx_json_would_send():
    """The scored TB2 path posts ``json=payload``; this module posts bytes.

    Pinned against httpx itself rather than against a literal, so an httpx change
    to its JSON convention shows up here instead of silently making the density
    curve incomparable with sandbox.py:1025.
    """
    command = "echo $((6*7))"
    payload = {"command": f"bash -c {sandbox._shell_quote(command)}"}
    assert exec_client._encode_body(command) == httpx.Request(
        "POST", "http://x/execute", json=payload
    ).content


def test_shell_quoting_is_the_sandbox_one():
    """This module keeps a copy of ``_shell_quote`` (sandbox.py imports it, so the
    reverse import would cycle). The copy is only safe while it agrees."""
    for raw in ["pwd", "a'b", "$(id)", 'say "hi"', "it's a 'test'", "x\ny"]:
        assert exec_client._shell_quote(raw) == sandbox._shell_quote(raw)


def test_authorization_omitted_without_a_token():
    assert "Authorization" not in exec_client._headers("", "sb", "ns", 8000)
    assert exec_client._headers("t", "sb", "ns", 8000)["Authorization"] == "Bearer t"


# ------------------------------------------------------------ outcome identity


def test_success_is_identical_on_both():
    echo = Echo()
    a, b = asyncio.run(_both(echo))
    assert fields(a) == fields(b) == (0, "/app\n", "")
    assert a.duration_s > 0 and b.duration_s > 0


def test_non_2xx_maps_to_1_on_both():
    echo = Echo(status=404, body='{"detail":"no such sandbox"}')
    a, b = asyncio.run(_both(echo))
    assert fields(a) == fields(b)
    assert a.return_code == 1
    assert a.stdout == ""
    assert a.stderr == 'Sandbox router error: 404 {"detail":"no such sandbox"}'


def test_exit_code_and_stderr_come_from_the_body():
    echo = Echo(body='{"stdout":"out","stderr":"boom","exit_code":2}')
    a, b = asyncio.run(_both(echo))
    assert fields(a) == fields(b) == (2, "out", "boom")


def test_unparseable_200_is_an_error_not_a_pass():
    echo = Echo(body="<html>gateway</html>")
    a, b = asyncio.run(_both(echo))
    assert a.return_code == b.return_code == 1
    assert a.stderr.startswith("Sandbox exec error: JSONDecodeError")


def test_hung_connection_maps_to_124_on_both(monkeypatch):
    """A hang is the timeout path. The pad is shrunk for the test's sake; its
    production value is pinned separately by ``test_timeout_pad_is_sandbox_pys``."""
    monkeypatch.setattr(exec_client, "_TIMEOUT_PAD_S", 0.05)
    echo = Echo(hang=True)
    a, b = asyncio.run(_both(echo, command="sleep 999", timeout_s=0.0))
    assert fields(a) == fields(b)
    assert a.return_code == 124
    assert a.stderr == "Sandbox exec timed out after 0.0s: sleep 999"
    assert len(echo.requests) == 2  # both did reach the server before giving up


def test_timeout_pad_is_sandbox_pys():
    """sandbox.py:1040 sends ``timeout=timeout_sec + 5``. Same pad or the two paths
    give up at different deadlines and their failure counts stop being comparable."""
    assert exec_client._TIMEOUT_PAD_S == 5.0


# ------------------------------------------------------------------- one client


def _counting(real, built: list):
    def spy(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)

    return spy


async def _five_execs(transport: str) -> Echo:
    echo = Echo()
    url = await echo.start()
    session = await open_session(transport, 30.0)
    try:
        for _ in range(5):
            r = await exec_once(
                session, transport, url, "tok", "sb-1", "ns", 8000, "pwd", 30.0
            )
            assert r.return_code == 0
    finally:
        await close_session(session)
    await echo.stop()
    return echo


def test_one_session_per_open_session_and_one_connection(monkeypatch):
    """The whole reason this module exists: no client construction per request.

    Two independent witnesses — the constructor is called once, and the server
    sees one TCP connection for all five execs (keep-alive reuse, which a
    per-request client cannot achieve).
    """
    for transport, module, attr in (
        ("aiohttp", aiohttp, "ClientSession"),
        ("httpx", httpx, "AsyncClient"),
    ):
        built: list = []
        monkeypatch.setattr(module, attr, _counting(getattr(module, attr), built))
        echo = asyncio.run(_five_execs(transport))
        assert built == [1], f"{transport} built {len(built)} clients"
        assert len(echo.requests) == 5
        assert echo.connections == 1, f"{transport} opened {echo.connections} sockets"


# ---------------------------------------------------------------- availability


def test_transport_available():
    assert transport_available("aiohttp") and transport_available("httpx")
    assert not transport_available("curl")


def test_unknown_transport_aborts_rather_than_returning_a_code():
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(open_session("curl", 30.0))

    async def bad():
        session = await open_session("httpx", 1.0)
        try:
            with pytest.raises(KeyError):
                await exec_once(
                    session, "curl", "http://127.0.0.1:1", "t", "s", "n", 1, "pwd", 1.0
                )
        finally:
            await close_session(session)

    asyncio.run(bad())


def test_missing_transport_module_is_reported_not_guessed(monkeypatch):
    monkeypatch.setattr(exec_client, "aiohttp", None)
    assert not transport_available("aiohttp")
    with pytest.raises(RuntimeError, match="httpx"):
        asyncio.run(open_session("aiohttp", 30.0))


def test_exec_result_json_shape():
    """``stderr`` defaults so a caller can build the three documented fields."""
    r = ExecResult(return_code=0, stdout="x", duration_s=1.0)
    assert r.stderr == ""
    assert json.dumps(r.__dict__)  # plain, serialisable, frozen dataclass
