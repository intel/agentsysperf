#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Two transports, one request.

``config.transport`` exists so the density driver can pay 73 µs of driver CPU per
POST instead of 744 µs. The saving is only usable if picking a transport changes
nothing else, because the scored Terminal-Bench path runs through this same
``exec()`` on httpx: if aiohttp altered the command the pod executes, the router
the request addresses, or how a failure is counted, a density curve and a scored
run would not be comparable — and the comparison, not merely the latency, would be
void.

So this file pins the equivalence rather than the speed (that number is measured in
``test_exec_client.py``, against a pinned client and rusage deltas):

* identical ``EnvironmentResult`` for 200, 404 and a hung router;
* byte-identical body and an identical routing header set, with the only permitted
  difference being the ``User-Agent``/``Connection`` each library adds for itself;
* a default config still on today's httpx client, so no existing caller moved;
* the per-loop client rebuild intact on both branches — the defect it fixes
  ("Event loop is closed" on the second ``asyncio.run``) is transport-independent.

``Echo`` and ``parse`` come from ``test_exec_client.py`` rather than being
copied: the point of the request-bytes test is that both paths agree with ONE
recorded wire format, and two servers could drift apart.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from agentsysperf.benchmarks.environments import exec_client
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
    _detached,
    _shell_quote,
)
from agentsysperf.benchmarks.environments.test_exec_client import Echo, parse

TRANSPORTS = ("httpx", "aiohttp")

#: A pod that ran the command and failed it: rc, stdout and stderr all non-default,
#: so a transport that dropped one of them cannot pass by returning zeros.
OK_BODY = json.dumps({"exit_code": 3, "stdout": "out\n", "stderr": "warn\n"})

#: Headers each library adds on its own behalf. Everything else must match: the
#: router routes on X-Sandbox-ID/Namespace/Port and admits on Authorization.
_LIBRARY_HEADERS = {"user-agent", "accept", "accept-encoding", "connection"}


def _env(transport: str, url: str) -> SandboxPodEnvironment:
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(
            router_url=url, router_token="tok", namespace="agent-sandbox-system",
            pod_port=8000, transport=transport,
        )
    )
    env._sandbox_id = "sb-1"  # normally set by the claim
    return env


async def _exec_both(echo: Echo, command: str = "pwd", timeout_sec: float = 30.0):
    """Run the same exec through both transports against ONE server, in order."""
    url = await echo.start()
    out = {}
    for transport in TRANSPORTS:
        env = _env(transport, url)
        try:
            out[transport] = await env.exec(command, timeout_sec=timeout_sec)
        finally:
            await exec_client.close_session(await env._session())
    await echo.stop()
    return out


# ── identical results ───────────────────────────────────────────────────────

def test_both_transports_report_the_same_successful_exec():
    """rc, stdout and stderr all come from the pod's JSON, on either library."""
    results = asyncio.run(_exec_both(Echo(body=OK_BODY)))
    assert results["httpx"] == results["aiohttp"]
    assert (results["httpx"].return_code, results["httpx"].stdout) == (3, "out\n")
    assert results["httpx"].stderr == "warn\n"


def test_both_transports_count_a_router_error_as_one_failure():
    """404 -> rc 1 with the status in stderr.

    httpx raises on any non-2xx and aiohttp only at >= 400, and aiohttp's own
    ``raise_for_status`` releases the body — so the two agree here only because the
    status decision is made once, above both, and the text is kept.
    """
    results = asyncio.run(_exec_both(Echo(status=404, body="no such sandbox")))
    assert results["httpx"] == results["aiohttp"]
    assert results["httpx"].return_code == 1
    assert results["httpx"].stderr.startswith("Sandbox router error: 404")
    assert "no such sandbox" in results["httpx"].stderr


def test_both_transports_report_a_hung_router_as_124(monkeypatch):
    """124 is `timeout`'s code and what a Harbor trial reads as "the pod hung".

    The +5 s pad is shortened here so the test does not sleep through it twice;
    that the pad is really 5.0 s — the value that keeps this path identical to the
    scored TB2 one — is asserted below rather than waited for. A hung server is the
    only faithful way in: a closed socket is a connection error (rc 1).
    """
    assert exec_client._TIMEOUT_PAD_S == 5.0, "the pad sandbox.py used to inline"
    monkeypatch.setattr(exec_client, "_TIMEOUT_PAD_S", 0.2)

    results = asyncio.run(_exec_both(Echo(hang=True), timeout_sec=0.05))
    assert results["httpx"] == results["aiohttp"]
    assert results["httpx"].return_code == 124
    assert "timed out after 0.05s" in results["httpx"].stderr


# ── identical bytes ─────────────────────────────────────────────────────────

def test_the_pod_executes_the_same_string_whichever_library_posted_it():
    """The request is built once, for both — so a transport switch cannot change
    what runs in the pod or which sandbox the router sends it to."""
    echo = Echo(body=OK_BODY)
    asyncio.run(_exec_both(echo, command="echo 'it worked'"))

    assert len(echo.requests) == 2, "one POST each"
    (line_h, head_h, body_h), (line_a, head_a, body_a) = (
        parse(raw) for raw in echo.requests)

    assert line_h == line_a == "POST /execute HTTP/1.1"
    assert body_h == body_a
    # The caller's command, inside the background-safe wrapper (sandbox._detached).
    wrapped = _detached("echo 'it worked'", 30.0)     # _exec_both's timeout
    assert json.loads(body_h) == {"command": f"bash -c {_shell_quote(wrapped)}"}
    differ = {k for k in set(head_h) | set(head_a) if head_h.get(k) != head_a.get(k)}
    assert differ <= _LIBRARY_HEADERS, f"{differ} is not the library's own doing"
    assert head_h["x-sandbox-id"] == head_a["x-sandbox-id"] == "sb-1"
    assert head_h["x-sandbox-namespace"] == "agent-sandbox-system"
    assert head_h["x-sandbox-port"] == "8000"
    assert head_h["authorization"] == head_a["authorization"] == "Bearer tok"
    assert head_h["content-length"] == head_a["content-length"], "one JSON encoder"


def test_the_caller_s_timeout_and_ids_reach_exec_once_unchanged(monkeypatch):
    """Including ``timeout_sec=None``, which is how Harbor's agents call this.

    That case is not the signature default: an explicit None overrode it and
    ``timeout_sec + 5`` raised ``TypeError: NoneType + int``, which Harbor printed
    as "Sandbox exec error" — a harness bug attributed to the cluster. Routing the
    arithmetic through exec_client must not reintroduce it.
    """
    seen: list[tuple] = []

    async def fake_exec_once(*args, **kw):
        seen.append(args)
        return exec_client.ExecResult(return_code=0, stdout="", duration_s=0.0)

    monkeypatch.setattr(exec_client, "exec_once", fake_exec_once)
    env = _env("aiohttp", "http://router")

    async def _go():
        try:
            return await env.exec("pwd", timeout_sec=None)
        finally:
            await exec_client.close_session(await env._session())

    result = asyncio.run(_go())

    assert result.return_code == 0
    _session, transport, url, token, sandbox_id, ns, port, cmd, timeout_s = seen[0]
    assert (transport, url, token) == ("aiohttp", "http://router", "tok")
    assert (sandbox_id, ns, port, cmd) == ("sb-1", "agent-sandbox-system", 8000,
                                           _detached("pwd", 120.0))
    assert timeout_s == SandboxPodEnvironment.DEFAULT_EXEC_TIMEOUT_SEC == 120.0


# ── nothing moved for the existing callers ──────────────────────────────────

def test_a_default_config_still_posts_with_the_same_httpx_client():
    """TB2 and streams construct the config without naming a transport."""
    assert SandboxEnvironmentConfig(router_url="http://router").transport == "httpx"

    env = _env("httpx", "http://router")

    async def _pair() -> tuple[Any, Any]:
        return await env._session(), env._http()

    session, direct = asyncio.run(_pair())
    assert session is direct, "the httpx branch is _http(), not a second client"
    assert isinstance(session, httpx.AsyncClient)
    assert session.timeout == httpx.Timeout(300.0)
    assert session.trust_env is False, "a proxy from the environment would reroute"


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_the_per_loop_client_rebuild_holds_on_both_transports(transport):
    """A client is bound to the loop that built it, and every loop gets its own
    (``start()``, the verifier and the sync wrapper's loop are three). aiohttp's
    ``ClientSession`` binds for the same reason httpx's client does."""
    env = _env(transport, "http://router")

    async def once() -> Any:
        first = await env._session()
        assert await env._session() is first, "one loop keeps one client"
        await exec_client.close_session(first)
        return first

    assert asyncio.run(once()) is not asyncio.run(once())


def test_an_unknown_transport_aborts_instead_of_being_a_pod_failure():
    """A typo raises out of the dispatch rather than becoming a return code.

    The client itself still falls back to httpx (anything that is not ``aiohttp``
    takes ``_http()`` verbatim, which is what keeps the existing callers exactly
    where they were), so the abort lands one line later, in ``exec_once``'s
    transport lookup — before any request goes out.
    """
    env = _env("aiohtttp", "http://router")
    with pytest.raises(KeyError, match="aiohtttp"):
        asyncio.run(env.exec("pwd", timeout_sec=1.0))


# ── a background process cannot wedge the pod ────────────────────────────────

def _as_the_runtime_runs_it(command: str, timeout_sec: float = 10.0):
    """What python-runtime-sandbox's /execute does with our body: shlex.split, then
    subprocess.run(capture_output=True) with no timeout of its own."""
    import shlex
    import subprocess
    body = json.loads(exec_client._encode_body(_detached(command, timeout_sec)))
    return subprocess.run(shlex.split(body["command"]), capture_output=True, text=True,
                          timeout=30)


def test_a_command_that_backgrounds_a_service_returns_at_once():
    # 2026-10-15: hf-model-inference backgrounded a Flask app; with bare
    # capture_output the call never returned and every later /execute hung.
    import time
    t = time.monotonic()
    p = _as_the_runtime_runs_it("sleep 30 & echo started")
    assert time.monotonic() - t < 5
    assert (p.returncode, p.stdout.strip()) == (0, "started")


def test_the_wrapper_keeps_exit_code_streams_and_quoting():
    p = _as_the_runtime_runs_it("x='a b'; echo \"$x\" $((6*7)); echo err >&2; exit 3")
    assert (p.returncode, p.stdout.strip(), p.stderr.strip()) == (3, "a b 42", "err")


def test_a_command_past_its_timeout_is_ended_in_the_pod_with_124():
    p = _as_the_runtime_runs_it("sleep 20", timeout_sec=1)
    assert p.returncode == 124
