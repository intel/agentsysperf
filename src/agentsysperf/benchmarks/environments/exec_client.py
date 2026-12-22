#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The two exec transports the density driver can post ``/execute`` with.

This module exists for one measured number. Pinned client, echo server in a
separate process, ``resource.getrusage`` deltas over 12,000 requests: one POST
costs **73.3 µs of driver CPU on aiohttp and 744 µs on httpx** at concurrency 16,
and at concurrency 64 aiohttp is flat (72.1 µs) while httpx has degraded to
1137 µs. At the d400 target of 36,960 exec/s that is the difference between a
6-process driver (3.93 cores) and a 24-process one (20.4 cores) — i.e. between
the instrument fitting in the driver node's free cores and the instrument being
the bottleneck it is supposed to be measuring.

Two functions and a dict lookup, deliberately. A Protocol or a base class over a
two-case dispatch would be an abstraction over nothing, and it would bury the
single property that makes the choice safe:

**both transports must put the same request on the wire.** The scored
Terminal-Bench path runs through ``benchmarks/environments/sandbox.py:1025-1058``
on httpx. If picking a transport also changed the request, an aiohttp density
curve would not be comparable with anything measured on the scored path — the pod
would be executing a different string, or the router would be addressing a
different sandbox — and the comparison, not merely the latency, would be void.
So the URL, the body bytes and the header set are built ONCE here and handed to
both libraries as **raw bytes**; the only wire difference left is the
``User-Agent`` and ``Connection`` each library adds for itself, and
``test_exec_client.py`` pins exactly that difference.

Handing over raw bytes is not fastidiousness. ``json=`` is not one encoding:
httpx serializes with compact separators (``httpx._content.encode_json``) and
aiohttp with ``json.dumps`` defaults, so the same payload goes out as 15 bytes on
one and 16 on the other, with two different ``Content-Length`` values. One
encoder here removes that, and keeps the httpx path byte-identical to what
sandbox.py sends today.

Sizing note, since a queue inside the instrument would be indistinguishable from
one in the cluster: aiohttp's default connector allows 100 connections with no
per-host cap, above the 67 agents a d400 shard drives, so nothing here serializes
before the router does.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from dataclasses import dataclass
from typing import Any

try:  # aiohttp is not a declared dependency of this package — see transport_available
    import aiohttp
except ImportError:  # pragma: no cover - both are installed here
    aiohttp = None

try:
    import httpx
except ImportError:  # pragma: no cover - both are installed here
    httpx = None

#: The wall-clock pad sandbox.py:1040 puts on top of the caller's command budget
#: (``timeout=timeout_sec + 5``): the transport gives up strictly later than the
#: command's own allowance, so a slow command comes back as a result rather than
#: as a client abort. Named rather than inlined only so both transports
#: demonstrably use the *same* pad; the value must stay 5.0 or the httpx path
#: stops matching the scored TB2 path.
_TIMEOUT_PAD_S = 5.0


@dataclass(frozen=True)
class ExecResult:
    """One ``/execute`` round trip, timed around the POST.

    ``duration_s`` on the 124 path is how long the *client* waited, not how long
    the pod ran — nothing is known about the pod after a timeout.
    """

    return_code: int
    stdout: str
    duration_s: float
    #: Present although the design listed three fields: sandbox.py's ``exec``
    #: returns ``EnvironmentResult(stdout, stderr, return_code)`` and both of its
    #: failure branches carry their whole explanation in stderr ("Sandbox exec
    #: timed out after ...", "Sandbox router error: 404 ..."). Dropping it would
    #: make this module unusable as that method's dispatch target without
    #: changing what a Harbor agent sees when a task fails.
    stderr: str = ""


def transport_available(name: str) -> bool:
    """Whether ``name`` can actually be opened in this interpreter.

    aiohttp is not in ``pyproject.toml``; it is here transitively via
    ``kubernetes`` and ``litellm``. The transport A/B gate therefore has to be
    able to report the default transport as *unavailable* — a skip with a reason
    — instead of discovering it at shard start, mid-window.
    """
    return {"aiohttp": aiohttp, "httpx": httpx}.get(name) is not None


#: Seconds an idle connection may wait to be reused, on both transports. It has
#: to be shorter than the router's own idle timeout, so the client retires a
#: connection before the server can close it. The Python sandbox-router runs
#: under uvicorn, whose keep-alive timeout defaults to 5 s, which is also httpx's
#: default expiry (aiohttp's is 15 s): a request sent as the server's timer fires
#: is answered by a reset, and the exec fails with rc 1. Measured against uvicorn
#: with its timeout at 1 s and the gap between execs swept within 3 ms of it: at
#: each library's default expiry 24 of 120 httpx execs and 13 of 120 aiohttp execs
#: failed that way, and none of 120 on either with the expiry at 0.8 of the
#: server's (this value against uvicorn's default).
KEEPALIVE_S = 4.0


@functools.lru_cache(maxsize=None)
def ssl_context() -> Any:
    """The SSL context every httpx client here is built with, made once per process.

    Exactly httpx's own default for ``verify=True, trust_env=False`` (the certifi
    bundle), so TLS verification is unchanged. Shared because httpx otherwise
    builds that context, reading the CA bundle from disk, inside every
    ``AsyncClient()``: 37 ms measured here against 0.04 ms with this, and paid even
    when the router URL is plain http and no TLS is ever negotiated.
    """
    return httpx.create_ssl_context(trust_env=False)


def httpx_client(timeout_s: float) -> Any:
    """The httpx client sandbox.py and :func:`open_session` both post with.

    httpx's default pool limits, except the keep-alive expiry (``KEEPALIVE_S``).
    """
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s),
        trust_env=False,
        verify=ssl_context(),
        limits=httpx.Limits(
            max_connections=100, max_keepalive_connections=20,
            keepalive_expiry=KEEPALIVE_S,
        ),
    )


def warm() -> None:
    """Pay the httpx path's once-per-process costs now, before any task's clock.

    Each is paid by the first client or the first request in a process, so left
    to happen then they all land in the first task's ``admit`` (its runtime_ready
    poll) and in no later task's; run-streams has a first task per slot. Measured
    against a loopback server in its own process, the first request of the first
    task took 112 ms and of each later task 2.9 ms; after this, 3.8 ms. That is
    the shared SSL context (44 ms), one client, never used, whose transport
    imports httpcore (38 ms), and one pass through anyio's asyncio backend, which
    httpcore otherwise loads at its first request (26 ms). No socket is opened.
    aiohttp has no such first-request cost (2 ms against 1-2 ms after).
    """
    if httpx is None:
        return
    httpx_client(1.0)
    import anyio  # an httpx dependency: httpcore's async pool runs on it
    try:
        asyncio.get_running_loop()
    except RuntimeError:  # the usual case; inside a loop, the first request pays it
        asyncio.run(anyio.sleep(0))


async def open_session(transport: str, timeout_s: float) -> Any:
    """One long-lived client for one shard. Async because ``aiohttp.ClientSession``
    binds to the running loop at construction.

    Opening a client per request is precisely the httpx cost this module exists to
    avoid: it re-does TLS-less connect, connector setup and pool bookkeeping on
    every one of the 92 exec/s an agent generates. ``timeout_s`` sets the client
    default; every request in :func:`exec_once` overrides it explicitly, exactly
    as sandbox.py's client carries ``httpx.Timeout(300.0)`` and then passes a
    per-call timeout anyway.

    ``trust_env=False`` on both (aiohttp's default, httpx's is not): a proxy or
    ``NO_PROXY`` picked up from the environment would silently reroute every exec,
    which is the same class of defect as the IMDS probe that inverted a verdict.
    """
    if transport == "aiohttp" and aiohttp is not None:
        return aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout_s), trust_env=False,
            connector=aiohttp.TCPConnector(keepalive_timeout=KEEPALIVE_S),
        )
    if transport == "httpx" and httpx is not None:
        return httpx_client(timeout_s)
    raise RuntimeError(
        f"transport {transport!r} unavailable; available: "
        f"{[n for n in sorted(_POST) if transport_available(n)]}"
    )


async def close_session(session: Any) -> None:
    """Close whichever client :func:`open_session` returned.

    The signature carries no transport name, so pick by the method that exists:
    httpx calls it ``aclose``, aiohttp calls it ``close``.
    """
    closer = getattr(session, "aclose", None) or session.close
    await closer()


def _shell_quote(s: str) -> str:
    """Quote a string for ``bash -c '...'`` wrapping.

    A copy of sandbox.py:1346-1348 rather than an import of it, because sandbox.py
    imports *this* module for its dispatch — importing back would be a cycle. Four
    lines duplicated is the cheaper of the two defects, but the two must stay
    identical: this is the string the pod executes.
    """
    return "'" + s.replace("'", "'\\''") + "'"


def _encode_body(command: str) -> bytes:
    """The one JSON encoder both transports use.

    Reproduces ``httpx._content.encode_json`` (compact separators, no NaN) so the
    httpx path stays byte-identical to sandbox.py:1025's ``json=payload`` while
    the aiohttp path stops depending on ``json.dumps`` defaults.
    """
    payload = {"command": f"bash -c {_shell_quote(command)}"}
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _headers(token: str, sandbox_id: str, namespace: str, port: int) -> dict[str, str]:
    """sandbox.py:1026-1033's header set, in that order.

    ``Authorization`` is conditional there and conditional here: the router admits
    an unauthenticated request in some deployments, and sending ``Bearer `` with an
    empty token is a different request from sending none.
    """
    headers = {
        "Content-Type": "application/json",
        "X-Sandbox-ID": sandbox_id,
        "X-Sandbox-Namespace": namespace,
        "X-Sandbox-Port": str(port),
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def _post_aiohttp(
    session: Any, url: str, body: bytes, headers: dict[str, str], timeout_s: float
) -> tuple[int, str]:
    async with session.post(
        url, data=body, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout_s)
    ) as resp:
        return resp.status, await resp.text()


async def _post_httpx(
    session: Any, url: str, body: bytes, headers: dict[str, str], timeout_s: float
) -> tuple[int, str]:
    resp = await session.post(url, content=body, headers=headers, timeout=timeout_s)
    return resp.status_code, resp.text


#: The whole dispatch. Both helpers return ``(status, text)`` and neither calls
#: ``raise_for_status``, so the status decision is made once, below — which is the
#: only way the two can agree. Their own versions do not: httpx raises on any
#: non-2xx, aiohttp only at >= 400, and aiohttp's also releases the response body,
#: so the 404 text that goes into ``stderr`` would be gone.
_POST = {"aiohttp": _post_aiohttp, "httpx": _post_httpx}

#: Every aiohttp timeout (``ServerTimeoutError`` and its Connection/Socket
#: subclasses) derives from the builtin ``TimeoutError``, which is also
#: ``asyncio.TimeoutError`` on 3.12; httpx's ``TimeoutException`` derives from
#: ``HTTPError`` and has to be named separately or it falls through to the generic
#: branch and a timeout gets reported as rc 1.
_TIMEOUTS: tuple[type[BaseException], ...] = (TimeoutError,) + (
    (httpx.TimeoutException,) if httpx is not None else ()
)


async def exec_once(
    session: Any,
    transport: str,
    router_url: str,
    token: str,
    sandbox_id: str,
    namespace: str,
    port: int,
    command: str,
    timeout_s: float,
) -> ExecResult:
    """POST one command to the router and map the outcome exactly as sandbox.py does.

    The mapping is copied, not invented: timeout -> 124, non-2xx -> 1, anything
    else raised -> 1 (sandbox.py:1049-1063). A density point and a scored TB2 trial
    have to count a failure the same way or the two cannot be compared at all.

    An unknown ``transport`` raises here rather than becoming a return code — a
    typo in a config must abort, not be reported as the pod having failed.
    """
    post = _POST[transport]
    body = _encode_body(command)
    headers = _headers(token, sandbox_id, namespace, port)
    url = f"{router_url}/execute"

    started = time.monotonic()
    try:
        status, text = await post(
            session, url, body, headers, timeout_s + _TIMEOUT_PAD_S
        )
        duration_s = time.monotonic() - started
        if not 200 <= status < 300:
            return ExecResult(
                return_code=1,
                stdout="",
                duration_s=duration_s,
                stderr=f"Sandbox router error: {status} {text[:200]}",
            )
        data = json.loads(text)
        return ExecResult(
            return_code=data.get("exit_code", 0),
            stdout=data.get("stdout", ""),
            duration_s=duration_s,
            stderr=data.get("stderr", ""),
        )
    except _TIMEOUTS:
        return ExecResult(
            return_code=124,
            stdout="",
            duration_s=time.monotonic() - started,
            stderr=f"Sandbox exec timed out after {timeout_s}s: {command[:200]}",
        )
    except Exception as e:  # noqa: BLE001 — sandbox.py:1059 is equally blind, on purpose
        return ExecResult(
            return_code=1,
            stdout="",
            duration_s=time.monotonic() - started,
            stderr=f"Sandbox exec error: {type(e).__name__}: {e}",
        )
