#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One event loop per environment for the synchronous callers.

``SyncEnvironmentWrapper`` used to run every call in a fresh ``asyncio.run``, so the
sandbox backend built a new HTTP client, and a new connection, for every exec:
about 40 ms per exec against about 2 ms on one loop, inside every ``act`` command
span of the LiteLLM agent and every probe read. What has to hold now:

* the agent's commands and the probe reads on one environment share one client and
  one TCP connection, on both transports;
* teardown closes that client and stops the loop's thread;
* a call in flight when the task is cancelled still ends in TaskCancelled, and
  only once the work it handed to a thread has ended; the canceller does not wait;
* a backend that cannot be weakly referenced, and a call made from the loop's own
  thread, still run (on a fresh loop, as before);
* the keep-alive expiry is shorter than the router's idle timeout.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
import types
import warnings

import aiohttp
import httpx
import pytest

from agentsysperf import run_driver
from agentsysperf.benchmarks.environments import base, exec_client
from agentsysperf.benchmarks.environments.base import (
    EnvironmentResult,
    StandaloneEnvironment,
    SyncEnvironmentWrapper,
    TaskCancelled,
    cancel_environment,
    close_environment_loop,
)
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)
from agentsysperf.benchmarks.environments.test_exec_client import Echo
from agentsysperf.benchmarks.harbor_adapter import HarborAdapter

TRANSPORTS = ("httpx", "aiohttp")


def _env_loop_threads() -> list:
    return [t for t in threading.enumerate() if t.name == "agentsysperf-env-loop"]


@pytest.fixture
def echo():
    """An Echo server on its own thread's loop, so sync code can call it."""
    loop = asyncio.new_event_loop()
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    server = Echo(body='{"stdout":"","stderr":"","exit_code":0}')
    url = asyncio.run_coroutine_threadsafe(server.start(), loop).result(5)
    yield server, url
    asyncio.run_coroutine_threadsafe(server.stop(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)
    th.join(5)
    loop.close()


def _pod(transport: str, url: str) -> SandboxPodEnvironment:
    env = SandboxPodEnvironment(SandboxEnvironmentConfig(router_url=url, transport=transport))
    env._sandbox_id = "sb-1"        # normally set by the claim
    env._pod_node_cache = "node-a"  # keeps the probe read off the Kubernetes API
    return env


def _teardown(env) -> None:
    HarborAdapter._teardown_environment(HarborAdapter.__new__(HarborAdapter), env)


def _counting(module, attr: str, built: list, monkeypatch) -> None:
    real = getattr(module, attr)

    def spy(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, attr, spy)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_commands_and_probe_reads_share_one_client_and_one_connection(
        transport, echo, monkeypatch):
    """The measured defect: a client, and a connection, per synchronous exec.

    Two wrappers, as in a real task: the agent loop's own, and the one
    ``phase_spans`` binds for the probe reads. Neither may build a client per call.
    """
    server, url = echo
    built: list = []
    module, attr = (httpx, "AsyncClient") if transport == "httpx" else (aiohttp, "ClientSession")
    _counting(module, attr, built, monkeypatch)
    env = _pod(transport, url)
    agent = SyncEnvironmentWrapper(env)
    for _ in range(5):
        assert agent.exec("true", timeout_sec=10).return_code == 0
    for _ in range(3):
        SyncEnvironmentWrapper(env).net_counters()
    _teardown(env)

    assert built == [1], f"{transport} built {len(built)} clients for 8 calls"
    assert len(server.requests) == 8
    assert server.connections == 1, f"{transport} opened {server.connections} sockets"


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_teardown_closes_the_client_and_stops_the_loop_thread(transport, echo):
    _, url = echo
    before = len(_env_loop_threads())
    env = _pod(transport, url)
    SyncEnvironmentWrapper(env).exec("true", timeout_sec=10)
    (client,) = env._clients.values()
    assert len(_env_loop_threads()) == before + 1

    _teardown(env)

    closed = client.is_closed if transport == "httpx" else client.closed
    assert closed, "the client the commands used must be closed, on its own loop"
    assert len(_env_loop_threads()) == before, "the loop's thread outlived teardown"


def test_a_later_call_after_teardown_gets_a_fresh_loop():
    env = StandaloneEnvironment()
    try:
        SyncEnvironmentWrapper(env).exec("true")
        close_environment_loop(env)
        assert SyncEnvironmentWrapper(env).exec("echo again").stdout.strip() == "again"
    finally:
        close_environment_loop(env)
        env.cleanup()


class _Hangs:
    """A backend whose exec does not return until the loop is torn down."""

    def __init__(self) -> None:
        self.entered = threading.Event()

    async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
        self.entered.set()
        await asyncio.Event().wait()


def test_a_call_in_flight_at_cancellation_ends_in_task_cancelled():
    """cancel_task marks the environment and tears it down from the driver's thread.

    The agent's call is then blocked on the environment loop; closing that loop
    must release it as TaskCancelled, not leave it waiting and not hand the agent
    loop an ordinary error to treat as an observation.
    """
    env = _Hangs()
    outcome: dict = {}

    def agent() -> None:
        try:
            SyncEnvironmentWrapper(env).exec("sleep 1000")
            outcome["r"] = "returned"
        except TaskCancelled:
            outcome["r"] = "cancelled"
        except BaseException as e:  # noqa: BLE001
            outcome["r"] = repr(e)

    th = threading.Thread(target=agent)
    th.start()
    assert env.entered.wait(5)
    cancel_environment(env)
    close_environment_loop(env)
    th.join(5)
    assert not th.is_alive()
    assert outcome["r"] == "cancelled"


@pytest.mark.parametrize("command_s, grace_s, unwound", [(1.5, 10.0, True), (3.0, 0.5, False)])
def test_cancel_task_returns_at_once_and_the_grace_window_still_decides(
        command_s, grace_s, unwound, tmp_path):
    """run_driver calls cancel_task, then gives the task's thread a grace window
    to end, and aborts the run (TaskOrphanedError) when it does not: a command
    still running would otherwise run beside the next task, its CPU in that task's
    rows. Closing the environment loop used to join a shutdown that waits for a
    StandaloneEnvironment command in flight, so cancel_task blocked for the whole
    command and the window bounded nothing. The canceller must return at once,
    and the task's thread must still end only once its command has, as it did
    when every call ran in its own asyncio.run."""
    env = StandaloneEnvironment(work_dir=tmp_path)
    adapter = HarborAdapter.__new__(HarborAdapter)
    adapter._live_tasks()["t1"] = (env, threading.Lock())
    marker = tmp_path / "running"
    before = len(_env_loop_threads())
    cancel_s: dict = {}

    class _TimedCancel:
        def cancel_task(self, task_id: str) -> bool:
            t = time.monotonic()
            try:
                return adapter.cancel_task(task_id)
            finally:
                cancel_s["s"] = time.monotonic() - t

    def task() -> None:
        SyncEnvironmentWrapper(env).exec(f"touch {marker}; sleep {command_s}", timeout_sec=60)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(task)
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists(), "the command never started"
        t0 = time.monotonic()
        ended = run_driver._cancel_and_wait(
            _TimedCancel(), types.SimpleNamespace(id="t1"), fut, grace_s)
        waited = time.monotonic() - t0

    assert cancel_s["s"] < 1.0, f"cancel_task blocked {cancel_s['s']:.2f}s on the command"
    assert ended is unwound
    if unwound:
        assert waited >= command_s - 0.5, "the task's thread ended before its command"
    else:
        assert waited < grace_s + 1.0, "the grace window no longer bounds the wait"
    assert isinstance(fut.exception(), TaskCancelled)  # in both, once the command ended
    assert len(_env_loop_threads()) == before, "the loop's thread outlived the task's"


def test_a_loop_whose_thread_work_never_returns_still_ends(monkeypatch):
    """A stopping loop waits for work handed to a thread for as long as
    asyncio.run would (300 s, scaled down here), and then ends anyway, and so does
    the cancelled call waiting for it. The canceller does not wait at all."""
    monkeypatch.setattr(base, "_LOOP_SHUTDOWN_TIMEOUT_S", 0.5)
    release = threading.Event()

    class _Stuck:
        def __init__(self) -> None:
            self.entered = threading.Event()

        async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
            self.entered.set()
            await asyncio.get_running_loop().run_in_executor(None, release.wait)

    env = _Stuck()
    outcome: dict = {}

    def agent() -> None:
        try:
            SyncEnvironmentWrapper(env).exec("x")
            outcome["r"] = "returned"
        except TaskCancelled:
            outcome["r"] = "cancelled"

    th = threading.Thread(target=agent)
    th.start()
    try:
        assert env.entered.wait(5)
        runner = base._environment_loop(env, start=False)
        cancel_environment(env)
        t0 = time.monotonic()
        close_environment_loop(env)
        assert time.monotonic() - t0 < 0.2, "the canceller waited on the loop"
        with pytest.warns(RuntimeWarning, match="did not finishing joining"):
            th.join(5)
            runner.thread.join(5)
        assert not th.is_alive() and not runner.thread.is_alive()
        assert time.monotonic() - t0 >= 0.4, "the shutdown did not wait for the work"
        assert outcome["r"] == "cancelled"
    finally:
        release.set()


class _NoWeakref:
    __slots__ = ("calls",)

    def __init__(self) -> None:
        self.calls = 0

    async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
        self.calls += 1
        return EnvironmentResult(stdout=command)


def test_a_backend_that_cannot_be_weakly_referenced_still_runs():
    before = len(_env_loop_threads())
    env = _NoWeakref()
    assert SyncEnvironmentWrapper(env).exec("x").stdout == "x"
    assert env.calls == 1
    assert len(_env_loop_threads()) == before, "it must not get a loop it can never release"


class _Reentrant:
    """A backend whose async reader calls the sync wrapper on itself."""

    async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
        return EnvironmentResult(stdout=command)

    async def net_counters(self):
        return SyncEnvironmentWrapper(self).exec("inner", timeout_sec=5).stdout


def test_a_call_from_the_loops_own_thread_does_not_wait_on_itself():
    env = _Reentrant()
    try:
        result: dict = {}
        th = threading.Thread(
            target=lambda: result.update(v=SyncEnvironmentWrapper(env).net_counters()))
        th.start()
        th.join(10)
        assert not th.is_alive(), "deadlocked on its own loop"
        assert result["v"] == "inner"
    finally:
        close_environment_loop(env)


def test_a_subprocess_backend_runs_on_the_loop_thread_and_leaves_none_behind(tmp_path):
    """The Docker backend's execs are asyncio subprocesses and StandaloneEnvironment's
    are executor threads; both now run on the environment loop's thread."""

    class _Subprocess:
        async def exec(self, command, timeout_sec=120.0, cwd=None, env=None):
            p = await asyncio.create_subprocess_exec(
                "bash", "-c", command, stdout=asyncio.subprocess.PIPE)
            out, _ = await p.communicate()
            return EnvironmentResult(stdout=out.decode(), return_code=p.returncode)

    before = {t.ident for t in threading.enumerate()}
    for env in (_Subprocess(), StandaloneEnvironment(work_dir=tmp_path)):
        w = SyncEnvironmentWrapper(env)
        assert w.exec("echo one; exit 3").return_code == 3
        assert w.exec("echo two").stdout.strip() == "two"
        close_environment_loop(env)
    deadline = time.monotonic() + 5
    while {t.ident for t in threading.enumerate()} - before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not {t.ident for t in threading.enumerate()} - before, "a thread outlived teardown"


def test_the_loop_is_shared_by_every_wrapper_of_one_environment_only():
    a, b = StandaloneEnvironment(), StandaloneEnvironment()
    try:
        SyncEnvironmentWrapper(a).exec("true")
        SyncEnvironmentWrapper(a).exec("true")
        SyncEnvironmentWrapper(b).exec("true")
        loop_a = base._environment_loop(a, start=False)
        loop_b = base._environment_loop(b, start=False)
        assert loop_a is not None and loop_b is not None and loop_a is not loop_b
    finally:
        for env in (a, b):
            close_environment_loop(env)
            env.cleanup()


# ── keep-alive must never race the router's idle timeout ────────────────────

#: uvicorn's default ``timeout_keep_alive``; the Python sandbox-router runs under it.
_UVICORN_KEEPALIVE_S = 5.0


def test_an_idle_connection_is_retired_before_the_router_closes_it():
    """A client that keeps a connection as long as the server does (httpx's default
    is 5 s, aiohttp's 15 s) sends some requests onto a socket the server is closing,
    and those execs fail with rc 1. Measured against uvicorn: 24 of 120 httpx execs
    sent within 3 ms of the server's timeout. The pool settings are checked here
    because the race itself needs a sweep of real sleeps around the timeout."""
    assert exec_client.KEEPALIVE_S < _UVICORN_KEEPALIVE_S

    async def check() -> None:
        h = await exec_client.open_session("httpx", 30.0)
        a = await exec_client.open_session("aiohttp", 30.0)
        try:
            assert h._transport._pool._keepalive_expiry == exec_client.KEEPALIVE_S
            assert a.connector._keepalive_timeout == exec_client.KEEPALIVE_S
        finally:
            await exec_client.close_session(h)
            await exec_client.close_session(a)

    asyncio.run(check())


def test_warm_builds_the_shared_ssl_context_and_is_safe_inside_a_loop():
    """exec_client.warm pays the httpx path's first-use costs at the factory, before
    any task. Inside a running loop it cannot run anyio's backend once, and must
    not leave a coroutine unawaited trying."""
    exec_client.ssl_context.cache_clear()
    exec_client.warm()
    assert exec_client.ssl_context.cache_info().currsize == 1

    async def inside() -> None:
        exec_client.warm()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asyncio.run(inside())


def test_the_pods_client_keeps_httpxs_own_pool_limits():
    async def get():
        env = _pod("httpx", "http://router.invalid")
        client = env._http()
        await client.aclose()
        return client

    pool = asyncio.run(get())._transport._pool
    assert (pool._max_connections, pool._max_keepalive_connections) == (100, 20)
