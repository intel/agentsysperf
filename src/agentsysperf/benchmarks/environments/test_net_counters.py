#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``net_counters()``: the environment's own interface counters.

The invariant under test throughout is *never a zero where a read failed*. An
all-zero :class:`NetCounters` is indistinguishable from a genuinely idle phase,
so every unreadable path here has to produce ``None`` — the measurement then
emits no record instead of a fabricated one.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

from agentsysperf.benchmarks.environments.base import (
    EnvironmentResult,
    NetCounters,
    StandaloneEnvironment,
    SupportsNetCounters,
    SyncEnvironmentWrapper,
    parse_proc_net_dev,
    read_host_net_counters,
)
from agentsysperf.benchmarks.environments.harbor import HarborEnvironmentAdapter
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)

# A real dump from a container: two header lines, then lo and one veth.
PROC_NET_DEV = """\
Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo:  123456     789    0    0    0     0          0         0   123456     789    0    0    0     0       0          0
  eth0: 9876543   12345    1    2    0     0          0         0   543210    6789    3    4    0     0       0          0
"""


# ── The parser ──────────────────────────────────────────────────────────────

def test_receive_and_transmit_columns_are_read_from_the_right_offsets():
    c = parse_proc_net_dev(PROC_NET_DEV)
    assert c is not None
    assert (c.rx_bytes, c.rx_packets, c.rx_errors, c.rx_dropped) == (9876543, 12345, 1, 2)
    assert (c.tx_bytes, c.tx_packets, c.tx_errors, c.tx_dropped) == (543210, 6789, 3, 4)


def test_loopback_is_excluded():
    """A test suite talking to its own localhost server is not network."""
    c = parse_proc_net_dev(PROC_NET_DEV)
    assert c is not None
    assert c.interfaces == ("eth0",)
    assert c.rx_bytes == 9876543  # not 9876543 + 123456


def test_several_interfaces_are_summed():
    text = PROC_NET_DEV + (
        "  eth1:      10       1    0    0    0     0          0         0"
        "        20       2    0    0    0     0       0          0\n"
    )
    c = parse_proc_net_dev(text)
    assert c is not None
    assert c.interfaces == ("eth0", "eth1")
    assert c.rx_bytes == 9876543 + 10
    assert c.tx_bytes == 543210 + 20


def test_a_dump_with_no_usable_line_is_none():
    """Empty stdout, an error message, a truncated line — all unreadable."""
    assert parse_proc_net_dev("") is None
    assert parse_proc_net_dev("cat: /proc/net/dev: No such file or directory") is None
    assert parse_proc_net_dev("  eth0: 1 2 3\n") is None  # < 12 columns
    assert parse_proc_net_dev("  eth0: " + "x " * 12) is None  # non-numeric


def test_a_dump_with_only_loopback_is_none():
    """Not zero: an image with no veth tells us nothing about its network."""
    lines = PROC_NET_DEV.splitlines()
    assert parse_proc_net_dev("\n".join(lines[:3])) is None


# ── since() ─────────────────────────────────────────────────────────────────

def test_deltas_are_taken_per_counter():
    before = NetCounters(rx_bytes=100, tx_bytes=10, rx_packets=5)
    after = NetCounters(rx_bytes=350, tx_bytes=40, rx_packets=9)
    deltas = after.since(before)
    assert deltas is not None
    assert deltas["rx_bytes"] == 250
    assert deltas["tx_bytes"] == 30
    assert deltas["rx_packets"] == 4
    assert deltas["tx_dropped"] == 0


def test_a_counter_going_backwards_is_none():
    """The pod was replaced, or a pool pod was reused: the pair is unrelated.

    Reporting ``after - before`` here would be a negative byte count; reporting
    ``after`` alone would attribute another task's traffic to this span.
    """
    before = NetCounters(rx_bytes=1_000_000)
    after = NetCounters(rx_bytes=4_096)
    assert after.since(before) is None


def test_interfaces_are_not_diffed():
    """``interfaces`` is a label, not a counter — it must not join the arithmetic."""
    before = NetCounters(rx_bytes=1, interfaces=("eth0",))
    after = NetCounters(rx_bytes=2, interfaces=("eth0", "eth1"))
    deltas = after.since(before)
    assert deltas is not None
    assert "interfaces" not in deltas


# ── The host reader / StandaloneEnvironment ─────────────────────────────────

def test_the_host_reader_works_on_this_box():
    c = read_host_net_counters()
    assert c is not None, "Linux CI host must have /proc/net/dev"
    assert c.rx_bytes > 0


def test_the_standalone_backend_reports_host_counters(tmp_path):
    """For that backend the host *is* the environment (see the docstring caveat)."""
    env = StandaloneEnvironment(work_dir=tmp_path)
    c = asyncio.run(env.net_counters())
    assert c is not None
    assert isinstance(env, SupportsNetCounters)


# ── The Docker backend ──────────────────────────────────────────────────────

class _ScriptedHarborEnv:
    def __init__(self, stdout: str = PROC_NET_DEV, return_code: int = 0) -> None:
        self.stdout = stdout
        self.return_code = return_code
        self.commands: List[str] = []

    async def exec(self, **kw: Any) -> SimpleNamespace:
        self.commands.append(kw["command"])
        return SimpleNamespace(
            stdout=self.stdout, stderr="", return_code=self.return_code
        )


def _harbor(**kw: Any) -> tuple[HarborEnvironmentAdapter, _ScriptedHarborEnv]:
    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    rec = _ScriptedHarborEnv(**kw)
    adapter._harbor_env = rec
    return adapter, rec


def test_the_docker_backend_reads_the_containers_procfs():
    adapter, rec = _harbor()
    c = asyncio.run(adapter.net_counters())
    assert c is not None
    assert c.rx_bytes == 9876543
    assert rec.commands == ["cat /proc/net/dev"]


def test_the_docker_backend_returns_none_before_start():
    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    assert asyncio.run(adapter.net_counters()) is None


def test_the_docker_backend_returns_none_on_a_failed_read():
    adapter, _ = _harbor(stdout="", return_code=1)
    assert asyncio.run(adapter.net_counters()) is None


def test_the_docker_backend_swallows_an_exec_failure():
    """A dead container must not take the span's other measurements with it."""

    class _Broken:
        async def exec(self, **kw: Any) -> Any:
            raise RuntimeError("container is gone")

    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    adapter._harbor_env = _Broken()
    assert asyncio.run(adapter.net_counters()) is None


def test_the_docker_backend_advertises_the_capability():
    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    assert isinstance(adapter, SupportsNetCounters)


# ── The Kubernetes sandbox backend ──────────────────────────────────────────

class _FakeResponse:
    """``status_code``/``text``, the two attributes ``exec_client`` reads.

    The status decision moved out of httpx and into ``exec_client.exec_once`` so
    the aiohttp and httpx paths cannot disagree on what a 404 means.
    """

    status_code = 200

    def __init__(self, stdout: str, exit_code: int) -> None:
        self.text = json.dumps(
            {"stdout": stdout, "stderr": "", "exit_code": exit_code})


class _ScriptedHTTP:
    def __init__(self, stdout: str = PROC_NET_DEV, exit_code: int = 0) -> None:
        self.stdout = stdout
        self.exit_code = exit_code
        self.payloads: List[Dict[str, Any]] = []

    async def post(self, url: str, **kw: Any) -> _FakeResponse:
        # ``content=`` raw bytes: exec_client encodes the body once so both
        # transports send identical bytes. Decoded here, so this fixture inspects
        # what the pod would actually receive.
        self.payloads.append(json.loads(kw["content"]))
        return _FakeResponse(self.stdout, self.exit_code)


def _sandbox(started: bool = True, **kw: Any):
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(
            router_url="http://router", provision="image", image="task:latest"
        )
    )
    if started:
        env._sandbox_id = "asp-fake"
    http = _ScriptedHTTP(**kw)
    env._http = lambda: http  # type: ignore[method-assign]
    return env, http


def test_the_pod_backend_reads_its_own_netns():
    env, http = _sandbox()
    c = asyncio.run(env.net_counters())
    assert c is not None
    assert c.rx_bytes == 9876543
    assert "cat /proc/net/dev" in http.payloads[0]["command"]


def test_the_pod_backend_returns_none_before_start():
    env, http = _sandbox(started=False)
    assert asyncio.run(env.net_counters()) is None
    assert http.payloads == [], "must not call /execute without a sandbox id"


def test_the_pod_backend_returns_none_on_a_failed_read():
    env, _ = _sandbox(stdout="", exit_code=1)
    assert asyncio.run(env.net_counters()) is None


def test_the_pod_backend_advertises_the_capability():
    env, _ = _sandbox()
    assert isinstance(env, SupportsNetCounters)


# ── The sync bridge the measurement uses ────────────────────────────────────

class _AsyncOnlyBackend:
    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        return EnvironmentResult()

    async def net_counters(self) -> Optional[NetCounters]:
        return parse_proc_net_dev(PROC_NET_DEV)

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


def test_the_sync_wrapper_reads_counters_without_an_event_loop():
    """The Measurement protocol is synchronous; the backends are not."""
    c = SyncEnvironmentWrapper(_AsyncOnlyBackend()).net_counters()
    assert c is not None
    assert c.rx_bytes == 9876543


def test_the_sync_wrapper_reads_counters_from_inside_a_running_loop():
    async def _call() -> Optional[NetCounters]:
        return SyncEnvironmentWrapper(_AsyncOnlyBackend()).net_counters()

    assert asyncio.run(_call()) is not None


def test_the_sync_wrapper_reports_none_for_a_backend_without_the_capability():
    class _Plain:
        async def exec(self, command: str, **kw: Any) -> EnvironmentResult:
            return EnvironmentResult()

    assert SyncEnvironmentWrapper(_Plain()).net_counters() is None
