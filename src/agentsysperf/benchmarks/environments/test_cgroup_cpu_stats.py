#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``cgroup_cpu_stats()``: the environment's own CPU accounting.

This is the only CPU source in the harness whose scope is one task, so the
invariant under test is the same one ``net_counters`` has to hold plus one more:

* **never a zero where a read failed** — an all-zero ``CgroupCpuStats`` is
  indistinguishable from a container that ran nothing, so every unreadable path
  produces ``None``;
* **never a "not throttled" claim from an absent field** — a kernel that reports
  no CFS accounting leaves ``nr_throttled`` at 0, which is why the reading
  carries ``fields_present`` and consumers must check it before saying "no
  throttling". That distinction is the whole reason this layer beats
  ``docker stats``, which cannot express throttling at all.

``CPU_STAT`` below is the verbatim output of :data:`CGROUP_CPU_READ_CMD` in a
live warm-pool pod on this cluster (``python-pool-2smpm``, 18 d uptime).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from agentsysperf.benchmarks.environments.base import (
    CGROUP_CPU_READ_CMD,
    CgroupCpuStats,
    StandaloneEnvironment,
    SupportsCgroupCpuStats,
    parse_cgroup_cpu_stat,
)
from agentsysperf.benchmarks.environments.harbor import HarborEnvironmentAdapter
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)

CPU_STAT = """\
usage_usec 1316394052
user_usec 1132527285
system_usec 183866766
core_sched.force_idle_usec 0
nr_periods 2521310
nr_throttled 0
throttled_usec 0
nr_bursts 0
burst_usec 0
cpu.max 100000 100000
cpuset.cpus.effective 97-104,289-296
"""


# ── The parser ──────────────────────────────────────────────────────────────

def test_a_real_pod_reading_parses_into_every_field():
    c = parse_cgroup_cpu_stat(CPU_STAT, host="worker1")
    assert c is not None
    assert c.usage_usec == 1_316_394_052          # 1,316 CPU-seconds
    assert c.user_usec == 1_132_527_285
    assert c.system_usec == 183_866_766
    assert (c.nr_periods, c.nr_throttled, c.throttled_usec) == (2_521_310, 0, 0)
    # cpu.max = quota 100 ms per 100 ms period = exactly one CPU.
    assert (c.quota_usec, c.period_usec) == (100_000, 100_000)
    assert c.cpus_effective == "97-104,289-296"
    assert c.host == "worker1"


def test_unrecognised_keys_are_ignored_not_fatal():
    """``nr_bursts``/``core_sched.*`` are kernel-version extras, not our fields."""
    c = parse_cgroup_cpu_stat(CPU_STAT)
    assert c is not None
    assert "nr_bursts" not in c.fields_present
    assert "core_sched.force_idle_usec" not in c.fields_present


def test_an_unlimited_cgroup_reports_no_quota():
    """``cpu.max`` of ``max`` is "no bandwidth limit", not "quota zero"."""
    c = parse_cgroup_cpu_stat(
        "usage_usec 500\ncpu.max max 100000\n"
    )
    assert c is not None
    assert c.quota_usec is None
    assert c.period_usec == 100_000


def test_a_truncated_cpu_max_is_not_half_read():
    """One token is a truncated read; a period without a quota is not a limit."""
    c = parse_cgroup_cpu_stat("usage_usec 500\ncpu.max\n")
    assert c is not None
    assert (c.quota_usec, c.period_usec) == (None, None)


def test_a_reading_without_usage_usec_is_none():
    """Empty stdout, a cgroup-v1 host, or no /sys/fs/cgroup — all unreadable.

    Zero here would read as "this container used no CPU", which is a measurement.
    """
    assert parse_cgroup_cpu_stat("") is None
    assert parse_cgroup_cpu_stat("cat: /sys/fs/cgroup/cpu.stat: No such file") is None
    # cgroup v1's cpu.stat really does look like this — no usage_usec at all.
    assert parse_cgroup_cpu_stat(
        "nr_periods 100\nnr_throttled 0\nthrottled_time 0\n"
    ) is None


def test_a_non_numeric_value_is_dropped_rather_than_coerced():
    c = parse_cgroup_cpu_stat("usage_usec 500\nnr_throttled notanumber\n")
    assert c is not None
    assert c.nr_throttled == 0
    assert "nr_throttled" not in c.fields_present   # ...and it says so


def test_fields_present_separates_no_throttling_from_no_accounting():
    """The distinction a plain 0 cannot make, and the reason the field exists."""
    accounted = parse_cgroup_cpu_stat(CPU_STAT)
    unaccounted = parse_cgroup_cpu_stat("usage_usec 500\nuser_usec 400\n")
    assert accounted is not None and unaccounted is not None
    assert accounted.nr_throttled == unaccounted.nr_throttled == 0
    assert "nr_throttled" in accounted.fields_present
    assert "nr_throttled" not in unaccounted.fields_present


# ── since() ─────────────────────────────────────────────────────────────────

def test_deltas_are_exact_integrals_over_the_window():
    """Two reads of a cumulative counter need no sampling — that is the point.

    ``docker stats`` gives an instantaneous percentage, which is why the
    single-node scripts poll it every second; these are integrals.
    """
    before = CgroupCpuStats(usage_usec=1_000_000, user_usec=800_000, nr_periods=10)
    after = CgroupCpuStats(usage_usec=4_500_000, user_usec=3_000_000, nr_periods=45)
    d = after.since(before)
    assert d is not None
    assert d["usage_usec"] == 3_500_000        # exactly 3.5 CPU-seconds
    assert d["user_usec"] == 2_200_000
    assert d["nr_periods"] == 35
    assert d["throttled_usec"] == 0


def test_a_counter_going_backwards_is_none():
    """A reused warm-pool pod is the normal case here, not an exotic one.

    Reporting ``after - before`` would be negative CPU time; reporting ``after``
    alone would credit this span with another task's CPU.
    """
    before = CgroupCpuStats(usage_usec=1_316_394_052)
    after = CgroupCpuStats(usage_usec=4_096)
    assert after.since(before) is None


def test_configuration_is_not_diffed():
    """quota/period/cpuset are labels; they must not join the arithmetic."""
    before = CgroupCpuStats(usage_usec=1, quota_usec=100_000, cpus_effective="0-7")
    after = CgroupCpuStats(usage_usec=2, quota_usec=200_000, cpus_effective="0-15")
    d = after.since(before)
    assert d is not None
    assert set(d) == {
        "usage_usec", "user_usec", "system_usec",
        "nr_periods", "nr_throttled", "throttled_usec",
    }


# ── The read command is shared, deliberately ────────────────────────────────

def test_the_read_command_constructs_no_cgroup_path():
    """The environment contract: ask the environment, never format a path for it.

    ``system.slice/docker-<id>.scope`` and
    ``kubepods.slice/…/cri-containerd-<id>.scope`` are not the same string, and
    choosing one is how this layer would break silently on the other backend.
    Inside a private cgroup namespace neither is needed.
    """
    assert "kubepods" not in CGROUP_CPU_READ_CMD
    assert "system.slice" not in CGROUP_CPU_READ_CMD
    assert "docker-" not in CGROUP_CPU_READ_CMD
    assert CGROUP_CPU_READ_CMD.count("/sys/fs/cgroup/") == 3


# ── The Docker backend ──────────────────────────────────────────────────────

class _ScriptedHarborEnv:
    def __init__(self, stdout: str = CPU_STAT, return_code: int = 0) -> None:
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


def test_the_docker_backend_reads_its_own_cgroup():
    adapter, rec = _harbor()
    c = asyncio.run(adapter.cgroup_cpu_stats())
    assert c is not None
    assert c.usage_usec == 1_316_394_052
    assert rec.commands == [CGROUP_CPU_READ_CMD]


def test_the_docker_backend_returns_none_before_start():
    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    assert asyncio.run(adapter.cgroup_cpu_stats()) is None


def test_a_nonzero_status_still_yields_a_usable_reading():
    """Each `cat` in the read command swallows its own error.

    So a missing ``cpuset.cpus.effective`` can set the exit status while
    ``cpu.stat`` came back fine. Gating on return_code would discard a good
    reading; the parser is the authority.
    """
    adapter, _ = _harbor(stdout=CPU_STAT, return_code=1)
    c = asyncio.run(adapter.cgroup_cpu_stats())
    assert c is not None
    assert c.usage_usec == 1_316_394_052


def test_the_docker_backend_swallows_an_exec_failure():
    """A dead container must not take the span's other measurements with it."""

    class _Broken:
        async def exec(self, **kw: Any) -> Any:
            raise RuntimeError("container is gone")

    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    adapter._harbor_env = _Broken()
    assert asyncio.run(adapter.cgroup_cpu_stats()) is None


def test_the_docker_backend_advertises_the_capability():
    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    assert isinstance(adapter, SupportsCgroupCpuStats)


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
    def __init__(self, stdout: str = CPU_STAT, exit_code: int = 0) -> None:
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


def test_the_pod_backend_reads_its_own_cgroup():
    env, http = _sandbox()
    c = asyncio.run(env.cgroup_cpu_stats())
    assert c is not None
    assert c.usage_usec == 1_316_394_052
    assert c.quota_usec == 100_000


def test_the_pod_backend_pays_exactly_one_exec():
    """The read is on the task's clock and crosses the capped router.

    Two files in one exec instead of two execs is the difference between a 2- and
    a 4-exec tax per measured phase on a serialization point that runs 2 replicas
    at ``limits.cpu: 1000m``.
    """
    env, http = _sandbox()
    asyncio.run(env.cgroup_cpu_stats())
    assert len(http.payloads) == 1


def test_the_pod_backend_returns_none_before_start():
    env, _ = _sandbox(started=False)
    assert asyncio.run(env.cgroup_cpu_stats()) is None


def test_the_pod_backend_advertises_the_capability():
    env, _ = _sandbox()
    assert isinstance(env, SupportsCgroupCpuStats)


# ── StandaloneEnvironment deliberately does NOT implement this ──────────────

def test_the_standalone_backend_does_not_claim_per_task_cpu(tmp_path):
    """It has no cgroup of its own, and the root cgroup is the whole machine.

    ``net_counters`` can report host interface counters with a caveat, because on
    a dev box those at least bound the task's traffic. The root cgroup's
    ``usage_usec`` is every process on the machine and would look exactly like a
    per-task number, which is the confusion this whole layer exists to end. No
    records is the honest outcome.
    """
    env = StandaloneEnvironment(work_dir=tmp_path)
    assert not isinstance(env, SupportsCgroupCpuStats)
