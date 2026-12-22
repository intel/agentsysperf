#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Counting-mode counters: the group layout, the arithmetic, and one live self-count."""
from __future__ import annotations

import os

import pytest

from agentsysperf.pmu import perf_event as P


class _FakeKernel:
    """Records opens; serves readings from a script of per-leader values."""

    def __init__(self, fail_on_open: int | None = None):
        self.opens, self.ioctls, self.closed = [], [], []
        self._next_fd = 100
        self.fail_on_open = fail_on_open
        self.values = {}       # leader fd -> tuple returned by read()

    def open(self, type_, config, pid, cpu, group_fd, flags, *, disabled):
        if self.fail_on_open is not None and len(self.opens) == self.fail_on_open:
            raise OSError(24, "Too many open files")
        self.opens.append((type_, config, pid, cpu, group_fd, flags, disabled))
        self._next_fd += 1
        return self._next_fd

    def ioctl(self, fd, request, arg):
        self.ioctls.append((fd, request, arg))

    def read(self, fd, n_values):
        return self.values[fd]

    def close(self, fd):
        self.closed.append(fd)


def test_one_group_per_cpu_led_by_cycles_on_the_cgroup():
    k = _FakeKernel()
    s = P.CounterSet(cgroup_fd=7, cpus=[0, 5], events=("cycles", "instructions", "page-faults"), kernel=k).open()
    assert s.fds == 6
    leaders = [o for o in k.opens if o[4] == -1]
    assert [(o[0], o[1], o[2], o[3], o[5], o[6]) for o in leaders] == [
        (0, 0, 7, 0, P.PERF_FLAG_PID_CGROUP, True), (0, 0, 7, 5, P.PERF_FLAG_PID_CGROUP, True)]
    siblings = [o for o in k.opens if o[4] != -1]
    assert all(not o[6] for o in siblings)                   # only the leader starts disabled
    assert {o[4] for o in siblings} == {101, 104}            # each sibling joins its CPU's leader
    s.enable()
    assert [(fd, req) for fd, req, _ in k.ioctls] == [(101, 0x2400), (104, 0x2400)]


def test_a_failed_open_closes_the_partial_set():
    k = _FakeKernel(fail_on_open=4)
    with pytest.raises(OSError):
        P.CounterSet(cgroup_fd=7, cpus=[0, 1], events=("cycles", "instructions", "page-faults"), kernel=k).open()
    assert sorted(k.closed) == [101, 102, 103, 104]


def test_a_reading_sums_the_cpus_and_a_delta_derives_the_record():
    k = _FakeKernel()
    s = P.CounterSet(cgroup_fd=7, cpus=[0, 1], events=("cycles", "instructions", "cache-references", "cache-misses"), kernel=k).open()
    k.values = {101: (4, 1000, 1000, 100, 200, 50, 10), 105: (4, 1000, 1000, 300, 400, 50, 40)}
    before = s.read()
    k.values = {101: (4, 3000, 2000, 1100, 2200, 150, 20), 105: (4, 3000, 2000, 1300, 2400, 150, 50)}
    after = s.read()
    d = P.delta(before, after)
    assert d.counts == {"cycles": 2000, "instructions": 4000, "cache-references": 200, "cache-misses": 20}
    assert d.running_fraction == 0.5                          # multiplexed half the time: visible
    rec = P.derive(d, seconds=2.0, cpu_seconds=1e-6)
    assert rec["ipc"] == 2.0 and rec["cache_miss_pct"] == 10.0
    assert rec["instructions_per_s"] == 2000.0 and rec["running_fraction"] == 0.5
    assert rec["effective_ghz"] == pytest.approx(2000 / 1e-6 / 1e9)
    assert "branch_miss_pct" not in rec                       # no denominator: omitted, not 0


def test_cpu_lists_parse_the_cpuset_format():
    assert P.cpu_list("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    assert P.cpu_list("") == []


def test_only_cgroup_or_pid_and_cycles_must_lead():
    with pytest.raises(ValueError):
        P.CounterSet(cpus=[0])
    with pytest.raises(ValueError):
        P.CounterSet(pid=0, cpus=[-1], events=("instructions", "cycles"))
    with pytest.raises(ValueError):
        P.CounterSet(pid=0, cpus=[-1], events=("cycles", "no-such-event"))


def _pmu_usable() -> bool:
    p = P.paranoid()
    if p is None or p > 2:
        return False
    try:
        with P.CounterSet(pid=0, cpus=[-1], events=("cycles", "instructions")) as s:
            s.enable(); s.read()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _pmu_usable(), reason="no PMU access for this process (paranoid > 2 or no PMU)")
def test_live_self_count_sees_a_busy_loop():
    with P.CounterSet(pid=0, cpus=[-1], events=("cycles", "instructions", "page-faults")) as s:
        s.enable()
        before = s.read()
        x = 0
        for i in range(2_000_000):
            x += i * i
        after = s.read()
    d = P.delta(before, after)
    assert d.counts["instructions"] > 10_000_000 and d.counts["cycles"] > 1_000_000
    assert 0.1 < P.derive(d, seconds=1.0)["ipc"] < 10
    assert d.running_fraction > 0.9
