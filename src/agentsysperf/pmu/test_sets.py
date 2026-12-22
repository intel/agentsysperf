#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The observer's set registry: cap, idle reaping, marks as cumulative readings."""
from __future__ import annotations

import pytest

from agentsysperf.pmu import perf_event as P
from agentsysperf.pmu.sets import Busy, Forbidden, PmuSets


class _FakeCounters:
    instances = []

    def __init__(self, *, cgroup_fd, cpus, events):
        self.cpus, self.events, self.fds = list(cpus), tuple(events), 0
        self.open_seconds, self.enabled, self.closed, self.n = 0.1, False, False, 0
        _FakeCounters.instances.append(self)

    def open(self):
        self.fds = len(self.cpus) * len(self.events); return self

    def enable(self): self.enabled = True
    def disable(self): self.enabled = False
    def close(self): self.closed = True

    def read(self):
        self.n += 1
        return P.Reading(at=1000.0 + self.n, counts={e: 100 * self.n for e in self.events},
                         time_enabled_ns=10 * self.n, time_running_ns=10 * self.n, cpus=len(self.cpus))


def _root(tmp_path, *cgroups):
    for cg in ("kubepods.slice",) + cgroups:
        d = tmp_path / cg; d.mkdir(parents=True, exist_ok=True)
        (d / "cpu.stat").write_text("usage_usec 5000000\nuser_usec 1\nsystem_usec 1\n")
    (tmp_path / "proc/sys/kernel").mkdir(parents=True)
    (tmp_path / "proc/sys/kernel/perf_event_paranoid").write_text("0\n")
    (tmp_path / "sys/devices/system/cpu").mkdir(parents=True)
    (tmp_path / "sys/devices/system/cpu/online").write_text("0-3\n")
    return tmp_path


@pytest.fixture
def sets(tmp_path):
    _FakeCounters.instances.clear()
    root = _root(tmp_path, "kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1.slice")
    return PmuSets(root, host_root=root, max_sets=2, idle_seconds=60, opener=_FakeCounters,
                   events=("cycles", "instructions"))


def test_start_opens_on_the_nodes_online_cpus_enables_and_is_idempotent(sets):
    got = sets.start("k1", "kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1.slice")
    assert got["fds"] == 8 and got["cpus"] == 4
    assert _FakeCounters.instances[0].enabled
    assert sets.start("k1", "kubepods.slice") == got        # a retry is not a second set
    assert len(_FakeCounters.instances) == 1


def test_marks_are_cumulative_and_carry_the_cgroups_cpu_usage(sets, tmp_path):
    sets.start("k1", "kubepods.slice")
    (tmp_path / "kubepods.slice/cpu.stat").write_text("usage_usec 5300000\n")
    m1 = sets.mark("k1"); m2 = sets.mark("k1")
    assert m1["counts"] == {"cycles": 100, "instructions": 100}
    assert m2["counts"] == {"cycles": 200, "instructions": 200} and m2["running_fraction"] == 1.0
    assert m1["cpu_usage_since_start_usec"] == 300000
    assert sets.stop("k1")["marks"] == 2 and _FakeCounters.instances[0].closed


def test_the_cap_refuses_a_third_set_by_name(sets):
    sets.start("a", "kubepods.slice"); sets.start("b", "kubepods.slice")
    with pytest.raises(Busy, match="cap 2"):
        sets.start("c", "kubepods.slice")


def test_a_node_with_paranoid_above_zero_refuses_with_the_reason(sets, tmp_path):
    (tmp_path / "proc/sys/kernel/perf_event_paranoid").write_text("4\n")
    with pytest.raises(Forbidden, match="paranoid=4"):
        sets.start("a", "kubepods.slice")


def test_unknown_cgroup_and_unknown_key_are_errors_not_silence(sets):
    with pytest.raises(FileNotFoundError):
        sets.start("a", "kubepods.slice/nope.slice")
    with pytest.raises(KeyError):
        sets.mark("ghost")


def test_a_set_nobody_marks_is_reaped(sets):
    sets.start("a", "kubepods.slice")
    assert sets.reap(now=1000.0 + 30) == []
    sets.mark("a")                                   # read at t=1001 on the fake clock
    assert sets.reap(now=1001.0 + 61) == ["a"]
    assert _FakeCounters.instances[0].closed and sets.status()["open"] == []


def test_a_cgroup_that_resolves_outside_the_root_is_forbidden(sets, tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / "kubepods.slice/escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(Forbidden, match="resolves outside"):
        sets.start("a", "kubepods.slice/escape")
    with pytest.raises(Forbidden, match="resolves outside"):
        sets.start("b", f"../{outside.name}")


def test_an_absolute_cgroup_outside_the_root_and_the_root_itself_are_forbidden(sets, tmp_path):
    """Only a cgroup strictly below the root: an absolute name replaces the root in the
    join, and the root itself is the whole host, which no caller counts."""
    with pytest.raises(Forbidden, match="resolves outside"):
        sets.start("a", str(tmp_path.parent))
    for name in ("", ".", "kubepods.slice/.."):
        with pytest.raises(Forbidden, match="resolves outside"):
            sets.start("b", name)
    assert sets.status()["open"] == []


def test_a_mark_reads_the_cgroup_that_was_checked_not_where_its_name_points_later(sets, tmp_path):
    """The check and every later read use the one resolved path: a name re-joined at the
    mark would follow a link swapped after the check out of the root."""
    inside = tmp_path / "kubepods.slice/kubepods-burstable.slice"
    (inside / "cpu.stat").write_text("usage_usec 1000000\n")
    link = tmp_path / "kubepods.slice/alias"
    link.symlink_to(inside, target_is_directory=True)
    got = sets.start("a", "kubepods.slice/alias")
    assert got["cgroup"] == "kubepods.slice/alias"          # reported by the name it was given

    outside = tmp_path.parent / f"{tmp_path.name}-swapped"
    outside.mkdir()
    (outside / "cpu.stat").write_text("usage_usec 9000000\n")
    link.unlink()
    link.symlink_to(outside, target_is_directory=True)
    (inside / "cpu.stat").write_text("usage_usec 1250000\n")
    assert sets.mark("a")["cpu_usage_since_start_usec"] == 250000


def test_a_set_outlives_the_drivers_default_task_cap():
    """A single-span agent loop marks only at its ends, so a set must survive a task that
    runs to the driver's default --timeout without being reaped under it."""
    import inspect

    from agentsysperf import cli
    from agentsysperf.pmu.sets import DEFAULT_IDLE_SECONDS

    cap = inspect.signature(cli.run).parameters["timeout"].default.default
    assert DEFAULT_IDLE_SECONDS > cap
