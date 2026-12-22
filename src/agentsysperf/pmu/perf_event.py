#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``perf_event_open`` in counting mode, scoped to a cgroup, without the perf binary.

Why the syscall and not ``perf stat``: the observer image is the driver image, which carries
no perf, and a perf user-space tool should match the node's kernel. The syscall ABI is the
stable thing. Why counting and not sampling: no interrupts, no ring buffers, no overhead
beyond the kernel switching the events in and out at context switches, and the question
being asked is "how many instructions and cycles did this cgroup spend between these two
marks", which counting answers exactly.

Why cgroup scope: a node-wide counter at N>1 cannot be attributed to one task, which is why
the density profile never had a PMU layer. A cgroup-scoped counter counts exactly that pod's
work on every CPU, so it is attributable at any N. On the sandbox nodes ``perf_event_paranoid``
is 0, which is what the kernel requires for CPU-scoped events without a capability; the
observer runs as nobody and needs nothing more. Measured on a 384-CPU node: opening one set
of 9 events on every CPU takes 0.8 s, enabling 50 ms, reading 1.2 ms, with every event
running 100% of its enabled time (two fixed and four general counters fit the core PMU, so
nothing is multiplexed).

One :class:`CounterSet` is one cgroup (or one process, for tests), one group per CPU with the
``cycles`` event as leader, read with ``PERF_FORMAT_GROUP`` so a reading is one ``read()``
per CPU. :func:`derive` turns the difference of two readings into the numbers the analyzers
consume (IPC, miss rates, effective frequency against the cgroup's CPU-seconds).
"""
from __future__ import annotations

import ctypes
import os
import struct
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_NR_PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241}.get(os.uname().machine, 298)
PERF_FLAG_PID_CGROUP = 1 << 2
_IOC_ENABLE, _IOC_DISABLE, _IOC_FLAG_GROUP = 0x2400, 0x2401, 1
_FORMAT_TOTAL_TIME_ENABLED, _FORMAT_TOTAL_TIME_RUNNING, _FORMAT_GROUP = 1, 2, 8
PERF_TYPE_HARDWARE, PERF_TYPE_SOFTWARE = 0, 1

#: name -> (type, config). The same nine events the L3 perf layer counts with ``perf stat``,
#: so records are comparable; ``cycles`` leads every group.
EVENTS: Dict[str, Tuple[int, int]] = {
    "cycles": (PERF_TYPE_HARDWARE, 0),
    "instructions": (PERF_TYPE_HARDWARE, 1),
    "cache-references": (PERF_TYPE_HARDWARE, 2),
    "cache-misses": (PERF_TYPE_HARDWARE, 3),
    "branch-instructions": (PERF_TYPE_HARDWARE, 4),
    "branch-misses": (PERF_TYPE_HARDWARE, 5),
    "context-switches": (PERF_TYPE_SOFTWARE, 3),
    "cpu-migrations": (PERF_TYPE_SOFTWARE, 4),
    "page-faults": (PERF_TYPE_SOFTWARE, 2),
}
DEFAULT_EVENTS: Tuple[str, ...] = tuple(EVENTS)


class _Attr(ctypes.Structure):
    """``struct perf_event_attr`` (PERF_ATTR_SIZE_VER8, 136 bytes)."""

    _fields_ = [
        ("type", ctypes.c_uint32), ("size", ctypes.c_uint32), ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64), ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64), ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32), ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64), ("config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64), ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32), ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64), ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16), ("_r1", ctypes.c_uint16),
        ("aux_sample_size", ctypes.c_uint32), ("_r2", ctypes.c_uint32),
        ("sig_data", ctypes.c_uint64), ("config3", ctypes.c_uint64),
    ]


_FLAG_DISABLED = 1 << 0


class Kernel:
    """The three kernel calls, as an object so tests can replace them."""

    def __init__(self) -> None:
        self._libc = ctypes.CDLL(None, use_errno=True)

    def open(self, type_: int, config: int, pid: int, cpu: int, group_fd: int, flags: int,
             *, disabled: bool) -> int:
        attr = _Attr()
        attr.type, attr.config, attr.size = type_, config, ctypes.sizeof(_Attr)
        attr.read_format = _FORMAT_TOTAL_TIME_ENABLED | _FORMAT_TOTAL_TIME_RUNNING | _FORMAT_GROUP
        attr.flags = _FLAG_DISABLED if disabled else 0
        fd = self._libc.syscall(_NR_PERF_EVENT_OPEN, ctypes.byref(attr), pid, cpu, group_fd, flags)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"perf_event_open({type_},{config}) cpu={cpu}: {os.strerror(err)}")
        return fd

    def ioctl(self, fd: int, request: int, arg: int) -> None:
        if self._libc.ioctl(fd, request, arg) < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"ioctl({fd}, {request:#x}): {os.strerror(err)}")

    def read(self, fd: int, n_values: int) -> Tuple[int, ...]:
        """``(nr, time_enabled, time_running, v0, v1, ...)`` of a group leader."""
        size = 8 * (3 + n_values)
        return struct.unpack(f"{3 + n_values}Q", os.read(fd, size))

    def close(self, fd: int) -> None:
        os.close(fd)


@dataclass(frozen=True)
class Reading:
    """Cumulative counts of a set at one moment, summed over its CPUs, with the kernel's
    own account of how long the events were enabled and actually on a counter."""

    at: float                       #: time.time() on the reading host
    counts: Dict[str, int]
    time_enabled_ns: int
    time_running_ns: int
    cpus: int

    @property
    def running_fraction(self) -> float:
        """1.0 means nothing was multiplexed; below that the counts are scaled estimates."""
        return self.time_running_ns / self.time_enabled_ns if self.time_enabled_ns else 1.0


def cpu_list(spec: str) -> List[int]:
    """``"0-3,8,10-11"`` -> ``[0, 1, 2, 3, 8, 10, 11]`` (the cpuset / ``cpu/online`` format)."""
    out: List[int] = []
    for part in spec.replace("\n", "").split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


class CounterSet:
    """Counters on one cgroup (``cgroup_fd``) or one process (``pid``), on ``cpus``.

    ``cgroup_fd`` is an ``O_RDONLY | O_DIRECTORY`` fd of the cgroup directory; the kernel
    counts every task in that cgroup and its descendants, on each listed CPU. ``pid`` with
    ``cpus=[-1]`` counts one process on any CPU, which needs no cgroup and is how the live
    test checks the arithmetic against a busy loop in this very process.
    """

    def __init__(self, *, cgroup_fd: Optional[int] = None, pid: Optional[int] = None,
                 cpus: Sequence[int], events: Sequence[str] = DEFAULT_EVENTS,
                 kernel: Optional[Kernel] = None) -> None:
        if (cgroup_fd is None) == (pid is None):
            raise ValueError("exactly one of cgroup_fd or pid")
        unknown = [e for e in events if e not in EVENTS]
        if unknown:
            raise ValueError(f"unknown events {unknown}; known: {list(EVENTS)}")
        if events[0] != "cycles":
            raise ValueError("cycles must lead every group (it is a fixed counter)")
        self.events = tuple(events)
        self.cpus = list(cpus)
        self._k = kernel or Kernel()
        self._target = cgroup_fd if cgroup_fd is not None else pid
        self._flags = PERF_FLAG_PID_CGROUP if cgroup_fd is not None else 0
        self._leaders: List[int] = []
        self._fds: List[int] = []
        self.opened_at: Optional[float] = None
        self.open_seconds = 0.0

    @property
    def fds(self) -> int:
        return len(self._fds)

    def open(self) -> "CounterSet":
        """Open every event on every CPU, disabled. Closes everything again on any failure
        so a partial set never lingers."""
        t = time.perf_counter()
        try:
            for cpu in self.cpus:
                lead = self._k.open(*EVENTS[self.events[0]], self._target, cpu, -1, self._flags,
                                    disabled=True)
                self._fds.append(lead)
                self._leaders.append(lead)
                for name in self.events[1:]:
                    fd = self._k.open(*EVENTS[name], self._target, cpu, lead, self._flags,
                                      disabled=False)
                    self._fds.append(fd)
        except OSError:
            self.close()
            raise
        self.open_seconds = time.perf_counter() - t
        self.opened_at = time.time()
        return self

    def enable(self) -> None:
        for lead in self._leaders:
            self._k.ioctl(lead, _IOC_ENABLE, _IOC_FLAG_GROUP)

    def disable(self) -> None:
        for lead in self._leaders:
            self._k.ioctl(lead, _IOC_DISABLE, _IOC_FLAG_GROUP)

    def read(self) -> Reading:
        """Sum the cumulative counts over every CPU's group."""
        counts = {name: 0 for name in self.events}
        enabled = running = 0
        n = len(self.events)
        for lead in self._leaders:
            values = self._k.read(lead, n)
            if values[0] != n:
                raise RuntimeError(f"group read returned {values[0]} values, expected {n}")
            enabled += values[1]
            running += values[2]
            for name, v in zip(self.events, values[3:]):
                counts[name] += v
        return Reading(at=time.time(), counts=counts, time_enabled_ns=enabled,
                       time_running_ns=running, cpus=len(self._leaders))

    def close(self) -> None:
        for fd in self._fds:
            try:
                self._k.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self._leaders.clear()

    def __enter__(self) -> "CounterSet":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


def delta(before: Reading, after: Reading) -> Reading:
    """Counts accumulated between two readings of the same set."""
    return Reading(at=after.at,
                   counts={k: after.counts[k] - before.counts.get(k, 0) for k in after.counts},
                   time_enabled_ns=after.time_enabled_ns - before.time_enabled_ns,
                   time_running_ns=after.time_running_ns - before.time_running_ns,
                   cpus=after.cpus)


def derive(d: Reading, *, seconds: float, cpu_seconds: Optional[float] = None) -> Dict[str, float]:
    """The numbers a record carries, from a delta over ``seconds`` of wall clock.

    ``cpu_seconds`` is the same cgroup's CPU time over the same window (cgroup ``cpu.stat``,
    which the observer already reads); with it, ``cycles / cpu_seconds`` is the frequency the
    cgroup's work actually ran at, and across a ladder that is whether turbo held under
    density. Ratios with a zero denominator are omitted rather than written as 0.
    """
    c = d.counts
    out: Dict[str, float] = {f"{k.replace('-', '_')}": float(v) for k, v in c.items()}
    out["seconds"] = seconds
    out["running_fraction"] = round(d.running_fraction, 4)
    if c.get("cycles"):
        out["ipc"] = c.get("instructions", 0) / c["cycles"]
    if c.get("cache-references"):
        out["cache_miss_pct"] = 100.0 * c.get("cache-misses", 0) / c["cache-references"]
    if c.get("branch-instructions"):
        out["branch_miss_pct"] = 100.0 * c.get("branch-misses", 0) / c["branch-instructions"]
    if seconds > 0:
        out["instructions_per_s"] = c.get("instructions", 0) / seconds
        out["cycles_per_s"] = c.get("cycles", 0) / seconds
    if cpu_seconds:
        out["cpu_seconds"] = cpu_seconds
        out["effective_ghz"] = c.get("cycles", 0) / cpu_seconds / 1e9
    return out


def online_cpus(root: str = "/") -> List[int]:
    """The node's online CPUs from ``/sys/devices/system/cpu/online`` under ``root`` (the
    observer's view of the host). Falls back to ``os.cpu_count()``: sysconf reports the
    online count regardless of this process's own cpuset, which is what is wanted."""
    try:
        with open(os.path.join(root, "sys/devices/system/cpu/online")) as f:
            return cpu_list(f.read())
    except (OSError, ValueError):
        return list(range(os.cpu_count() or 1))


def paranoid(root: str = "/") -> Optional[int]:
    try:
        with open(os.path.join(root, "proc/sys/kernel/perf_event_paranoid")) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


__all__ = ["CounterSet", "DEFAULT_EVENTS", "EVENTS", "Kernel", "PERF_FLAG_PID_CGROUP", "Reading",
           "cpu_list", "delta", "derive", "online_cpus", "paranoid"]
