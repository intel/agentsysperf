#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The observer's open counter sets: one per key, capped, reaped when idle.

The driver owns the spans; the observer owns the counters. A set is started on a cgroup and
read at marks; every mark returns the **cumulative** counts since the set was opened, with
the cgroup's own ``cpu.stat`` usage at the same instant, so the driver computes deltas
between the marks it owns and the observer keeps no span state at all. A set the driver
forgets (it crashed, it was cancelled) is closed after :attr:`PmuSets.idle_seconds` without
a mark, so counters never outlive the run that asked for them.

The cap matters more than it looks. A cgroup-scoped event costs the kernel work at every
context switch on every CPU it is attached to, per event; one set is nine events per CPU and
is noise, sixteen sets would be 144 and would show in the numbers they are meant to explain.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from agentsysperf.pmu import perf_event as P

#: What a node-scope set attaches to: everything kubelet runs on the node. The observer,
#: CNI and kubelet's own work are outside it or negligible, so at density this is the
#: sandbox population.
NODE_SCOPE_CGROUP = "kubepods.slice"


class Busy(RuntimeError):
    """The node's cap on open sets is reached."""


class Forbidden(RuntimeError):
    """This node will not let an unprivileged process count (perf_event_paranoid > 0)."""


def _usage_usec(cg: str) -> Optional[int]:
    try:
        for line in Path(cg, "cpu.stat").read_text().splitlines():
            if line.startswith("usage_usec "):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


class _Open:
    def __init__(self, key: str, cgroup: str, path: str, counters: Any, usage0: Optional[int]) -> None:
        # cgroup is the name the caller gave; path is the directory that name was checked
        # to resolve to, the only one this set ever reads.
        self.key, self.cgroup, self.path, self.counters = key, cgroup, path, counters
        self.started = self.last_mark = time.time()
        self.usage0 = usage0
        self.marks = 0


#: How long a set may go without a mark before it is reaped. Above the driver's default
#: per-task cap (`agentsysperf run --timeout`, 3600 s) with margin, because an agent whose
#: whole loop is one span (terminus-2) marks only at that span's ends: at 1800 s a
#: terminus-2 task that ran 1831 s had its counters reaped before the driver closed them.
DEFAULT_IDLE_SECONDS = 7200.0


class PmuSets:
    def __init__(self, cgroup_root: Path, *, host_root: Optional[Path] = None, max_sets: int = 4,
                 idle_seconds: float = DEFAULT_IDLE_SECONDS, cpus: Optional[Sequence[int]] = None,
                 events: Sequence[str] = P.DEFAULT_EVENTS,
                 opener: Callable[..., Any] = P.CounterSet) -> None:
        self.cgroup_root = cgroup_root
        self.host_root = host_root
        self.max_sets = max_sets
        self.idle_seconds = idle_seconds
        self.events = tuple(events)
        self._cpus = list(cpus) if cpus is not None else None
        self._opener = opener
        self._open: Dict[str, _Open] = {}
        self._lock = threading.Lock()

    # ── permissions and CPUs, read from the node ───────────────────────────────
    def paranoid(self) -> Optional[int]:
        return P.paranoid(str(self.host_root)) if self.host_root else P.paranoid()

    def cpus(self) -> List[int]:
        if self._cpus is None:
            self._cpus = P.online_cpus(str(self.host_root)) if self.host_root else P.online_cpus()
        return self._cpus

    # ── the three operations ──────────────────────────────────────────────────
    def start(self, key: str, cgroup: str) -> Dict[str, Any]:
        """Open and enable a set on ``cgroup`` (relative to the cgroup root) under ``key``.
        Starting an existing key returns it unchanged: a retried request is not a second set."""
        with self._lock:
            if key in self._open:
                return self._describe(self._open[key])
            if len(self._open) >= self.max_sets:
                raise Busy(f"{len(self._open)} sets open, cap {self.max_sets}: "
                           + ", ".join(sorted(self._open)))
            p = self.paranoid()
            if p is not None and p > 0:
                raise Forbidden(f"perf_event_paranoid={p} on this node; cgroup counting needs <= 0")
            # realpath resolves every "..", "." and symlink, so the prefix test on its result
            # is the whole check: strictly below the root (the trailing separator keeps out a
            # sibling such as cgroup2/), or refused. Only the checked path is used from here.
            root = os.path.join(os.path.realpath(self.cgroup_root), "")
            cg = os.path.realpath(os.path.join(root, cgroup))
            if not cg.startswith(root):
                raise Forbidden(f"cgroup {cgroup!r} resolves outside {self.cgroup_root}")
            if not os.path.isdir(cg):
                raise FileNotFoundError(f"no cgroup {cgroup} under {self.cgroup_root}")
            fd = os.open(cg, os.O_RDONLY | os.O_DIRECTORY)
            try:
                counters = self._opener(cgroup_fd=fd, cpus=self.cpus(), events=self.events).open()
            finally:
                os.close(fd)      # the events hold their own reference to the cgroup
            counters.enable()
            self._open[key] = o = _Open(key, cgroup, cg, counters, _usage_usec(cg))
            return self._describe(o)

    def mark(self, key: str) -> Dict[str, Any]:
        """Cumulative counts now, plus the cgroup's CPU usage now, both on this node's clock."""
        with self._lock:
            o = self._open[key]
            r = o.counters.read()
            o.last_mark = r.at
            o.marks += 1
            usage = _usage_usec(o.path)
            return {"key": key, "at": r.at, "since_start_s": round(r.at - o.started, 6),
                    "counts": r.counts, "time_enabled_ns": r.time_enabled_ns,
                    "time_running_ns": r.time_running_ns, "running_fraction": round(r.running_fraction, 4),
                    "cpus": r.cpus, "cpu_usage_usec": usage,
                    "cpu_usage_since_start_usec": (usage - o.usage0) if usage is not None and o.usage0 is not None else None}

    def stop(self, key: str) -> Dict[str, Any]:
        with self._lock:
            o = self._open.pop(key)
            try:
                o.counters.disable()
            finally:
                o.counters.close()
            return {"key": key, "cgroup": o.cgroup, "marks": o.marks,
                    "open_s": round(time.time() - o.started, 3)}

    def reap(self, now: Optional[float] = None) -> List[str]:
        """Close sets nobody has marked for ``idle_seconds``."""
        now = now if now is not None else time.time()
        with self._lock:
            idle = [k for k, o in self._open.items() if now - o.last_mark > self.idle_seconds]
            for k in idle:
                o = self._open.pop(k)
                try:
                    o.counters.close()
                except Exception:  # noqa: BLE001 — closing an idle set  # nosec B110
                    pass
        return idle

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {"max_sets": self.max_sets, "idle_seconds": self.idle_seconds,
                    "paranoid": self.paranoid(), "events": list(self.events),
                    "open": [self._describe(o) for o in self._open.values()]}

    def close_all(self) -> None:
        with self._lock:
            for o in self._open.values():
                o.counters.close()
            self._open.clear()

    @staticmethod
    def _describe(o: _Open) -> Dict[str, Any]:
        return {"key": o.key, "cgroup": o.cgroup, "fds": o.counters.fds,
                "cpus": len(o.counters.cpus), "open_seconds": round(o.counters.open_seconds, 3),
                "started": o.started, "marks": o.marks}


__all__ = ["Busy", "Forbidden", "NODE_SCOPE_CGROUP", "PmuSets"]
