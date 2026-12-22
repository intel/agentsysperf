#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A rung's node-scope counters: every observer asked, refusals named, deltas derived."""
from __future__ import annotations

from agentsysperf.pmu import node_scope


class _Client:
    def __init__(self):
        self.calls, self.n = [], {}

    def observers(self):
        return {"master1": "10.0.0.1", "worker1": "10.0.0.2"}

    def call(self, ip, method, path, **params):
        self.calls.append((ip, method, path, params))
        if ip == "10.0.0.1" and path == "/pmu/start":
            raise RuntimeError("403: perf_event_paranoid=4 on this node; cgroup counting needs <= 0")
        if path == "/pmu/start":
            return {"cgroup": "kubepods.slice", "fds": 3456, "open_seconds": 0.85}
        if path == "/pmu/mark":
            n = self.n[ip] = self.n.get(ip, 0) + 1
            return {"at": 100.0 * n, "cpus": 384, "time_enabled_ns": n, "time_running_ns": n,
                    "counts": {"cycles": 300e9 * n, "instructions": 450e9 * n, "cache-references": 10 * n,
                               "cache-misses": 1 * n, "branch-instructions": 100 * n, "branch-misses": 1 * n,
                               "context-switches": 0, "cpu-migrations": 0, "page-faults": 0},
                    "cpu_usage_usec": 50_000_000 * n}
        if path == "/pmu/stop":
            return {"marks": 2}
        raise AssertionError(path)


def test_the_rung_reading_per_node_and_the_refusal_by_name():
    c = _Client()
    h = node_scope.start("ladder_n64", client=c)
    assert "worker1" in h["sets"] and "master1" in h["errors"] and "paranoid=4" in h["errors"]["master1"]
    got = node_scope.stop(h)
    w = got["nodes"]["worker1"]
    assert w["ipc"] == 1.5 and w["cache_miss_pct"] == 10.0 and w["seconds"] == 100.0
    assert w["cpu_seconds"] == 50.0 and w["effective_ghz"] == 6.0      # 300e9 cycles / 50 cpu-s
    assert got["errors"]["master1"].startswith("403") and got["scope"] == "kubepods.slice"
    assert [c_[2] for c_ in c.calls if c_[0] == "10.0.0.2"] == ["/pmu/start", "/pmu/mark", "/pmu/mark", "/pmu/stop"]
    assert c.calls[-1][3] == {"key": "ladder_n64:node"}


def test_stopping_what_never_started_is_a_named_absence():
    assert node_scope.stop(None) == {"nodes": {}, "errors": {"*": "not started"}}
