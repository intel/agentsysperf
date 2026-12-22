#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The role observer's arithmetic: per-pod deltas across a pod set that changes every few
seconds, and the window statistics a rung is stored with."""
from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.streams import role_load
from agentsysperf.streams.role_load import Sampler, classify, pod_cgroup, read_counters


def _pod(name, *containers, ns="agent-sandbox-system", uid="a-b-c", qos="Burstable"):
    return {"metadata": {"name": name, "namespace": ns, "uid": uid},
            "spec": {"containers": [{"name": c} for c in containers]},
            "status": {"qosClass": qos}}


@pytest.mark.parametrize("pod, role", [
    (_pod("d", "driver"), "driver"),
    (_pod("r", "router"), "router"),
    # agent-sandbox v1.x's Go router: without it, router CPU fell into "everything else".
    (_pod("sandbox-router-7c9d5b6f4-x2x9k", "sandbox-router"), "router"),
    (_pod("t", "runtime-inject", "runtime"), "sandbox"),
    (_pod("pgvector-0", "pgvector", ns="pgvector"), "store"),
    (_pod("calico", "calico-node", ns="kube-system"), None),
])
def test_a_pods_role_comes_from_the_container_names_the_balloons_match(pod, role):
    assert classify(pod) == role


def test_cgroup_paths_follow_the_systemd_drivers_layout():
    root = Path("/cg")
    assert pod_cgroup(_pod("x", "runtime", uid="1-2"), root) == \
        root / "kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1_2.slice"
    assert pod_cgroup(_pod("x", "runtime", uid="1-2", qos="BestEffort"), root) == \
        root / "kubepods.slice/kubepods-besteffort.slice/kubepods-besteffort-pod1_2.slice"
    assert pod_cgroup(_pod("x", "runtime", uid="1-2", qos="Guaranteed"), root) == \
        root / "kubepods.slice/kubepods-pod1_2.slice"


def test_counters_are_read_from_cpu_stat_and_memory_current(tmp_path):
    (tmp_path / "cpu.stat").write_text(
        "usage_usec 2000000\nuser_usec 1500000\nsystem_usec 500000\n"
        "nr_periods 10\nnr_throttled 2\nthrottled_usec 3000\n")
    (tmp_path / "memory.current").write_text("1048576\n")
    assert read_counters(tmp_path) == {"usage_usec": 2_000_000, "nr_periods": 10,
                                       "nr_throttled": 2, "throttled_usec": 3000,
                                       "mem_bytes": 1048576}
    assert read_counters(tmp_path / "gone") is None   # a pod that exited


def _c(usage, mem=0, periods=0, throttled=0):
    return {"usage_usec": usage, "nr_periods": periods, "nr_throttled": throttled,
            "throttled_usec": throttled * 100, "mem_bytes": mem}


def test_the_first_reading_is_a_baseline_and_later_ones_are_deltas():
    s = Sampler()
    s.add(100.0, {"d": ("driver", _c(50_000_000))})       # 50 s of lifetime: not this rung's
    s.add(101.0, {"d": ("driver", _c(50_500_000))})
    (only,) = s.samples
    assert only["roles"]["driver"]["cpu_usec"] == 500_000  # half a core over one second


def test_a_pod_that_appears_counts_all_its_usage_and_one_that_exits_none():
    s = Sampler()
    s.add(0.0, {"t1": ("sandbox", _c(1_000_000))})
    s.add(1.0, {"t1": ("sandbox", _c(1_200_000)), "t2": ("sandbox", _c(300_000))})
    s.add(2.0, {"t2": ("sandbox", _c(400_000))})           # t1 exited: no negative delta
    assert [x["roles"]["sandbox"]["cpu_usec"] for x in s.samples] == [500_000, 100_000]


def test_a_pod_missing_for_one_round_is_not_counted_twice():
    # The bug this guards: dropping a pod from memory when one read failed made it
    # "first seen" again, so its whole lifetime landed in a single interval.
    s = Sampler()
    s.add(0.0, {"r": ("router", _c(90_000_000))})
    s.add(1.0, {})                                          # cgroup briefly unreadable
    s.add(2.0, {"r": ("router", _c(90_200_000))})
    assert s.samples[-1]["roles"]["router"]["cpu_usec"] == 200_000


def test_a_window_reports_cores_throttling_and_memory_per_role():
    s = Sampler()
    s.add(0.0, {"r": ("router", _c(0, periods=0)), "d": ("driver", _c(0))})
    for t in range(1, 11):   # router: 2 cores, 1 in 10 periods throttled; driver: 0.5 cores
        s.add(float(t), {"r": ("router", _c(2_000_000 * t, mem=2**30, periods=10 * t, throttled=t)),
                         "d": ("driver", _c(500_000 * t, mem=2**31))})
    w = s.window(0.0, 10.0)
    assert w["samples"] == 10 and w["covered_s"] == pytest.approx(10.0)
    router, driver = w["roles"]["router"], w["roles"]["driver"]
    assert router["cpu_cores_mean"] == pytest.approx(2.0)
    assert router["cpu_core_s"] == pytest.approx(20.0)
    assert router["throttled_pct"] == pytest.approx(10.0)
    assert router["mem_mb_max"] == pytest.approx(1024.0)
    assert driver["cpu_cores_mean"] == pytest.approx(0.5)
    # No CFS quota means nothing could throttle: None, not a reassuring 0.
    assert driver["throttled_pct"] is None
    assert s.window(3.0, 5.0)["samples"] == 2


def test_a_window_older_than_the_observer_says_it_is_partial():
    s = Sampler()
    assert s.window(s.started - 60, s.started + 60)["partial"] is True


def test_querying_with_no_observers_records_why_instead_of_raising():
    got = role_load.query(0.0, 1.0, service="asp-role-observer.invalid")
    assert got["nodes"] == {} and got["errors"]


def test_asking_for_node_facts_with_no_observers_records_why_instead_of_raising():
    got = role_load.facts(service="asp-role-observer.invalid")
    assert got["nodes"] == {} and got["errors"]


def test_a_window_is_resolved_on_the_observers_own_clock():
    # The asker sends "from 60 s ago to 10 s ago"; an observer whose clock is 506 s
    # ahead (seen on one measured cluster) reads its own last 60..10 s, not eight minutes off.
    q = {"ago_start": ["60"], "ago_end": ["10"]}
    assert role_load.window_bounds(q, now=10_506.0) == (10_446.0, 10_496.0)


# ── /pmu endpoints ───────────────────────────────────────────────────────────

class _Sets:
    """A PmuSets stand-in that records what it was asked and can refuse."""

    def __init__(self):
        self.calls, self.open = [], set()

    def start(self, key, cgroup):
        from agentsysperf.pmu.sets import Busy
        if len(self.open) >= 1:
            raise Busy("1 sets open, cap 1")
        self.open.add(key); self.calls.append(("start", key, cgroup))
        return {"key": key, "cgroup": cgroup, "fds": 8}

    def mark(self, key):
        if key not in self.open:
            raise KeyError(key)
        return {"key": key, "counts": {"cycles": 1}}

    def stop(self, key):
        self.open.remove(key); return {"key": key}

    def status(self):
        return {"open": sorted(self.open)}


def test_pmu_start_resolves_a_pod_by_name_or_the_node_scope():
    sets = _Sets(); pods = {"task-abc": "kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1.slice"}
    st, body = role_load.handle_pmu("POST", "/pmu/start", {"key": ["k"], "pod": ["task-abc"]}, sets, pods)
    assert st == 200 and body["cgroup"].endswith("pod1.slice")
    sets.stop("k")
    st, body = role_load.handle_pmu("POST", "/pmu/start", {"key": ["k"], "scope": ["node"]}, sets, pods)
    assert st == 200 and body["cgroup"] == "kubepods.slice"


def test_pmu_refusals_say_why():
    sets = _Sets(); pods = {}
    assert role_load.handle_pmu("POST", "/pmu/start", {"key": ["k"], "pod": ["ghost"]}, sets, pods)[0] == 404
    assert role_load.handle_pmu("POST", "/pmu/start", {"key": ["k"]}, sets, pods)[0] == 400
    assert role_load.handle_pmu("GET", "/pmu/mark", {"key": ["ghost"]}, sets, pods)[0] == 404
    role_load.handle_pmu("POST", "/pmu/start", {"key": ["a"], "scope": ["node"]}, sets, pods)
    st, body = role_load.handle_pmu("POST", "/pmu/start", {"key": ["b"], "scope": ["node"]}, sets, pods)
    assert st == 429 and "cap 1" in body["error"]
    assert role_load.handle_pmu("GET", "/pmu/start", {"key": ["a"], "scope": ["node"]}, sets, pods)[0] == 404   # wrong method
    assert role_load.handle_pmu("GET", "/pmu", {}, None, pods)[0] == 503                                   # PMU off


def test_pmu_mark_and_stop_round_trip():
    sets = _Sets()
    role_load.handle_pmu("POST", "/pmu/start", {"key": ["a"], "scope": ["node"]}, sets, {})
    assert role_load.handle_pmu("GET", "/pmu/mark", {"key": ["a"]}, sets, {})[1]["counts"] == {"cycles": 1}
    assert role_load.handle_pmu("POST", "/pmu/stop", {"key": ["a"]}, sets, {})[0] == 200
    assert role_load.handle_pmu("GET", "/pmu", {}, sets, {})[1]["open"] == []


# ── observer discovery off-cluster ───────────────────────────────────────────


def test_observer_ips_fall_back_to_endpoints_when_dns_fails(monkeypatch):
    """A host driver (no cluster DNS) still finds the observers through the API."""
    import socket as _socket
    import sys
    import types

    from agentsysperf.streams import role_load as R

    def _no_dns(*a, **k):
        raise _socket.gaierror("Name or service not known")

    monkeypatch.setattr(R.socket, "getaddrinfo", _no_dns)
    sub = types.SimpleNamespace(addresses=[types.SimpleNamespace(ip="10.0.0.2"),
                                           types.SimpleNamespace(ip="10.0.0.1")])
    calls = []

    class _Core:
        def read_namespaced_endpoints(self, name, namespace):
            calls.append((name, namespace))
            return types.SimpleNamespace(subsets=[sub])

    class _Helper:
        core_v1_api = _Core()

    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox", types.ModuleType("k8s_agent_sandbox"))
    mod = types.ModuleType("k8s_agent_sandbox.k8s_helper")
    mod.K8sHelper = _Helper
    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox.k8s_helper", mod)
    assert R._observer_ips("asp-role-observer.agent-sysperf.svc.cluster.local", 9105) == ["10.0.0.1", "10.0.0.2"]
    assert calls == [("asp-role-observer", "agent-sysperf")]


def test_observer_ips_without_dns_or_api_is_an_oserror(monkeypatch):
    import socket as _socket
    import sys
    import types

    from agentsysperf.streams import role_load as R

    monkeypatch.setattr(R.socket, "getaddrinfo",
                        lambda *a, **k: (_ for _ in ()).throw(_socket.gaierror("nope")))

    class _Core:
        def read_namespaced_endpoints(self, name, namespace):
            raise RuntimeError("no kubeconfig")

    mod = types.ModuleType("k8s_agent_sandbox.k8s_helper")
    mod.K8sHelper = lambda: types.SimpleNamespace(core_v1_api=_Core())
    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox.k8s_helper", mod)
    with pytest.raises(OSError, match="endpoints lookup failed"):
        R._observer_ips("asp-role-observer.agent-sysperf.svc.cluster.local", 9105)
    # A bare name has no namespace to ask about: the DNS error stands.
    with pytest.raises(OSError):
        R._observer_ips("observer", 9105)


@pytest.mark.parametrize("cgroup", ["../etc", "kubepods.slice/../../etc", "a//b", ".", "/", "x/./y"])
def test_pmu_start_refuses_a_cgroup_path_that_could_leave_the_root(cgroup):
    """Unauthenticated port: cgroup= is a relative path under the root and nothing else."""
    sets = _Sets()
    st, body = role_load.handle_pmu("POST", "/pmu/start", {"key": ["k"], "cgroup": [cgroup]}, sets, {})
    assert st == 400 and "cgroup=" in body["error"]
    assert role_load.handle_pmu("POST", "/pmu/start", {"key": ["k"], "cgroup": ["kubepods.slice/x"]},
                                sets, {})[0] == 200
