#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The l3_cgroup layer against a fake observer: when it starts, what it records, how it fails."""
from __future__ import annotations

import threading
import time

from agentsysperf.analyzers._attribution_guard import attribution_refusal
from agentsysperf.measurements.l3_cgroup import CgroupPmuMeasurement
from agentsysperf.protocols import NullMeasurement
from agentsysperf.runner import RunContext
from agentsysperf.streams.role_load import ObserverError


class _Observer:
    def __init__(self, refuse=None, open_delay=0.0, stop_delay=0.0, unlisted=0, not_found=None):
        self.calls, self.refuse, self.open_delay = [], refuse, open_delay
        self.stop_delay = stop_delay
        #: How many /pmu/start calls answer 404 before the pod is listed (-1: never).
        self.unlisted = unlisted
        #: Another 404 body for /pmu/start, every time (a missing cgroup, a missing route).
        self.not_found = not_found
        self.threads = []
        self.n = 0

    def observers(self):
        return {"worker1": "10.0.0.1"}

    def call(self, ip, method, path, **params):
        self.calls.append((ip, method, path, params))
        self.threads.append((path, threading.current_thread() is threading.main_thread()))
        if path == "/pmu/start":
            if self.not_found:
                raise ObserverError(404, {"error": self.not_found})
            if self.unlisted:
                self.unlisted -= 1
                raise ObserverError(404, {"error": f"no pod {params['pod']!r} on this node (known: 3)"})
            time.sleep(self.open_delay)
            if self.refuse:
                raise RuntimeError(self.refuse)
            return {"cgroup": "kubepods.slice/x/pod1.slice", "fds": 3456, "open_seconds": 0.8}
        if path == "/pmu/mark":
            self.n += 1
            return {"at": 1000.0 + 2.0 * self.n, "cpus": 384,
                    "counts": {"cycles": 3_000_000_000 * self.n, "instructions": 6_000_000_000 * self.n,
                               "cache-references": 1_000_000 * self.n, "cache-misses": 100_000 * self.n,
                               "branch-instructions": 10_000 * self.n, "branch-misses": 100 * self.n,
                               "context-switches": 10 * self.n, "cpu-migrations": 0, "page-faults": 5 * self.n},
                    "time_enabled_ns": 10**9 * self.n, "time_running_ns": 10**9 * self.n,
                    "cpu_usage_usec": 1_000_000 * self.n}
        if path == "/pmu/stop":
            time.sleep(self.stop_delay)
            return {"marks": self.n}
        raise AssertionError(path)


class _Ctx:
    def __init__(self, ident):
        self._ident = ident

    def env_identity(self):
        return (lambda: self._ident) if self._ident is not None else None


IDENT = {"pod": "task-pod-1", "node": "worker1"}


def _layer(obs, ident=IDENT, **kw):
    m = CgroupPmuMeasurement(client=obs, **kw)
    m.set_context(_Ctx(ident))
    m.start(run_id="r1", output_dir=None)
    return m


def _admit(m):
    """As in a real run: no pod exists while admit is open; it exists at its close."""
    m._ctx._ident = None
    m.observe_span(span_id="t/admit", kind="governance", node_id="admit")
    m._ctx._ident = IDENT
    return m.finalize_span("t/admit")


def test_admit_starts_the_counters_at_its_close_and_the_next_phase_is_recorded():
    obs = _Observer()
    m = _layer(obs)
    assert _admit(m) == ()                                  # pod exists now: start kicked off
    m.observe_span(span_id="t/commit", kind="verify", node_id="commit")
    (rec,) = m.finalize_span("t/commit")
    assert rec.layer == "l3"
    p = rec.payload
    assert p["measured_scope"] == "environment_cgroup" and p["measured_host"] == "worker1"
    assert p["pod"] == "task-pod-1" and p["phase"] == "commit" and p["duration_s"] == 2.0
    assert p["ipc"] == 2.0 and p["cache_miss_pct"] == 10.0 and p["cycles"] == 3e9
    assert p["cpu_seconds"] == 1.0 and p["effective_ghz"] == 3.0
    assert p["counter_enabled_pct_min"] == 100.0 and p["counters_multiplexed"] is False
    assert p["llc_miss_per_s"] == 50_000.0
    starts = [c for c in obs.calls if c[2] == "/pmu/start"]
    assert starts == [("10.0.0.1", "POST", "/pmu/start", {"key": "r1:task-pod-1", "pod": "task-pod-1"})]
    m.stop()
    assert obs.calls[-1][2] == "/pmu/stop"
    # a cgroup-scoped row is attributable without any l1 record
    assert attribution_refusal(l3=p, l1={"measured_host": "driver-pod"}, require_l1=True) is None


def test_a_span_that_opens_before_the_set_is_ready_is_unmeasured_not_blocked():
    obs = _Observer(open_delay=0.5)
    m = _layer(obs, start_wait_s=0.05)
    _admit(m)
    t = time.perf_counter()
    m.observe_span(span_id="t/reason", kind="inference", node_id="reason")
    assert time.perf_counter() - t < 0.4
    assert m.finalize_span("t/reason") == ()
    assert "not ready for 1 span" in m.skip_reason
    time.sleep(0.6)
    m.observe_span(span_id="t/act", kind="tool", node_id="act")
    assert len(m.finalize_span("t/act")) == 1
    m.stop()


def test_a_refusal_is_named_and_nothing_is_written():
    obs = _Observer(refuse="429: 4 sets open, cap 4")
    m = _layer(obs)
    _admit(m)
    m.observe_span(span_id="t/commit", kind="verify", node_id="commit")
    assert m.finalize_span("t/commit") == ()
    assert "worker1: 429" in m.skip_reason
    m.stop()
    assert not [c for c in obs.calls if c[2] == "/pmu/stop"]
    assert len([c for c in obs.calls if c[2] == "/pmu/start"]) == 1, "only a 404 is asked again"


def test_without_an_environment_identity_the_layer_is_silent_and_says_why():
    obs = _Observer()
    m = _layer(obs, ident=None)
    m.observe_span(span_id="s", kind="compute", node_id="act")
    assert m.finalize_span("s") == () and obs.calls == []
    assert "not a sandbox run" in m.skip_reason


def test_non_phase_spans_are_ignored():
    obs = _Observer()
    m = _layer(obs)
    _admit(m)
    m.observe_span(span_id="t/turn_1/some_sub", kind="compute", node_id="turn_1")
    assert m.finalize_span("t/turn_1/some_sub") == ()


def test_a_serial_run_closes_each_finished_pods_set_before_the_next_task():
    # 2026-10-15: a 10-task run kept every pod's set open until the run ended and was
    # refused counters from task 5 on (observer cap 4).
    obs = _Observer()
    m = _layer(obs)
    for i in range(1, 7):
        m._ctx._ident = {"pod": f"task-pod-{i}", "node": "worker1"}
        m.finalize_span(f"t{i}/admit")                      # pod exists: its set starts
        m.observe_span(span_id=f"t{i}/act", kind="tool", node_id="act")
        assert len(m.finalize_span(f"t{i}/act")) == 1
        assert list(m._sessions) == [f"task-pod-{i}"]       # never more than one open
    stops = [c[3]["key"] for c in obs.calls if c[2] == "/pmu/stop"]
    assert stops == [f"r1:task-pod-{i}" for i in range(1, 6)]
    m.stop()
    assert [c[3]["key"] for c in obs.calls if c[2] == "/pmu/stop"][-1] == "r1:task-pod-6"


def test_a_pod_with_a_span_still_open_keeps_its_set():
    obs = _Observer()
    m = _layer(obs)
    m._ctx._ident = {"pod": "a", "node": "worker1"}
    m.finalize_span("a/admit")
    m.observe_span(span_id="a/act", kind="tool", node_id="act")    # still open
    m._ctx._ident = {"pod": "b", "node": "worker1"}
    m.finalize_span("b/admit")
    assert set(m._sessions) == {"a", "b"}
    assert not [c for c in obs.calls if c[2] == "/pmu/stop"]
    m.stop()


class _NoObservers(_Observer):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def observers(self):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_with_no_observer_answering_it_says_so_rather_than_that_one_refused():
    # With the observer Service unreachable this read "observer refused: <node>: no
    # observer for this node", which sends an operator after a refusal no observer made.
    for answer in ({}, ConnectionRefusedError("asp-role-observer: connection refused")):
        m = _layer(_NoObservers(answer))
        _admit(m)
        m.observe_span(span_id="t/commit", kind="verify", node_id="commit")
        assert m.finalize_span("t/commit") == ()
        assert m.skip_reason == "no role observer answered (asp-role-observer)"
        assert "refused" not in m.skip_reason


def test_a_node_no_observer_serves_is_named_as_such():
    m = _layer(_NoObservers({"worker2": "10.0.0.2"}))
    _admit(m)
    m.observe_span(span_id="t/commit", kind="verify", node_id="commit")
    assert m.finalize_span("t/commit") == ()
    assert m.skip_reason == "no role observer on node(s) worker1"


def _opened(m, pod="task-pod-1", timeout=1.0):
    """Wait, as the runtime's boot does, until the layer's own thread has the pod's set."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sess = m._sessions.get(pod)
        if sess is not None and sess.ready.is_set():
            return sess
        time.sleep(0.005)
    raise AssertionError(f"no set for {pod} within {timeout} s")


def _provision(m, ident=IDENT):
    """As in an image-mode run: the pod is up mid-provision and the environment says so."""
    m._ctx._ident = None
    m.observe_span(span_id="t/admit", kind="governance", node_id="admit")
    m._ctx._ident = ident
    t = time.perf_counter()
    m.observe_env_pod()
    return time.perf_counter() - t


def test_a_pod_announced_while_it_provisions_is_ready_before_the_next_span():
    # Live, cluster profile: with the set opened at the close of admit/provision, the span
    # after admit waited ~0.33 s for it (rc4: inside the agent span; rc5: just before it).
    obs = _Observer(open_delay=0.3)
    m = _layer(obs)
    assert _provision(m) < 0.05, "the open runs on the layer's thread, not the provisioner's"
    time.sleep(0.4)                                         # the runtime boots meanwhile
    assert m.finalize_span("t/admit") == ()
    t = time.perf_counter()
    m.observe_span(span_id="t/agent", kind="agent_step", node_id="agent")
    assert time.perf_counter() - t < 0.05, "nothing left to wait for at the span's open"
    (rec,) = m.finalize_span("t/agent")
    assert rec.payload["pod"] == "task-pod-1" and rec.payload["node_id"] == "agent"
    assert [c[2] for c in obs.calls if c[2] == "/pmu/start"] == ["/pmu/start"]
    assert ("/pmu/start", False) in obs.threads
    m.stop()


def test_announcing_a_pod_starts_no_thread_on_the_announcers(monkeypatch):
    # The announcement runs inside admit/provision, where a thread start (~0.2 ms) is harness
    # time in the provisioning number; a thread started ahead takes the work instead.
    before = set(threading.enumerate())
    obs = _Observer()
    m = _layer(obs)
    started = []
    real = threading.Thread.start

    def spy(self):
        if threading.current_thread() is threading.main_thread():
            started.append(self.name)
        real(self)

    monkeypatch.setattr(threading.Thread, "start", spy)
    for i in (1, 2):
        pod = f"task-pod-{i}"
        _provision(m, {"pod": pod, "node": "worker1"})
        assert started == [], "a thread started on the provisioning thread"
        _opened(m, pod)
        m.observe_span(span_id=f"{pod}/agent", kind="agent_step", node_id="agent")
        assert len(m.finalize_span(f"{pod}/agent")) == 1
    ours = [t for t in threading.enumerate() if t.name == "l3_cgroup" and t not in before]
    assert ours, "the layer's threads"
    m.stop()
    for t in ours:
        t.join(1.0)
    assert not [t for t in ours if t.is_alive()], "stop() ends the spare"


def test_closing_the_previous_pods_set_is_not_on_the_tasks_thread():
    # Live: every task but the first had 220 ms between admit/provision and admit/stage,
    # the previous pod's /pmu/stop made at the close of admit/provision.
    obs = _Observer(stop_delay=0.3)
    m = _layer(obs)
    _admit(m)
    m.observe_span(span_id="t/act", kind="tool", node_id="act")
    assert len(m.finalize_span("t/act")) == 1
    for announce in (False, True):
        pod = f"task-pod-{2 + announce}"
        m._ctx._ident = {"pod": pod, "node": "worker1"}
        t = time.perf_counter()
        m.observe_env_pod() if announce else m.finalize_span(f"{pod}/admit/provision")
        assert time.perf_counter() - t < 0.1
        m.observe_span(span_id=f"{pod}/act", kind="tool", node_id="act")
        assert len(m.finalize_span(f"{pod}/act")) == 1
    paths = [(c[2], c[3].get("key")) for c in obs.calls if c[2] in ("/pmu/start", "/pmu/stop")]
    assert paths == [("/pmu/start", "r1:task-pod-1"), ("/pmu/stop", "r1:task-pod-1"),
                     ("/pmu/start", "r1:task-pod-2"), ("/pmu/stop", "r1:task-pod-2"),
                     ("/pmu/start", "r1:task-pod-3")], "each close before the next open"
    assert ("/pmu/stop", True) not in obs.threads
    m.stop()


def test_an_observer_that_has_not_listed_the_pod_yet_is_asked_again(caplog):
    # The observer lists its node's pods every 5 s; a set asked for as soon as the pod is
    # up can be ahead of that listing.
    caplog.set_level("INFO", logger="agentsysperf.measurements.l3_cgroup")
    obs = _Observer(unlisted=2)
    m = _layer(obs)
    m.START_RETRY_S = 0.01
    _provision(m)
    _opened(m)                                              # the runtime boots meanwhile
    m.observe_span(span_id="t/agent", kind="agent_step", node_id="agent")
    assert len(m.finalize_span("t/agent")) == 1
    assert len([c for c in obs.calls if c[2] == "/pmu/start"]) == 3
    assert "3 request(s) over" in caplog.text, "how long the listing took is in the log"
    assert m.skip_reason == "counters were not ready for 0 span(s)"
    m.stop()


def test_a_pod_the_observer_never_lists_is_a_refusal_once_the_retries_run_out():
    obs = _Observer(unlisted=-1)
    m = _layer(obs)
    m.START_RETRY_S, m.START_RETRY_FOR_S = 0.01, 0.05
    _provision(m)
    m.observe_span(span_id="t/agent", kind="agent_step", node_id="agent")
    assert m.finalize_span("t/agent") == ()
    _opened(m)
    assert "observer refused: worker1: 404: no pod 'task-pod-1'" in m.skip_reason
    m.stop()
    assert not [c for c in obs.calls if c[2] == "/pmu/stop"]


def test_a_span_never_waits_for_a_pod_the_observer_has_not_listed():
    # With the real retry window a pod the observer never lists (its listing failing, say)
    # used to hold the agent's open and the commit's open for start_wait_s each: +3 s a task.
    obs = _Observer(unlisted=-1)
    m = _layer(obs)
    assert m.START_RETRY_FOR_S > 2 * m.start_wait_s
    _provision(m)
    for phase in ("agent", "commit"):
        t = time.perf_counter()
        m.observe_span(span_id=f"t/{phase}", kind="phase", node_id=phase)
        assert time.perf_counter() - t < 0.1, f"{phase} waited for the observer's listing"
        assert m.finalize_span(f"t/{phase}") == ()
    assert m.skip_reason == "counters were not ready for 2 span(s)"
    t = time.perf_counter()
    m.stop()                                                # cuts the retries short
    assert time.perf_counter() - t < 1.0
    assert "observer refused: worker1: 404: no pod 'task-pod-1'" in m.skip_reason


def test_only_the_observers_not_listed_answer_is_asked_again():
    # A 404 for a cgroup path that is not there (another cgroup layout) or a route the
    # observer does not serve (an older image) does not clear by waiting: refused at once.
    for body in ("no cgroup kubepods.slice/x under /host/sys/fs/cgroup", "HTTP Error 404: Not Found"):
        obs = _Observer(not_found=body)
        m = _layer(obs)
        _provision(m)
        t = time.perf_counter()
        m.observe_span(span_id="t/agent", kind="agent_step", node_id="agent")
        assert time.perf_counter() - t < 0.1
        assert m.finalize_span("t/agent") == ()
        assert m.skip_reason == f"observer refused: worker1: 404: {body}"
        assert len([c for c in obs.calls if c[2] == "/pmu/start"]) == 1
        m.stop()


def test_a_node_whose_listing_never_came_is_not_retried_until_it_lists_a_pod():
    obs = _Observer(unlisted=-1)
    m = _layer(obs)
    m.START_RETRY_S, m.START_RETRY_FOR_S = 0.01, 0.05

    def task(pod):
        before = len([c for c in obs.calls if c[2] == "/pmu/start"])
        _provision(m, {"pod": pod, "node": "worker1"})
        _opened(m, pod)
        return len([c for c in obs.calls if c[2] == "/pmu/start"]) - before

    assert task("p1") > 2                                   # retried until the window ran out
    assert task("p2") == 1, "the node's listing never came: one request, as before retries"
    obs.unlisted = 0
    assert task("p3") == 1 and not m._sessions["p3"].failed  # it lists again
    obs.unlisted = 1
    assert task("p4") == 2, "a node that listed a pod is retried again"
    m.stop()


def test_the_end_of_a_run_does_not_wait_out_an_open_still_being_retried():
    obs = _Observer(unlisted=-1)
    m = _layer(obs)
    m.START_RETRY_S = 5.0
    _provision(m)
    time.sleep(0.05)
    t = time.perf_counter()
    m.stop()
    assert time.perf_counter() - t < 1.0


def test_a_pod_announced_just_before_the_end_of_a_run_opens_no_set_after_it():
    # Its identity can take an API read (~40 ms) on the opening thread; a stop() inside
    # that read used to find no session, and the set opened after it was never closed.
    obs = _Observer()
    m = _layer(obs)

    def slow():
        time.sleep(0.1)
        return IDENT

    m._ctx.env_identity = lambda: slow
    m.observe_env_pod()
    time.sleep(0.02)
    m.stop()
    time.sleep(0.2)
    assert [c[2] for c in obs.calls] == [] and m._sessions == {}


def test_a_set_closed_while_the_previous_one_is_closing_is_never_opened():
    obs = _Observer(stop_delay=0.3)
    m = _layer(obs)
    _admit(m)
    m.observe_span(span_id="t/act", kind="tool", node_id="act")
    assert len(m.finalize_span("t/act")) == 1
    m._ctx._ident = {"pod": "task-pod-2", "node": "worker1"}
    m.observe_env_pod()                     # its thread closes task-pod-1's set first (0.3 s)
    time.sleep(0.05)
    t = time.perf_counter()
    m.stop()
    assert time.perf_counter() - t < 0.6, "stop() waits out the close, not an open after it"
    assert [(c[2], c[3]["key"]) for c in obs.calls if c[2] != "/pmu/mark"] == [
        ("/pmu/start", "r1:task-pod-1"), ("/pmu/stop", "r1:task-pod-1")]
    assert "refused" not in m.skip_reason


class _Raises(NullMeasurement):
    name = "broken"

    def observe_env_pod(self):
        raise RuntimeError("boom")


def test_the_run_context_tells_the_layers_on_the_thread_that_bound_the_environment():
    obs = _Observer()
    m = CgroupPmuMeasurement(client=obs)
    with RunContext(measurements=[_Raises(), m], run_id="r1") as ctx:
        ctx.set_env_identity(lambda: IDENT)                 # bound for this thread only
        ctx.env_pod_known()                                 # a raising layer is skipped
        for _ in range(100):
            if m._sessions and m._sessions["task-pod-1"].ready.is_set():
                break
            time.sleep(0.01)
        assert [c[2] for c in obs.calls] == ["/pmu/start"]
        other = threading.Thread(target=ctx.env_pod_known)
        other.start()
        other.join()
        assert len(m._sessions) == 1, "another thread's environment is not this one"
        ctx.set_env_identity(None)
