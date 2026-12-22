#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One experiment at a time: the lease's arithmetic against a fake coordination API."""
from __future__ import annotations

import copy
import datetime as dt
import json
import random
import threading
import time
from types import SimpleNamespace as NS

import pytest

from agentsysperf.launch import lease as L


class _ApiError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


class _Api:
    """read/create/replace/delete on one Lease, as the API server does them: a 404 when
    absent, a 409 for a create of an existing Lease, and a 409 for a replace or a delete
    whose resourceVersion is not the stored one. Reads hand out copies, so a caller's
    edits reach the server only through a write. ``before_write`` runs once, just before
    the next write is checked: another driver's write landing between a read and a write.
    """

    def __init__(self):
        self.lease = None
        self.version = 0
        self.ops = []
        self.before_write = None
        self.lock = threading.RLock()

    def _interleave(self):
        hook, self.before_write = self.before_write, None
        if hook:
            hook()

    def _store(self, body):
        self.version += 1
        body = copy.deepcopy(body)
        body.metadata.resource_version = str(self.version)
        self.lease = body

    def _check(self, rv):
        if self.lease is None:
            raise _ApiError(404)
        if rv is not None and rv != self.lease.metadata.resource_version:
            raise _ApiError(409)

    def read_namespaced_lease(self, name, ns):
        with self.lock:
            if self.lease is None:
                raise _ApiError(404)
            return copy.deepcopy(self.lease)

    def create_namespaced_lease(self, ns, body):
        self._interleave()
        with self.lock:
            if self.lease is not None:
                raise _ApiError(409)
            self.ops.append("create")
            self._store(body)

    def replace_namespaced_lease(self, name, ns, body):
        self._interleave()
        with self.lock:
            self._check(getattr(body.metadata, "resource_version", None))
            self.ops.append("replace")
            self._store(body)

    def delete_namespaced_lease(self, name, ns, body=None):
        self._interleave()
        with self.lock:
            self._check(body.preconditions.resource_version if body else None)
            self.ops.append("delete")
            self.lease = None

    def members(self):
        return sorted(json.loads(self.lease.metadata.annotations[L.MEMBERS_ANNOTATION]))


@pytest.fixture(autouse=True)
def _k8s_shim(monkeypatch):
    """lease.py imports kubernetes lazily; give it the names it uses."""
    import sys, types
    k = types.ModuleType("kubernetes"); c = types.ModuleType("kubernetes.client")
    e = types.ModuleType("kubernetes.client.exceptions")
    e.ApiException = _ApiError
    c.V1Lease = lambda metadata, spec: NS(metadata=metadata, spec=spec)
    c.V1ObjectMeta = lambda **kw: NS(**kw)
    c.V1LeaseSpec = lambda **kw: NS(**kw)
    c.V1DeleteOptions = lambda **kw: NS(**kw)
    c.V1Preconditions = lambda **kw: NS(**kw)
    c.exceptions = e; k.client = c
    monkeypatch.setitem(sys.modules, "kubernetes", k)
    monkeypatch.setitem(sys.modules, "kubernetes.client", c)
    monkeypatch.setitem(sys.modules, "kubernetes.client.exceptions", e)
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_NAMESPACE", "agent-sandbox-system")
    for var in ("AGENTSYSPERF_EXPERIMENT_LEASE", L.HOLDER_ENV, "JOB_COMPLETION_INDEX"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(L, "_backoff", lambda: time.sleep(random.uniform(0, 0.002)))


def test_the_first_experiment_takes_the_lease_and_the_second_is_refused():
    api = _Api()
    assert L.acquire("ladder_full_1", api) is True
    with pytest.raises(L.Busy, match="ladder_full_1"):
        L.acquire("characterize_fix_git_2", api)
    assert L.current(api)["holder"] == "ladder_full_1"


def test_release_frees_it_only_for_its_holder():
    api = _Api()
    L.acquire("a", api)
    L.release("b", api)                 # not the holder: nothing happens
    assert L.current(api)["holder"] == "a"
    L.release("a", api)
    assert L.current(api) is None


def test_a_dead_holders_lease_expires_and_is_taken_over(monkeypatch):
    api = _Api()
    L.acquire("died", api)
    old = L._now() - dt.timedelta(seconds=L.LEASE_SECONDS + 5)
    api.lease.spec.renew_time = old
    assert L.current(api)["expired"] is True
    assert L.acquire("next", api) is True
    assert api.lease.spec.lease_transitions == 1


def test_renew_by_a_non_holder_is_refused():
    api = _Api()
    L.acquire("a", api)
    with pytest.raises(L.Busy):
        L.renew("b", api)


def test_held_releases_on_the_way_out_even_when_the_run_raises(monkeypatch):
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    with pytest.raises(RuntimeError):
        with L.held("run-1") as taken:
            assert taken is True and L.current(api)["holder"] == "run-1"
            raise RuntimeError("the run failed")
    assert L.current(api) is None


def test_without_a_cluster_the_run_proceeds_unserialised(monkeypatch):
    monkeypatch.setattr(L, "_api", lambda: None)
    with L.held("host-run") as taken:
        assert taken is False


def test_the_lease_can_be_switched_off_deliberately(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "off")
    monkeypatch.setattr(L, "_api", lambda: (_ for _ in ()).throw(AssertionError("must not be called")))
    with L.held("x") as taken:
        assert taken is False


def test_a_host_or_docker_run_never_opens_the_cluster_api(monkeypatch):
    """With a ~/.kube/config pointing at an unreachable cluster, a plain single-node run
    used to retry that API server before giving up. The lease is for runs that share the
    cluster's sandbox nodes; the others must not even look for a kubeconfig."""
    monkeypatch.setattr(L, "_api", lambda: (_ for _ in ()).throw(AssertionError("must not be called")))
    for engine in ("host", "docker"):
        with L.held("run-1", engine=engine) as taken:
            assert taken is False
        assert "runs on this host" in L.wanted(engine)


def test_the_cluster_engine_takes_the_lease_and_a_caller_without_an_engine_still_tries(monkeypatch):
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    with L.held("lad_1", engine=L.CLUSTER_ENGINE) as taken:
        assert taken is True and L.current(api)["holder"] == "lad_1"
    assert L.current(api) is None
    with L.held("dash-1") as taken:              # engine unknown: the pre-2.0 behaviour
        assert taken is True
    assert L.wanted(None) is None and L.wanted("k8s-sandbox") is None


def test_lease_on_forces_it_for_a_host_run_and_off_skips_it_for_the_cluster_one(monkeypatch):
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "on")
    with L.held("run-2", engine="host") as taken:
        assert taken is True
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "off")
    monkeypatch.setattr(L, "_api", lambda: (_ for _ in ()).throw(AssertionError("must not be called")))
    with L.held("lad_2", engine=L.CLUSTER_ENGINE) as taken:
        assert taken is False


def test_a_nested_hold_in_the_same_process_neither_acquires_nor_releases(monkeypatch):
    # A ladder holds the lease once; each rung's run-streams call enters held() again.
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    with L.held("ladder_quick_1") as outer:
        assert outer is True
        with L.held("ladder_quick_1_n4") as inner:
            assert inner is True
            assert L.current(api)["holder"] == "ladder_quick_1", "the ladder, not its rung"
        assert L.current(api) is not None, "the rung's exit must not release the ladder's lease"
    assert L.current(api) is None


# ── Fan-out: the shards of one Job are one experiment ─────────────────────────────────
#
# The chart sets AGENTSYSPERF_EXPERIMENT_HOLDER to the Job's name in every shard of a
# fan-out Job. Without it each shard took the lease under its own minted id, run-<second>:
# shards that started in different seconds refused each other (exit 75), and shards that
# shared a second shared the holder, so the first to finish deleted the lease while its
# siblings still ran.

JOB = "asp-agentsysperf-driver-1"


class _Clock:
    def __init__(self):
        self.t = dt.datetime(2026, 10, 27, 16, 18, 21, tzinfo=dt.timezone.utc)

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += dt.timedelta(seconds=seconds)


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(L, "_now", c)
    return c


def _shard_holder(monkeypatch, started_at):
    """The holder a shard's `agentsysperf run` (no --run-id) asks for: its minted id, which
    the Job's name replaces."""
    monkeypatch.setenv(L.HOLDER_ENV, JOB)
    return L.holder_identity(f"run-{started_at}")


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("seconds_apart", [0, 1])
@pytest.mark.parametrize("order", ["first-in-first-out", "last-in-first-out"])
def test_every_shard_of_a_job_holds_the_lease_until_the_last_one_leaves(
        monkeypatch, clock, n, seconds_apart, order):
    api = _Api()
    shards = []
    for i in range(n):
        holder = _shard_holder(monkeypatch, 1793117901 + i * seconds_apart)
        assert L.acquire(holder, api, member=f"shard{i}") is True, f"shard {i} refused"
        shards.append((holder, f"shard{i}"))
        clock.advance(seconds_apart)
    assert {h for h, _ in shards} == {JOB}
    assert api.members() == sorted(m for _, m in shards)
    leaving = shards if order == "first-in-first-out" else shards[::-1]
    for k, (holder, member) in enumerate(leaving):
        with pytest.raises(L.Busy, match=JOB):
            L.acquire("characterize_fix_git_2", api)
        L.release(holder, api, member=member)
        still = sorted(m for _, m in leaving[k + 1:])
        if still:
            assert L.current(api)["holder"] == JOB, f"{member} left and freed it for {still}"
            assert api.members() == still
    assert L.current(api) is None and api.ops[-1] == "delete"
    assert L.acquire("characterize_fix_git_2", api) is True


def test_without_the_job_holder_a_shard_keeps_its_own_run_id(monkeypatch):
    # A host run or a one-pod Job: the holder is the run id, as before.
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    with L.held("terminal-bench_1793117902") as taken:
        assert taken and L.current(api)["holder"] == "terminal-bench_1793117902"
    assert L.current(api) is None


def test_a_shard_joins_through_held_and_its_exit_leaves_the_lease_to_a_sibling(monkeypatch, clock):
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    L.acquire(JOB, api, member="shard0")               # shard 0 started a second earlier
    clock.advance(1)
    monkeypatch.setenv(L.HOLDER_ENV, JOB)
    monkeypatch.setenv("JOB_COMPLETION_INDEX", "1")
    with L.held("run-1793117902", engine=L.CLUSTER_ENGINE) as taken:
        assert taken is True
        assert L.current(api)["holder"] == JOB and api.members() == ["shard0", "shard1"]
    assert L.current(api)["holder"] == JOB, "shard 1's exit released shard 0's lease"
    assert api.members() == ["shard0"]
    L.release(JOB, api, member="shard0")
    assert L.current(api) is None


def test_a_renewal_in_flight_as_a_shard_leaves_does_not_put_it_back(monkeypatch, clock):
    """held() used to stop its renewer and release at once. A renewal that had read the
    lease then wrote after the release, lost on the resourceVersion, read again and put
    the shard that had just left back, so the last shard out replaced the lease instead
    of deleting it and the next experiment was refused until it expired. A process that
    exited while that renewal retried could abort. Leaving waits for the renewal."""
    api = _Api()
    monkeypatch.setattr(L, "_api", lambda: api)
    monkeypatch.setattr(L, "LEASE_SECONDS", 0.03)      # renew every 10 ms; the clock is frozen
    monkeypatch.setenv(L.HOLDER_ENV, JOB)
    monkeypatch.setenv("JOB_COMPLETION_INDEX", "0")
    L.acquire(JOB, api, member="shard1")
    leaving, in_flight, renewers = threading.Event(), threading.Event(), []

    class _Thread(threading.Thread):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            renewers.append(self)

        def join(self, timeout=None):
            leaving.set()                   # the shard waits for its renewer
            super().join(timeout)

    real_release = L.release

    def release(*args, **kwargs):
        real_release(*args, **kwargs)
        leaving.set()                       # the shard's release landed first

    def renewal_in_flight():                # the renewer read the lease; hold its write
        in_flight.set()
        leaving.wait(10)

    monkeypatch.setattr(L, "threading", NS(Event=threading.Event, Thread=_Thread))
    monkeypatch.setattr(L, "release", release)
    with L.held("run-1793117901", engine=L.CLUSTER_ENGINE) as taken:
        assert taken is True and api.members() == ["shard0", "shard1"]
        api.before_write = renewal_in_flight
        assert in_flight.wait(10), "no renewal started"
    still_renewing = [t for t in renewers if t.is_alive()]
    for t in renewers:
        threading.Thread.join(t, 10)
    assert api.members() == ["shard1"], "the renewal in flight put the shard that left back"
    assert not still_renewing, "held() returned with its renewal still running"
    real_release(JOB, api, member="shard1")
    assert L.current(api) is None, "the last shard out left the lease held"


def test_two_shards_creating_the_lease_at_once_both_hold_it():
    # Both read 404; shard 1's create lands first. Shard 0's create gets a 409, which used
    # to escape as a generic error: the run went ahead unserialised with a warning.
    api = _Api()
    api.before_write = lambda: L.acquire(JOB, api, member="shard1")
    assert L.acquire(JOB, api, member="shard0") is True
    assert api.members() == ["shard0", "shard1"]


def test_a_create_lost_to_another_experiment_is_refused_not_run_unserialised():
    api = _Api()
    api.before_write = lambda: L.acquire("other_experiment", api, member="x")
    with pytest.raises(L.Busy, match="other_experiment"):
        L.acquire(JOB, api, member="shard0")
    assert L.current(api)["holder"] == "other_experiment"


def test_a_join_racing_a_siblings_write_keeps_both_entries():
    # Shard 2 reads the lease; shard 1's join lands before shard 2's write. Without the
    # resourceVersion one of the two entries was lost.
    api = _Api()
    L.acquire(JOB, api, member="shard0")
    api.before_write = lambda: L.acquire(JOB, api, member="shard1")
    L.acquire(JOB, api, member="shard2")
    assert api.members() == ["shard0", "shard1", "shard2"]


def test_the_last_shard_leaving_as_a_sibling_joins_does_not_delete_it_from_under_it():
    api = _Api()
    L.acquire(JOB, api, member="shard0")
    api.before_write = lambda: L.acquire(JOB, api, member="shard1")   # a retried shard
    L.release(JOB, api, member="shard0")
    assert L.current(api)["holder"] == JOB and api.members() == ["shard1"]


def test_a_killed_shard_stops_counting_once_it_has_missed_the_lease_duration(clock):
    api = _Api()
    for i in range(3):
        L.acquire(JOB, api, member=f"shard{i}")
    # shard 0 is OOM-killed: it never renews and never leaves. The others renew on schedule.
    for _ in range(4):
        clock.advance(L.LEASE_SECONDS / 3)
        L.renew(JOB, api, member="shard1")
        L.renew(JOB, api, member="shard2")
    assert api.members() == ["shard1", "shard2"]
    L.release(JOB, api, member="shard1")
    with pytest.raises(L.Busy):
        L.acquire("next_experiment", api)
    L.release(JOB, api, member="shard2")
    assert L.current(api) is None, "the dead shard's entry kept the lease past the last live one"


def test_a_lease_left_to_a_freshly_killed_shard_expires_and_is_then_taken_over(clock):
    api = _Api()
    L.acquire(JOB, api, member="shard0")
    L.acquire(JOB, api, member="shard1")
    clock.advance(10)
    L.release(JOB, api, member="shard1")        # shard 0 was killed a moment ago
    assert L.current(api)["holder"] == JOB      # its entry is still fresh: not deleted
    clock.advance(L.LEASE_SECONDS - 20)
    with pytest.raises(L.Busy, match=JOB):
        L.acquire("next_experiment", api)
    clock.advance(30)                           # nobody renewed for the lease's duration
    assert L.current(api)["expired"] is True
    assert L.acquire("next_experiment", api, member="x") is True
    assert api.lease.spec.lease_transitions == 1 and api.members() == ["x"]


def test_shards_running_concurrently_are_one_experiment_and_others_wait():
    """Real threads on one fake API server: four shards join at random moments, renew and
    leave in random order, while another experiment keeps trying to start. It must never
    get the lease while a shard is still inside, and must get it once none is."""
    for _ in range(5):
        api = _Api()
        inside, guard = set(), threading.Lock()
        joined = threading.Barrier(4 + 1)
        violations, errors, rival_took = [], [], []
        done = threading.Event()

        def shard(i):
            try:
                time.sleep(random.uniform(0, 0.01))
                assert L.acquire(JOB, api, member=f"shard{i}") is True
                with guard:
                    inside.add(i)
                joined.wait()
                for _ in range(3):
                    time.sleep(random.uniform(0, 0.01))
                    L.renew(JOB, api, member=f"shard{i}")
                with guard:
                    inside.discard(i)       # before release: never counts a shard that left
                L.release(JOB, api, member=f"shard{i}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def rival():
            while True:
                # Read before the attempt: once every shard has left, this attempt must
                # take the lease, and a Busy from it is a failure, not a retry.
                last = done.is_set()
                try:
                    L.acquire("other_experiment", api, member="o")
                except L.Busy:
                    if last:
                        return
                    continue
                with guard:
                    if inside:
                        violations.append(sorted(inside))
                rival_took.append(True)
                return

        threads = [threading.Thread(target=shard, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        joined.wait()
        r = threading.Thread(target=rival)
        r.start()
        for t in threads:
            t.join()
        done.set()
        r.join()
        assert not errors, errors
        assert not violations, f"another experiment took the lease while {violations} ran"
        assert rival_took, "the lease was not free after the last shard left"
