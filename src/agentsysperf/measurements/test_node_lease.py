#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One owner per node for the node-wide layers.

The defect: ``run_benchmark`` registers every discovered probe, so N concurrent
benchmark processes each start their own node-wide collector on one PMU. Three
concurrent ``perf stat -a`` sessions measured here returned counter-enabled
fractions of 22–91% and cycle counts diverging 1.81e9 / 4.98e9 / 1.96e9 — wrong
numbers that look like data.

Every test points the lease at a ``tmp_path`` file. Using the real
``/tmp/agentsysperf-node-layers.lock`` would make these tests contend with any
benchmark running on the box, which is exactly the failure they exist to prevent.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import stat

import pytest

from agentsysperf.measurements._node_lease import (
    DEFAULT_LOCK_PATH,
    DENIED_ATTR,
    LOCK_PATH_ENV,
    NodeLayerLease,
    lock_path,
)
from agentsysperf.protocols import MeasurementRecord, NullMeasurement
from agentsysperf.runner import RunContext, track_span


@pytest.fixture
def lease_path(tmp_path, monkeypatch):
    p = tmp_path / "node-layers.lock"
    monkeypatch.setenv(LOCK_PATH_ENV, str(p))
    return p


class _NodeProbe(NullMeasurement):
    """A node-wide probe that records whether it was ever started."""

    name = "fake_node"
    layer = "fake_node"
    node_scoped = True

    def __init__(self) -> None:
        self.started = False

    def start(self, *, run_id, output_dir) -> None:
        self.started = True

    def finalize_span(self, span_id):
        return (MeasurementRecord(span_id=span_id, layer=self.layer, payload={}),)


class _TaskProbe(NullMeasurement):
    """A task-scoped probe, which must be unaffected by the election."""

    name = "fake_task"
    layer = "fake_task"

    def __init__(self) -> None:
        self.started = False

    def start(self, *, run_id, output_dir) -> None:
        self.started = True

    def finalize_span(self, span_id):
        return (MeasurementRecord(span_id=span_id, layer=self.layer, payload={}),)


# ── The lease ───────────────────────────────────────────────────────────────

def test_the_first_holder_wins_and_the_second_loses(lease_path):
    a, b = NodeLayerLease(), NodeLayerLease()
    assert a.acquire() is True
    assert b.acquire() is False, "two processes must not both own the PMU"
    a.release()
    assert b.acquire() is True, "the lease must be reusable once released"
    b.release()


def test_release_is_idempotent_and_safe_when_never_held(lease_path):
    lease = NodeLayerLease()
    lease.release()                      # never acquired
    assert lease.acquire() is True
    lease.release()
    lease.release()                      # twice
    assert lease.held is False


def _child_reports_whether_it_got_the_lease(path: str, q) -> None:
    os.environ[LOCK_PATH_ENV] = path
    lease = NodeLayerLease()
    q.put(lease.acquire())
    lease.release()


def test_a_second_PROCESS_is_denied(lease_path):
    """The case the mechanism exists for; an in-process check cannot show it.

    ``run-streams`` spawns workers with ``multiprocessing``, and two
    ``agentsysperf run`` invocations in two terminals contend identically.
    """
    held = NodeLayerLease()
    assert held.acquire() is True
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child_reports_whether_it_got_the_lease,
                    args=(str(lease_path), q))
    p.start()
    got = q.get(timeout=30)
    p.join(timeout=30)
    held.release()
    assert got is False


def test_the_lease_dies_with_its_holder(lease_path):
    """flock is released by the kernel on exit, including SIGKILL.

    A PID file or a timeout-based lease would leave the node layers unownable
    after a crash, which is worse than the contention it guards against.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child_reports_whether_it_got_the_lease,
                    args=(str(lease_path), q))
    p.start()
    assert q.get(timeout=30) is True
    p.join(timeout=30)
    assert NodeLayerLease().acquire() is True


def test_an_unopenable_lock_path_grants_rather_than_disables(monkeypatch, tmp_path):
    """Refusing here would trade a working capability for a hypothetical risk."""
    monkeypatch.setenv(LOCK_PATH_ENV, str(tmp_path / "nonexistent-dir" / "l.lock"))
    lease = NodeLayerLease()
    assert lease.acquire() is True
    lease.release()


def test_the_lease_file_is_created_readable_by_others_and_writable_by_no_one_else(lease_path):
    """Another user's process must open it to take the flock, and reading is enough."""
    old = os.umask(0)
    try:
        lease = NodeLayerLease()
        assert lease.acquire() is True
    finally:
        os.umask(old)
    lease.release()
    assert stat.S_IMODE(os.stat(lease_path).st_mode) == 0o644


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a read-only file for writing too")
def test_a_lease_file_this_process_cannot_write_is_still_a_lease(lease_path):
    """Another user's lease file: opened read-only, it is still one lease. Failing to open
    it read-write must not grant a second owner."""
    lease_path.touch()
    os.chmod(lease_path, 0o400)
    a, b = NodeLayerLease(), NodeLayerLease()
    assert a.acquire() is True
    assert b.acquire() is False, "two processes must not both own the PMU"
    a.release()
    assert b.acquire() is True
    b.release()


def test_a_planted_symlink_is_not_followed_to_create_its_target(lease_path, tmp_path):
    """In /tmp anyone may plant the lease's name as a link to a file that does not exist
    yet; the lease never creates that file, whoever runs it."""
    target = tmp_path / "elsewhere" / "victim"
    target.parent.mkdir()
    lease_path.symlink_to(target)
    lease = NodeLayerLease()
    lease.acquire()
    lease.release()
    assert not target.exists()


def test_the_default_path_is_node_local(monkeypatch):
    """A shared or networked home would make two NODES contend for one lease."""
    monkeypatch.delenv(LOCK_PATH_ENV, raising=False)
    assert str(lock_path()) == DEFAULT_LOCK_PATH
    assert str(lock_path()).startswith("/tmp/")


# ── RunContext election ─────────────────────────────────────────────────────

def test_the_owner_runs_every_layer(lease_path, tmp_path):
    node, task = _NodeProbe(), _TaskProbe()
    with RunContext(measurements=[node, task], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert node.started and task.started
    assert {r.layer for r in ctx.records} == {"fake_node", "fake_task"}


def test_a_loser_keeps_task_layers_and_drops_only_node_layers(lease_path, tmp_path):
    """Losing must not abort the run: a 12-worker sweep would refuse to start."""
    holder = NodeLayerLease()
    assert holder.acquire() is True
    try:
        node, task = _NodeProbe(), _TaskProbe()
        with RunContext(measurements=[node, task], output_dir=tmp_path) as ctx:
            with track_span(ctx, "t", kind="k", node_id="n"):
                pass
    finally:
        holder.release()

    assert node.started is False, "the node probe must not even be started"
    assert task.started is True
    assert {r.layer for r in ctx.records} == {"fake_task"}


def test_a_denied_probe_is_stamped_with_a_reason_for_the_coverage_line(
    lease_path, tmp_path
):
    """A gap that reads as a broken probe sends the reader to fix the wrong thing."""
    from agentsysperf.run_driver import _measurement_skip_reason

    holder = NodeLayerLease()
    assert holder.acquire() is True
    try:
        node = _NodeProbe()
        with RunContext(measurements=[node], output_dir=tmp_path):
            pass
    finally:
        holder.release()

    reason = getattr(node, DENIED_ATTR, "")
    assert "another process" in reason
    assert _measurement_skip_reason(node) == reason


def test_the_denial_reason_outranks_unavailable(lease_path, tmp_path):
    """"unavailable" would send a reader to install a profiler that works fine."""
    from agentsysperf.run_driver import _measurement_skip_reason

    node = _NodeProbe()
    node._available = False
    holder = NodeLayerLease()
    assert holder.acquire() is True
    try:
        with RunContext(measurements=[node], output_dir=tmp_path):
            pass
    finally:
        holder.release()
    assert "another process" in _measurement_skip_reason(node)


def test_a_task_only_run_never_touches_the_lock_file(lease_path, tmp_path):
    """No node-scoped probe registered means no contention with a live sweep."""
    with RunContext(measurements=[_TaskProbe()], output_dir=tmp_path) as ctx:
        with track_span(ctx, "t", kind="k", node_id="n"):
            pass
    assert not lease_path.exists()
    assert ctx.records


def test_the_lease_is_released_at_stop_not_at_exit(lease_path, tmp_path):
    """The next worker in a queue must be able to own the layers immediately."""
    with RunContext(measurements=[_NodeProbe()], output_dir=tmp_path):
        assert NodeLayerLease().acquire() is False       # held during the run
    assert NodeLayerLease().acquire() is True            # free after it


def test_the_real_probes_declare_their_scope():
    """The election is driven by declared scope, so the declarations are the API."""
    from agentsysperf.measurements.l1_subspan import L1SubSpanMeasurement
    from agentsysperf.measurements.l1_system import L1SystemMeasurement
    from agentsysperf.measurements.l3_perf import L3PerfMeasurement
    from agentsysperf.measurements.net import NetTelemetryMeasurement
    from agentsysperf.measurements.cgroup_cpu import CgroupCpuMeasurement
    from agentsysperf.measurements.perfspect.measurement import PerfSpectMeasurement

    assert L3PerfMeasurement.node_scoped is True
    assert L1SystemMeasurement.node_scoped is True
    assert PerfSpectMeasurement.node_scoped is True
    # Task-scoped: these read this process or this container, so every concurrent
    # worker may and must run them.
    assert L1SubSpanMeasurement.node_scoped is False
    assert NetTelemetryMeasurement.node_scoped is False
    assert CgroupCpuMeasurement.node_scoped is False
