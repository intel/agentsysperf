#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for L3's physical-plausibility guard on perf counter sums.

Motivating observation (reproduced on a 288-core Clearwater Forest host): while
an exclusive-PMU collector holds the counters, a concurrent system-wide `perf stat`
exits 0 and writes well-formed CSV in which every event reads back a
near-identical ~1.7e18 count. The derived metrics come out as IPC ~= 1.0 and
cache/branch miss rates ~= 100%, which the analyzers then convert into
confident `memory_bound` / `dram_bound` verdicts.

Measured on that host, same 5s window:
  PMU free:      cycles 4.24e10, IPC 0.26, cache-miss  0.46%, branch-miss 5.58%
  PMU held:      cycles 1.72e18, IPC 1.02, cache-miss 99.79%, branch-miss 99.43%
"""

from __future__ import annotations

import os

from agentsysperf.measurements.l3_perf.probe import _counts_are_physical


def test_healthy_counters_accepted():
    """Real 5s system-wide sample with the PMU free."""
    sums = {
        "cycles": 42_426_279_458.0,
        "instructions": 11_059_603_645.0,
        "cache-references": 1_214_887_556.0,
        "cache-misses": 5_618_377.0,
        "branch-instructions": 3_275_786_549.0,
        "branch-misses": 182_674_555.0,
    }
    assert _counts_are_physical(sums, 5.035) is True


def test_pmu_contention_counters_rejected():
    """Real 5s system-wide sample taken while an exclusive collector held the PMU."""
    sums = {
        "cycles": 1.724945541861901e18,
        "instructions": 1.754319817156429e18,
        "cache-references": 1.734034557738039e18,
        "cache-misses": 1.730415875007039e18,
        "branch-instructions": 1.706729638320561e18,
        "branch-misses": 1.697051867288366e18,
    }
    assert _counts_are_physical(sums, 5.039) is False


def test_more_misses_than_references_rejected():
    """>100% cache miss rate is impossible regardless of cycle count."""
    sums = {"cache-references": 1000.0, "cache-misses": 1001.0}
    assert _counts_are_physical(sums, 1.0) is False


def test_more_branch_misses_than_branches_rejected():
    sums = {"branch-instructions": 1000.0, "branch-misses": 1001.0}
    assert _counts_are_physical(sums, 1.0) is False


def test_all_misses_is_allowed():
    """A 100% miss rate is extreme but physically reachable — don't reject it."""
    sums = {"cache-references": 1000.0, "cache-misses": 1000.0}
    assert _counts_are_physical(sums, 1.0) is True


def test_cycle_ceiling_scales_with_cpu_count():
    """Just under the per-host ceiling passes; an order of magnitude over fails."""
    cpus = os.cpu_count() or 1
    just_under = {"cycles": cpus * 5e9}          # 5 GHz/CPU for one second
    way_over = {"cycles": cpus * 100e9}          # 100 GHz/CPU
    assert _counts_are_physical(just_under, 1.0) is True
    assert _counts_are_physical(way_over, 1.0) is False


def test_missing_cycles_not_rejected():
    """Absent counters are a coverage gap, not corruption."""
    assert _counts_are_physical({}, 1.0) is True


# ─── per-interval salvage ────────────────────────────────────────────

def _finalize(monkeypatch, tmp_path, rows, *, window=(0.0, 1.0)):
    """Drive _emit_for_window over a synthetic interval list."""
    import agentsysperf.measurements.l3_perf.probe as mod

    # Make the physical ceilings deterministic across CI runners.
    monkeypatch.setattr(mod.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(mod, "parse_perf_csv_interval", lambda text: rows)
    csv = tmp_path / "l3.csv"
    csv.write_text("stub")

    m = mod.L3PerfMeasurement()
    m._csv_path = csv
    m._sample_interval_ms = 100
    return m._emit_for_window(
        span_id="span", kind="test", node_id="n",
        window_start_s=window[0], window_end_s=window[1],
    )


def test_bursty_corruption_salvages_the_good_intervals(monkeypatch, tmp_path):
    """The real pattern: corruption arrives in bursts, not uniformly.

    Summing first would let two ~1e17 intervals poison a span that is otherwise
    entirely valid. Six good intervals must survive two bad ones.
    """
    rows = []
    for ts in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        rows += [(ts, "cycles", 1.5e9), (ts, "instructions", 1.0e9)]
    for ts in (0.7, 0.8):
        rows += [(ts, "cycles", 3.9e16), (ts, "instructions", 3.8e16)]

    rec = _finalize(monkeypatch, tmp_path, rows)
    assert rec is not None, "a mostly-good span must not be thrown away"
    assert rec.payload["sample_counts"]["cycles"] == 6
    # 6.0e9 instructions / 9.0e9 cycles — the corrupt intervals contributed
    # nothing, so IPC reflects the good data only.
    assert abs(rec.payload["ipc"] - (6.0e9 / 9.0e9)) < 1e-9


def test_corrupt_interval_drops_its_sibling_events(monkeypatch, tmp_path):
    """Events at a bad timestamp are corrupted together, so the whole
    interval goes — not just the cycles counter."""
    rows = [
        (0.1, "cycles", 1.5e9), (0.1, "cache-references", 1.0e8),
        (0.2, "cycles", 3.9e16), (0.2, "cache-references", 3.8e16),
    ]
    rec = _finalize(monkeypatch, tmp_path, rows)
    assert rec.payload["events"]["cache-references"] == 1.0e8
    assert rec.payload["sample_counts"]["cache-references"] == 1


def test_fully_corrupt_span_still_rejected(monkeypatch, tmp_path):
    """Nothing salvageable -> no record, rather than a fabricated one."""
    rows = [(ts, "cycles", 3.9e16) for ts in (0.1, 0.2, 0.3)]
    assert _finalize(monkeypatch, tmp_path, rows) is None


# ─── Preventing contention, not just detecting it ────────────────────────
#
# Everything above detects a contended reading after the fact. These cover the
# two mechanisms added 2026-09-18 to stop it happening, after three orphaned
# `perf stat -a` samplers were found still counting — one for 15 days on the
# worker node the task pods run on, holding the PMU against every measurement
# taken meanwhile. `_node_lease.py` could not see them: it arbitrates between
# processes that ask for the lease, and an orphan never asks.

import signal
import subprocess

import pytest

from agentsysperf.measurements.l3_perf import probe as l3
from agentsysperf.measurements.l3_perf.probe import L3PerfMeasurement


class _StubProc:
    def __init__(self, pid=4242):
        self.pid = pid
        self.signals = []

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def send_signal(self, sig):
        self.signals.append(("pid", sig))

    def kill(self):
        self.signals.append(("pid", signal.SIGKILL))


def _spawnable(monkeypatch, launched):
    """Patch out everything start() needs so only the spawn shape is exercised."""
    monkeypatch.setattr(l3, "perf_available", lambda: True)
    monkeypatch.setattr(l3, "_pmu_holders", lambda host="": [])

    def fake_popen(argv, stdout=None, stderr=None, **kw):
        launched["argv"] = argv
        launched["kw"] = kw
        return _StubProc()

    monkeypatch.setattr(l3.subprocess, "Popen", fake_popen)


def test_start_stands_down_when_perf_already_holds_the_pmu(monkeypatch, tmp_path):
    """A second collector must report nothing rather than something wrong.

    Two system-wide perf sessions time-slice the same counters and both readings
    become scaled estimates — the silent corruption the module docstring above
    quantifies. A PMU probe has no useful degraded mode, so the layer disables
    itself, matching how perfspect handles an unusable PMU.
    """
    monkeypatch.setattr(l3, "perf_available", lambda: True)
    monkeypatch.setattr(l3, "_pmu_holders", lambda host="": ["3424180", "963380"])
    spawned = []
    monkeypatch.setattr(
        l3.subprocess, "Popen",
        lambda *a, **k: spawned.append(a) or _StubProc(),
    )

    m = L3PerfMeasurement(host="")
    m.start(run_id="r", output_dir=tmp_path)

    assert not spawned, "must not spawn perf while another process holds the PMU"
    assert m._available is False
    assert list(m.observe_span(span_id="s", kind="task", node_id="n") or ()) == []
    assert list(m.finalize_span("s") or ()) == []


def test_an_unanswerable_holder_check_does_not_block_the_run(monkeypatch, tmp_path):
    """"Unknown" is not "contended".

    An unreachable host or a missing pgrep must not disable the layer — that
    would turn a transient ssh failure into silently absent hardware data.
    """
    monkeypatch.setattr(
        l3.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(OSError("no pgrep")),
    )
    assert l3._pmu_holders() == []
    assert l3._pmu_holders("worker1") == []


def test_the_perf_child_carries_a_wall_clock_ceiling(monkeypatch, tmp_path):
    """stop() is the only thing that reaps perf, and it is not always reached.

    An orphaned `timeout` keeps its own clock and kills its child with no
    cooperation from anything upstream, which is the one property a
    leak-on-SIGKILL fix must have. `-s INT` so perf still flushes.
    """
    launched = {}
    _spawnable(monkeypatch, launched)
    L3PerfMeasurement(host="").start(run_id="r", output_dir=tmp_path)

    argv = launched["argv"]
    assert argv[:3] == ["timeout", "-s", "INT"], argv
    assert int(argv[3]) == l3._DEFAULT_MAX_RUNTIME_S
    assert "perf" in argv and "stat" in argv


def test_the_ceiling_is_configurable_and_rejects_nonsense(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSYSPERF_L3_MAX_RUNTIME_S", "1800")
    assert l3._max_runtime_s() == 1800
    for bad in ("0", "-5", "banana", ""):
        monkeypatch.setenv("AGENTSYSPERF_L3_MAX_RUNTIME_S", bad)
        assert l3._max_runtime_s() == l3._DEFAULT_MAX_RUNTIME_S, bad


def test_the_child_is_its_own_group_leader_so_the_group_can_be_reaped(
    monkeypatch, tmp_path,
):
    launched = {}
    _spawnable(monkeypatch, launched)
    L3PerfMeasurement(host="").start(run_id="r", output_dir=tmp_path)
    assert launched["kw"].get("start_new_session") is True, (
        "without this the child's pid is not its pgid and killpg cannot reap the "
        "timeout+perf tree"
    )


def test_local_cleanup_signals_the_group_because_SIGKILL_cannot_be_forwarded(
    monkeypatch, tmp_path,
):
    """The anti-orphan property, and why it is not just tidiness.

    The child is `timeout … perf`. SIGKILL is not forwarded, so killing the
    wrapper alone leaves perf running — verified directly on this host. Cleanup
    must therefore target the process group.
    """
    launched = {}
    _spawnable(monkeypatch, launched)
    m = L3PerfMeasurement(host="")
    m.start(run_id="r", output_dir=tmp_path)

    killed = []
    monkeypatch.setattr(l3.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))
    m.stop()

    assert killed, "cleanup must go through killpg, not send_signal alone"
    assert killed[0] == (4242, signal.SIGINT)


def test_local_cleanup_falls_back_when_the_group_is_already_gone(
    monkeypatch, tmp_path,
):
    """A reaped group must not raise out of teardown."""
    launched = {}
    _spawnable(monkeypatch, launched)
    m = L3PerfMeasurement(host="")
    m.start(run_id="r", output_dir=tmp_path)
    proc = m._proc

    monkeypatch.setattr(
        l3.os, "killpg",
        lambda pgid, sig: (_ for _ in ()).throw(ProcessLookupError()),
    )
    m.stop()  # must not raise
    assert ("pid", signal.SIGINT) in proc.signals, "falls back to the bare pid"


def test_remote_stop_signals_the_process_group_so_perf_cannot_be_orphaned(
    monkeypatch, tmp_path,
):
    """Same invariant over ssh, where the recorded pid is the wrapper's.

    The pid file records what the launcher exec'd — now `timeout`, not perf. A
    bare `kill -KILL <pid>` there would reap the wrapper and orphan perf,
    recreating the leak. So both the flush and the escalation address the group,
    and the pgid is read with `ps` rather than assumed equal to the pid.
    """
    sent = []
    monkeypatch.setattr(
        l3.subprocess, "run",
        lambda argv, **kw: sent.append(argv[-1])
        or subprocess.CompletedProcess(argv, 0, "", ""),
    )
    m = L3PerfMeasurement(host="worker1")
    m._remote_pidfile = "/tmp/asp_l3_deadbeef.pid"
    m._proc = _StubProc()
    m._stop_remote()

    assert len(sent) == 2, "flush over one connection, escalation over another"
    flush, escalate = sent
    assert "kill -INT -- \"-$G\"" in flush and "pgid=" in flush
    assert "kill -KILL -- \"-$G\"" in escalate
    assert "rm -f /tmp/asp_l3_deadbeef.pid" in escalate
