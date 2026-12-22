#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for L3 sampling on a *remote* node.

Why this exists: ``perf`` sees only the host it runs on. With the harness on the
control-plane node and the workload's containers on a worker, a local
``perf stat -a`` describes the harness — measured on this cluster as IPC 1.53 /
62.9% cache-miss where the workload's own process reads 5.51 / 9.1%, which is
enough to flip every ``CPUBoundAnalyzer`` verdict to ``memory_bound``. So the
scope is not a detail: it decides whether a stored row means anything.

These tests are hermetic — no ssh, no perf. What they pin is the shape of the
transport, i.e. the four things that were wrong or absent in the first cut:
the launcher must record perf's *own* pid (a shell that ``exec``s it), the span
clock must be re-based on the remote perf's first interval, the stop must signal
over a second connection (ssh forwards no signals), and a row must name the host
it came from. ``test_pmu_contention.py`` covers the real-hardware side.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from agentsysperf.measurements.l3_perf import probe as l3
from agentsysperf.measurements.l3_perf.probe import L3PerfMeasurement

_ROWS = "0.500000000,1000000,,cycles,,,,\n0.500000000,2000000,,instructions,,,,\n"


class _FakePopen:
    """A launched process that stays alive until asked."""

    def __init__(self, argv, stdout=None, stderr=None):
        self.argv = argv
        self.pid = 4242
        self._rc = None
        self.killed = False

    def poll(self):
        return self._rc

    def wait(self, timeout=None):
        self._rc = 0
        return 0

    def kill(self):
        self.killed = True
        self._rc = -9


@pytest.fixture
def remote(monkeypatch, tmp_path):
    """A remote-host L3 plugin whose ssh calls are recorded, not run."""
    state = {"ssh": [], "launched": None, "rows": _ROWS}

    def fake_run(argv, **kwargs):
        state["ssh"].append(" ".join(argv))
        # The availability probe asks for perf's exit code and nproc.
        return subprocess.CompletedProcess(argv, 0, "rc=0\n384\n", "")

    def fake_popen(argv, stdout=None, stderr=None, **kwargs):
        # **kwargs so the fake tolerates spawn options it does not model
        # (start_new_session, added for process-group cleanup).
        state["launched"] = _FakePopen(argv, stdout, stderr)
        if state["rows"] and stderr is not None:
            stderr.write(state["rows"])
            stderr.flush()
        return state["launched"]

    monkeypatch.setattr(l3.subprocess, "run", fake_run)
    monkeypatch.setattr(l3.subprocess, "Popen", fake_popen)
    # Stub the PMU-holder precondition the same way `perf_available` is stubbed
    # below: these tests are about the spawn/stop wire format, not about
    # contention detection (that lives in test_pmu_contention.py). Without this
    # the guard reads `fake_run`'s canned stdout as a list of holders and
    # correctly stands the layer down, so nothing is ever launched.
    monkeypatch.setattr(l3, "_pmu_holders", lambda host="": [])

    def _make(**kwargs):
        m = L3PerfMeasurement(host="worker1", **kwargs)
        return m, state

    return _make


def _start(measurement, tmp_path: Path) -> None:
    measurement.start(run_id="r", output_dir=tmp_path)


def test_remote_start_streams_perf_over_ssh(remote, tmp_path):
    m, state = remote()
    _start(m, tmp_path)

    argv = state["launched"].argv
    assert argv[0] == "ssh" and "worker1" in argv
    remote_cmd = argv[-1]
    assert "perf stat" in remote_cmd and "-I 100" not in remote_cmd.split("exec ")[0]
    # The original invariant here was `exec perf` — i.e. the pid file holds
    # perf's OWN pid, so a surviving shell can't swallow the flush signal. The
    # runtime ceiling (`timeout -s INT`) means the exec'd process is now the
    # wrapper, so the invariant moved rather than weakened: no shell survives the
    # exec, and cleanup signals the process GROUP so perf is reached through the
    # wrapper. Verified directly on this host that SIGKILL to `timeout` alone
    # orphans its child while a group kill gets both — see
    # `test_remote_stop_signals_the_process_group_so_perf_cannot_be_orphaned`.
    assert remote_cmd.startswith("echo $$ >"), "the launcher must record a pid"
    assert " exec " in remote_cmd, (
        "the launcher must exec, so no shell outlives the recorded pid"
    )
    assert "timeout -s INT" in remote_cmd, (
        "the perf child must carry its own wall-clock ceiling: stop() is the only "
        "thing that reaps it, and stop() is not reached when the driver is killed "
        "— which is how a sampler once ran for 15 days holding the PMU"
    )
    assert m.measured_host == "worker1"
    assert m._cpu_count == 384, "the impossibility ceiling must use the remote CPU count"


def test_the_span_clock_is_rebased_on_the_remote_perfs_first_sample(remote, tmp_path):
    m, _ = remote()
    before = time.monotonic()
    _start(m, tmp_path)

    # First row carries ts=0.5, so perf started ~0.5s before it appeared: t0 must
    # be pushed back by that much, not left at the moment ssh was spawned.
    assert m._t0_perf_clock is not None
    assert m._t0_perf_clock <= before - 0.4, (
        "without re-basing, ssh connect + perf init shift every span window by "
        "up to a second and short phases get the wrong samples"
    )


def test_the_layer_disables_itself_when_no_remote_rows_arrive(remote, tmp_path, caplog):
    m, state = remote()
    state["rows"] = ""  # perf produced nothing over the channel

    with caplog.at_level("WARNING"):
        m.start(run_id="r", output_dir=tmp_path)
        m._align_to_first_sample(timeout_s=0.3)

    assert m._available is False, (
        "attributing spans against an unaligned clock would invent numbers"
    )
    assert any("worker1" in r.getMessage() for r in caplog.records)


def test_perf_that_fails_on_the_remote_node_yields_no_records(remote, tmp_path, caplog):
    m, _ = remote()

    def failing_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, "rc=129\n384\n", "")

    with caplog.at_level("WARNING"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(l3.subprocess, "run", failing_run)
            m.start(run_id="r", output_dir=tmp_path)

    assert m._available is False
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "worker1" in said and "perf_event_paranoid" in said, (
        "the operator needs the node name and the fix, not just a silent layer"
    )


def test_remote_stop_signals_over_a_second_connection_then_cleans_up(remote, tmp_path):
    m, state = remote()
    _start(m, tmp_path)
    state["ssh"].clear()

    m.stop()

    joined = " | ".join(state["ssh"])
    assert "kill -INT" in joined, (
        "ssh forwards no signals, so the flush has to be sent to the recorded pid"
    )
    assert "kill -KILL" in joined and "rm -f" in joined, (
        "a survivor keeps counting into the next run and writes into whatever "
        "CSV the next ssh opens"
    )
    assert m._proc is None


def test_a_remote_record_names_the_host_it_profiled(remote, tmp_path):
    m, _ = remote()
    _start(m, tmp_path)
    m.observe_span(span_id="s", kind="terminal_bench", node_id="n")
    # Rows arriving *inside* the span window. Timestamps are on the remote
    # perf's clock, which start() has just re-based, so they are derived from it
    # rather than hardcoded — that is the point of the re-basing.
    rel = time.monotonic() - m._t0_perf_clock + 0.01
    m._csv_file.write(
        f"{rel:.9f},1000000,,cycles,,,,\n{rel:.9f},2000000,,instructions,,,,\n"
    )
    m._csv_file.flush()
    time.sleep(0.05)
    records = list(m.finalize_span("s"))

    assert records, "the streamed rows fall inside the span window"
    assert records[0].payload["measured_host"] == "worker1"
    assert records[0].payload["ipc"] == pytest.approx(2.0)


def test_local_mode_is_unchanged_and_says_local(monkeypatch, tmp_path):
    monkeypatch.setattr(l3, "perf_available", lambda: True)
    monkeypatch.setattr(l3, "_pmu_holders", lambda host="": [])
    launched = {}
    monkeypatch.setattr(
        l3.subprocess, "Popen",
        lambda argv, stdout=None, stderr=None, **kwargs: launched.setdefault(
            "argv", argv) and None or _FakePopen(argv, stdout, stderr),
    )
    m = L3PerfMeasurement(host="")
    m.start(run_id="r", output_dir=tmp_path)

    # argv[0] is `timeout` since the runtime ceiling landed; the property this
    # test is about is that nothing routes through ssh locally.
    assert "ssh" not in launched["argv"], "no ssh in the local path"
    assert "perf" in launched["argv"]
    assert m.measured_host == "local"


def test_the_remote_probe_does_not_read_the_callers_stdin(tmp_path):
    """ssh forwards its stdin to the remote command, and every ssh this layer starts
    inherited the caller's: with AGENTSYSPERF_L3_HOST set, a run inside
    `while read ...; do agentsysperf run ...; done < list` or an `ssh host bash -s` script
    consumed the rest of the input. A stand-in ssh that reads all of its stdin, as ssh
    does, answers the availability probe and streams one interval row; the layer starts
    and stops in a child whose stdin is a 5000-line pipe, and every line must still reach
    `wc`."""
    import os
    import sys

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "ssh"
    fake.write_text(
        "#!/bin/sh\n"
        "cat >/dev/null\n"
        'case "$*" in\n'
        "  *'perf stat -a -e cycles'*) printf 'rc=0\\n4\\n' ;;\n"
        "  *'exec timeout'*) printf '0.100000000,1000,,cycles,,,,\\n' >&2 ;;\n"
        "esac\n"
    )
    fake.chmod(0o755)
    sampler = (
        "import sys\n"
        "from pathlib import Path\n"
        "from agentsysperf.measurements.l3_perf.probe import L3PerfMeasurement\n"
        "m = L3PerfMeasurement()\n"
        "m.start(run_id='r', output_dir=Path(sys.argv[1]))\n"
        "assert m._available, 'the stand-in ssh did not start the layer'\n"
        "m.stop()\n"
    )
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
           "AGENTSYSPERF_L3_HOST": "node-b"}
    script = 'seq 1 5000 | { "$0" -c "$1" "$2" 2>"$3"; echo "rc=$?"; wc -l; }'
    out = subprocess.run(["bash", "-c", script, sys.executable, sampler, str(tmp_path / "out"),
                          str(tmp_path / "err")],
                         capture_output=True, text=True, timeout=120, env=env)
    lines = out.stdout.split()
    assert lines[0] == "rc=0", (out.stdout, (tmp_path / "err").read_text()[-2000:])
    assert lines[-1] == "5000", out.stdout
