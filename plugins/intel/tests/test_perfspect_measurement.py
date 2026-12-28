#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for the PerfSpect measurement plugin.

Focus: the command actually handed to the binary. PerfSpect writes NO metric
files at all when privilege elevation fails, so whether `--noroot` is present
is the difference between 5-of-5 and 4-of-5 measurement layers on a host
without passwordless sudo.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip("agentsysperf_intel")

from agentsysperf_intel.measurements.perfspect import measurement as ps
from agentsysperf_intel.measurements.perfspect.measurement import PerfSpectMeasurement


@pytest.fixture
def probe(monkeypatch):
    """A measurement instance that never touches the real host."""
    def _make(**kwargs):
        monkeypatch.setattr(PerfSpectMeasurement, "_check_available", lambda self: True)
        return PerfSpectMeasurement(perfspect_path="/fake/perfspect", **kwargs)
    return _make


# ─── --noroot selection ──────────────────────────────────────────────

def test_noroot_added_when_sudo_needs_password(probe, monkeypatch):
    monkeypatch.setattr(ps.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(ps, "_needs_noroot", lambda: True)
    cmd = probe()._build_command(Path("/tmp/out"))
    assert "--noroot" in cmd


def test_noroot_omitted_when_elevation_works(probe, monkeypatch):
    monkeypatch.setattr(ps, "_needs_noroot", lambda: False)
    cmd = probe()._build_command(Path("/tmp/out"))
    assert "--noroot" not in cmd


def test_noroot_explicit_override_wins(probe, monkeypatch):
    monkeypatch.setattr(ps, "_needs_noroot", lambda: True)
    assert "--noroot" not in probe(noroot=False)._build_command(Path("/tmp/out"))
    monkeypatch.setattr(ps, "_needs_noroot", lambda: False)
    assert "--noroot" in probe(noroot=True)._build_command(Path("/tmp/out"))


# ─── _needs_noroot itself ────────────────────────────────────────────

def test_needs_noroot_false_as_root(monkeypatch):
    monkeypatch.setattr(ps.os, "geteuid", lambda: 0)
    assert ps._needs_noroot() is False


def test_needs_noroot_false_with_passwordless_sudo(monkeypatch):
    monkeypatch.setattr(ps.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(
        ps.subprocess, "run",
        lambda *a, **k: type("R", (), {"returncode": 0})(),
    )
    assert ps._needs_noroot() is False


def test_needs_noroot_true_when_sudo_rejects(monkeypatch):
    monkeypatch.setattr(ps.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(
        ps.subprocess, "run",
        lambda *a, **k: type("R", (), {"returncode": 1})(),
    )
    assert ps._needs_noroot() is True


def test_needs_noroot_true_when_sudo_missing(monkeypatch):
    """No sudo binary at all -> don't try to elevate."""
    monkeypatch.setattr(ps.os, "geteuid", lambda: 1000)
    def _boom(*a, **k):
        raise FileNotFoundError("sudo")
    monkeypatch.setattr(ps.subprocess, "run", _boom)
    assert ps._needs_noroot() is True


# ─── PMU-contention detection ────────────────────────────────────────

def test_pmu_corruption_fingerprint_detected():
    """Reproduced on hardware: perfspect during an exclusive-PMU collection
    emits IPC=CPI=1.000000 with stddev 0 and no error from either tool."""
    assert ps._pmu_corrupted({"ipc": 1.0, "cpi": 1.0}) is True


def test_impossible_cpu_utilization_detected():
    """Real value from a contended collection: 56,874,283% utilization."""
    assert ps._pmu_corrupted({"cpu_utilization_pct": 56874283.5}) is True


def test_healthy_metrics_not_flagged():
    """Standalone perfspect on the same host: IPC 0.42, CPI 2.40."""
    assert ps._pmu_corrupted({"ipc": 0.421208, "cpi": 2.395828}) is False


def test_genuine_ipc_of_one_not_flagged():
    """A real IPC of 1.0 has CPI 1.0 too, so the pair alone is ambiguous —
    but a workload at exactly 1.000000/1.000000 is not physically plausible.
    Guard the near-miss case that must survive."""
    assert ps._pmu_corrupted({"ipc": 1.0, "cpi": 1.02}) is False


def test_missing_ipc_not_flagged():
    """--noroot collections omit some metrics; absence is not corruption."""
    assert ps._pmu_corrupted({}) is False


# ─── span-kind normalization ────────────────────────────────────────

@pytest.mark.parametrize("kind", ["terminal-bench", "terminal_bench", "swe_bench"])
def test_collect_kinds_match_either_separator(probe, kind):
    assert _norm(kind) in probe(noroot=True)._collect_kinds


def test_synthetic_cpu_not_instrumented_by_default(probe):
    """Its tasks target 3s, far under the floor, so collecting on them is waste."""
    assert _norm("synthetic_cpu") not in probe(noroot=True)._collect_kinds


def test_synthetic_cpu_can_still_be_opted_into(probe):
    """Excluded by default, not forbidden — a long-running driver may want it."""
    p = probe(noroot=True, collect_kinds=["synthetic_cpu"])
    assert _norm("synthetic_cpu") in p._collect_kinds


def _norm(kind: str) -> str:
    return ps._norm_kind(kind)


def test_unknown_kind_warns_once_not_per_span(probe, caplog):
    """A kind outside the allowlist means zero perfspect rows — say so, once.

    At DEBUG this was indistinguishable from "PerfSpect ran and measured
    nothing"; per-span it would drown the log, since the agent loop emits many
    short sub-spans per task.
    """
    measurement = probe(noroot=True)
    with caplog.at_level("DEBUG"):
        measurement.observe_span("run::t/turn_0", kind="inference")
        measurement.observe_span("run::t/turn_1", kind="inference")

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1, "one warning per distinct kind, not per span"
    assert "inference" in warnings[0].getMessage()


def test_known_kind_is_not_warned_about(probe, monkeypatch, caplog):
    measurement = probe(noroot=True)
    monkeypatch.setattr(measurement, "_available", False)  # stop before Popen
    with caplog.at_level("WARNING"):
        measurement.observe_span("run::t", kind="terminal-bench")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


# ─── the minimum measurable span ─────────────────────────────────────
#
# Measured on a 384-CPU host: the first
# metrics file appears 30.3s in, and a collection terminated at 20s exits
# "no metrics collected" with an empty output dir. The plugin used to warn
# below 10s, which let 10-25s spans through to produce nothing at all.

class _DeadProc:
    """A perfspect that has already exited and wrote nothing."""

    returncode = 0

    def terminate(self) -> None:
        pass

    def wait(self, timeout: float = 0) -> int:
        return 0


def _finalize_after(measurement, span_dir, elapsed_s: float):
    """Finalize a span that appears to have run for *elapsed_s*."""
    import time as _time

    measurement._active_spans["span"] = {
        "proc": {"local_proc": _DeadProc()},
        "dir": span_dir,
        "start_time": _time.time() - elapsed_s,
        "kind": "terminal_bench",
        "node_id": "n",
    }
    return measurement.finalize_span("span")


def test_a_span_below_the_measured_floor_says_why_it_is_empty(probe, tmp_path, caplog):
    measurement = probe(noroot=True)
    with caplog.at_level("WARNING"):
        assert _finalize_after(measurement, tmp_path, 20.0) == []

    said = " ".join(r.getMessage() for r in caplog.records)
    assert "ran only 20.0s" in said and "30s" in said, (
        "an empty perfspect layer must name the duration it needed; a bare "
        '"no records for any span" reads as a broken install'
    )


def test_the_floor_is_the_measured_one_not_ten_seconds(probe, tmp_path, caplog):
    """25s produced metrics on this host, 20s did not — 10s never could."""
    assert ps.MIN_SPAN_S >= 25.0, "regressing this floor re-hides the empty layer"

    measurement = probe(noroot=True)
    with caplog.at_level("WARNING"):
        _finalize_after(measurement, tmp_path, 12.0)
    assert any("contribute no rows" in r.getMessage() for r in caplog.records), (
        "a 12s span passed the old 10s floor and then silently measured nothing"
    )


class _FakeProc:
    """A perfspect process that exits on request and records that it was asked."""

    def __init__(self) -> None:
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None) -> int:
        return 0


class _Clock:
    """A fake clock so the summary poll's deadline expires without real waiting."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _finalize(probe, monkeypatch, tmp_path, elapsed_s):
    """Finalize a span that ran ``elapsed_s`` seconds, on a fake clock."""
    p = probe(noroot=True)
    proc = _FakeProc()
    p._active_spans["compile"] = {
        "proc": {"local_proc": proc}, "dir": tmp_path, "kind": "terminal_bench",
        "node_id": None, "start_time": 1000.0,
    }
    clock = _Clock(1000.0 + elapsed_s)
    monkeypatch.setattr(ps.time, "time", clock.time)
    monkeypatch.setattr(ps.time, "sleep", clock.sleep)
    return p, proc, p.finalize_span("compile")


def test_span_with_no_metric_files_emits_no_record(probe, monkeypatch, tmp_path):
    """Zero records, not zeroed metrics.

    The perfspect layer must be *absent* rather than present-and-zero, so
    downstream analyzers see a missing layer instead of a fabricated reading.
    """
    _, proc, records = _finalize(probe, monkeypatch, tmp_path, 3.3)
    assert records == []
    # The collector must still be stopped, or it runs for its full --duration.
    assert proc.terminated is True


def test_short_span_warns_once_naming_the_span_as_unmeasured(
    probe, monkeypatch, tmp_path, caplog
):
    with caplog.at_level("WARNING"):
        _finalize(probe, monkeypatch, tmp_path, 3.3)
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1, "one cause should produce one warning"
    msg = warnings[0].getMessage()
    assert "UNMEASURED" in msg
    assert "compile" in msg
    assert "3.3s" in msg
    assert "Expected" in msg


def test_long_span_with_no_metrics_warns_that_it_is_unexpected(
    probe, monkeypatch, tmp_path, caplog
):
    """A span that clears the floor and still yields nothing is a real problem.

    Wording it the same as the short-span case would hide a privilege or
    PMU-contention failure behind an "expected" message.
    """
    with caplog.at_level("WARNING"):
        _finalize(probe, monkeypatch, tmp_path, ps.MIN_SPAN_S + 15.0)
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "unexpected" in msg
    assert "Expected for a span this short" not in msg


def test_duration_never_discards_a_span_before_parsing(probe, monkeypatch, tmp_path):
    """A short span whose metrics DID land must still be kept.

    The floor is a measurement from one host and moves with core count and
    elevation latency, so it must not veto data that actually exists.
    """
    (tmp_path / "host_metrics_summary.csv").write_text(
        "metric,mean,min,max,stddev\nIPC,1.5,1.5,1.5,0\n"
    )
    _, _, records = _finalize(probe, monkeypatch, tmp_path, 3.3)
    assert len(records) == 1, "metrics existed for a short span and were discarded"
    assert records[0].payload["ipc"] == 1.5


def test_a_short_span_that_produced_metrics_is_not_warned_about(
    probe, monkeypatch, tmp_path, caplog
):
    """The floor only explains an empty result; it is not a warning on its own."""
    (tmp_path / "host_metrics_summary.csv").write_text(
        "metric,mean,min,max,stddev\nIPC,1.5,1.5,1.5,0\n"
    )
    with caplog.at_level("WARNING"):
        _finalize(probe, monkeypatch, tmp_path, 3.3)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


# ─── metric parsing: platform-conditional TMA, and NaN ───────────────

_P_CORE_CSV = """metric,mean,min,max,stddev
IPC,1.147424,1.147424,1.147424,0.000000
TMA_Backend_Bound(%),58.747156,58.747156,58.747156,0.000000
TMA_..Memory_Bound(%),16.285242,16.285242,16.285242,0.000000
TMA_......MEM_Bandwidth(%),NaN,NaN,NaN,NaN
memory bandwidth total (MB/sec),689.737600,689.737600,689.737600,0.000000
"""

# E-core parts emit no TMA rows at all (verified on Clearwater Forest).
_E_CORE_CSV = """metric,mean,min,max,stddev
IPC,1.147424,1.147424,1.147424,0.000000
memory bandwidth total (MB/sec),689.737600,689.737600,689.737600,0.000000
"""


def _parse(probe, tmp_path, csv_text):
    (tmp_path / "host_metrics_summary.csv").write_text(csv_text)
    return probe(noroot=True)._parse_metrics(tmp_path)


def test_memory_bound_tma_bucket_is_read_when_the_part_reports_it(probe, tmp_path):
    """The level-2 bucket was never mapped, so this signal was dead everywhere."""
    m = _parse(probe, tmp_path, _P_CORE_CSV)
    assert m["tma_memory_bound"] == pytest.approx(0.16285242)


def test_memory_bound_absent_on_parts_without_tma(probe, tmp_path):
    """Absence must come from the data, not from a hardcoded None.

    The key is simply missing, which reads downstream as "not measured" rather
    than as a measured value.
    """
    m = _parse(probe, tmp_path, _E_CORE_CSV)
    assert "tma_memory_bound" not in m
    assert m["ipc"] == pytest.approx(1.147424)  # the rest still parses


def test_nan_metrics_are_dropped_not_stored(probe, tmp_path):
    """float("NaN") does not raise, and a stored NaN fails every > silently.

    That is indistinguishable downstream from "measured and below threshold",
    which is the same fabrication as recording an uncounted event as 0.0.
    """
    m = _parse(probe, tmp_path, _P_CORE_CSV)
    assert not any(
        isinstance(v, float) and math.isnan(v) for v in m.values()
    ), "a NaN reached the payload"
    assert "tma_......mem_bandwidth(pct)" not in m


# ─── the PMU owner election's view of this layer ─────────────────────
#
# runner._elect_pmu_owner ranks probes by ``name`` and skips one whose
# ``pmu_available()`` is False, and it runs before start(). Without the name,
# this layer ranked as an unknown third-party probe; without the hook, the
# election assumed it could collect even when start() was about to stand it
# down, and l3_perf lost the PMU to a layer that then produced nothing.

def test_the_layer_is_named_for_the_election(probe):
    assert PerfSpectMeasurement.name == "perfspect"
    assert probe(noroot=True).name == "perfspect"


def test_pmu_available_follows_the_binary_check(probe, monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_DISABLE_PERFSPECT", raising=False)
    measurement = probe(noroot=True)
    assert measurement.pmu_available() is True
    measurement._available = False
    assert measurement.pmu_available() is False


def test_pmu_available_is_false_when_the_env_stands_the_layer_down(probe, monkeypatch):
    """Checked before start(), so the env switch must be read here as well."""
    monkeypatch.setenv("AGENTSYSPERF_DISABLE_PERFSPECT", "1")
    assert probe(noroot=True).pmu_available() is False


# ─── standing the layer down ─────────────────────────────────────────
#
# Both this layer and l3_perf are system-wide perf collections. Sharing one
# node's PMU makes every count a multiplexed estimate, so a per-phase study
# (which perfspect cannot serve anyway, see MIN_SPAN_S above) needs a way to
# leave the counters to the finer layer — without unregistering the plugin,
# because entry-point discovery would bring it straight back.

def test_the_layer_can_be_stood_down_by_env(probe, monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSYSPERF_DISABLE_PERFSPECT", "1")
    measurement = probe(noroot=True)
    measurement.start(run_id="r", output_dir=tmp_path)

    assert measurement._available is False, (
        "a disabled layer must also skip observe_span, or it spawns collections "
        "whose records nothing reads"
    )
    measurement.observe_span(span_id="s", kind="terminal_bench", node_id="n")
    assert measurement._active_spans == {}


def test_the_layer_stays_on_when_the_env_is_absent(probe, monkeypatch, tmp_path):
    monkeypatch.delenv("AGENTSYSPERF_DISABLE_PERFSPECT", raising=False)
    measurement = probe(noroot=True)
    measurement.start(run_id="r", output_dir=tmp_path)

    assert measurement._available is True


# ─── the ssh transport ───────────────────────────────────────────────
#
# Why it exists: `--scope system` profiles the machine perfspect runs on. With
# the harness on master1 and the sandbox pods on worker1, a local collection
# measures the harness. Two things here are only obvious after they bite:
# perfspect's self-elevated child holds the ssh channel open (so the launch
# needs `setsid --fork`, not `nohup ... &`), and `pkill -f <path>` matches the
# very shell that runs it (so the pattern must be bracketed).

class _FakeSSH:
    """Records remote command lines; replies to the liveness probe."""

    def __init__(self, alive: str = "1", rc: int = 0):
        self.calls: list[str] = []
        self._alive, self._rc = alive, rc

    def __call__(self, *args, timeout: float = 30.0):
        import subprocess as _sp

        cmd = " ".join(args)
        self.calls.append(cmd)
        out = f"alive={self._alive}\n" if "alive=" in cmd else ""
        return _sp.CompletedProcess(args=["ssh"], returncode=self._rc,
                                    stdout=out, stderr="")

    def said(self, needle: str) -> bool:
        return any(needle in c for c in self.calls)


def _remote(probe, monkeypatch, ssh: _FakeSSH):
    measurement = probe(host="worker1", noroot=True)
    monkeypatch.setattr(measurement, "_ssh", ssh)
    return measurement


def test_the_kill_pattern_cannot_match_the_command_that_carries_it(probe):
    import re

    remote_dir = "/tmp/agentsysperf_perfspect_deadbeef1234"
    pattern = probe()._kill_pattern(remote_dir)

    assert re.search(pattern, remote_dir), "the pattern must still find perfspect"
    assert not re.search(pattern, f"sudo -n pkill -TERM -f {pattern}"), (
        "an unbracketed pattern matches the remote shell running the pkill, "
        "which kills our own ssh session instead of the collection"
    )


def test_remote_start_detaches_from_the_ssh_channel(probe, monkeypatch, tmp_path):
    ssh = _FakeSSH()
    handle = _remote(probe, monkeypatch, ssh)._start_remote(tmp_path)

    launch = ssh.calls[0]
    assert "setsid --fork" in launch, (
        "nohup is not enough: perfspect re-execs under sudo and that child "
        "inherits the ssh channel, so the start call never returns"
    )
    assert "</dev/null" in launch and ">" in launch, (
        "stdin/stdout must leave the ssh channel or the session stays open"
    )
    assert handle["remote_dir"] in launch
    assert "remote_pid" not in handle, (
        "the launcher's pid is not the process that has to be signalled"
    )


def test_remote_start_that_dies_immediately_raises_and_cleans_up(
    probe, monkeypatch, tmp_path
):
    ssh = _FakeSSH(alive="0")
    with pytest.raises(RuntimeError, match="could not start perfspect"):
        _remote(probe, monkeypatch, ssh)._start_remote(tmp_path)

    assert ssh.said("rm -rf /tmp/agentsysperf_perfspect_"), (
        "a failed launch must not leave its directory on a node nobody watches"
    )


def test_remote_stop_signals_by_pattern_and_always_cleans_up(
    probe, monkeypatch, tmp_path
):
    ssh = _FakeSSH()
    measurement = _remote(probe, monkeypatch, ssh)
    handle = measurement._start_remote(tmp_path)
    ssh.calls.clear()
    # scp fails: the metrics are lost, but the remote node must still be left
    # clean and the workload must not see an exception.
    monkeypatch.setattr(
        ps.subprocess, "run",
        lambda *a, **k: ps.subprocess.CompletedProcess(a[0], 1, "", "boom"),
    )

    measurement._stop_collector(handle, tmp_path)

    assert ssh.said(f"pkill -TERM -f {handle['pattern']}"), (
        "SIGTERM is what makes perfspect flush its summary CSV"
    )
    assert ssh.said("sudo -n pkill -TERM"), (
        "perfspect elevates itself; the login user cannot signal the root half"
    )
    assert ssh.said("chmod -R a+r"), "root-owned files would scp as nothing"
    assert ssh.said("pkill -KILL") and ssh.said(f"rm -rf {handle['remote_dir']}"), (
        "a survivor keeps counting into the next span"
    )


def test_no_remote_command_both_pkills_and_names_the_directory(
    probe, monkeypatch, tmp_path
):
    """The bracket trick only holds if the literal path is not on the same line.

    Observed on worker1: the cleanup sent `pkill -KILL -f perfspec[t]_<hex>;
    rm -rf /tmp/...perfspect_<hex>` as ONE exec. The regex matched the literal
    path in the `rm` half, so pkill killed its own shell — `rm` had removed the
    summary CSVs and stopped, leaving 16 half-deleted trees on the node and
    metrics that had already been scp'd but could no longer be re-read.
    """
    import re

    ssh = _FakeSSH()
    measurement = _remote(probe, monkeypatch, ssh)
    handle = measurement._start_remote(tmp_path)
    measurement._stop_collector(handle, tmp_path)

    for call in ssh.calls:
        if "pkill" not in call:
            continue
        assert not re.search(handle["pattern"], call.split("pkill", 1)[1]), (
            f"this command signals a pattern that matches its own text: {call}"
        )


def test_a_remote_record_names_the_host_it_profiled(probe, monkeypatch, tmp_path):
    measurement = _remote(probe, monkeypatch, _FakeSSH())
    monkeypatch.setattr(measurement, "_stop_collector", lambda *a: None)
    monkeypatch.setattr(measurement, "_parse_metrics", lambda d: {"ipc": 2.0})
    measurement._active_spans["span"] = {
        "proc": {"remote_dir": "/tmp/x", "pattern": "/tmp/x"},
        "dir": tmp_path, "start_time": 0.0, "kind": "terminal_bench", "node_id": "n",
    }

    payload = measurement.finalize_span("span")[0].payload
    assert payload["measured_host"] == "worker1", (
        "counters from another machine are unusable evidence unless the row "
        "says which machine they came from"
    )


# ─── the caller's stdin ──────────────────────────────────────────────

@pytest.mark.parametrize("where", ["remote", "local"])
def test_the_collector_does_not_read_the_callers_stdin(where, tmp_path):
    """ssh forwards its stdin to the remote command, and every ssh this layer starts
    inherited the caller's, as did the local perfspect: with AGENTSYSPERF_PERFSPECT_HOST
    set, a run inside `while read ...; do agentsysperf run ...; done < list` or an
    `ssh host bash -s` script consumed the rest of the input. Stand-ins for ssh, scp and
    perfspect read all of their stdin; one span is collected in a child whose stdin is a
    5000-line pipe, and every line must still reach `wc`."""
    import os
    import subprocess
    import sys

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("ssh", 'case "$*" in\n'
                "  *--version*) printf '0\\nsudo_ok\\n' ;;\n"
                "  *alive=*) echo alive=1 ;;\n"
                "esac\n"),
        ("scp", ""),
        ("perfspect", ""),
    ):
        (bin_dir / name).write_text(f"#!/bin/sh\ncat >/dev/null\n{body}")
        (bin_dir / name).chmod(0o755)
    collect = (
        "import sys\n"
        "from agentsysperf_intel.measurements.perfspect.measurement import PerfSpectMeasurement\n"
        "m = PerfSpectMeasurement(noroot=True, perfspect_path=sys.argv[1])\n"
        "m._available = True  # this host's perf_event_paranoid is not the question\n"
        "m._await_summary = lambda *a, **k: None  # the stand-ins write no summary\n"
        "m.start(run_id='r')\n"
        "m.observe_span('task-1', kind='task')\n"
        "assert m._active_spans, 'no collector was started'\n"
        "import time; time.sleep(1)  # let the local stand-in reach its read\n"
        "m.finalize_span('task-1')\n"
        "m.stop()\n"
    )
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    env.pop("AGENTSYSPERF_DISABLE_PERFSPECT", None)
    if where == "remote":
        env["AGENTSYSPERF_PERFSPECT_HOST"] = "node-b"
        binary = "~/perfspect/perfspect"
    else:
        env.pop("AGENTSYSPERF_PERFSPECT_HOST", None)
        binary = str(bin_dir / "perfspect")
    script = 'seq 1 5000 | { "$0" -c "$1" "$2" 2>"$3"; echo "rc=$?"; wc -l; }'
    out = subprocess.run(["bash", "-c", script, sys.executable, collect, binary,
                          str(tmp_path / "err")],
                         capture_output=True, text=True, timeout=120, env=env)
    lines = out.stdout.split()
    assert lines[0] == "rc=0", (out.stdout, (tmp_path / "err").read_text()[-2000:])
    assert lines[-1] == "5000", out.stdout
