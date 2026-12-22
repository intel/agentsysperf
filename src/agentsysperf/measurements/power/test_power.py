#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for the host package-power layer.

The first test is the one that matters most. turbostat emits an aggregate row plus
one row per package, and averaging them together instead of preferring the aggregate
**silently halves the answer on a two-socket part** — measured on this host as
~165 W against a true package total of ~330 W. That is a wrong number that looks
entirely plausible, which is the worst kind, and it was hit for real while wiring
this up by passing ``--show PkgWatt`` without a column that marks the aggregate row.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from agentsysperf.measurements.power import turbostat as ts
from agentsysperf.measurements.power.probe import PowerMeasurement


class TestAggregateRowIsPreferred:
    """The halving trap."""

    def test_aggregate_row_wins_over_per_socket_rows(self):
        """With a per-core column present, the ``-`` row is the package total."""
        lines = [
            "Core\tPkgWatt",
            "-\t320.0",      # aggregate: the answer
            "0\t159.0",      # socket 0
            "1\t161.0",      # socket 1
        ]
        values = ts._parse_pkg_watt_diagnostics(lines)["accepted_values"]
        assert values == [320.0], (
            "must take the aggregate row; averaging all three would report ~213 W "
            "and averaging the sockets would report ~160 W for a 320 W package"
        )

    def test_summary_only_output_is_unambiguous(self):
        """With ``-S`` there is exactly one row per interval and no aggregate marker.

        This is why the argv uses ``-S``: the aggregate/per-socket distinction cannot
        be made when every row's first field is a wattage, so the safe move is to ask
        turbostat for only the summary.
        """
        lines = ["PkgWatt", "320.94", "326.73"]
        values = ts._parse_pkg_watt_diagnostics(lines)["accepted_values"]
        assert values == [320.94, 326.73]

    def test_argv_asks_for_summary_only(self):
        """Regression guard for the bug above — the flags are load-bearing."""
        monitor = ts.TurbostatMonitor(ts.Path("/tmp"), command="/usr/bin/turbostat")
        argv = monitor._argv()
        assert "-S" in argv, "without -S the parser cannot identify the aggregate row"
        assert "Core,PkgWatt" in argv, "a per-core column marks the aggregate row"

    def test_the_wrapper_path_keeps_its_own_arguments(self):
        """The deployment's wrapper embeds its flags; do not second-guess it."""
        monitor = ts.TurbostatMonitor(ts.Path("/tmp"), command=ts.DEFAULT_TURBOSTAT)
        assert monitor._argv() == ["sudo", "-n", ts.DEFAULT_TURBOSTAT]


class TestResolution:
    def test_a_missing_turbostat_returns_a_reason_not_an_exception(self, monkeypatch):
        """Power is additive context; its absence must never fail a benchmark."""
        monkeypatch.setattr(ts, "DEFAULT_TURBOSTAT", "/nonexistent/wrapper")
        monkeypatch.setattr(ts.shutil, "which", lambda _: None)
        monkeypatch.setattr(ts, "_PERFSPECT_CANDIDATES", ())
        command, reason = ts.resolve_turbostat()
        assert command == ""
        assert "no turbostat found" in reason

    def test_an_explicit_bad_path_is_reported_not_silently_replaced(self):
        command, reason = ts.resolve_turbostat("/nope/turbostat")
        assert command == ""
        assert "/nope/turbostat" in reason, "the reason must name what was tried"


class TestTheCallersInput:
    def test_turbostat_does_not_read_the_callers_stdin(self, tmp_path):
        """Measured: `seq 1 5000 | { agentsysperf run ...; wc -l; }` printed 3960, because
        `sudo turbostat` inherited the pipe and read it. A stand-in that reads all of
        stdin runs as the sampler's child; every line must still reach `wc`."""
        fake = tmp_path / "turbostat"
        fake.write_text("#!/bin/sh\nexec cat\n")
        fake.chmod(0o755)
        sampler = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from agentsysperf.measurements.power import turbostat as ts\n"
            "m = ts.TurbostatMonitor(Path(sys.argv[1]), command=sys.argv[2])\n"
            "m._argv = lambda: [sys.argv[2]]\n"
            "m.start('execution'); time.sleep(0.5); m.stop()\n"
        )
        script = 'seq 1 5000 | { "$0" -c "$1" "$2" "$3" >/dev/null 2>&1; wc -l; }'
        out = subprocess.run(["bash", "-c", script, sys.executable, sampler,
                              str(tmp_path / "out"), str(fake)],
                             capture_output=True, text=True, timeout=120)
        assert out.stdout.strip() == "5000", (out.stdout, out.stderr)


class TestWindowing:
    """Span attribution is by timestamp, not by the phase label."""

    def _monitor(self, tmp_path):
        m = ts.TurbostatMonitor(tmp_path, command="/usr/bin/turbostat")
        m._timed = [
            (100.0, "Core\tPkgWatt"),
            (101.0, "-\t300.0"),
            (102.0, "-\t310.0"),
            (103.0, "-\t320.0"),
        ]
        return m

    def test_only_samples_inside_the_window_are_used(self, tmp_path):
        m = self._monitor(tmp_path)
        assert m.window_values(101.5, 102.5) == [310.0]

    def test_the_header_is_reattached_when_the_window_slices_it_off(self, tmp_path):
        """The parser needs the header to find the PkgWatt column.

        A span starting mid-run will never contain the header row, so without
        reattaching it every such span would silently yield zero samples.
        """
        m = self._monitor(tmp_path)
        assert m.window_values(102.5, 103.5) == [320.0]

    def test_an_empty_window_yields_nothing(self, tmp_path):
        assert self._monitor(tmp_path).window_values(200.0, 300.0) == []


class TestProbeContract:
    def test_a_disabled_layer_is_inert(self):
        """No turbostat must mean no records, not an exception and not zeros."""
        probe = PowerMeasurement()
        probe._available = False
        probe.observe_span(span_id="s", kind="task", node_id="n")
        assert list(probe.finalize_span("s")) == []
        assert list(probe.stop()) == []

    def test_a_span_with_no_sample_emits_no_record(self, tmp_path):
        """Absent is not zero: a sub-interval span legitimately has no sample.

        Emitting 0 W would read as an idle socket, which is a measurement claim we
        did not make.
        """
        probe = PowerMeasurement()
        probe._available = True
        probe._monitor = ts.TurbostatMonitor(tmp_path, command="/usr/bin/turbostat")
        probe._monitor._timed = []
        probe.observe_span(span_id="s", kind="task", node_id="n")
        assert list(probe.finalize_span("s")) == []

    def test_a_record_reports_concurrency_and_host(self, tmp_path):
        """Both fields exist to stop a reader over-claiming attribution."""
        probe = PowerMeasurement()
        probe._available = True
        probe._monitor = ts.TurbostatMonitor(tmp_path, command="/usr/bin/turbostat")
        # The header arrives before the span (turbostat starts with the run); the
        # reading arrives DURING it. Ordering matters: a sample stamped after the
        # span closes is correctly excluded, which is what an earlier version of this
        # test got wrong by placing the reading 10 ms in the future.
        probe._monitor._timed = [(time.time(), "Core\tPkgWatt")]
        probe.observe_span(span_id="a", kind="task", node_id="n")
        probe.observe_span(span_id="b", kind="task", node_id="n")
        probe._monitor._timed.append((time.time(), "-\t330.0"))
        (record,) = tuple(probe.finalize_span("a"))
        assert record.layer == "power"
        assert record.payload["avg_power_w"] == pytest.approx(330.0)
        assert record.payload["concurrent_spans"] == 2, (
            "two spans were open, so these watts are not span a's alone"
        )
        assert record.payload["measured_host"]
        assert record.payload["scope"] == "host_package"

    def test_it_does_not_claim_the_pmu(self):
        """turbostat reads RAPL/MSR, so it must compose with a PMU layer.

        If this were pmu_exclusive the PMU-owner election would drop either power or
        l3_perf, and a run could not have both — verified in practice: a real run
        recorded layers ['l1', 'l1_system', 'l3', 'power'] together.
        """
        assert PowerMeasurement.pmu_exclusive is False
        assert PowerMeasurement.node_scoped is True

    def test_the_layer_does_not_take_the_node_lease_itself(self):
        """The runner holds one lease per process; a second acquire self-denies.

        Acquiring here would contend with ``RunContext._elect_node_layer_owner``'s own
        flock from inside the same process, disabling the layer exactly when it was
        working. Guard against reintroduction.
        """
        import inspect
        source = inspect.getsource(PowerMeasurement)
        assert "NodeLayerLease" not in source
        assert ".acquire()" not in source
