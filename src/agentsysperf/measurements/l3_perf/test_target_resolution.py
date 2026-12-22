#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Attribution scope for the entry-point-discovered L3 plugin.

``discover_measurements()`` instantiates entry-point plugins with no arguments,
so ``target`` is ``None`` for every ``agentsysperf run`` and the counters are
node-wide. ``AGENTSYSPERF_L3_TARGET`` is the channel that narrows them.

The default stays node-wide. ``_attribution_guard`` demotes ``node`` rows and
accepts ``process:<pid>`` ones, so ``self`` is only better where this process IS
the workload (``synthetic_cpu``). In a sandbox run it is the driver, and on a
remote ``AGENTSYSPERF_L3_HOST`` it is not even a PID that exists there.

These tests pin the resolution order and the reported scope. They do not run
perf.
"""

from __future__ import annotations

import os

import pytest

from agentsysperf.analyzers._attribution_guard import counters_are_span_scoped
from agentsysperf.measurements.l3_perf.probe import (
    _DEFAULT_TARGET,
    L3PerfMeasurement,
)


@pytest.fixture(autouse=True)
def _no_target_env(monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_L3_TARGET", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_L3_HOST", raising=False)


def test_discovered_plugin_stays_node_wide_and_the_guard_still_demotes_it():
    """A ``self`` default would turn a demoted verdict into a licensed one about
    the driver process on every sandbox run."""
    probe = L3PerfMeasurement()
    assert probe._target is _DEFAULT_TARGET is None
    assert probe.measured_scope == "node"
    assert not counters_are_span_scoped({"measured_scope": probe.measured_scope})


def test_env_self_scopes_an_in_process_run(monkeypatch):
    """The opt-in for synthetic_cpu, where this process is the workload."""
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", "self")
    probe = L3PerfMeasurement()
    assert probe.measured_scope == f"process:{os.getpid()}"
    assert counters_are_span_scoped({"measured_scope": probe.measured_scope})


def test_explicit_argument_always_wins(monkeypatch):
    """examples/ and other callers pass their own target; do not override."""
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", "self")
    assert L3PerfMeasurement(target="system").measured_scope == "node"
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", "system")
    assert L3PerfMeasurement(target="self").measured_scope == f"process:{os.getpid()}"


def test_env_selects_the_scope_for_a_discovered_plugin(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", "cgroup:/kubepods/podxyz")
    probe = L3PerfMeasurement()
    assert probe.measured_scope == "cgroup:/kubepods/podxyz"
    assert counters_are_span_scoped({"measured_scope": probe.measured_scope})


def test_env_system_is_node_wide(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", "system")
    probe = L3PerfMeasurement()
    assert probe.measured_scope == "node"
    assert not counters_are_span_scoped({"measured_scope": probe.measured_scope})


def test_blank_env_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", "   ")
    assert L3PerfMeasurement()._target is _DEFAULT_TARGET


@pytest.mark.parametrize("typo", ["cgroup/kubepods/x", "process:42", "bogus"])
def test_an_unrecognised_target_reports_the_scope_perf_actually_uses(monkeypatch, typo):
    """perf falls back to ``-a`` on an unknown spec. Echoing the string back
    would label a node-wide row with a scope the guard accepts."""
    monkeypatch.setenv("AGENTSYSPERF_L3_TARGET", typo)
    probe = L3PerfMeasurement(core_range="0-7")
    assert probe.measured_scope == "node"
    assert not counters_are_span_scoped({"measured_scope": probe.measured_scope})


def test_self_with_a_remote_host_stands_down_before_touching_it(monkeypatch, tmp_path):
    """``self`` is a PID on this machine; over ssh it names nothing, or an
    unrelated process, while the row would still claim ``process:<pid>``."""
    probe = L3PerfMeasurement(target="self", host="10.0.0.1")

    def _no_ssh():
        raise AssertionError("must stand down before probing the remote host")

    monkeypatch.setattr(probe, "_check_remote_available", _no_ssh)
    probe.start(run_id="r", output_dir=tmp_path)
    assert probe._available is False
    assert probe._proc is None


def test_a_named_pid_is_allowed_on_a_remote_host():
    """Unlike ``self``, ``pid:<N>`` can name a process on the other node."""
    probe = L3PerfMeasurement(target="pid:4242", host="10.0.0.1")
    assert probe.measured_scope == "process:4242"
    assert probe.measured_host == "10.0.0.1"


def test_pid_target_is_reported_in_the_documented_process_form():
    """A stored row must say WHOSE process, not 'self'."""
    assert L3PerfMeasurement(target="pid:4242").measured_scope == "process:4242"


def test_core_range_still_reports_cores_scope():
    probe = L3PerfMeasurement(target="system", core_range="0-7")
    assert probe.measured_scope == "cores:0-7"
    assert counters_are_span_scoped({"measured_scope": probe.measured_scope})


def test_node_scope_is_the_only_string_the_guard_rejects():
    """Guard contract: anything narrower than the node is span-scoped."""
    assert not counters_are_span_scoped({"measured_scope": "node"})
    assert not counters_are_span_scoped({})
    assert not counters_are_span_scoped({"measured_scope": "  "})
    for narrow in ("process:1", "cgroup:/x", "cores:0-3"):
        assert counters_are_span_scoped({"measured_scope": narrow})
