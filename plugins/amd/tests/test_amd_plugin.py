#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The AMD plugin installs, gates on vendor, and registers nothing unvalidated."""
from __future__ import annotations

import pytest

pytest.importorskip("agentsysperf_amd")

import agentsysperf_amd  # noqa: E402
from agentsysperf.platform.detect import PlatformInfo  # noqa: E402

_HOSTS = {
    "intel": PlatformInfo(vendor="GenuineIntel"),
    "amd": PlatformInfo(vendor="AuthenticAMD"),
    "arm": PlatformInfo(vendor="ARM"),
}


def test_gate_opens_only_on_amd():
    assert agentsysperf_amd.unavailable_reason(_HOSTS["amd"]) is None
    for vendor, host in _HOSTS.items():
        if vendor != "amd":
            assert "amd-only" in agentsysperf_amd.unavailable_reason(host)


def test_registers_no_plugins_yet():
    from importlib.metadata import entry_points

    groups = ("measurements", "hardware_telemetry", "optimization_profiles",
              "report_generators", "analyzers", "benchmarks")
    mine = [ep for g in groups for ep in entry_points(group=f"agentsysperf.{g}")
            if ep.value.startswith("agentsysperf_amd")]
    assert mine == [], "register a AMD component only once it is validated on AMD silicon"
