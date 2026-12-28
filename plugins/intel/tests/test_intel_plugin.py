#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The Intel plugin registers through the core's entry points, keeps the
core's contracts (PMU ownership, node scope), and stays silent off Intel."""
from __future__ import annotations

import pytest

pytest.importorskip("agentsysperf_intel")

from agentsysperf_intel.measurements.perfspect import PerfSpectMeasurement  # noqa: E402
from agentsysperf.platform.detect import PlatformInfo  # noqa: E402
from agentsysperf.protocols import (  # noqa: E402
    discover_measurements,
    discover_optimization_profiles,
    discover_report_generators,
)


def test_entry_points_restore_the_moved_names():
    assert "perfspect" in discover_measurements()
    assert {"amx_only", "full_xeon"} <= set(discover_optimization_profiles())
    assert "pptx" in discover_report_generators()["xeon_pptx"].output_formats


def test_perfspect_keeps_core_contracts():
    assert PerfSpectMeasurement.name == "perfspect"
    assert PerfSpectMeasurement.pmu_exclusive is True
    assert PerfSpectMeasurement.node_scoped is True


@pytest.mark.parametrize("vendor", ["AuthenticAMD", "ARM"])
def test_perfspect_is_unavailable_off_intel(monkeypatch, vendor):
    import agentsysperf.platform.detect as detect

    monkeypatch.setattr(detect, "detect_platform",
                        lambda **kw: PlatformInfo(vendor=vendor))
    probe = PerfSpectMeasurement()
    assert probe.pmu_available() is False


def test_cli_report_pptx_resolves_to_the_plugin():
    from agentsysperf.cli import _pick_report_generator

    assert type(_pick_report_generator("pptx")).__name__ == "XeonPowerPointGenerator"
