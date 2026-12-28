#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""AgentSysPerf AMD plugin: home for AMD-only measurements, profiles and reports.

The vendor-neutral core already runs on AMD hosts (portable L1/L3 layers,
CPUID/MIDR detection, the `base` and `tuned_host` profiles). This package is
where AMD-specific additions go, registered through the same entry-point
groups the Intel plugin uses.

It registers NO plugins yet. That is deliberate: an entry point that emits
numbers must be built and validated on AMD silicon, with documented event
encodings; a guessed one would read as a real measurement (see the README's
"no fabricated PMU codes" rule). See README.md for the intended scope.
"""
from __future__ import annotations

from typing import Optional

VENDOR = "amd"


def unavailable_reason(platform_info=None) -> Optional[str]:
    """None on AMD silicon, else why this plugin's components must not run.

    Every component added here must call this (or
    ``agentsysperf.platform.vendor_gate("amd")``) before collecting.
    """
    from agentsysperf.platform import vendor_gate

    return vendor_gate(VENDOR, platform_info=platform_info)


__all__ = ["VENDOR", "unavailable_reason"]
