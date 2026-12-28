#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Platform detection for AgentSysPerf.

Auto-discovers hardware capabilities (CPU vendor, L3 size, DRAM bandwidth,
NUMA topology) so analyzers and measurements use detected values instead
of hardcoded Intel-specific constants.

Identifies Intel, AMD and Arm CPUs; vendor plugins gate on
:func:`vendor_gate`.
"""

from .detect import PlatformInfo, detect_platform, vendor_gate

__all__ = ["PlatformInfo", "detect_platform", "vendor_gate"]
