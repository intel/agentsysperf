#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""AgentSysPerf Intel plugin: Intel-only measurements, profiles and reports.

Everything here depends on Intel silicon or Intel tooling and was moved out of
the vendor-neutral core. It registers through the standard AgentSysPerf entry
points (see this package's pyproject.toml), so installing it is all that is
needed:

- measurement ``perfspect`` — Intel PerfSpect TMA / uncore metrics;
- optimization profiles ``amx_only``, ``amx_onednn``, ``amx_numa_hugepages``,
  ``full_xeon``, ``openvino_xeon``;
- report generator ``xeon_pptx`` — the Intel-branded PowerPoint deck.

Every component gates on ``agentsysperf.platform.vendor_gate("intel")`` (or the AMX
ISA requirement), so on AMD or Arm it reports itself unavailable rather than
producing numbers.
"""

VENDOR = "intel"

__all__ = ["VENDOR"]
