#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""cgroup_cpu measurement: per-phase CPU and CFS throttling for the task's container.

The only CPU layer whose scope is the unit of work — ``l1`` is the harness
process and ``l1_system``/``l3_perf`` are a whole node.

Registered via the ``agentsysperf.measurements`` entry point as ``cgroup_cpu``.
"""
from agentsysperf.measurements.cgroup_cpu.probe import CgroupCpuMeasurement

__all__ = ["CgroupCpuMeasurement"]
