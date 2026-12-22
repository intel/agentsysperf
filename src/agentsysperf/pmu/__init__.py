#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Hardware counters by cgroup, read on the node that owns the PMU.

The role observer (:mod:`agentsysperf.streams.role_load`) opens them for a task pod or for
a node's whole pod population; see :mod:`agentsysperf.pmu.perf_event`.
"""
