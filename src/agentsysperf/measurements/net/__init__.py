#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Net measurement: per-phase network counters read from the task's environment.

Registered via the ``agentsysperf.measurements`` entry point as ``net``.
"""
from agentsysperf.measurements.net.probe import NetTelemetryMeasurement

__all__ = ["NetTelemetryMeasurement"]
