#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Analyzer plugins shipped with AgentSysPerf core.

Analyzers transform raw MeasurementRecords into domain insights.
External analyzers register via the ``agentsysperf.analyzers`` entry point.
"""

from agentsysperf.analyzers.cache import CacheAnalyzer
from agentsysperf.analyzers.cpu_bound import CPUBoundAnalyzer
from agentsysperf.analyzers.memory_leak import MemoryLeakAnalyzer
from agentsysperf.analyzers.memory_bandwidth import MemoryBandwidthAnalyzer
from agentsysperf.analyzers.network import NetworkLatencyAnalyzer
from agentsysperf.analyzers.phase_profiler import PhaseProfiler
from agentsysperf.analyzers.scaling import ScalingAnalyzer
from agentsysperf.analyzers.task_signature import TaskSignatureAnalyzer

# EmonAnalyzer is Intel-specific (its TMA layers depend on the closed EMON
# database). It is not in this release: a plugin that provides it registers via
# the ``agentsysperf.analyzers`` entry point when installed — it is
# intentionally NOT re-exported here.

__all__ = [
    "CPUBoundAnalyzer",
    "CacheAnalyzer",
    "MemoryLeakAnalyzer",
    "MemoryBandwidthAnalyzer",
    "NetworkLatencyAnalyzer",
    "PhaseProfiler",
    "ScalingAnalyzer",
    "TaskSignatureAnalyzer",
]
