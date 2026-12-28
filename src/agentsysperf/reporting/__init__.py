#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Visualization and reporting infrastructure for AgentSysPerf results."""

from agentsysperf.reporting.markdown_report import MarkdownReportGenerator

# The Intel-branded PowerPoint generator moved to the Intel plugin
# (plugins/intel, agentsysperf_intel.reporting.xeon_pptx).
__all__ = ["MarkdownReportGenerator"]
