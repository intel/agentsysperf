#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Visualization and reporting infrastructure for AgentSysPerf results."""

from agentsysperf.reporting.markdown_report import MarkdownReportGenerator

__all__ = ["XeonPowerPointGenerator", "MarkdownReportGenerator"]


def __getattr__(name: str):
    # xeon_pptx imports matplotlib, seaborn and python-pptx, which the driver and
    # dashboard images leave out on purpose (deploy/driver/requirements-driver.txt).
    # Importing it here eagerly made `import agentsysperf.reporting` -- and with it
    # `agentsysperf report --format md` -- fail in those images. Loaded on first
    # use instead; the ``xeon_pptx`` report-generator entry point still resolves
    # through this hook, and a missing matplotlib surfaces only when a pptx is asked for.
    if name == "XeonPowerPointGenerator":
        from agentsysperf.reporting.xeon_pptx import XeonPowerPointGenerator

        return XeonPowerPointGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
