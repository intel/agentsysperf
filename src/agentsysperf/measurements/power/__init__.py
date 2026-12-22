#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Host package-power measurement (turbostat ``PkgWatt``).

The parsing and outlier filter come from an earlier AgentSysPerf power sampler
(``streams/power.py``, same project and license); see
:mod:`agentsysperf.measurements.power.turbostat` for what was kept verbatim and what was
adapted, and why.
"""

from agentsysperf.measurements.power.probe import PowerMeasurement
from agentsysperf.measurements.power.turbostat import (
    POWER_FILTER_VERSION,
    TurbostatMonitor,
    resolve_turbostat,
)

__all__ = [
    "POWER_FILTER_VERSION",
    "PowerMeasurement",
    "TurbostatMonitor",
    "resolve_turbostat",
]
