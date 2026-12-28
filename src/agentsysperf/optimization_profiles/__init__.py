#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Vendor-neutral :class:`OptimizationProfilePlugin` implementations.

- ``base`` — the portable reference: FP32, the platform's default ISA path,
  unpinned, 4K pages. Claims nothing, so it is trivially engaged.
- ``tuned_host`` — the portable peak arm: governor, THP and NUMA balancing
  declared in ``host_state`` and checked on the live host before the run.

Vendor-specific profiles are not part of the core. Install a vendor plugin
(``pip install -e plugins/intel`` for the AMX/oneDNN/OpenVINO arms); they
register under the same entry-point group and reuse :class:`BaseProfileImpl`,
so ``agentsysperf run --profile`` checks and verifies them identically.
"""

from agentsysperf.optimization_profiles.profiles import (
    BaseProfile,
    TunedHostProfile,
)

__all__ = [
    "BaseProfile",
    "TunedHostProfile",
]
