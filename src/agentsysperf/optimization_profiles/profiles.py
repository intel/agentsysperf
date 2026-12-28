#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The vendor-neutral reference :class:`OptimizationProfilePlugin` profiles.

``base`` (stock) and ``tuned_host`` (portable OS-level peak) are the
base/peak pair every platform can run. Vendor-specific profiles live in the
vendor plugins (``plugins/intel`` ships the AMX/oneDNN/OpenVINO arms) and
register under the same ``agentsysperf.optimization_profiles`` entry point.

``apply()``, ``host_state_failures()`` and ``verify_engaged()`` come from
:class:`BaseProfileImpl`.
"""

from __future__ import annotations

from agentsysperf.optimization_profiles._base import BaseProfileImpl, ProfileSpec


class BaseProfile(BaseProfileImpl):
    """Stock ``pip install`` reality: the platform's default ISA path, no
    vendor math library, FP32, unpinned, 4K pages.

    Deliberately a *reasonable* baseline so speedups against it aren't
    inflated. ``is_baseline=True`` is the only profile for which this
    flag is set — the reporter invalidates the study if any
    non-baseline arm shows up with this flag.

    ``verify_counters`` is empty: the profile claims nothing, so
    verify_engaged() trivially passes. The full design has a separate
    ``baseline_purity_check`` that asserts AMX / hugepage / isolcpus
    activity is NOT present on a baseline run; that check belongs in a
    runner-level audit step, not in this profile's verify_engaged.
    """

    SPEC = ProfileSpec(
        name="base",
        is_baseline=True,
        axes={
            "isa": "platform_default",
            "math_library": "reference",
            "runtime": "vanilla",
            "quantization": "fp32",
            "numa": "unpinned",
            "memory_pages": "4k",
            "core_isolation": "shared",
            "accelerator": "none",
        },
        verify_counters={},
        notes=(
            "Portable reference. Reporter invalidates the study if this "
            "arm shows AMX/oneDNN activity (would mean a rigged base)."
        ),
    )


class TunedHostProfile(BaseProfileImpl):
    """Vendor-neutral peak arm for the OS-level knobs every platform has.

    The base-vs-peak control for agentic workloads, which are dominated by
    process/container churn rather than matrix math: fixed high frequency
    policy, transparent hugepages on, automatic NUMA balancing off. Every
    setting is checked against the live host before the run (host_state);
    nothing is assumed. Runs on Intel, AMD and Arm alike.
    """

    SPEC = ProfileSpec(
        name="tuned_host",
        is_baseline=False,
        axes={
            "isa": "platform_default",
            "math_library": "reference",
            "runtime": "vanilla",
            "quantization": "fp32",
            "numa": "unpinned",
            "memory_pages": "thp_always",
            "core_isolation": "shared",
            "accelerator": "none",
        },
        verify_counters={},
        host_state={
            "cpu_governor": "performance",
            "thp_enabled": "always",
            "numa_balancing": "0",
        },
        notes=(
            "Portable peak arm: governor=performance, THP=always, "
            "numa_balancing=0, verified on the host before the run."
        ),
    )


__all__ = [
    "BaseProfile",
    "TunedHostProfile",
]
