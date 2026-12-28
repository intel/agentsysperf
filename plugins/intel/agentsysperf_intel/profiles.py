#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Intel reference :class:`OptimizationProfilePlugin` arms (moved from core).

Five arms that layer Xeon-specific axes onto the vendor-neutral ``base``
profile so a measured speedup can be attributed to one axis: AMX, oneDNN /
IPEX, NUMA-local pinning, 2M/1G hugepages, isolcpus, INT8/INT4 quantization,
QAT offload and the OpenVINO runtime.

Hardware availability:

- ``amx_only`` / ``amx_onednn`` — Sapphire Rapids (4th Gen Xeon) or later.
- ``amx_numa_hugepages`` — SPR+ for AMX; NUMA/hugepage axes are OS-level.
- ``full_xeon`` — Granite Rapids (Xeon 6) or later for INT4-AMX, plus a SKU
  with on-die QAT for the accelerator axis.
- ``openvino_xeon`` — SPR+ for AMX; OpenVINO runtime is software.

Counter naming: ``amx_active_cycle_ratio``, ``onednn_kernel_dispatch_ratio``,
``hugepage_fault_ratio``, ``numa_remote_access_ratio_max``,
``accel_queue_depth_qat`` and ``openvino_infer_request_ratio`` are contract
names, not generic ``perf`` events. A telemetry plugin must advertise them in
``available_events``; until one does, ``agentsysperf run --profile`` refuses
these arms before any task runs (abort, don't degrade).

Thresholds are starting estimates from the design package and need
calibration on real silicon before being trusted.
"""

from __future__ import annotations

from agentsysperf.optimization_profiles._base import BaseProfileImpl, ProfileSpec


class AMXOnlyProfile(BaseProfileImpl):
    """Isolate the AMX contribution: AMX ISA + INT8, otherwise stock.

    INT8/VNNI quantization is required because AMX-TDPBSSD operates on
    INT8 tiles; FP32 would force the kernel back to AVX-512.
    """

    SPEC = ProfileSpec(
        name="amx_only",
        is_baseline=False,
        requires=("amx",),
        vendor="intel",
        axes={
            "isa": "amx_tdpbssd",
            "math_library": "reference",
            "runtime": "vanilla",
            "quantization": "int8_vnni",
            "numa": "unpinned",
            "memory_pages": "4k",
            "core_isolation": "shared",
            "accelerator": "none",
        },
        verify_counters={
            # Tile-active cycles must be a real fraction of busy cycles,
            # else the kernel silently fell back to AVX-512.
            "amx_active_cycle_ratio": 0.05,
        },
        notes="Isolates AMX vs the base ISA. INT8 needed for AMX path.",
    )


class AMXoneDNNProfile(BaseProfileImpl):
    """AMX + tuned GEMM library (oneDNN under IPEX runtime).

    Layered on top of amx_only: same ISA + quantization, but adds
    oneDNN dispatch through Intel Extension for PyTorch. Attribution
    target: oneDNN's contribution beyond the raw ISA.
    """

    SPEC = ProfileSpec(
        name="amx_onednn",
        is_baseline=False,
        requires=("amx",),
        vendor="intel",
        axes={
            "isa": "amx_tdpbssd",
            "math_library": "onednn",
            "runtime": "ipex",
            "quantization": "int8_vnni",
            "numa": "unpinned",
            "memory_pages": "4k",
            "core_isolation": "shared",
            "accelerator": "none",
        },
        verify_counters={
            "amx_active_cycle_ratio": 0.05,
            # Most matmuls should land on oneDNN kernels, not on the
            # framework's fallback path.
            "onednn_kernel_dispatch_ratio": 0.5,
        },
        notes=(
            "Adds oneDNN+IPEX on top of AMX. Attributes the library "
            "contribution separately from raw ISA."
        ),
    )


class AMXNumaHugepagesProfile(BaseProfileImpl):
    """AMX + memory subsystem tuning: NUMA-local + 2M hugepages + isolcpus.

    Layered on top of amx_onednn: keeps the AMX/oneDNN/IPEX/INT8 stack,
    adds the memory-subsystem axes. Attribution target: the
    memory-subsystem contribution at fixed compute config.
    """

    SPEC = ProfileSpec(
        name="amx_numa_hugepages",
        is_baseline=False,
        requires=("amx",),
        vendor="intel",
        host_state={"hugepages_2m": ">=1", "numa_balancing": "0"},
        axes={
            "isa": "amx_tdpbssd",
            "math_library": "onednn",
            "runtime": "ipex",
            "quantization": "int8_vnni",
            "numa": "numa_local",
            "memory_pages": "hugepages_2m",
            "core_isolation": "isolcpus_affinity",
            "accelerator": "none",
        },
        verify_counters={
            "amx_active_cycle_ratio": 0.05,
            # Most large allocations should land on hugepages, not 4K.
            "hugepage_fault_ratio": 0.5,
            # Cross-socket access should be rare — the _max suffix
            # means "stay below this", not "exceed it".
            "numa_remote_access_ratio_max": 0.15,
        },
        notes=(
            "Adds NUMA-local pinning + 2M hugepages + core isolation. "
            "Isolates the memory-subsystem contribution."
        ),
    )


class FullXeonProfile(BaseProfileImpl):
    """Everything on: INT4-AMX, 1G hugepages, QAT accelerator offload.

    Headline 'Xeon-optimized' arm. Only valid if EVERY counter clears
    its threshold — partial engagement aborts the arm rather than
    reporting under-engaged numbers as if they were the full profile.

    Note: INT4-AMX path requires Granite Rapids (Gen 6) or later for
    full support; on SPR (Gen 4) and EMR (Gen 5) the int4_amx
    quantization will likely fall back to INT8 paths. QAT requires
    a SKU with on-die accelerator.
    """

    SPEC = ProfileSpec(
        name="full_xeon",
        is_baseline=False,
        requires=("amx",),
        vendor="intel",
        host_state={"hugepages_1g": ">=1", "numa_balancing": "0"},
        axes={
            "isa": "amx_tdpbssd",
            "math_library": "onednn",
            "runtime": "ipex",
            "quantization": "int4_amx",
            "numa": "numa_local",
            "memory_pages": "hugepages_1g",
            "core_isolation": "isolcpus_affinity",
            "accelerator": "qat",
        },
        verify_counters={
            "amx_active_cycle_ratio": 0.05,
            "onednn_kernel_dispatch_ratio": 0.5,
            "hugepage_fault_ratio": 0.5,
            "numa_remote_access_ratio_max": 0.15,
            # QAT actually receiving offloaded work — depth >= 1 means
            # at least one outstanding request was queued during the
            # sample window.
            "accel_queue_depth_qat": 1.0,
        },
        notes=(
            "All axes on. The headline 'Xeon-optimized' arm. Only valid "
            "if EVERY counter clears its threshold."
        ),
    )


class OpenVINOXeonProfile(BaseProfileImpl):
    """Alternative runtime arm: OpenVINO + oneMKL instead of IPEX + oneDNN.

    Lets the study compare IPEX vs OpenVINO as a clean swap with
    everything else equal. AMX still required (OpenVINO uses it).
    Quantization stays at INT8/VNNI; the int4_amx path is IPEX-specific.
    """

    SPEC = ProfileSpec(
        name="openvino_xeon",
        is_baseline=False,
        requires=("amx",),
        vendor="intel",
        host_state={"hugepages_2m": ">=1", "numa_balancing": "0"},
        axes={
            "isa": "amx_tdpbssd",
            "math_library": "onemkl",
            "runtime": "openvino",
            "quantization": "int8_vnni",
            "numa": "numa_local",
            "memory_pages": "hugepages_2m",
            "core_isolation": "isolcpus_affinity",
            "accelerator": "none",
        },
        verify_counters={
            "amx_active_cycle_ratio": 0.05,
            # Most inferences should run through the OpenVINO path,
            # not framework fallbacks.
            "openvino_infer_request_ratio": 0.9,
            "hugepage_fault_ratio": 0.5,
        },
        notes=(
            "Alternative runtime arm. Lets the study compare IPEX vs "
            "OpenVINO as a clean swap, everything else equal."
        ),
    )


__all__ = [
    "AMXOnlyProfile",
    "AMXoneDNNProfile",
    "AMXNumaHugepagesProfile",
    "FullXeonProfile",
    "OpenVINOXeonProfile",
]
