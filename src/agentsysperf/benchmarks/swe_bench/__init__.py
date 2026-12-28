#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""SWE-Bench benchmark adapters for AgentSysPerf.

SWE-Bench tests agent capabilities on real-world software engineering tasks:
fixing GitHub issues in open-source repositories.

Two adapters live here:

:class:`~agentsysperf.benchmarks.swe_bench.harbor.SweBenchVerifiedAdapter`
    The scored path. Harbor-packaged ``swebench-verified``; the instance's own
    ``tests/test.sh`` runs FAIL_TO_PASS/PASS_TO_PASS in the instance image.
    This is what the ``swe_bench`` entry point resolves to.

:class:`~agentsysperf.benchmarks.swe_bench.adapter.SWEBenchAdapter`
    The mini-swe-agent path. Each submitted patch is tested by the SWE-bench
    harness (``swebench.harness.run_evaluation``), and a task passes only when the
    harness reports it resolved; without the harness it is UNSCORED. It has its own
    benchmark name and no entry point, so its rows never join the Harbor path's.
    Kept for its per-step latency instrumentation.
"""

from .adapter import SWEBenchAdapter
from .harbor import SWEBENCH_VERIFIED, SweBenchVerifiedAdapter, load_swe_bench_verified

__all__ = [
    "SWEBENCH_VERIFIED",
    "SWEBenchAdapter",
    "SweBenchVerifiedAdapter",
    "load_swe_bench_verified",
]
