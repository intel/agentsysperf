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

Two adapters live here, and only one of them produces a score:

:class:`~agentsysperf.benchmarks.swe_bench.harbor.SweBenchVerifiedAdapter`
    The scored path. Harbor-packaged ``swebench-verified``; the instance's own
    ``tests/test.sh`` runs FAIL_TO_PASS/PASS_TO_PASS in the instance image.
    This is what the ``swe_bench`` entry point resolves to.

:class:`~agentsysperf.benchmarks.swe_bench.adapter.SWEBenchAdapter`
    The older mini-swe-agent path. It runs no tests at all — its verdict is the
    agent's own report that it submitted a patch — so it is UNSCORED and reports
    ``reward=0.0`` with ``extra["unscored"]``. Kept because its per-step latency
    instrumentation is real and the agentsysperf-emon plugin's SWE-bench driver
    uses it.
"""

from .adapter import SWEBenchAdapter
from .harbor import SWEBENCH_VERIFIED, SweBenchVerifiedAdapter, load_swe_bench_verified

__all__ = [
    "SWEBENCH_VERIFIED",
    "SWEBenchAdapter",
    "SweBenchVerifiedAdapter",
    "load_swe_bench_verified",
]
