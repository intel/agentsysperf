#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins the split between the two SWE-bench paths: they never share a benchmark id, and
the registered one is scored by Harbor's shared reward-file path. How the mini-swe-agent
path scores is in ``test_scoring_no_fallback.py``."""

from __future__ import annotations

from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
from agentsysperf.benchmarks.swe_bench import SWEBenchAdapter, SweBenchVerifiedAdapter
from agentsysperf.benchmarks.swe_bench.harbor import SWEBENCH_VERIFIED


def test_the_two_adapters_cannot_be_conflated_in_the_store():
    # benchmark_id comes from `name`; one shared id would mix two
    # agents' pass rates.
    assert SWEBenchAdapter.name != SweBenchVerifiedAdapter.name
    assert SweBenchVerifiedAdapter.name == "swe_bench"


def test_the_scored_adapter_inherits_harbor_scoring_and_defaults_to_verified():
    assert issubclass(SweBenchVerifiedAdapter, HarborAdapter)
    # No override of _run_oracle/_score: scoring is the shared reward-file path.
    assert SweBenchVerifiedAdapter._run_oracle is HarborAdapter._run_oracle
    assert SweBenchVerifiedAdapter._score is HarborAdapter._score
    assert SWEBENCH_VERIFIED == "swebench-verified"
    # Flat name, not org/name: swebench-verified is a legacy-registry dataset and
    # the registry client is chosen by the name's shape.
    assert "/" not in SWEBENCH_VERIFIED
