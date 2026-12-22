#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Which benchmark a run drives, and which dataset it drives it against.

The trap being pinned: ``--dataset`` used to default to Terminal-Bench's dataset
for every benchmark, so ``-b swe-bench`` with no ``--dataset`` would have loaded
TB2 tasks and stored them under the ``swe-bench`` id — a run whose provenance
row contradicts its own contents.
"""

from __future__ import annotations

import pytest

from agentsysperf.run_driver import (
    RunConfig,
    _harbor_benchmark,
    _uses_harbor_dataset,
)


def test_each_harbor_benchmark_defaults_to_its_own_dataset():
    assert RunConfig().dataset_name == "terminal-bench/terminal-bench-2"
    assert RunConfig(benchmark="swe-bench").dataset_name == "swebench-verified"


def test_an_explicit_dataset_is_never_overridden():
    cfg = RunConfig(benchmark="swe-bench", dataset_name="terminal-bench/terminal-bench-2")
    assert cfg.dataset_name == "terminal-bench/terminal-bench-2"


def test_a_non_harbor_benchmark_gets_no_dataset_name():
    # Stamping a dataset on generated tasks is the same class of lie as stamping
    # a model on a run that never called one.
    cfg = RunConfig(benchmark="synthetic_cpu")
    assert cfg.dataset_name == ""
    assert not _uses_harbor_dataset(cfg)


@pytest.mark.parametrize("slug", ["swe-bench", "swe_bench", "terminal-bench", "terminal_bench"])
def test_both_separators_resolve(slug):
    assert _harbor_benchmark(slug) is not None


def test_every_registered_harbor_benchmark_resolves_to_a_harbor_adapter():
    from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
    from agentsysperf.run_driver import _HARBOR_BENCHMARKS

    for slug, entry in _HARBOR_BENCHMARKS.items():
        cls = entry.adapter_class()
        assert issubclass(cls, HarborAdapter), slug
        assert entry.dataset, slug
