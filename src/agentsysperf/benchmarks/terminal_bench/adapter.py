#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
Terminal-Bench adapter for AgentSysPerf.

Terminal-Bench tasks are Harbor packages, so everything about driving them —
environment provisioning, phase spans, ``tests/test.sh`` + reward-file scoring —
is Harbor-generic and lives in
:class:`~agentsysperf.benchmarks.harbor_adapter.HarborAdapter`. What is actually
specific to this benchmark is only its ``name`` (the ``benchmark_id`` in the
results store) and its default task supply.

Read ``harbor_adapter.py`` for the substance; a new Harbor-packaged benchmark
should look like this file, not like a copy of that one.
"""

from __future__ import annotations

from typing import Any, Optional

from agentsysperf.benchmarks.harbor_adapter import HarborAdapter, HostExecutionRefused
# Re-exported: the oracle verdict type is part of this module's historical
# surface (tests and the sandbox factory import it from here).
from agentsysperf.benchmarks.harbor_scoring import OracleVerdict


class TerminalBenchAdapter(HarborAdapter):
    """Drives Terminal-Bench tasks through any :class:`AgentInvoker`.

    Tasks come from :mod:`agentsysperf.benchmarks.terminal_bench.dataset`
    (Harbor-managed by default via
    :mod:`agentsysperf.benchmarks.terminal_bench.harbor_loader`; JSONL or
    synthetic samples available). With no ``dataset_loader`` the adapter falls
    back to :func:`generate_sample_tasks` so tests and smoke runs work with no
    external dataset.
    """

    name = "terminal_bench"
    version = "0.1.0"

    def _default_dataset_loader(self) -> Optional[Any]:
        from agentsysperf.benchmarks.terminal_bench.dataset import (
            generate_sample_tasks,
        )

        return generate_sample_tasks


__all__ = ["HostExecutionRefused", "OracleVerdict", "TerminalBenchAdapter"]
