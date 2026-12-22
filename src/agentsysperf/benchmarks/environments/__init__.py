#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Execution environments, shared by every benchmark.

An "environment" here is wherever a task's commands actually run. Nothing in
this package knows what benchmark is driving it — an environment is handed
commands and a :class:`~agentsysperf.benchmarks.staging.StagingPlan`, and
reports what it did. Which benchmark asked is the adapter's business.

  :mod:`.base`      the result type, the ``EnvironmentBackend`` Protocol, local
                    subprocess execution, and the sync wrapper the agent loops use
  :mod:`.harbor`    a Harbor task directory as a Docker container
  :mod:`.sandbox`   a Kubernetes sandbox pod, via the sandbox router

These lived under ``benchmarks/terminal_bench/`` until they were moved here.
That was misleading rather than merely untidy: the generic agent loop
(:mod:`agentsysperf.agent_loops.litellm_terminal_loop`), the stream
orchestrator and the CLI all already imported them, so every caller reached
into a package named after a benchmark it was not running.

Only :mod:`.base` is re-exported here. Importing a specific backend should be
explicit, and should not drag its dependencies (``httpx``, ``harbor``) into
processes that use a different one.
"""

from __future__ import annotations

from agentsysperf.benchmarks.environments.base import (
    EnvironmentBackend,
    EnvironmentResult,
    StandaloneEnvironment,
    SyncEnvironmentWrapper,
)

__all__ = [
    "EnvironmentBackend",
    "EnvironmentResult",
    "StandaloneEnvironment",
    "SyncEnvironmentWrapper",
]
