#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Deterministic record/replay for agentic CPU benchmarking.

Records one canonical LLM trajectory, then replays it byte-identically on every
CPU under test so run-over-run variance drops from ~±15% to ~±2% and the
hardware signal becomes visible. Every replayed turn is checked against the
observation recorded for it, so a run that diverged cannot pass as valid.
Ported from an earlier AWS-based harness into AgentSysPerf for on-prem CPU
hosts; the AWS SSM/Bedrock plumbing is intentionally
dropped — only the portable proxy + fixture core is kept.

See :mod:`agentsysperf.replay.proxy` for the HTTP proxy, :mod:`agentsysperf.replay.manager`
for the :class:`ReplayProxy` lifecycle wrapper, and :mod:`agentsysperf.replay.fixture`
for fixture I/O + validation.
"""
from agentsysperf.replay.fixture import (
    FixtureStats,
    fixture_stats,
    load_fixture,
    validate_fixture,
)
from agentsysperf.replay.manager import ReplayProxy

__all__ = [
    "ReplayProxy",
    "FixtureStats",
    "load_fixture",
    "fixture_stats",
    "validate_fixture",
]
