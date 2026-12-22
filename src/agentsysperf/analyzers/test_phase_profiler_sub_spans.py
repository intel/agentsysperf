#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`admit` is four owners in one number, and PhaseProfiler used to report it as one.

Measured on run ``tb2_terminus2_capture_20260909_082342``, task
``terminal-bench/fix-git`` (image mode, worker2) — the numbers used verbatim below:

    admit                7.029 s   phase='admit'
      admit/provision    6.921 s   untagged  <- 98.5% of admit, and invisible
      admit/stage        0.011 s   untagged
      residual           0.097 s   our own kubectl provisioning-telemetry calls

The child spans were already being recorded on every scored run; they are simply
untagged, because only the outer span carries ``phase=`` (the one-tag rule in
``benchmarks/phase_spans.py`` — tagging a child would double-count the phase). So
the grouping dropped them, `admit` read as a monolith, and the emitted advice was
``PHASE_SOLUTIONS["admit"]["default"]`` = "Connection pooling for auth service"
for a cost that is a Sandbox CR create, an image pull and an in-pod pip install.
There is no auth service.

This is a read-side fix: no new table, no new spans, no migration.
"""

from __future__ import annotations

import pytest

from agentsysperf.analyzers.phase_profiler import PhaseProfiler, _dominant_sub_span
from agentsysperf.protocols import MeasurementRecord

TASK = "terminal-bench/fix-git"


def _l1(span_id: str, duration_us: int, phase: str | None = None,
        kind: str = "governance") -> MeasurementRecord:
    payload = {
        "kind": kind, "duration_us": duration_us, "cpu_time_s": 0.0,
        "cpu_pct_mean": 0.0, "cpu_pct_peak": 0.0, "rss_kb_peak": 0,
        "num_threads_peak": 1, "sample_count": 1,
    }
    if phase:
        payload["phase"] = phase
    return MeasurementRecord(span_id=span_id, layer="l1", payload=payload)


#: The real fix-git shape, with the real durations.
RECORDS = [
    _l1(TASK, 36_743_000, kind="terminal_bench"),
    _l1(f"{TASK}/admit", 7_029_494, phase="admit"),
    _l1(f"{TASK}/admit/provision", 6_921_419),
    _l1(f"{TASK}/admit/stage", 10_631),
    _l1(f"{TASK}/commit", 3_890_000, phase="commit"),
    _l1(f"{TASK}/commit/stage", 23_000),
    _l1(f"{TASK}/turn_1_llm", 2_573_237, phase="reason", kind="inference"),
    _l1(f"{TASK}/turn_1_cmd", 1_523_445, phase="act", kind="execution"),
]


def _breakdown(records=RECORDS):
    return next(iter(PhaseProfiler().analyze(records))).evidence["phase_breakdown"]


def test_admit_names_its_provisioning_cost():
    """The headline: admit must say how much of itself is pod provisioning."""
    sub = _breakdown()["admit"]["sub_spans"]
    assert sub["provision_ms"] == pytest.approx(6921.4, abs=0.1)
    assert sub["provision_pct"] > 95
    assert sub["stage_ms"] == pytest.approx(10.6, abs=0.1)


def test_an_unobserved_child_is_absent_not_zero():
    """Migration 0013's doctrine, carried into the analyzer.

    ``admit/setup`` has no span when the task declares no setup commands, which is
    deliberate. Reporting ``setup_ms: 0`` would assert the task's setup was
    instantaneous; absence correctly says nobody measured it.
    """
    sub = _breakdown()["admit"]["sub_spans"]
    assert "setup_ms" not in sub
    assert "setup_pct" not in sub


def test_the_residual_is_named_rather_than_left_to_be_misread():
    """provision + stage != admit, and the gap must not read as agent work.

    On the reference run this residual is 54-313 ms of our own kubectl calls
    (``_pod_node``/``_node_runtime``), collected after the provision sub-span closes.
    """
    sub = _breakdown()["admit"]["sub_spans"]
    assert sub["unattributed_ms"] == pytest.approx(97.4, abs=0.5)
    accounted = sub["provision_ms"] + sub["stage_ms"] + sub["unattributed_ms"]
    assert accounted == pytest.approx(_breakdown()["admit"]["wall_ms"], abs=1.0)


def test_the_wrong_owner_recommendation_is_replaced():
    """"Connection pooling for auth service" must not survive a 98.5% provision.

    A confidently wrong recommendation is worse than none: it sends the reader to
    optimise a subsystem that is not in the measurement.
    """
    solutions = _breakdown()["admit"]["solutions"]
    assert not any("auth service" in s for s in solutions)
    assert any("provision" in s for s in solutions)


def test_a_phase_without_children_is_untouched():
    """reason/act have no instrumented children; they must not grow an empty key."""
    bd = _breakdown()
    assert "sub_spans" not in bd["reason"]
    assert "sub_spans" not in bd["act"]
    assert bd["reason"]["solutions"], "phase advice still works where it is apt"


def test_commit_gets_the_same_treatment():
    """The mechanism is lineage-based, not admit-specific."""
    sub = _breakdown()["commit"]["sub_spans"]
    assert sub["stage_ms"] == pytest.approx(23.0, abs=0.1)


def test_children_are_not_double_counted_into_the_phase_total():
    """The reason children stay untagged.

    admit's wall_ms must be the outer span alone (7029 ms). If the children were
    tagged they would be summed in too, reporting ~13.9 s for a 7.0 s phase.
    """
    assert _breakdown()["admit"]["wall_ms"] == pytest.approx(7029.5, abs=1.0)


def test_only_direct_children_count_as_steps():
    """A grandchild must not be attributed as a step of the phase."""
    records = RECORDS + [_l1(f"{TASK}/admit/provision/deeper", 5_000_000)]
    sub = _breakdown(records)["admit"]["sub_spans"]
    assert "deeper_ms" not in sub
    assert "provision/deeper_ms" not in sub
    assert sub["provision_ms"] == pytest.approx(6921.4, abs=0.1)


def test_dominance_helper_ignores_the_residual():
    """``unattributed`` is a residual, not a subsystem — it cannot be optimised."""
    assert _dominant_sub_span({"unattributed_pct": 99.0}) is None
    assert _dominant_sub_span({"provision_pct": 98.5}) == "provision"
    assert _dominant_sub_span({"stage_pct": 0.15}) is None, "below the threshold"
