#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The experiment table is the security boundary: closed choices, refused unknowns."""
from __future__ import annotations

import pytest

from agentsysperf.launch import packages as P


def test_the_two_experiments_match_the_projects_job_runnable_scenarios():
    assert P.PACKAGES["characterize"].kind == "run"
    assert P.PACKAGES["ladder"].kind == "run-streams"
    assert "sweep" not in P.PACKAGES, "the density sweep is host-only and is not offered"


def test_choices_resolve_to_defaults_and_refuse_anything_not_listed():
    ladder = P.PACKAGES["ladder"]
    assert ladder.resolve({})["rungs"].key == "quick"
    assert ladder.resolve({"rungs": "full"})["rungs"].minutes == 15
    with pytest.raises(ValueError, match="no option"):
        ladder.resolve({"rungs": "4,8,16,32,64,128,256"})
    with pytest.raises(ValueError, match="no choice"):
        ladder.resolve({"nodes": "worker1"})


def test_every_rung_option_has_its_rungs():
    rungs = P.PACKAGES["ladder"].choice("rungs")
    assert {o.key for o in rungs.options} == set(P.RUNGS)
    assert P.RUNGS["full"][-1] == 192
    assert P.PACKAGES["ladder"].needs_replay_fixture and not P.PACKAGES["smoke"].needs_replay_fixture


def test_characterize_offers_only_screened_tasks_and_names_the_live_option():
    ch = P.PACKAGES["characterize"]
    assert {o.key for o in ch.choice("task").options} == set(P.SCREENED_TASKS)
    live = ch.choice("agent").get("live")
    assert live.needs_live_model and "gateway" in live.label
    assert ch.minutes({"agent": "live"}) == 8


def test_a_broken_table_does_not_import(monkeypatch):
    monkeypatch.setitem(P.PACKAGES, "bad", P.Package(
        key="bad", title="", answers="", summary="", chart_preset="smoke", kind="sweep"))
    with pytest.raises(ValueError, match="kind must be"):
        P._validate()


def test_time_left_is_the_unrun_share_of_each_rungs_typical_minutes():
    rungs = (4, 16)
    assert P.minutes_left(rungs, {}) == P.rung_minutes(4) + P.rung_minutes(16)
    assert P.minutes_left(rungs, {4: 1.0, 16: 0.5}) == P.rung_minutes(16) * 0.5
    assert P.minutes_left(rungs, {4: 1.0, 16: 1.0}) == 0.0
    assert P.ladder_minutes(rungs) == P.STARTUP_MINUTES + P.rung_minutes(4) + P.rung_minutes(16)
    # a rung outside the table scales from the nearest observed one, never guesses zero
    assert P.rung_minutes(256) >= P.rung_minutes(192)
