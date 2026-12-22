#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`agentsysperf preflight --json` writes one JSON document to stdout, and nothing else.

The ``--fix`` hint used to follow the document on stdout whenever a check had a known
fix, so every consumer that parsed the output failed with "Extra data".
"""
from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from agentsysperf.cli import app
from agentsysperf.preflight import system_check
from agentsysperf.preflight.system_check import CheckResult, CheckStatus, SystemReport

FIXABLE = CheckResult(name="CPU governor", category="cpu", status=CheckStatus.MISCONFIGURED,
                      current_value="powersave", expected_value="performance",
                      fix_command="sudo cpupower frequency-set -g performance")
PASSING = CheckResult(name="perf_event_paranoid", category="kernel", status=CheckStatus.OK,
                      current_value="0", expected_value="<= 0")


@pytest.fixture
def report(monkeypatch):
    def install(*checks):
        monkeypatch.setattr(system_check.SystemCheck, "run",
                            lambda self: SystemReport(checks=list(checks), platform_info={"cpu": "x"}))
    return install


def test_json_stays_valid_when_a_check_has_a_known_fix(report):
    report(FIXABLE, PASSING)
    result = CliRunner().invoke(app, ["preflight", "--json"])
    assert result.exit_code == 1                       # not ready: a cpu check failed
    doc = json.loads(result.stdout)
    assert doc["ready"] is False
    assert [c["fix_command"] for c in doc["checks"] if c["status"] != "OK"] == [FIXABLE.fix_command]
    assert "Re-run with --fix" in result.stderr        # the hint still reaches a person


def test_without_json_the_hint_follows_the_summary_on_stdout(report):
    report(FIXABLE)
    result = CliRunner().invoke(app, ["preflight"])
    assert "Re-run with --fix" in result.stdout and result.exit_code == 1


def test_json_with_fix_is_refused_before_anything_runs(monkeypatch):
    """--fix prompts and echoes a transcript, which is not JSON; and it runs sudo, so it
    must not start on a combination that cannot report what it did."""
    ran = []
    monkeypatch.setattr(system_check.SystemCheck, "run", lambda self: ran.append(1))
    result = CliRunner().invoke(app, ["preflight", "--json", "--fix", "--yes"])
    assert result.exit_code == 2 and not ran
    assert result.stdout == "" and "cannot be combined" in result.stderr
