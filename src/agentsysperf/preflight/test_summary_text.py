#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The text report counts each status on its own and marks a skipped check as not run.

It printed "13/13 passed, 0 issues" under a table with a ⚠ warning and a ✗ skipped row,
because ``passed`` (which decides nothing but this line) includes WARNING and SKIPPED.
"""
from __future__ import annotations

from agentsysperf.preflight.system_check import CheckResult, CheckStatus, SystemReport


def _check(name: str, status: CheckStatus) -> CheckResult:
    return CheckResult(name=name, category="kernel", status=status,
                       current_value="x", expected_value="y")


def _rows(text: str) -> dict:
    return {line.split()[1]: line.split()[0] for line in text.splitlines()
            if line[:1] in ("✓", "⚠", "–", "✗")}


def test_a_warning_and_a_skipped_check_are_counted_apart_from_ok():
    report = SystemReport(checks=[_check("a", CheckStatus.OK), _check("b", CheckStatus.OK),
                                  _check("w", CheckStatus.WARNING),
                                  _check("s", CheckStatus.SKIPPED)])
    text = report.summary()
    assert "Result: 4 checks: 2 OK, 1 warning, 1 skipped, 0 failed" in text
    assert "passed" not in text.splitlines()[-1]
    assert _rows(text) == {"a": "✓", "b": "✓", "w": "⚠", "s": "–"}


def test_a_failed_check_keeps_its_cross_and_is_counted_as_failed():
    report = SystemReport(checks=[_check("ok", CheckStatus.OK),
                                  _check("gone", CheckStatus.MISSING),
                                  _check("bad", CheckStatus.MISCONFIGURED)])
    text = report.summary()
    assert "Result: 3 checks: 1 OK, 0 warnings, 0 skipped, 2 failed" in text
    assert _rows(text) == {"ok": "✓", "gone": "✗", "bad": "✗"}
    assert not report.ready
