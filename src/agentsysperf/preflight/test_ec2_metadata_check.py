#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The EC2-metadata-probe check.

Off EC2, boto3 still asks 169.254.169.254 for credentials and pays the full
connect timeout — ~2.01 s on every LLM call here. That lands in a driver-side
agent's ``act`` span (which stays open until litellm dispatches its pre-call
hook), so it is a *correctness* problem: on a 6-turn fix-git run it made ``act``
outrank ``reason`` and inverted PhaseProfiler's verdict. These tests pin the
conditions under which the check speaks up, because a check that cried wolf on
every non-AWS host would be turned off and the stall would come back.
"""

from __future__ import annotations

import pytest

from agentsysperf.preflight.system_check import CheckStatus, SystemCheck

_CRED_VARS = (
    "AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
    "AWS_PROFILE", "AWS_SESSION_TOKEN",
)


@pytest.fixture
def check(monkeypatch):
    """A clean AWS environment.

    EC2-ness is read from DMI, which these tests do not stub: on an actual EC2
    instance the check correctly returns SKIPPED and the assertions below would
    fail. That is the right trade -- stubbing it would let the check regress
    silently on the hosts we actually run on, which are not EC2.
    """
    for var in ("AWS_EC2_METADATA_DISABLED",) + _CRED_VARS:
        monkeypatch.delenv(var, raising=False)

    def _probe() -> "object":
        result = [c for c in SystemCheck().run().checks
                  if c.name == "EC2 metadata probe"]
        assert len(result) == 1, "check missing from the report"
        return result[0]

    return _probe


def test_credentials_in_env_off_ec2_is_a_failure(check, monkeypatch):
    """The case that corrupted phase attribution: creds are already in the
    environment, so the probe cannot succeed *and* cannot be needed."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token")
    result = check()
    assert result.status is CheckStatus.MISCONFIGURED
    assert result.category != "optional", "must count against report.ready"


def test_the_remedy_travels_even_though_it_is_not_a_runnable_command(check, monkeypatch):
    """`preflight --fix` runs argv lists, so `export` cannot be a fix_command --
    it would raise FileNotFoundError and take the whole fix loop down. The
    instruction has to reach the operator through `notes` instead."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token")
    result = check()
    assert result.fix_command == "", "an export would crash --fix"
    assert "AWS_EC2_METADATA_DISABLED=true" in result.notes


def test_disabled_passes_case_insensitively(check, monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token")
    for value in ("true", "TRUE", "True", " true "):
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", value)
        assert check().status is CheckStatus.OK, f"{value!r} should disable IMDS"


def test_a_truthy_looking_value_botocore_ignores_is_still_a_failure(check, monkeypatch):
    """botocore compares against the literal string 'true'
    (utils.py: ``env.get('AWS_EC2_METADATA_DISABLED', 'false').lower() == 'true'``),
    so '1' and 'yes' leave the probe fully enabled. Reporting them OK would hide
    exactly the stall this check exists to catch."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token")
    for value in ("1", "yes", "on"):
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", value)
        result = check()
        assert result.status is CheckStatus.MISCONFIGURED, f"{value!r} is ignored"
        assert "only honours 'true'" in result.current_value


def test_no_aws_credentials_is_a_warning_not_a_failure(check):
    """Nothing is affected yet on a host not doing AWS work, and a preflight that
    fails there would be disabled wholesale."""
    result = check()
    assert result.status is CheckStatus.WARNING
    assert result.passed, "a WARNING must not block the report"
