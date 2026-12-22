#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The litellm model-cost-map check.

Unless ``LITELLM_LOCAL_MODEL_COST_MAP`` is ``True``, litellm fetches its model-cost map
from GitHub on import: a network call inside whatever window the importing process is
in, and offline a retry thread beside the measured tasks. The check warns when an LLM
run is likely and stays quiet otherwise, and it must agree with litellm about which
values switch the fetch off.
"""

from __future__ import annotations

import pytest

from agentsysperf.preflight import system_check
from agentsysperf.preflight.system_check import CheckStatus, SystemCheck

NAME = "litellm model-cost map"


@pytest.fixture
def check(monkeypatch):
    """No cost-map setting and no LLM endpoint or key in the environment."""
    for var in ("LITELLM_LOCAL_MODEL_COST_MAP",) + system_check._LLM_CONTEXT_VARS:
        monkeypatch.delenv(var, raising=False)

    def _probe():
        report = SystemCheck().run()
        (result,) = [c for c in report.checks if c.name == NAME]
        return result, report

    return _probe


def test_unset_with_an_llm_key_in_env_is_a_warning(check, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    result, report = check()
    assert result.status is CheckStatus.WARNING
    assert result.passed, "a WARNING must not fail the report"
    assert "OPENAI_API_KEY" in result.notes, "the warning names what made it an LLM context"
    assert "LITELLM_LOCAL_MODEL_COST_MAP=True" in result.notes
    assert result.fix_command == "", "an export is not a runnable fix (preflight --fix runs argv lists)"


@pytest.mark.parametrize("var", ["OPENAI_BASE_URL", "AWS_BEARER_TOKEN_BEDROCK"])
def test_an_endpoint_or_a_bedrock_token_is_an_llm_context_too(check, monkeypatch, var):
    monkeypatch.setenv(var, "x")
    assert check()[0].status is CheckStatus.WARNING


def test_without_any_llm_endpoint_or_key_it_is_skipped(check):
    result, _ = check()
    assert result.status is CheckStatus.SKIPPED
    assert result.passed
    assert "LITELLM_LOCAL_MODEL_COST_MAP=True" in result.notes, "the remedy still travels"


@pytest.mark.parametrize("value", ["True", "true", "TRUE"])
def test_set_to_true_is_ok(check, monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", value)
    assert check()[0].status is CheckStatus.OK


@pytest.mark.parametrize("value", ["1", "yes", " true"])
def test_a_value_litellm_ignores_still_warns_and_says_why(check, monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", value)
    result, _ = check()
    assert result.status is CheckStatus.WARNING
    assert "only honours 'true'" in result.current_value


@pytest.mark.parametrize("value", ["True", "true", "1", "yes", " true", ""])
def test_the_check_agrees_with_litellm_about_which_values_skip_the_fetch(check, monkeypatch, value):
    """Read litellm's own decision rather than restating it: with a client that records
    every GET, a value litellm honours makes no request at all."""
    cost_map = pytest.importorskip("litellm.litellm_core_utils.get_model_cost_map")
    import httpx

    calls = []

    class _Recorder:
        def get(self, url, timeout):
            calls.append(url)
            raise httpx.ConnectError("no network in this test")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", value)
    model_map = cost_map.get_model_cost_map(url="http://cost-map.invalid/", max_attempts=1,
                                            client=_Recorder())
    assert model_map, "litellm falls back to its packaged map either way"
    litellm_skips_the_fetch = not calls
    assert (check()[0].status is CheckStatus.OK) == litellm_skips_the_fetch, (value, calls)
