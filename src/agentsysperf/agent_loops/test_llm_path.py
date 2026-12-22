#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The LLM path class, the gateway flags and the signals a LiteLLM proxy sends back.

A path class decides whether the cache bypass goes on every call, so a wrong one either
sends a field a model server may refuse or leaves a cache answering what `reason` times.
The class comes from the contract, else from the toolkit's own service names; nothing
else is guessed, and a contract value this cannot read stops the run.

Run: pytest src/agentsysperf/agent_loops/test_llm_path.py -q
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentsysperf.agent_loops import llm_path


@pytest.mark.parametrize("url, expected", [
    # The Intel Agent Toolkit's LiteLLM Service, however much of its name is spelled out.
    ("http://litellm.litellm.svc.cluster.local:4000", "litellm"),
    ("http://litellm.litellm.svc:4000/v1", "litellm"),
    ("http://litellm.litellm:4000", "litellm"),
    # Its Envoy AI gateway, called directly (no key, no guardrail, no cache).
    ("http://ai-gateway.envoy-gateway-system.svc.cluster.local/llm-inference/qwen2-5-coder-14b/v1",
     "ai-gateway"),
    # LiteLLM through the edge gateway: subdomain mode and path mode.
    ("https://litellm.example.com/v1", "edge"),
    ("https://example.com/litellm/v1", "edge"),
    ("https://example.com/litellm", "edge"),
    # Nothing that names none of those: the classic GenAI gateway, a model server, a
    # hosted API, a port-forward. None of them can be told apart by URL.
    ("http://genai-gateway-service.genai-gateway.svc.cluster.local:4000", None),
    ("http://qwen-kserve-workload-svc.llm-inference:8000/v1", None),
    ("https://api.openai.com/v1", None),
    ("http://127.0.0.1:4000/v1", None),
    ("http://litellm.example.com/v1", None),
    ("https://example.com/litellmx/v1", None),
    ("", None), (None, None), ("not a url", None),
])
def test_only_the_toolkits_own_names_imply_a_path_class(url, expected):
    assert llm_path.classify_base_url(url) == expected


def test_the_contract_names_the_path_and_wins_over_the_url():
    env = {"AGENTSYSPERF_LLM_PATH": "Direct"}
    path = llm_path.resolve("http://litellm.litellm.svc.cluster.local:4000", env)
    assert (path.path_class, path.source, path.litellm_proxy) == ("direct", "contract", False)
    path = llm_path.resolve("http://127.0.0.1:4000", {"AGENTSYSPERF_LLM_PATH": "litellm"})
    assert (path.path_class, path.source, path.litellm_proxy) == ("litellm", "contract", True)


def test_without_the_contract_the_url_decides_or_nothing_does():
    path = llm_path.resolve("https://litellm.example.com/v1", {})
    assert (path.path_class, path.source, path.litellm_proxy) == ("edge", "base_url", True)
    path = llm_path.resolve("http://genai-gateway-service.genai-gateway.svc.cluster.local:4000", {})
    assert (path.path_class, path.source, path.litellm_proxy) == (None, None, False)


@pytest.mark.parametrize("value", ["gateway", "vllm", "true"])
def test_a_path_class_this_does_not_know_stops_the_run(value):
    with pytest.raises(ValueError, match="AGENTSYSPERF_LLM_PATH=.*litellm, ai-gateway, edge, direct"):
        llm_path.resolve(None, {"AGENTSYSPERF_LLM_PATH": value})


def test_the_gateway_flags_are_recorded_as_the_contract_states_them():
    env = {"AGENTSYSPERF_GATEWAY_GUARDRAILS": "true", "AGENTSYSPERF_GATEWAY_CACHE": "True",
           "AGENTSYSPERF_GATEWAY_HYBRID_ROUTER": "false"}
    path = llm_path.resolve(None, env)
    assert path.gateway == {"guardrails": True, "cache": True, "hybrid_router": False}
    # Unstated is not false: a key the contract leaves out is not recorded.
    assert llm_path.resolve(None, {"AGENTSYSPERF_GATEWAY_CACHE": "false"}).gateway == {"cache": False}
    assert llm_path.resolve(None, {}).gateway == {}


@pytest.mark.parametrize("value", ["1", "yes", "on", "enabled"])
def test_a_gateway_flag_that_is_not_true_or_false_stops_the_run(value):
    with pytest.raises(ValueError, match="AGENTSYSPERF_GATEWAY_GUARDRAILS"):
        llm_path.resolve(None, {"AGENTSYSPERF_GATEWAY_GUARDRAILS": value})


def test_the_metadata_names_the_class_and_the_flags_but_no_url():
    url = "http://litellm.litellm.svc.cluster.local:4000"
    md = llm_path.resolve(url, {"AGENTSYSPERF_GATEWAY_CACHE": "true"}).metadata(cache_bypass=True)
    assert md == {"class": "litellm", "class_source": "base_url", "gateway": {"cache": True},
                  "cache_bypass": True, "litellm_version": None}
    assert "litellm.svc" not in str(md)
    assert llm_path.LLMPath().metadata(cache_bypass=False)["gateway"] is None


def test_the_bypass_is_the_request_field_the_proxys_cache_handler_reads():
    assert llm_path.CACHE_BYPASS_BODY == {"cache": {"no-cache": True}}


def _response(headers=None, **hidden):
    return SimpleNamespace(_hidden_params={"additional_headers": headers or {}, **hidden})


def test_the_headers_litellm_keeps_are_read_without_its_prefix():
    response = _response({"llm_provider-x-litellm-version": "1.84.0",
                          "LLM_PROVIDER-X-LiteLLM-Cache-Key": "abc", "content-type": "json"})
    assert llm_path.response_headers(response) == {
        "x-litellm-version": "1.84.0", "x-litellm-cache-key": "abc", "content-type": "json"}
    assert llm_path.response_headers(SimpleNamespace()) == {}
    assert llm_path.response_headers(SimpleNamespace(_hidden_params=None)) == {}


def test_a_cache_hit_is_the_proxys_cache_key_header_or_litellms_own_flag():
    hit = _response({"llm_provider-x-litellm-cache-key": "abc"})
    assert llm_path.served_from_cache(hit, llm_path.response_headers(hit))
    local = _response(cache_hit=True)
    assert llm_path.served_from_cache(local, llm_path.response_headers(local))
    # A miss: no cache-key header (LiteLLM sends none, its value being empty).
    miss = _response({"llm_provider-x-litellm-version": "1.84.0"}, cache_hit=None)
    assert not llm_path.served_from_cache(miss, llm_path.response_headers(miss))


@pytest.mark.parametrize("text, reason", [
    # LiteLLM 1.84.0: the block, wrapped as a guardrail execution error (HTTP 500).
    ("litellm.InternalServerError: OpenAIException - Custom code guardrail execution failed: "
     "Blocked by the content-safety guardrail: unsafe content (categories: Violent).\n"
     "Received Model Group=qwen2-5-coder-14b", "unsafe content (categories: Violent)."),
    # LiteLLM 1.105.1: the block as the reply's text (HTTP 200, finish_reason content_filter).
    ("Blocked by the content-safety guardrail: the guard model backend is unreachable (timeout).",
     "the guard model backend is unreachable (timeout)."),
    ("Blocked by the content-safety guardrail:", "(no reason given)"),
    ("The model mentions a content-safety guardrail.", None),
    ("", None), (None, None),
])
def test_a_guardrail_block_is_known_by_the_toolkits_prefix(text, reason):
    assert llm_path.guardrail_block(text) == reason
