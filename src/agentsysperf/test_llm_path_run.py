#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What `run_benchmark` does with the LLM path: who gets the cache bypass, what refuses to
start, and the provenance a pod adds (its mesh enrolment, the sandbox stack).

The agent loop's side, through a real endpoint, is agent_loops/test_gateway_signals.py.

Run: pytest src/agentsysperf/test_llm_path_run.py -q
"""
from __future__ import annotations

import pytest

from agentsysperf import run_driver as rd

_KEYS = ("AGENTSYSPERF_LLM_PATH", "AGENTSYSPERF_GATEWAY_GUARDRAILS", "AGENTSYSPERF_GATEWAY_CACHE",
         "AGENTSYSPERF_GATEWAY_HYBRID_ROUTER", "OPENAI_API_BASE", "OPENAI_BASE_URL")


@pytest.fixture(autouse=True)
def _no_contract(monkeypatch):
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)


def _tb(**kw):
    return rd.RunConfig(benchmark="terminal-bench", agent="litellm", model="openai/m", **kw)


@pytest.mark.parametrize("base_url, contract, bypass", [
    ("http://litellm.litellm.svc.cluster.local:4000", None, True),
    ("https://litellm.example.com/v1", None, True),                  # edge: LiteLLM too
    ("http://127.0.0.1:4000/v1", "litellm", True),                  # a port-forward, named
    ("http://ai-gateway.envoy-gateway-system.svc.cluster.local/ns/m/v1", None, False),
    ("http://genai-gateway-service.genai-gateway.svc.cluster.local:4000", None, False),
    ("http://litellm.litellm.svc.cluster.local:4000", "direct", False),  # the contract wins
])
def test_only_a_litellm_path_gets_the_cache_bypass(monkeypatch, base_url, contract, bypass):
    if contract:
        monkeypatch.setenv("AGENTSYSPERF_LLM_PATH", contract)
    invoker, name, _ = rd._build_invoker(_tb(api_base=base_url))
    assert name == "litellm" and invoker.bypass_gateway_cache is bypass


def test_the_base_url_from_the_environment_is_the_one_litellm_calls(monkeypatch):
    # litellm reads OPENAI_BASE_URL before OPENAI_API_BASE.
    monkeypatch.setenv("OPENAI_BASE_URL", "http://litellm.litellm.svc:4000")
    monkeypatch.setenv("OPENAI_API_BASE", "http://genai-gateway-service.genai-gateway:4000")
    assert rd._llm_path(_tb()).path_class == "litellm"


def test_an_invoker_that_takes_no_bypass_is_built_as_before(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LLM_PATH", "litellm")
    invoker, name, _ = rd._build_invoker(rd.RunConfig(benchmark="terminal-bench", agent="noop"))
    assert name == "noop" and not hasattr(invoker, "bypass_gateway_cache")


def test_a_replay_has_no_path_and_a_recording_has_its_upstreams(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    assert rd._llm_path(_tb(replay_mode="replay")) is None
    recording = _tb(replay_mode="record", upstream="http://litellm.litellm.svc:4000")
    assert rd._llm_path(recording).path_class == "litellm"
    invoker, _, _ = rd._build_invoker(recording)
    assert invoker.bypass_gateway_cache is True, "the record proxy forwards the body"
    assert rd._llm_path(rd.RunConfig(benchmark="synthetic_cpu")) is None


def test_a_contract_value_that_cannot_be_read_stops_the_run_before_any_work(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LLM_PATH", "vllm")
    built = []
    monkeypatch.setattr(rd, "_build_adapter_and_tasks", lambda cfg: built.append(cfg))
    store = type("S", (), {"get_run": lambda self, run_id: None})()
    with pytest.raises(ValueError, match="AGENTSYSPERF_LLM_PATH='vllm'"):
        rd.run_benchmark(_tb(run_id="bad-path"), store=store, stamp=1)
    assert built == []


def test_the_run_header_names_the_path_and_the_bypass(monkeypatch, capsys):
    cfg = _tb(api_base="http://litellm.litellm.svc.cluster.local:4000")
    rd._print_run_header(cfg, [], agent_name="litellm", agent_locus="driver", cache_bypass=True)
    out = capsys.readouterr().out
    assert "LLM path: litellm (from the base URL); the gateway's response cache is bypassed" in out
    rd._print_run_header(_tb(api_base="http://127.0.0.1:4000"), [], agent_name="litellm",
                         agent_locus="driver")
    assert "LLM path" not in capsys.readouterr().out, "an unknown path adds no line"


# ── the pod's mesh enrolment ──────────────────────────────────────────────────

_HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid\n"


def _socket_table(tmp_path, name, ports, state="0A"):
    rows = "".join(f"   {i}: 00000000:{p:04X} 00000000:0000 {state} 00000000:00000000 00:00000000 "
                   f"00000000  1337        0 {1000 + i} 1 0000000000000000 100 0 0 10 0\n"
                   for i, p in enumerate(ports))
    path = tmp_path / name
    path.write_text(_HEADER + rows)
    return str(path)


def test_the_listening_ports_are_read_from_both_socket_tables(tmp_path):
    v4 = _socket_table(tmp_path, "tcp", [15001, 15006])
    v6 = _socket_table(tmp_path, "tcp6", [15008])
    established = _socket_table(tmp_path, "tcp-est", [8080], state="01")
    assert rd._listening_ports((v4, v6, established)) == {15001, 15006, 15008}
    assert rd._listening_ports((str(tmp_path / "absent"),)) is None


@pytest.mark.parametrize("ports, ambient", [
    ({15001, 15006, 15008}, True),                  # ztunnel's in-pod listeners
    ({15001, 15006, 15008, 15021, 15090}, False),   # an Envoy sidecar, not ambient
    ({15001, 15006}, False),
    (set(), False),                                  # out of the mesh
    (None, None),                                    # unreadable: not recorded
])
def test_ambient_enrolment_is_ztunnels_listeners_in_the_pod(monkeypatch, ports, ambient):
    monkeypatch.setattr(rd, "_listening_ports", lambda *a: ports)
    assert rd._istio_ambient() is ambient


def test_the_mesh_enrolment_is_in_a_pods_provenance(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_DRIVER_IMAGE", "agentsysperf-driver:t")
    monkeypatch.setattr(rd, "_listening_ports", lambda *a: {15001, 15006, 15008})
    assert rd._provenance()["mesh_ambient"] is True
    monkeypatch.setattr(rd, "_listening_ports", lambda *a: None)
    assert "mesh_ambient" not in rd._provenance()


# ── the sandbox stack ─────────────────────────────────────────────────────────

def test_a_sandbox_run_records_the_sdk_and_the_runtime_image():
    from agentsysperf.benchmarks.environments.sandbox import DEFAULT_RUNTIME_IMAGE

    cfg = _tb(engine={"schema": 1, "name": "k8s-sandbox", "selected_by": "--engine"})
    stack = rd._run_metadata(cfg, stamp=1)["sandbox_stack"]
    assert stack["runtime_image"] == DEFAULT_RUNTIME_IMAGE
    assert stack["sdk"] is None or stack["sdk"].startswith("k8s-agent-sandbox ")
    assert rd._run_metadata(_tb(engine={"name": "docker"}), stamp=1)["sandbox_stack"] is None
    assert rd._run_metadata(_tb(), stamp=1)["sandbox_stack"] is None


def test_a_recording_forwards_to_the_contracts_endpoint(monkeypatch):
    """Measured in a toolkit Job: the contract sets OPENAI_API_BASE only, and --record
    refused with "record mode needs an upstream LLM URL" while a live run used it."""
    monkeypatch.setenv("OPENAI_API_BASE", "http://litellm.litellm.svc.cluster.local:4000")
    recording = _tb(replay_mode="record")
    assert rd._record_upstream(recording) == "http://litellm.litellm.svc.cluster.local:4000"
    assert rd._llm_path(recording).path_class == "litellm"
    assert rd._llm_endpoint(recording).startswith("http://litellm.litellm.svc.cluster.local:4000 ")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://other:4000")
    assert rd._record_upstream(recording) == "http://other:4000", "litellm's order"
