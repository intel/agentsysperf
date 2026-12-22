#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Concurrency and KPI-correctness tests for VLLMInferenceAdapter.

Offline: every test stubs ``_send_completion_request``, so nothing here needs a
vLLM server, a GPU or a network. What they pin down is the arithmetic that a
concurrency sweep depends on — and that used to be wrong in two ways:

* throughput was divided by the *sum* of per-request latencies, which equals
  wall-clock only while requests do not overlap. At concurrency N it
  over-counted elapsed time by ~N, so a sweep reported throughput collapsing
  as it actually scaled.
* ``ttft_s`` was stamped after the whole (non-streamed) body arrived, making it
  end-to-end latency. ITL was then latency/tokens, i.e. the same measurement
  again — so queueing delay was invisible and TTFT/ITL could not disagree.
"""

from __future__ import annotations

import time

from agentsysperf.benchmarks.vllm_inference import VLLMInferenceAdapter
from agentsysperf.testing.noop_invoker import NoOpAgentInvoker


def _adapter(concurrency: int) -> VLLMInferenceAdapter:
    ad = VLLMInferenceAdapter(
        mode="remote",
        server_url="http://stub.invalid",
        model="stub-model",
        concurrency=concurrency,
    )
    # run_task() health-polls the server for up to 120 s before issuing requests.
    # These tests never reach a real one, so short-circuit the probe rather than
    # paying 120 s per test.
    ad._wait_for_server = lambda timeout=120: True  # type: ignore[method-assign]
    return ad


def _first_task(ad: VLLMInferenceAdapter):
    return next(iter(ad.list_tasks(limit=1)))


def _stub_response(ad: VLLMInferenceAdapter, *, latency_s: float, out_tokens: int,
                   ttft_s: float) -> None:
    """Make every request take ``latency_s`` and report a fixed token budget."""

    def _send(prompt: str, max_tokens: int):  # noqa: ARG001 - signature parity
        time.sleep(latency_s)
        return {
            "usage": {"prompt_tokens": 128, "completion_tokens": out_tokens},
            "ttft_s": ttft_s,
        }

    ad._send_completion_request = _send  # type: ignore[method-assign]


def test_concurrency_defaults_to_one_and_is_recorded():
    ad = _adapter(1)
    assert ad._concurrency == 1
    assert VLLMInferenceAdapter(mode="remote")._concurrency == 1
    # Non-positive values are clamped rather than producing a ThreadPoolExecutor
    # with max_workers=0, which raises.
    assert _adapter(0)._concurrency == 1
    assert _adapter(-4)._concurrency == 1


def test_throughput_uses_wall_clock_not_summed_latencies():
    """The regression that would invert a concurrency curve.

    10 requests x 0.05 s, 8 tokens each, run 5-wide. Summed latencies would be
    ~0.5 s giving ~160 tok/s; wall-clock is ~0.1 s giving ~800 tok/s. Only the
    latter is the throughput the endpoint actually delivered.
    """
    ad = _adapter(5)
    task = _first_task(ad)
    task.extra["num_requests"] = 10
    _stub_response(ad, latency_s=0.05, out_tokens=8, ttft_s=0.01)

    result = ad.run_task(task, agent_invoker=NoOpAgentInvoker())
    kpis = result.extra["kpis"]

    summed = kpis["total_time_s"]
    wall = kpis["wall_elapsed_s"]
    # Requests really did overlap: wall is far below the summed latency.
    assert wall < summed / 2, (wall, summed)
    # And throughput is scored against wall, not the sum.
    assert kpis["generation_tokens_per_sec"] == kpis["total_completion_tokens"] / wall
    assert kpis["generation_tokens_per_sec"] > kpis["total_completion_tokens"] / summed
    assert kpis["concurrency"] == 5


def test_serial_path_scores_identically_to_before():
    """concurrency=1 must not move any number: wall == sum of latencies."""
    ad = _adapter(1)
    task = _first_task(ad)
    task.extra["num_requests"] = 4
    _stub_response(ad, latency_s=0.02, out_tokens=10, ttft_s=0.005)

    kpis = ad.run_task(task, agent_invoker=NoOpAgentInvoker()).extra["kpis"]

    # Serially these coincide to within scheduling noise, so the wall-clock
    # denominator is a no-op for every pre-existing serial result.
    assert kpis["wall_elapsed_s"] >= kpis["total_time_s"]
    assert kpis["wall_elapsed_s"] < kpis["total_time_s"] + 0.05
    assert kpis["concurrency"] == 1


def test_ttft_and_itl_are_independent_signals():
    """ITL must not be a restatement of TTFT.

    With ttft=0.5 s, total=1.0 s and 11 tokens, real ITL is
    (1.0-0.5)/10 = 50 ms. The old formula gave total/tokens = 91 ms, which is
    just TTFT smeared over the token count.
    """
    ad = _adapter(1)
    task = _first_task(ad)
    task.extra["num_requests"] = 1
    _stub_response(ad, latency_s=1.0, out_tokens=11, ttft_s=0.5)

    kpis = ad.run_task(task, agent_invoker=NoOpAgentInvoker()).extra["kpis"]

    assert abs(kpis["ttft_p50_ms"] - 500) < 50
    # ~50 ms, and specifically NOT total/tokens (~91 ms).
    assert 40 < kpis["itl_p50_ms"] < 65
    # The superseded formula, recomputed here so the test fails if anyone
    # reinstates it: latency spread over every token, first one included.
    old_formula_ms = kpis["total_time_s"] * 1000 / 11
    assert abs(kpis["itl_p50_ms"] - old_formula_ms) > 25, (
        kpis["itl_p50_ms"], old_formula_ms
    )


def test_percentiles_do_not_overrun_on_tiny_samples():
    """p99 on a 1-sample set indexed past the end before the clamp."""
    ad = _adapter(1)
    task = _first_task(ad)
    task.extra["num_requests"] = 1
    _stub_response(ad, latency_s=0.01, out_tokens=4, ttft_s=0.002)

    kpis = ad.run_task(task, agent_invoker=NoOpAgentInvoker()).extra["kpis"]

    assert kpis["ttft_p99_ms"] > 0
    assert kpis["successful_requests"] == 1


def test_failed_requests_do_not_inflate_throughput():
    ad = _adapter(2)
    task = _first_task(ad)
    task.extra["num_requests"] = 4

    calls = {"n": 0}

    def _send(prompt: str, max_tokens: int):  # noqa: ARG001
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise RuntimeError("server said no")
        return {"usage": {"prompt_tokens": 128, "completion_tokens": 8}, "ttft_s": 0.01}

    ad._send_completion_request = _send  # type: ignore[method-assign]

    kpis = ad.run_task(task, agent_invoker=NoOpAgentInvoker()).extra["kpis"]

    assert kpis["total_requests"] == 4
    assert kpis["successful_requests"] == 2
    # Only the successful requests' tokens count toward generated throughput.
    assert kpis["total_completion_tokens"] == 16
