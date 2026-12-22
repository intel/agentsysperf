#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Window maths on the synthetic expositions.

The fixtures are invented (``testdata/MANIFEST.json``); ``derived_vllm_counters.json``
is an independent arithmetic pass over the same text (hit shares, histogram means),
so the window maths is checked against something other than itself.
"""

from __future__ import annotations

import json
import math

import pytest

from agentsysperf.measurements.vllm_serving.conftest import (
    TESTDATA, bump, drop, fixture_text,
)
from agentsysperf.measurements.vllm_serving.scrape import (
    SCHEMA, ScrapeError, Snapshot, dcgm_window, fetch, hist_quantile, redact_url,
    require_http_url, serving_window,
)

DERIVED = json.loads((TESTDATA / "derived_vllm_counters.json").read_text())
GPU = "vllm_gpu_synthetic.metrics.txt"
CPU_A = "vllm_cpu_a_synthetic.metrics.txt"
CPU_B = "vllm_cpu_b_synthetic.metrics.txt"
DCGM = "dcgm_synthetic.metrics.txt"


def snap(text: str, t: float = 0.0, url: str = "http://10.1.2.3:8000/metrics") -> Snapshot:
    return Snapshot.from_text(text, url=url, t_unix=t)


def since_start(name: str):
    return serving_window(None, snap(fixture_text(name), 100.0))


# ── Fixture hit shares, to 1e-12 against the independent pass ───────────────

def test_gpu_token_hit_share_matches_the_independent_pass():
    w = since_start(GPU)
    d = DERIVED["vllm_gpu_synthetic"]
    assert w["deltas"]["prompt_tokens"] == 9_600_000
    assert w["deltas"]["prompt_tokens_cached"] == 8_604_000
    assert w["derived"]["hit_share_tokens"] == pytest.approx(d["hit_share"], abs=1e-12)
    assert abs(w["derived"]["hit_share_tokens"] - 0.89625) < 5e-6
    assert w["deltas"]["requests_success_total"] == d["requests"]
    assert w["window"]["since_start"] is True


def test_cpu_block_hit_share_matches_the_independent_pass():
    w = since_start(CPU_A)
    d = DERIVED["vllm_cpu_a_synthetic"]
    assert (w["deltas"]["prefix_cache_hits"], w["deltas"]["prefix_cache_queries"]) == (61_200, 72_000)
    assert w["derived"]["hit_share_blocks"] == pytest.approx(d["hit_share"], abs=1e-12)
    assert abs(w["derived"]["hit_share_blocks"] - 0.85) < 5e-6


@pytest.mark.parametrize("name, key", [(GPU, "vllm_gpu_synthetic"), (CPU_A, "vllm_cpu_a_synthetic")])
def test_means_from_histogram_sums_match_the_independent_pass(name, key):
    w, d = since_start(name), DERIVED[key]
    h = w["histograms"]
    for hist, dk in (("time_to_first_token_seconds", "ttft_mean_s"),
                     ("request_prefill_time_seconds", "prefill_mean_s"),
                     ("request_queue_time_seconds", "queue_mean_s")):
        assert h[hist]["sum_delta"] / h[hist]["count_delta"][-1] == pytest.approx(d[dk], abs=1e-12)
    req = d["requests"]
    assert w["deltas"]["prompt_tokens"] / req == pytest.approx(d["mean_prompt"], abs=1e-9)
    assert w["derived"]["computed_prompt_tokens"] / req == pytest.approx(d["mean_uncached"], abs=1e-9)


def test_cache_config_is_typed():
    cc = since_start(GPU)["endpoint"]["cache_config"]
    assert cc["kv_cache_size_tokens"] == 524288 and cc["block_size"] == 16
    assert cc["enable_prefix_caching"] is True and cc["gpu_memory_utilization"] == 0.9
    cpu = since_start(CPU_A)["endpoint"]["cache_config"]
    assert "kv_cache_size_tokens" in cpu          # "None" -> None, kept as a fact
    assert cpu["kv_cache_size_tokens"] is None and cpu["block_size"] == 128


def test_model_name_and_redacted_url():
    w = since_start(GPU)
    assert w["schema"] == SCHEMA
    assert w["endpoint"]["model_name"] == "example/model-7b"
    assert w["endpoint"]["url"] == "<host redacted>:8000/metrics"
    assert "10.1.2.3" not in json.dumps(w)


# ── Windows between two snapshots ───────────────────────────────────────────

def test_a_window_is_the_counter_delta():
    before = fixture_text(GPU)
    after = bump(bump(before, "vllm:prompt_tokens_total", 1000), "vllm:prompt_tokens_cached_total", 900)
    after = bump(after, "vllm:request_success_total", 3, label='finished_reason="stop"')
    w = serving_window(snap(before, 10.0), snap(after, 70.0))
    assert w["window"]["duration_s"] == 60.0 and "since_start" not in w["window"]
    assert w["deltas"]["prompt_tokens"] == 1000 and w["deltas"]["prompt_tokens_cached"] == 900
    assert w["derived"]["hit_share_tokens"] == pytest.approx(0.9, abs=1e-12)
    assert w["deltas"]["requests_success"]["stop"] == 3
    assert w["deltas"]["requests_success_total"] == 3
    assert w["integrity"]["reset_detected"] is False
    # No queries in the window: undefined, listed, and not a 0.
    assert "hit_share_blocks" not in w["derived"]
    assert any("hit_share_blocks" in u for u in w["integrity"]["undefined"])


def test_an_idle_window_has_no_quantiles_and_no_zero_share():
    t = fixture_text(GPU)
    w = serving_window(snap(t, 0.0), snap(t, 5.0))
    assert "hit_share_tokens" not in w["derived"]
    assert "p50" not in w["histograms"]["time_to_first_token_seconds"]
    assert w["histograms"]["time_to_first_token_seconds"]["count_delta"][-1] == 0


def test_a_server_with_no_traffic_lists_the_share_as_undefined():
    w = since_start(CPU_B)
    assert w["deltas"]["prompt_tokens"] == 0
    assert "hit_share_tokens" not in w["derived"]
    assert w["integrity"]["undefined"]


def test_a_counter_decrease_is_a_reset_and_drops_the_deltas():
    before = fixture_text(GPU)
    after = bump(before, "vllm:prompt_tokens_total", -5)
    w = serving_window(snap(before, 0.0), snap(after, 1.0))
    assert w["integrity"]["reset_detected"] is True
    assert "deltas" not in w and "derived" not in w and "histograms" not in w
    assert any("prompt_tokens_total" in r for r in w["integrity"]["reset_reasons"])


def test_a_changed_created_timestamp_is_a_reset():
    before = fixture_text(CPU_A)
    after = bump(bump(before, "vllm:prompt_tokens_created", 60.0), "vllm:prompt_tokens_total", 10)
    w = serving_window(snap(before), snap(after, 1.0))
    assert w["integrity"]["reset_detected"] is True and "deltas" not in w


def test_a_missing_metric_is_listed_never_zero():
    t = drop(fixture_text(GPU), "vllm:prompt_tokens_cached_total")
    t = drop(t, "vllm:kv_cache_usage_perc")
    w = serving_window(snap(t), snap(t, 1.0))
    assert "vllm:prompt_tokens_cached_total" in w["integrity"]["missing"]
    assert "vllm:kv_cache_usage_perc" in w["integrity"]["missing"]
    assert "prompt_tokens_cached" not in w["deltas"]
    assert "hit_share_tokens" not in w["derived"] and "computed_prompt_tokens" not in w["derived"]
    assert "kv_cache_usage_perc" not in w["gauges"]


def test_gauges_summarise_the_samples():
    base = fixture_text(GPU)
    samples = [snap(bump(base, "vllm:num_requests_running", v), t)
               for t, v in ((1.0, 2), (2.0, 4), (3.0, 0))]
    w = serving_window(snap(base, 0.0), snap(base, 4.0), samples=samples, sample_s=1.0)
    g = w["gauges"]["num_requests_running"]
    assert (g["max"], g["n"]) == (4.0, 5) and g["mean"] == pytest.approx(6 / 5)
    assert "waiting_bottleneck_2x60s" not in w["gauges"]      # window < 2 x 60 s


def test_waiting_bottleneck_flag():
    base = fixture_text(GPU)
    waiting = [snap(bump(base, "vllm:num_requests_waiting", 2), t) for t in range(0, 130, 10)]
    w = serving_window(snap(base, 0.0), snap(base, 130.0), samples=waiting)
    assert w["gauges"]["waiting_bottleneck_2x60s"] is True
    w = serving_window(snap(base, 0.0), snap(base, 130.0), samples=[])
    assert w["gauges"]["waiting_bottleneck_2x60s"] is False


# ── Bucket-delta quantiles ──────────────────────────────────────────────────

def test_hist_quantile_hand_computed():
    le = [0.1, 0.5, 1.0, math.inf]
    cum = [10, 30, 40, 40]
    assert hist_quantile(le, cum, 0.5) == pytest.approx(0.3, abs=1e-12)    # 0.1 + 0.4 * 10/20
    assert hist_quantile(le, cum, 0.99) == pytest.approx(0.98, abs=1e-12)  # 0.5 + 0.5 * 9.6/10
    assert hist_quantile(le, cum, 0.05) == pytest.approx(0.02, abs=1e-12)  # 0 + 0.1 * 2/10
    assert hist_quantile(le, [10, 10, 10, 20], 0.9) == 1.0                 # +Inf -> top bound
    assert hist_quantile(le, [0, 0, 0, 0], 0.5) is None                    # nothing observed


def test_window_quantiles_come_from_bucket_deltas():
    before = fixture_text(GPU)
    # 10 new observations, all in the (0.04, 0.06] TTFT bucket.
    after = before
    for le in ("0.06", "0.08", "0.1", "0.25", "0.5", "0.75", "1.0", "2.5", "5.0", "7.5",
               "10.0", "20.0", "40.0", "80.0", "160.0", "640.0", "2560.0", "+Inf"):
        after = bump(after, "vllm:time_to_first_token_seconds_bucket", 10, label=f'le="{le}"')
    after = bump(after, "vllm:time_to_first_token_seconds_count", 10)
    w = serving_window(snap(before), snap(after, 1.0))
    h = w["histograms"]["time_to_first_token_seconds"]
    assert h["count_delta"][-1] == 10
    assert h["p50"] == pytest.approx(0.04 + 0.02 * 0.5, abs=1e-12)


# ── DCGM ────────────────────────────────────────────────────────────────────

def test_dcgm_pod_filter_selects_one_pods_gpus():
    d = snap(fixture_text(DCGM))
    out = dcgm_window(d, d, pod=r"^serving/vllm-0$")
    assert [g["gpu"] for g in out["gpus"]] == ["2", "3", "4", "5"]
    assert {g["pod"] for g in out["gpus"]} == {"vllm-0"}
    out = dcgm_window(d, d, gpus=["6", "7"])
    assert {g["pod"] for g in out["gpus"]} == {"vllm-1"}


def test_dcgm_energy_is_the_mj_counter_delta_in_joules():
    before = fixture_text(DCGM)
    after = bump(before, "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", 5_000, label='gpu="6"')
    out = dcgm_window(snap(before, 0.0), snap(after, 1.0), gpus=["6", "7"])
    by = {g["gpu"]: g for g in out["gpus"]}
    assert by["6"]["energy_j"] == 5.0 and by["7"]["energy_j"] == 0.0
    for f in ("power_w_mean", "sm_active_mean", "tensor_active_mean", "dram_active_mean",
              "gpu_util_mean", "fb_used_mib_max"):
        assert f in by["6"], f
    assert out["missing"] == [] and out["reset_detected"] is False


def test_dcgm_missing_fields_are_listed_per_gpu():
    t = drop(fixture_text(DCGM), "DCGM_FI_PROF_DRAM_ACTIVE")
    out = dcgm_window(snap(t), snap(t, 1.0), gpus=["0"])
    assert out["missing"] == ["DCGM_FI_PROF_DRAM_ACTIVE[gpu=0]"]
    assert "dram_active_mean" not in out["gpus"][0]
    t = drop(t, "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION")
    out = dcgm_window(snap(t), snap(t, 1.0), gpus=["0"])
    assert "energy_j" not in out["gpus"][0]
    assert "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION[gpu=0]" in out["missing"]


def test_dcgm_energy_decrease_is_a_reset_and_flows_into_the_window():
    before = fixture_text(DCGM)
    after = bump(before, "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", -1, label='gpu="6"')
    out = dcgm_window(snap(before), snap(after, 1.0), gpus=["6"])
    assert out["reset_detected"] is True and "energy_j" not in out["gpus"][0]
    v = fixture_text(GPU)
    w = serving_window(snap(v), snap(v, 1.0), dcgm=out)
    assert w["integrity"]["reset_detected"] is True


def test_dcgm_refuses_an_unfiltered_node_and_lists_an_empty_match():
    d = snap(fixture_text(DCGM))
    with pytest.raises(ValueError):
        dcgm_window(d, d)
    assert dcgm_window(d, d, pod="no-such-pod")["missing"] == ["dcgm: filter matched no GPU"]


def test_redact_url():
    assert redact_url("http://10.1.2.3:8000/metrics") == "<host redacted>:8000/metrics"
    assert redact_url("https://vllm.example/metrics") == "<host redacted>/metrics"


# ── Scheme gate ─────────────────────────────────────────────────────────────

def test_fetch_refuses_a_non_http_scheme(tmp_path):
    """urlopen would read ``file:///…``; a configured URL is gated to http(s)."""
    secret = tmp_path / "secret.txt"
    secret.write_text("m 1\n")
    with pytest.raises(ScrapeError, match="scheme 'file'"):
        fetch(secret.as_uri())
    assert require_http_url("https://vllm.example/metrics") == "https://vllm.example/metrics"
    assert require_http_url("HTTP://vllm.example/metrics") == "HTTP://vllm.example/metrics"
