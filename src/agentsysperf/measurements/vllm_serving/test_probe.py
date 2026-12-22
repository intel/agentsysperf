#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``VllmServingMeasurement`` against a local fixture server."""

from __future__ import annotations

import importlib
import json
import time
import tomllib
from pathlib import Path

import pytest

from agentsysperf.measurements.vllm_serving import VllmServingMeasurement
from agentsysperf.measurements.vllm_serving.conftest import bump, fixture_text
from agentsysperf.measurements.vllm_serving.probe import ENV_DCGM, ENV_VLLM, parse_endpoints
from agentsysperf.protocols import Measurement

GPU = fixture_text("vllm_gpu_synthetic.metrics.txt")
DCGM = fixture_text("dcgm_synthetic.metrics.txt")
# src/agentsysperf/measurements/vllm_serving -> the checkout root
REPO = Path(__file__).resolve().parents[4]

PAYLOAD_KEYS = {"schema", "endpoint", "window", "deltas", "derived", "histograms", "gauges",
                "integrity", "labels"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (ENV_VLLM, ENV_DCGM, "AGENTSYSPERF_DCGM_POD", "AGENTSYSPERF_DCGM_GPU",
              "AGENTSYSPERF_VLLM_SAMPLE_S", "AGENTSYSPERF_VLLM_TIMEOUT_S"):
        monkeypatch.delenv(k, raising=False)


def test_it_is_a_measurement_and_not_node_scoped():
    p = VllmServingMeasurement()
    assert isinstance(p, Measurement)
    assert (p.name, p.layer, p.node_scoped, p.pmu_exclusive) == (
        "vllm_serving", "vllm_serving", False, False)


def test_unconfigured_is_disabled_with_a_reason_and_emits_nothing(tmp_path):
    p = VllmServingMeasurement()
    p.start(run_id="r", output_dir=tmp_path)
    assert not p.enabled and ENV_VLLM in p.skip_reason
    p.observe_span(span_id="t", kind="terminal_bench", node_id="t")
    assert list(p.finalize_span("t")) == [] and list(p.stop()) == []
    assert p._sampler is None


def test_the_run_coverage_line_shows_the_reason():
    from agentsysperf.run_driver import _measurement_skip_reason
    p = VllmServingMeasurement()
    p.start(run_id="r")
    assert _measurement_skip_reason(p) == p.skip_reason != ""


def test_an_unreachable_endpoint_disables_rather_than_raises(tmp_path):
    p = VllmServingMeasurement(endpoints=[("x", "http://127.0.0.1:9/metrics")], timeout_s=0.5)
    p.start(run_id="r", output_dir=tmp_path)
    assert not p.enabled and p.skip_reason.startswith("baseline scrape failed")


def test_dcgm_without_a_filter_is_refused(monkeypatch):
    monkeypatch.setenv(ENV_VLLM, "a=http://127.0.0.1:9/metrics")
    monkeypatch.setenv(ENV_DCGM, "http://127.0.0.1:9/metrics")
    p = VllmServingMeasurement()
    p.start(run_id="r")
    assert not p.enabled and "unfiltered" in p.skip_reason


def test_a_malformed_env_is_a_reason_not_a_crash(monkeypatch):
    monkeypatch.setenv(ENV_VLLM, "no-equals-sign")
    p = VllmServingMeasurement()
    p.start(run_id="r")
    assert not p.enabled and "name=url" in p.skip_reason


def test_parse_endpoints():
    assert parse_endpoints("a=http://h:1/metrics, b=http://h:2/metrics") == [
        ("a", "http://h:1/metrics"), ("b", "http://h:2/metrics")]


def test_task_and_run_records(metrics_server, tmp_path, monkeypatch):
    srv = metrics_server
    srv.bodies = {"/metrics": GPU, "/dcgm": DCGM}
    monkeypatch.setenv(ENV_VLLM, f"primary={srv.url('/metrics')}")
    monkeypatch.setenv(ENV_DCGM, srv.url("/dcgm"))
    monkeypatch.setenv("AGENTSYSPERF_DCGM_GPU", "6,7")
    monkeypatch.setenv("AGENTSYSPERF_VLLM_SAMPLE_S", "0.05")
    p = VllmServingMeasurement()
    p.start(run_id="run-1", output_dir=tmp_path)
    assert p.enabled and p._sampler.alive

    p.observe_span(span_id="tb/task1", kind="terminal_bench", node_id="task1")
    p.observe_span(span_id="tb/task1/turn_0_llm", kind="inference", node_id="llm_call_0")
    srv.bodies["/metrics"] = bump(bump(GPU, "vllm:prompt_tokens_total", 2000),
                                  "vllm:prompt_tokens_cached_total", 1500)
    srv.bodies["/dcgm"] = bump(DCGM, "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", 7_000, label='gpu="6"')
    time.sleep(0.2)
    assert list(p.finalize_span("tb/task1/turn_0_llm")) == []    # nested: not bracketed
    (rec,) = p.finalize_span("tb/task1")
    assert rec.span_id == "tb/task1" and rec.layer == "vllm_serving"
    pl = rec.payload
    assert PAYLOAD_KEYS <= set(pl) and pl["schema"] == "vllm-serving-window/v1"
    assert pl["deltas"]["prompt_tokens"] == 2000
    assert pl["derived"]["hit_share_tokens"] == pytest.approx(0.75, abs=1e-12)
    assert pl["window"]["kind"] == "terminal_bench" and pl["window"]["span_id"] == "tb/task1"
    assert pl["integrity"]["concurrent_spans"] == 1
    assert pl["gauges"]["num_requests_running"]["n"] >= 2
    assert {g["gpu"]: g["energy_j"] for g in pl["dcgm"]["gpus"]} == {"6": 7.0, "7": 0.0}
    assert "127.0.0.1" not in json.dumps(pl)

    (run,) = p.stop()
    assert run.span_id == "run-1" and run.payload["window"]["span_id"] == "run"
    assert run.payload["deltas"]["prompt_tokens_cached"] == 1500
    assert p._sampler is not None and not p._sampler.alive          # thread stopped
    raw = tmp_path / "vllm_serving"
    assert sorted(x.name for x in raw.iterdir()) == [
        "dcgm.after.txt", "dcgm.before.txt", "primary.after.txt", "primary.before.txt"]
    assert srv.url("/metrics") in (raw / "primary.before.txt").read_text()   # full URL kept here
    assert set(srv.methods) == {"GET"}
    assert list(p.stop()) == []                                        # idempotent


def test_concurrent_spans_are_counted(metrics_server, tmp_path):
    srv = metrics_server
    srv.bodies = {"/metrics": GPU}
    p = VllmServingMeasurement(endpoints=[("p", srv.url("/metrics"))], sample_s=0)
    p.start(run_id="r", output_dir=tmp_path)
    p.observe_span(span_id="tb/a", kind="k", node_id="a")
    p.observe_span(span_id="tb/b", kind="k", node_id="b")
    (ra,) = p.finalize_span("tb/a")
    (rb,) = p.finalize_span("tb/b")
    assert ra.payload["integrity"]["concurrent_spans"] == 2
    assert rb.payload["integrity"]["concurrent_spans"] == 1
    p.stop()


def test_the_entry_point_resolves_from_pyproject():
    if not (REPO / "pyproject.toml").exists():
        pytest.skip("imported from an installed package, not a checkout")
    doc = tomllib.loads((REPO / "pyproject.toml").read_text())
    target = doc["project"]["entry-points"]["agentsysperf.measurements"]["vllm_serving"]
    mod, attr = target.split(":")
    assert getattr(importlib.import_module(mod), attr) is VllmServingMeasurement


def test_the_serving_profile_and_only_it_names_the_layer():
    from agentsysperf import profiles as P
    serving = P._BUILTIN["serving"]
    assert "vllm_serving" in serving.measurements and serving.llm == "live"
    assert "vllm_serving" not in P._BUILTIN[P.BASELINE].measurements
    assert "vllm_serving" not in P._BUILTIN["minimal"].measurements


def test_a_non_http_endpoint_disables_with_a_reason(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("m 1\n")
    p = VllmServingMeasurement(endpoints=[("x", secret.as_uri())])
    p.start(run_id="r", output_dir=tmp_path)
    assert not p.enabled and "scheme 'file'" in p.skip_reason
    assert list(p.stop()) == []
