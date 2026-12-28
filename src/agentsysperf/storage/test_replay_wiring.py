#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Replay-journal wiring in the run driver (no live LLM).

The full record->replay round-trip needs a real LLM (the one interactive,
key-gated smoke). These tests cover the WIRING: mode selection, fixture
validation gating, and the off-mode null context — all without launching the
proxy subprocess or calling an LLM.

Run: pytest src/agentsysperf/storage/test_replay_wiring.py -q
"""
from __future__ import annotations

import json

import pytest

from agentsysperf.run_driver import RunConfig, _maybe_proxy


def test_off_mode_is_null_context():
    cm = _maybe_proxy(RunConfig(benchmark="synthetic_cpu", replay_mode="off"))
    with cm as proxy:
        assert proxy is None  # no proxy, live/no-LLM path


def test_replay_validates_fixture_and_rejects_bad(tmp_path):
    # An empty/invalid fixture must fail loud BEFORE any run starts.
    bad = tmp_path / "bad.jsonl"
    bad.write_text("")  # zero trials
    with pytest.raises(ValueError, match="fixture failed validation"):
        _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="replay", fixture=bad))


def test_replay_missing_fixture_rejected(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="replay",
                              fixture=tmp_path / "nope.jsonl"))


def test_replay_accepts_valid_fixture(tmp_path):
    # A minimal valid fixture (one trial, one turn) passes validation and yields
    # a ReplayProxy manager (not started here — we don't enter the context).
    fix = tmp_path / "ok.jsonl"
    entry = {
        "trial_key": "abc123def4567890",
        "turn": 0,
        "latency_ms": 10,
        "wants_stream": False,
        "response": {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
        "recorded_at": 0,
        "observation": "task prompt",
        "observation_sha": "0" * 64,
        "command_wait": "agent",
    }
    fix.write_text(json.dumps(entry) + "\n")
    cm = _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="replay", fixture=fix))
    from agentsysperf.replay import ReplayProxy
    assert isinstance(cm, ReplayProxy)
    assert cm.mode == "replay" and cm.fixture == fix


def test_record_mode_builds_proxy_with_upstream(tmp_path):
    cm = _maybe_proxy(RunConfig(
        benchmark="terminal-bench", replay_mode="record",
        fixture=tmp_path / "out.jsonl",
        upstream="https://gw.example/v1"))
    from agentsysperf.replay import ReplayProxy
    assert isinstance(cm, ReplayProxy) and cm.mode == "record"
    assert cm.upstream == "https://gw.example/v1"
    # No port given: the proxy takes a free one at start, never a fixed 4001 that a
    # second run on the host would find answered by the first one's proxy.
    assert cm.port is None


def test_a_given_proxy_port_is_the_one_the_proxy_binds(tmp_path):
    cm = _maybe_proxy(RunConfig(
        benchmark="terminal-bench", replay_mode="record", fixture=tmp_path / "out.jsonl",
        upstream="https://gw.example/v1", proxy_port=4123))
    assert cm.port == 4123


def test_record_mode_requires_upstream(tmp_path, monkeypatch):
    # No --upstream, no $OPENAI_BASE_URL and no $OPENAI_API_BASE -> fail loud BEFORE any run.
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    with pytest.raises(ValueError, match="upstream"):
        _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="record",
                              fixture=tmp_path / "out.jsonl"))


def test_record_upstream_key_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "real-token-xyz")
    cm = _maybe_proxy(RunConfig(
        benchmark="terminal-bench", replay_mode="record",
        fixture=tmp_path / "out.jsonl", upstream="https://gw.example/v1"))
    assert cm.upstream_key == "real-token-xyz", "real upstream credential not threaded to proxy"


def test_replay_refuses_legacy_fixture_without_observations(tmp_path):
    fix = tmp_path / "legacy.jsonl"
    fix.write_text(json.dumps({
        "trial_key": "abc123def4567890", "turn": 0, "latency_ms": 1,
        "wants_stream": False, "recorded_at": 0,
        "response": {"choices": [{"message": {"role": "assistant", "content": "x"}}]},
    }) + "\n")
    with pytest.raises(ValueError, match="no observation fingerprint"):
        _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="replay", fixture=fix))
    cm = _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="replay",
                                fixture=fix, allow_unverified_fixture=True))
    assert cm.allow_unverified_fixture is True


def test_replay_refuses_command_wait_mismatch(tmp_path):
    fix = tmp_path / "fixed.jsonl"
    fix.write_text(json.dumps({
        "trial_key": "abc123def4567890", "turn": 0, "latency_ms": 1,
        "wants_stream": False, "recorded_at": 0, "observation": "p",
        "observation_sha": "0" * 64, "command_wait": "fixed",
        "response": {"choices": [{"message": {"role": "assistant", "content": "x"}}]},
    }) + "\n")
    with pytest.raises(ValueError, match="command_wait"):
        _maybe_proxy(RunConfig(benchmark="terminal-bench", replay_mode="replay", fixture=fix))


def test_divergence_report_marks_run_invalid():
    from agentsysperf.run_driver import _replay_invalid_reasons

    assert _replay_invalid_reasons({"diverged_trials": [], "unverified_trials": []}) == []
    reasons = _replay_invalid_reasons({
        "diverged_trials": ["t1"], "unverified_trials": [],
        "trials": {"t1": {"first_diverged_turn": 3, "min_similarity": 0.4}},
    })
    assert "turn 3" in reasons[0]
    assert _replay_invalid_reasons(None)
