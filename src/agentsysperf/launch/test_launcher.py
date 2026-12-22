#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The refusal paths, because they are the security boundary.

This launcher is reachable from a dashboard served at an internal URL with **no
authentication**. So the tests that matter are not "a run starts" — they are the ones that
prove what *cannot* happen: no argv built from an unknown key, no launch while the sentinel
is absent, no credential inherited into the child, no signal sent to a process that is not
the run.

`spawn()` is never exercised end-to-end here. It starts a detached benchmark on a real
cluster; a unit test must not. Everything up to the `Popen` is reachable through the
refusal paths, and the happy path is verified by actually running it on a cluster.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from agentsysperf.launch import launcher as L
from agentsysperf.launch.presets import LAUNCH_PRESETS, placement_args


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Point the launcher at a throwaway AGENTSYSPERF_HOME."""
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path))
    return tmp_path


def _enable(home: Path) -> None:
    (home / L.SENTINEL_NAME).touch()


# ── The gate ────────────────────────────────────────────────────────────────

def test_launching_is_off_unless_the_sentinel_file_exists(home):
    """Default-off, and off means refused rather than silently ignored."""
    assert L.launching_enabled() is False
    got = L.spawn("smoke")
    assert isinstance(got, L.Rejection)
    assert "disabled" in got.reason
    # The refusal names the exact command to enable it — an operator must not have to
    # read the source to run a demo.
    assert str(home / L.SENTINEL_NAME) in got.reason


def test_the_gate_is_read_per_call_not_cached_at_import(home):
    """Streamlit does not reload agentsysperf modules, so a cached gate would need a
    server restart to flip — i.e. be unusable exactly when it is needed."""
    assert L.launching_enabled() is False
    _enable(home)
    assert L.launching_enabled() is True
    (home / L.SENTINEL_NAME).unlink()
    assert L.launching_enabled() is False


def test_a_deployment_pin_overrides_the_sentinel(home, monkeypatch):
    """The dashboard chart's default. Its hostPath store is the node's own
    ~/.agentsysperf, so the sentinel there is the host operator's switch and must not
    arm the ingress-exposed pod."""
    _enable(home)
    monkeypatch.setenv(L.LAUNCH_PIN_ENV, "off")
    assert L.launching_enabled() is False
    got = L.spawn("smoke")
    assert isinstance(got, L.Rejection)
    assert "disabled for this deployment" in got.reason


# ── Nothing the caller sends reaches a command line ─────────────────────────

@pytest.mark.parametrize("key", [
    "nope",
    "smoke; rm -rf /",
    "smoke && curl evil",
    "$(whoami)",
    "../../etc/passwd",
    "",
])
def test_an_unknown_or_hostile_preset_key_is_refused_before_any_argv_exists(key, home):
    """The dict lookup is the whole check: a key that is not a known preset produces no
    argv at all, so there is nothing for a metacharacter to be interpreted by."""
    _enable(home)
    got = L.spawn(key)
    assert isinstance(got, L.Rejection)
    assert "unknown preset" in got.reason
    assert not (home / "launches").exists(), "a refused launch must leave no directory"


def test_the_preset_table_is_the_only_source_of_argv():
    """No preset accepts an interpolation point. Checked structurally rather than by
    reading: argv is a tuple of literals, and the two injected flags are barred."""
    for key, preset in LAUNCH_PRESETS.items():
        assert isinstance(preset.argv, tuple), key
        for token in preset.argv:
            assert isinstance(token, str)
            assert not any(c in token for c in ";|&$`\n><"), f"{key}: {token!r}"
        assert "--run-id" not in preset.argv
        assert "--output" not in preset.argv
        # The node is a cluster fact the contract supplies at spawn time, not a literal.
        assert "--sandbox-node" not in preset.argv


def test_the_sandbox_node_comes_from_the_contract_or_not_at_all():
    """No cluster contract, no pin; a contract pins the first sandbox node; a malformed
    contract pins nothing rather than something it guessed."""
    assert placement_args({}) == ()
    assert placement_args({"AGENTSYSPERF_SANDBOX_NODES": '["node2", "node3"]'}) == ("--sandbox-node", "node2")
    assert placement_args({"AGENTSYSPERF_SANDBOX_NODES": "[]"}) == ()
    assert placement_args({"AGENTSYSPERF_SANDBOX_NODES": "not json"}) == ()
    assert placement_args({"AGENTSYSPERF_SANDBOX_NODES": '[""]'}) == ()


# ── Credentials must not reach the child ────────────────────────────────────

def test_the_child_environment_never_inherits_a_credential(monkeypatch, tmp_path):
    """Measured, not hypothetical: the real dashboard process holds
    AWS_BEARER_TOKEN_BEDROCK and other vendor session tokens. `env=os.environ` would hand
    a live Bedrock credential to a process any anonymous visitor can start."""
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "SOME_VENDOR_SESSION_TOKEN",
                 "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY",
                 "GITHUB_TOKEN"):
        monkeypatch.setenv(name, "SECRET-VALUE-MUST-NOT-PROPAGATE")

    env = L._child_env(tmp_path)

    assert "SECRET-VALUE-MUST-NOT-PROPAGATE" not in "".join(env.values())
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "SOME_VENDOR_SESSION_TOKEN",
                 "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY",
                 "GITHUB_TOKEN"):
        assert name not in env


def test_an_unknown_future_secret_is_excluded_by_default(monkeypatch, tmp_path):
    """The allowlist's whole point: a secret nobody has thought of yet must not leak
    while waiting for someone to add it to a denylist."""
    monkeypatch.setenv("SOME_BRAND_NEW_VENDOR_TOKEN", "leak-me")
    assert "SOME_BRAND_NEW_VENDOR_TOKEN" not in L._child_env(tmp_path)


def test_the_imds_rule_is_set_literally_not_inherited(monkeypatch, tmp_path):
    """Hard project rule: exactly "true"; botocore ignores 1/yes. The dashboard's own
    environment does not carry it, so inheriting would silently violate the rule."""
    monkeypatch.delenv("AWS_EC2_METADATA_DISABLED", raising=False)
    assert L._child_env(tmp_path)["AWS_EC2_METADATA_DISABLED"] == "true"

    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "1")   # a wrong inherited value
    assert L._child_env(tmp_path)["AWS_EC2_METADATA_DISABLED"] == "true"


def test_the_child_uses_litellms_packaged_cost_map(monkeypatch, tmp_path):
    """The allowlist drops whatever the dashboard's own environment says, so the child
    would fetch litellm's model-cost map from GitHub as it starts unless this is set."""
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    assert L._child_env(tmp_path)["LITELLM_LOCAL_MODEL_COST_MAP"].lower() == "true"


# ── Single flight, and not stealing someone else's experiment ───────────────

def test_a_held_launch_lock_refuses_rather_than_queues(home, monkeypatch):
    _enable(home)
    monkeypatch.setattr(L, "_lock_held_by_other",
                        lambda path: 4242 if path == L.LAUNCH_LOCK else None)
    got = L.spawn("smoke")
    assert isinstance(got, L.Rejection)
    assert "already running" in got.reason and "4242" in got.reason


def test_a_density_experiment_in_flight_blocks_the_button(home, monkeypatch):
    """The most valuable guard in the design: a browser click during a density sweep adds
    load to a node under measurement and silently contaminates that run's curve."""
    _enable(home)
    monkeypatch.setattr(L, "_lock_held_by_other",
                        lambda path: 777 if path == L.DENSITY_LOCK else None)
    got = L.spawn("scored")
    assert isinstance(got, L.Rejection)
    assert "density" in got.reason and "contaminate" in got.reason


def test_the_lock_probe_never_blocks_and_never_keeps_the_lock(tmp_path):
    """It is called from a page render, so it must be non-blocking; and it must not hold
    what it probed, or the first render would lock everyone else out."""
    path = str(tmp_path / "probe.lock")
    assert L._lock_held_by_other(path) is None
    assert L._lock_held_by_other(path) is None      # still free after probing

    holder = subprocess.Popen(["flock", path, "-c", "sleep 30"])
    try:
        import time
        for _ in range(50):
            if L._lock_held_by_other(path) is not None:
                break
            time.sleep(0.1)
        assert L._lock_held_by_other(path) is not None
    finally:
        holder.kill()
        holder.wait()


# ── Liveness: trust the process table over the status file ──────────────────

def test_a_terminal_status_is_reported_as_written(home):
    assert L.derive_state({"state": "done", "pid": 999999}, "ui-smoke-20260918-120000") == "done"
    assert L.derive_state({"state": "rejected"}, "ui-smoke-20260918-120000") == "rejected"


def test_a_running_status_for_a_dead_process_becomes_vanished(home):
    """A wrapper killed with SIGKILL never writes a terminal status, so `running` in the
    file is not evidence that anything is running."""
    assert L.derive_state({"state": "running", "pid": 999999},
                          "ui-smoke-20260918-120000") == "vanished"


def test_pid_reuse_cannot_masquerade_as_a_live_run(home):
    """A bare /proc/<pid> existence check would report an unrelated process — after a
    reboot or heavy churn, somebody's shell — as this run still going."""
    assert L._pid_is_run(os.getpid(), "ui-smoke-20260918-120000") is False
    state = L.derive_state({"state": "running", "pid": os.getpid()},
                           "ui-smoke-20260918-120000")
    assert state == "vanished"


# ── Cancel must not signal the wrong thing ─────────────────────────────────

def test_cancel_refuses_a_run_id_it_did_not_mint(home):
    """os.killpg as this user could take out a colleague's session. The id shape is the
    first gate; the cmdline check below is the real one."""
    for bogus in ("../../1", "1", "systemd", "ui-x", "", "ui-smoke-2026-09-18"):
        assert "refusing" in L.cancel(bogus)


def test_cancel_refuses_when_the_process_is_not_identifiable_as_the_run(home):
    run_id = "ui-smoke-20260918-120000"
    d = home / "launches" / run_id
    d.mkdir(parents=True)
    # This process is alive but its cmdline does not contain the run id.
    (d / "status.json").write_text(json.dumps(
        {"state": "running", "pid": os.getpid(), "pgid": os.getpgid(0)}))
    msg = L.cancel(run_id)
    assert "no longer identifiable" in msg
    assert "refusing to signal" in msg


def test_cancel_with_no_recorded_pid_says_so(home):
    run_id = "ui-smoke-20260918-120000"
    d = home / "launches" / run_id
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": "queued"}))
    assert "nothing to cancel" in L.cancel(run_id)


# ── The log tail is bounded, because it renders into a public page ──────────

def test_the_log_tail_is_bounded_and_starts_on_a_line_boundary(home):
    run_id = "ui-smoke-20260918-120000"
    d = home / "launches" / run_id
    d.mkdir(parents=True)
    (d / "console.log").write_text("".join(f"line {i:06d}\n" for i in range(200_000)))

    out = L.tail_log(run_id, nbytes=4096)
    assert 0 < len(out.encode()) <= 4096
    assert out.startswith("line "), "a partial first line would render as garbage"
    assert out.endswith("\n")


def test_a_missing_log_is_empty_not_an_error(home):
    assert L.tail_log("ui-smoke-20260918-120000") == ""


# ── Identity and provenance ────────────────────────────────────────────────

def test_minted_ids_are_prefixed_so_demo_rows_are_identifiable(home):
    """These rows land in the same database as the reference runs, so a reader — and a
    cleanup — must be able to tell a demo click from a measurement campaign."""
    rid = L.mint_run_id("smoke", now=1789740000.0)
    assert rid.startswith("ui-smoke-")
    assert L._RUN_ID_RE.match(rid), rid


def test_minting_sanitises_the_key_into_the_id(home):
    assert L.mint_run_id("weird/key name", now=1789740000.0).startswith("ui-weirdkeyname-")


def test_status_of_an_unknown_run_is_empty_not_an_exception(home):
    assert L.read_status("ui-smoke-20260918-120000") == {}
    assert L.list_launches() == []


def test_the_census_reads_without_writing(home, monkeypatch):
    """The dashboard opens the store read-only everywhere; the census must not be the one
    thing that writes, and it must survive a missing database."""
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(home))
    census = L.store_census()
    assert census["counts"] == {} or set(census["counts"])
    assert census["run_ids"] == []
    assert not (home / "results.db").exists()
