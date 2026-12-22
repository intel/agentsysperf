#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Cluster config: precedence, and the failures it exists to prevent.

The bug this module was written for is the one asserted in
``test_no_router_url_default_survives``: a stale cluster IP baked in as a
default, which is indistinguishable from a working config until the connection
times out mid-run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf import cluster_config as cc

SAMPLE = Path("config/cluster.example.yaml")


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "cluster.yaml"
    p.write_text(body)
    return p


# ─── locating the file ──────────────────────────────────────────────────────

def test_unconfigured_is_not_an_error(tmp_path, monkeypatch):
    """No config means single-node/local, which is a supported way to run."""
    monkeypatch.delenv("AGENTSYSPERF_CLUSTER_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)  # no ./config/cluster.yaml here
    assert cc.load() == {}
    assert cc.resolve({}) == {}


def test_explicit_missing_path_raises(tmp_path):
    """Asking for a specific target and silently not getting it is the bug."""
    with pytest.raises(FileNotFoundError):
        cc.find_config(tmp_path / "nope.yaml")


def test_env_var_missing_path_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_CLUSTER_CONFIG", str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        cc.find_config()


def test_non_mapping_config_is_rejected(tmp_path):
    p = _write(tmp_path, "- just\n- a\n- list\n")
    with pytest.raises(ValueError):
        cc.load(p)


# ─── mapping to environment variables ───────────────────────────────────────

def test_resolve_maps_values_to_the_env_vars_the_probes_read(tmp_path):
    p = _write(tmp_path, """
sandbox:
  router_url: http://10.0.0.1:8080
  router_token: ""
  pod_node: worker-7
measurement:
  l3_host: worker-7
  perfspect_host: worker-7
""")
    out = cc.resolve(cc.load(p))
    assert out["SANDBOX_ROUTER_URL"] == "http://10.0.0.1:8080"
    assert out["AGENTSYSPERF_SANDBOX_NODE"] == "worker-7"
    assert out["AGENTSYSPERF_L3_HOST"] == "worker-7"
    assert out["AGENTSYSPERF_PERFSPECT_HOST"] == "worker-7"
    # Empty is omitted, not exported blank: a caller must be able to tell
    # "unconfigured" from "configured to nothing".
    assert "SANDBOX_ROUTER_TOKEN" not in out


def test_measurement_hosts_default_to_the_workload_node(tmp_path):
    """The node running the workload is the node worth measuring."""
    p = _write(tmp_path, """
nodes:
  workload: node2
sandbox:
  router_url: http://r:8080
""")
    out = cc.resolve(cc.load(p))
    assert out["AGENTSYSPERF_L3_HOST"] == "node2"
    assert out["AGENTSYSPERF_PERFSPECT_HOST"] == "node2"


def test_explicit_measurement_host_beats_the_workload_default(tmp_path):
    p = _write(tmp_path, """
nodes:
  workload: node2
measurement:
  l3_host: local
""")
    out = cc.resolve(cc.load(p))
    assert out["AGENTSYSPERF_L3_HOST"] == "local"
    assert out["AGENTSYSPERF_PERFSPECT_HOST"] == "node2"


def test_only_true_disable_flags_are_exported(tmp_path):
    """`false` must not become the string "False", which is truthy downstream."""
    p = _write(tmp_path, """
measurement:
  disable_emon: true
  disable_perfspect: false
""")
    out = cc.resolve(cc.load(p))
    assert out["AGENTSYSPERF_DISABLE_EMON"] == "1"
    assert "AGENTSYSPERF_DISABLE_PERFSPECT" not in out


# ─── precedence ─────────────────────────────────────────────────────────────

def test_an_exported_variable_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDBOX_ROUTER_URL", "http://override:9999")
    p = _write(tmp_path, "sandbox:\n  router_url: http://from-file:8080\n")
    applied = cc.apply(path=p)
    assert "SANDBOX_ROUTER_URL" not in applied
    import os

    assert os.environ["SANDBOX_ROUTER_URL"] == "http://override:9999"


def test_apply_sets_unset_variables(tmp_path, monkeypatch):
    # setenv first, so monkeypatch records the variable and its undo restores
    # "unset". A bare delenv of an unset variable records nothing, so the value
    # cc.apply() writes into os.environ would outlive this test: the L3 probe in
    # later tests would then aim at that host and skip test_run_integration's verdict.
    monkeypatch.setenv("AGENTSYSPERF_L3_HOST", "unused")
    monkeypatch.delenv("AGENTSYSPERF_L3_HOST")
    p = _write(tmp_path, "measurement:\n  l3_host: l3-host.example\n")
    applied = cc.apply(path=p)
    assert applied["AGENTSYSPERF_L3_HOST"] == "l3-host.example"
    import os

    assert os.environ["AGENTSYSPERF_L3_HOST"] == "l3-host.example"


# ─── auto discovery ─────────────────────────────────────────────────────────

def test_auto_calls_discovery_with_the_configured_object_names(tmp_path, monkeypatch):
    seen = {}

    def fake_discover(namespace, service, secret, port, secret_key):
        seen.update(namespace=namespace, service=service, secret=secret, port=port,
                    secret_key=secret_key)
        return "http://1.2.3.4:8080", "tok"

    monkeypatch.setattr(cc, "discover_router", fake_discover)
    p = _write(tmp_path, """
sandbox:
  router_url: auto
  router_token: auto
  namespace: my-ns
  router_service: my-svc
  router_secret: my-secret
  router_port: 9090
""")
    out = cc.resolve(cc.load(p))
    assert seen == {"namespace": "my-ns", "service": "my-svc",
                    "secret": "my-secret", "port": 9090, "secret_key": "ROUTER_AUTH_TOKEN"}
    assert out["SANDBOX_ROUTER_URL"] == "http://1.2.3.4:8080"
    assert out["SANDBOX_ROUTER_TOKEN"] == "tok"

    # A router that takes a ServiceAccount token: its Secret's key is `token`.
    p.write_text(p.read_text() + "  router_secret_key: token\n")
    cc.resolve(cc.load(p))
    assert seen["secret_key"] == "token"


def _fake_kubectl(monkeypatch, secret_data):
    """svc/sandbox-router-svc at 10.0.0.1, and one Secret with *secret_data* (plain text)."""
    import base64
    import json
    import subprocess

    def run(cmd, **kw):
        if cmd[1:3] == ["get", "svc"]:
            out = "10.0.0.1"
        elif cmd[1:3] == ["get", "secret"]:
            out = json.dumps({"data": {k: base64.b64encode(v.encode()).decode()
                                       for k, v in secret_data.items()}})
        else:
            raise AssertionError(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(cc.subprocess, "run", run)


def test_discovery_reads_the_token_under_the_named_key(monkeypatch):
    _fake_kubectl(monkeypatch, {"ROUTER_AUTH_TOKEN": "hex-token", "token": "sa-token"})
    assert cc.discover_router() == ("http://10.0.0.1:8080", "hex-token")
    assert cc.discover_router(secret_key="token") == ("http://10.0.0.1:8080", "sa-token")


def test_a_secret_without_the_named_key_says_so(monkeypatch, caplog):
    """A mistyped key reads as an unauthenticated router, and the 401 comes much later;
    the log line names the key that was looked for."""
    _fake_kubectl(monkeypatch, {"ROUTER_AUTH_TOKEN": "hex-token"})
    with caplog.at_level("INFO", logger=cc.__name__):
        assert cc.discover_router(secret_key="tokn") == ("http://10.0.0.1:8080", "")
    assert "has no key tokn" in caplog.text


def test_unreachable_cluster_leaves_the_router_unset(tmp_path, monkeypatch):
    """A laptop with a dead kubeconfig must still be able to start a local run."""
    monkeypatch.setattr(cc, "discover_router", lambda **kw: ("", ""))
    p = _write(tmp_path, "sandbox:\n  router_url: auto\n  router_token: auto\n")
    out = cc.resolve(cc.load(p))
    assert "SANDBOX_ROUTER_URL" not in out


def test_discover_router_survives_no_kubectl(monkeypatch):
    def boom(*a, **kw):
        raise FileNotFoundError("kubectl")

    monkeypatch.setattr(cc.subprocess, "run", boom)
    assert cc.discover_router() == ("", "")


# ─── the regression that motivated the module ───────────────────────────────

def test_no_router_url_default_survives(monkeypatch):
    """An unset router must stay unset, not fall back to some cluster's IP.

    A cluster IP is only meaningful inside the cluster that issued it, so a
    baked-in default outlives its cluster and then points at nothing while
    looking configured.
    """
    monkeypatch.delenv("SANDBOX_ROUTER_URL", raising=False)
    from agentsysperf.benchmarks.environments.sandbox import SandboxEnvironmentConfig

    assert SandboxEnvironmentConfig().router_url == ""


def test_start_without_a_router_says_how_to_set_one(monkeypatch):
    import asyncio

    from agentsysperf.benchmarks.environments import sandbox as sandbox_mod
    from agentsysperf.benchmarks.environments.sandbox import (
        SandboxEnvironmentConfig,
        SandboxPodEnvironment,
    )

    # Discovery is tried first now; with no cluster it fails, and the error must
    # still say how to set the router by hand.
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: None)
    env = SandboxPodEnvironment(SandboxEnvironmentConfig(router_url=""))
    with pytest.raises(RuntimeError, match="no sandbox router URL"):
        asyncio.run(env.start())


# ─── the shipped sample ─────────────────────────────────────────────────────

@pytest.mark.skipif(not SAMPLE.is_file(), reason="run from the repo root")
def test_the_sample_config_parses_and_only_names_known_keys():
    """A sample that does not load, or documents a key nothing reads, is worse
    than none: it invites edits that silently do nothing."""
    cfg = cc.load(SAMPLE)
    assert cfg, "sample config parsed empty"
    for dotted in cc.ENV_MAP:
        section, key = dotted.split(".", 1)
        assert key in cfg.get(section, {}), f"{dotted} missing from the sample"


@pytest.mark.skipif(not SAMPLE.is_file(), reason="run from the repo root")
def test_the_sample_ships_no_literal_token():
    cfg = cc.load(SAMPLE)
    assert cc.get(cfg, "sandbox.router_token") == cc.AUTO


# ─── the contract version ───────────────────────────────────────────────────

@pytest.mark.parametrize("declared", [None, "", "1", 1, "1.4", 1.0])
def test_contract_version_1_and_its_absence_are_read(declared):
    assert cc.check_contract_version(declared, "here") == 1


@pytest.mark.parametrize("declared", ["2", 2, "2.0", "0"])
def test_another_contract_major_is_refused_naming_both_versions(declared):
    """Keys renamed or redefined under a new major would be read under their old
    meaning: pods placed, or Secrets picked, wrongly and without an error."""
    with pytest.raises(cc.ContractVersionError) as raised:
        cc.check_contract_version(declared, "ConfigMap ns/asp-cluster-env")
    message = str(raised.value)
    assert f"declares contract version {declared}" in message
    assert "reads contract version 1" in message and "ConfigMap ns/asp-cluster-env" in message


@pytest.mark.parametrize("declared", ["v1", "one", "1.x", "1.2.3"])
def test_a_contract_version_that_is_no_version_is_refused(declared):
    with pytest.raises(cc.ContractVersionError, match="is not a contract version"):
        cc.check_contract_version(declared, "here")


def test_the_cluster_file_is_refused_at_another_contract_major(tmp_path):
    p = _write(tmp_path, "AGENTSYSPERF_CONTRACT_VERSION: 2\nsandbox:\n  router_url: http://r:8080\n")
    with pytest.raises(cc.ContractVersionError, match="contract version 2"):
        cc.load(p)
    # A file from before the key, and one at 1, load as they did.
    assert cc.load(_write(tmp_path, "sandbox:\n  router_url: http://r:8080\n"))["sandbox"]
    assert cc.load(_write(tmp_path, "AGENTSYSPERF_CONTRACT_VERSION: 1\n"))


@pytest.mark.skipif(not SAMPLE.is_file(), reason="run from the repo root")
def test_the_sample_states_the_contract_version_this_release_reads():
    assert cc.load(SAMPLE)[cc.CONTRACT_VERSION_KEY] == cc.CONTRACT_VERSION
