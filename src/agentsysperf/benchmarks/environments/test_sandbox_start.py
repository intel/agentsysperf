#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What ``SandboxPodEnvironment.start()`` does before any pod exists.

Two properties, both found by the in-pod fidelity A/B on a lab cluster:

* **An unset router is discovered, through the Kubernetes client.** A driver pod
  has a ServiceAccount but no kubectl, so the kubectl-based ``auto`` came back
  empty in-cluster and every task failed on "no sandbox router URL" — while the
  client-based discovery that works there was never called.
* **The SDK import is its own sub-span.** It moved out of the provision timer and
  into admit's unattributed gap, which made provisioning read ~10x faster
  (279-386 ms -> 27-32 ms) for the same pods.

The SDK is stood in by an empty module so these run without it installed.
"""

from __future__ import annotations

import asyncio
import sys
import types
from contextlib import contextmanager

import pytest

from agentsysperf.benchmarks.environments import sandbox as sandbox_mod
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox", types.ModuleType("k8s_agent_sandbox"))
    monkeypatch.setattr(sandbox_mod, "_NODE_RUNTIME_CACHE", {"worker1": "containerd://1.7.24"})


def _pool_env(router_url: str, monkeypatch) -> SandboxPodEnvironment:
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(router_url=router_url, provision="pool"))
    env._pod_facts = {"node": "worker1", "created_at": None, "runtime_class": None}

    def claim() -> None:
        env._sandbox_id = "sbx-1"

    monkeypatch.setattr(env, "_start_pool", claim)
    return env


@pytest.mark.parametrize("unset", ["", "auto"])
def test_an_unset_router_is_discovered_through_the_client(unset, monkeypatch):
    monkeypatch.setattr(sandbox_mod, "_discover_router_url", lambda: "http://10.0.0.9:8080")
    env = _pool_env(unset, monkeypatch)

    asyncio.run(env.start())

    assert env.config.router_url == "http://10.0.0.9:8080"


def test_an_explicit_router_is_not_second_guessed(monkeypatch):
    def _forbidden():
        raise AssertionError("discovered despite an explicit router")

    monkeypatch.setattr(sandbox_mod, "_discover_router_url", _forbidden)
    env = _pool_env("http://router", monkeypatch)

    asyncio.run(env.start())

    assert env.config.router_url == "http://router"


def test_a_failed_discovery_says_why_and_how_to_set_one(monkeypatch):
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: None)
    env = _pool_env("", monkeypatch)

    with pytest.raises(RuntimeError, match="no sandbox router URL") as exc:
        asyncio.run(env.start())

    assert "no Kubernetes client" in str(exc.value)
    assert "SANDBOX_ROUTER_URL" in str(exc.value)


def test_the_sdk_import_is_its_own_step_before_provision(monkeypatch):
    steps: list[str] = []

    @contextmanager
    def sink(step: str):
        steps.append(step)
        yield

    env = _pool_env("http://router", monkeypatch)
    env.set_span_sink(sink)

    asyncio.run(env.start())

    assert steps[:2] == ["sdk_import", "provision"]


def test_a_pool_claim_carries_the_labels_cleanup_selects_on(monkeypatch):
    """A pool run leaks its SandboxClaim (the Sandbox belongs to the warm pool),
    and run-streams' cleanup finds leaks by label — so an unlabelled claim was
    invisible to the barrier."""
    seen: dict = {}

    class FakeClient:
        def __init__(self, connection_config):
            pass

        def create_sandbox(self, **kw):
            seen.update(kw)
            session = types.SimpleNamespace(headers={}, trust_env=True)
            return types.SimpleNamespace(
                sandbox_id="sbx-1", connector=types.SimpleNamespace(session=session))

    sdk = types.ModuleType("k8s_agent_sandbox")
    sdk.SandboxClient = FakeClient
    models = types.ModuleType("k8s_agent_sandbox.models")
    models.SandboxDirectConnectionConfig = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox", sdk)
    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox.models", models)

    env = SandboxPodEnvironment(SandboxEnvironmentConfig(
        router_url="http://router", provision="pool", warmpool="p",
        run_id="w0_n4_s0_fix-git", run_group="w0_n4"))
    env._start_pool()

    assert seen["labels"] == {
        "app.kubernetes.io/managed-by": "agentsysperf",
        sandbox_mod.RUN_ID_LABEL: "w0-n4-s0-fix-git",
        sandbox_mod.RUN_GROUP_LABEL: "w0-n4",
    }


def test_a_router_discovered_in_start_is_its_own_step(monkeypatch):
    """A caller that builds its own config still discovers in start(); timed, so
    it cannot read as admit's unattributed gap."""
    steps: list[str] = []

    @contextmanager
    def sink(step: str):
        steps.append(step)
        yield

    monkeypatch.setattr(sandbox_mod, "_discover_router_url", lambda: "http://10.0.0.9:8080")
    env = _pool_env("", monkeypatch)
    env.set_span_sink(sink)

    asyncio.run(env.start())

    assert steps[:3] == ["router_discovery", "sdk_import", "provision"]


def test_sandboxes_are_owned_by_the_driver_pod_only_in_its_namespace(monkeypatch):
    """A deleted driver Job skips every finally-sweep; an owner reference lets the
    garbage collector delete the Sandboxes instead. It must name the driver Pod,
    and only when that pod is in the Sandbox's namespace (owners cannot cross)."""
    from agentsysperf.benchmarks.environments.sandbox import _owner_references

    for var in ("AGENTSYSPERF_OWNER_POD_NAME", "AGENTSYSPERF_OWNER_POD_UID", "POD_NAMESPACE"):
        monkeypatch.delenv(var, raising=False)
    assert _owner_references("agent-sandbox-system") == []  # on a host: no owner

    monkeypatch.setenv("AGENTSYSPERF_OWNER_POD_NAME", "rs-n16-abcde")
    monkeypatch.setenv("AGENTSYSPERF_OWNER_POD_UID", "1234-uid")
    monkeypatch.setenv("POD_NAMESPACE", "agent-sandbox-system")
    assert _owner_references("agent-sandbox-system") == [
        {"apiVersion": "v1", "kind": "Pod", "name": "rs-n16-abcde", "uid": "1234-uid"}]
    assert _owner_references("other-namespace") == []
