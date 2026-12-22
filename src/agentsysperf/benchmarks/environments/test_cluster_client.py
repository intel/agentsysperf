#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The driver reaches Kubernetes through the client, not a `kubectl` binary.

Three reads used to shell out to `kubectl`: the node's container runtime, the
router's clusterIP, and a task pod's node/creationTimestamp/runtimeClassName. A
driver *pod* has no kubeconfig and need not carry a `kubectl` binary, so that was
the blocker for running the driver in-cluster at all.

The property these tests protect is that **one code path serves both deployments**.
`K8sHelper` tries `load_incluster_config()` and falls back to `load_kube_config()`,
so a pod uses its mounted ServiceAccount and a bare-metal driver uses the
operator's kubeconfig. That matters beyond convenience: bare-metal multinode
measurement is an ongoing use case, not a legacy path, so the move to the client
must not trade one deployment for the other.

Verified out-of-band against the real cluster as the driver ServiceAccount with
deploy/driver/rbac.yaml applied: all three reads succeed, and `get secrets` is
denied 403 (the router token arrives as $SANDBOX_ROUTER_TOKEN from a mounted
Secret, so the driver never needs the Secret API).
"""

from __future__ import annotations

import pytest

from agentsysperf.benchmarks.environments import sandbox as sandbox_mod


@pytest.fixture(autouse=True)
def _reset_client_cache(monkeypatch):
    """`_core_v1` memoizes; each test must start from cold."""
    monkeypatch.setattr(sandbox_mod, "_CORE_V1", None)
    monkeypatch.setattr(sandbox_mod, "_NODE_RUNTIME_CACHE", {})


class _FakeApi:
    """Only the three shapes the code reads."""

    def __init__(self, *, runtime="containerd://1.7.24", cluster_ip="10.0.0.1"):
        self._runtime = runtime
        self._cluster_ip = cluster_ip
        self.calls: list[str] = []

    def read_node(self, name):
        self.calls.append(f"read_node:{name}")
        return type("N", (), {"status": type("S", (), {
            "node_info": type("I", (), {"container_runtime_version": self._runtime})()
        })()})()

    def read_namespaced_service(self, name, ns):
        self.calls.append(f"read_svc:{ns}/{name}")
        return type("S", (), {"spec": type("Sp", (), {"cluster_ip": self._cluster_ip})()})()


def test_node_runtime_is_read_through_the_client(monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: api)
    assert sandbox_mod._node_runtime("worker1") == ("containerd", "1.7.24")
    assert api.calls == ["read_node:worker1"]


def test_node_runtime_is_cached_not_re_read(monkeypatch):
    """It is called on a measured path; a second round trip would land in a number."""
    api = _FakeApi()
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: api)
    sandbox_mod._node_runtime("worker1")
    sandbox_mod._node_runtime("worker1")
    assert api.calls == ["read_node:worker1"], "second call must hit the cache"


def test_router_url_is_discovered_not_assumed(monkeypatch):
    """The clusterIP baked into the source is stale; discovery is the only truth."""
    api = _FakeApi(cluster_ip="192.0.2.17")
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: api)
    assert sandbox_mod._discover_router_url() == "http://192.0.2.17:8080"


def test_no_cluster_degrades_instead_of_crashing(monkeypatch):
    """A clusterless host must still import and run the non-cluster paths.

    `_node_runtime` returning `(None, None)` is deliberate: a guessed runtime would
    silently label every provisioning number "runc", which is the axis the number
    exists to compare.
    """
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: None)
    assert sandbox_mod._node_runtime("worker1") == (None, None)


def test_no_cluster_makes_the_router_refuse_with_a_route_out(monkeypatch):
    """Raising is right here — there is no safe guess for a router address.

    A wrong one costs a whole run before it says so (connections to a dead address
    time out, which reads as "the cluster is down"), so the error must name both
    escape hatches.
    """
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: None)
    with pytest.raises(ValueError) as excinfo:
        sandbox_mod._discover_router_url()
    msg = str(excinfo.value)
    assert "router_url=" in msg and "SANDBOX_ROUTER_TOKEN" not in msg
    assert "$SANDBOX_ROUTER_URL" in msg


def test_an_api_error_on_the_router_read_names_rbac(monkeypatch):
    """In a pod the overwhelmingly likely cause is a missing Role rule; say so."""
    class _Boom:
        def read_namespaced_service(self, name, ns):
            raise RuntimeError("forbidden")

    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: _Boom())
    with pytest.raises(ValueError, match="RBAC"):
        sandbox_mod._discover_router_url()


def test_client_construction_failure_is_cached(monkeypatch):
    """A clusterless host pays one failed attempt, not one per call."""
    attempts = []

    def _boom():
        attempts.append(1)
        raise RuntimeError("no config")

    # Patch the SDK helper, not `_core_v1` — this exercises the real function,
    # which imports K8sHelper lazily inside its body. That import is also why this
    # one test needs the SDK present while the rest of the module runs on a
    # clusterless host against `_FakeApi`, so the skip is per-test, not module-wide.
    helper_mod = pytest.importorskip("k8s_agent_sandbox.k8s_helper")
    monkeypatch.setattr(helper_mod, "K8sHelper", _boom)

    assert sandbox_mod._core_v1() is None
    assert sandbox_mod._core_v1() is None
    assert len(attempts) == 1, "the failure must be memoized, not retried per call"


def test_the_module_no_longer_shells_out():
    """The regression guard: no `kubectl` argv anywhere in the module source.

    A reintroduced shellout would work on the bare-metal driver and fail only once
    deployed in a pod — the slowest possible place to find out.
    """
    import inspect

    source = inspect.getsource(sandbox_mod)
    assert '"kubectl"' not in source
    assert "'kubectl'" not in source
