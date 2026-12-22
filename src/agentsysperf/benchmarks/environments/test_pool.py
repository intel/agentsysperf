#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pool facts read through the Kubernetes API.

What these pin is not "the client was called" but the four judgements that were
getting made wrong before the extraction, each of which produced a plausible number
rather than an error:

* An unreadable fact is ``None``/``0``/``[]``, **except** where the caller uses the
  answer as a barrier — there it raises, because an empty list reads as "nothing to
  clean".
* A pool's pods are found by the pool's own **selector**, not by name prefix. Three
  of the four pools on this cluster share a prefix.
* The declared balloon width is only usable **because it is verified accepted**, so
  the acceptance status travels with the number.
* The width is **logical** CPUs, and says so, because the basis it replaced was
  physical cores.

The fixtures are the real shapes read off the cluster on 2026-09-18, not invented
ones — including the drained pool whose ``status`` has no ``readyReplicas`` key at
all, which is what made ``int(v or 0)`` matter.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentsysperf.benchmarks.environments import pool as pool_api


# ── Fixtures: the shapes this cluster actually returns ───────────────────────

#: Trimmed from `kubectl get balloonspolicy -n kube-system default -o json`.
POLICY = {
    "metadata": {"generation": 17},
    "spec": {"balloonTypes": [
        {"name": "router-balloon", "minCPUs": 64, "maxCPUs": 64, "maxBalloons": 1},
        {"name": "sandbox-balloon", "minCPUs": 288, "maxCPUs": 288, "maxBalloons": 1},
        {"name": "vllm-balloon", "minCPUs": 1, "maxCPUs": 1024},
        {"name": "reserved"},
    ]},
    "status": {"nodes": {
        "master1": {"generation": 17, "status": "Success", "errors": ""},
        "worker1": {"generation": 17, "status": "Success", "errors": ""},
        "worker2": {"generation": 17, "status": "Success", "errors": ""},
    }},
}

#: The four live warm pools. Two are drained and publish no `readyReplicas`.
WARM_POOLS = {
    "python-pool": {"metadata": {"name": "python-pool"},
                    "status": {"selector": "warm-pool-sandbox=ed572cc4"}},
    "python-pool-t2": {"metadata": {"name": "python-pool-t2"},
                       "status": {"selector": "warm-pool-sandbox=6e29404d"}},
    "python-pool-worker1": {"metadata": {"name": "python-pool-worker1"},
                            "status": {"readyReplicas": 104, "replicas": 104,
                                       "selector": "warm-pool-sandbox=886cdfc0"}},
    "python-pool-worker2": {"metadata": {"name": "python-pool-worker2"},
                            "status": {"readyReplicas": 104, "replicas": 104,
                                       "selector": "warm-pool-sandbox=8b6ce479"}},
}

#: Which node each selector's pods sit on, keyed as the fake CoreV1 will be queried.
PODS_BY_SELECTOR = {
    "warm-pool-sandbox=886cdfc0": [("python-pool-worker1-2lkxl", "worker1"),
                                   ("python-pool-worker1-9zzqp", "worker1")],
    "warm-pool-sandbox=8b6ce479": [("python-pool-worker2-abcde", "worker2")],
    "warm-pool-sandbox=ed572cc4": [],
}


class _ApiError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


class _FakeCore:
    def __init__(self):
        self.selectors_seen = []

    def list_namespaced_pod(self, namespace, label_selector=None):
        self.selectors_seen.append(label_selector)
        pods = PODS_BY_SELECTOR.get(label_selector, [])
        return SimpleNamespace(items=[
            SimpleNamespace(metadata=SimpleNamespace(name=n),
                            spec=SimpleNamespace(node_name=node))
            for n, node in pods
        ])


#: What agent-sandbox v0.5.0's discovery answers at v1beta1 (it serves v1alpha1 too).
#: v1.0.x answers the same at v1beta1 and nothing at v1alpha1.
SERVED_V1BETA1 = {
    ("agents.x-k8s.io", "v1beta1"): ["sandboxes", "sandboxes/status"],
    ("extensions.agents.x-k8s.io", "v1beta1"): [
        "sandboxclaims", "sandboxclaims/status", "sandboxtemplates",
        "sandboxwarmpools", "sandboxwarmpools/scale", "sandboxwarmpools/status"],
}


class _FakeCustom:
    """Serves the fixtures; records every call and deletes; raises for anything not stubbed."""

    def __init__(self, policy=POLICY, sandboxes=(), served=SERVED_V1BETA1):
        self.policy = policy
        self.sandboxes = list(sandboxes)
        self.deleted = []
        self.served = served
        self.calls = []

    def get_api_resources(self, *, group, version):
        if (group, version) not in self.served:
            raise _ApiError(404)
        return SimpleNamespace(resources=[SimpleNamespace(name=n)
                                          for n in self.served[(group, version)]])

    def _ask(self, group, version, plural):
        self.calls.append((group, version, plural))
        if plural != "balloonspolicies" and (group, version) not in self.served:
            raise _ApiError(404)   # what the apiserver answers for an unserved version

    def get_namespaced_custom_object(self, *, group, version, namespace, plural, name):
        self._ask(group, version, plural)
        if plural == "balloonspolicies":
            if self.policy is None:
                raise _ApiError(403)
            return self.policy
        if plural == "sandboxwarmpools":
            if name not in WARM_POOLS:
                raise _ApiError(404)
            return WARM_POOLS[name]
        raise AssertionError(f"unexpected get: {plural}")

    def list_namespaced_custom_object(self, *, group, version, namespace, plural,
                                      label_selector=None):
        self._ask(group, version, plural)
        if plural == "sandboxwarmpools":
            return {"items": list(WARM_POOLS.values())}
        if plural == "sandboxes":
            return {"items": [{"metadata": {"name": n}} for n in self.sandboxes]}
        if plural == "sandboxclaims":
            return {"items": []}
        raise AssertionError(f"unexpected list: {plural}")

    def delete_namespaced_custom_object(self, *, group, version, namespace, plural, name):
        self._ask(group, version, plural)
        if name not in self.sandboxes:
            raise _ApiError(404)
        self.sandboxes.remove(name)
        self.deleted.append(name)


@pytest.fixture
def apis(monkeypatch):
    """Install fakes for both clients and hand them back for assertions."""
    core, custom = _FakeCore(), _FakeCustom()
    monkeypatch.setattr(pool_api, "_apis", lambda: (core, custom))
    return core, custom


@pytest.fixture
def no_cluster(monkeypatch):
    monkeypatch.setattr(pool_api, "_apis", lambda: (None, None))


# ── Pool membership is asked, not pattern-matched ────────────────────────────

def test_pods_come_from_the_pools_own_selector_not_its_name(apis):
    """`python-pool-worker1` both contains and starts with `python-pool`, so name
    matching would attribute one pool's 104 pods to a pool that is drained to 0."""
    core, _ = apis
    names = pool_api.pool_pod_names("python-pool-worker1")

    assert names == ["python-pool-worker1-2lkxl", "python-pool-worker1-9zzqp"]
    assert core.selectors_seen == ["warm-pool-sandbox=886cdfc0"]


def test_a_pool_publishing_no_selector_yields_nothing_rather_than_all_pods(monkeypatch):
    """An empty label selector matches every pod in the namespace — 237 of them —
    which would read as one pool owning the whole cluster."""
    core = _FakeCore()
    custom = _FakeCustom()
    monkeypatch.setattr(pool_api, "_apis", lambda: (core, custom))
    monkeypatch.setitem(WARM_POOLS, "selectorless", {"status": {}})

    assert pool_api.pool_pod_names("selectorless") == []
    assert core.selectors_seen == []


def test_ready_is_zero_for_a_drained_pool_whose_status_omits_the_key(apis):
    """Both shared pools are drained and publish `status` with no `readyReplicas`."""
    assert pool_api.pool_ready("python-pool") == 0
    assert pool_api.pool_ready("python-pool-worker1") == 104


def test_ready_is_zero_for_a_pool_that_does_not_exist(apis):
    assert pool_api.pool_ready("no-such-pool") == 0


def test_all_four_live_pools_are_discoverable(apis):
    """Discovery exists so the caller can refuse an ambiguous choice; it has to see
    every candidate to know the choice is ambiguous."""
    assert sorted(pool_api.list_warm_pools()) == [
        "python-pool", "python-pool-t2", "python-pool-worker1", "python-pool-worker2",
    ]


def test_nodes_are_read_from_placement_and_deduplicated(apis):
    """Placement is an observation here: nothing in this harness pins pool pods."""
    assert pool_api.pool_nodes("python-pool-worker1") == ["worker1"]
    assert pool_api.pool_nodes("python-pool-worker2") == ["worker2"]
    assert pool_api.pool_nodes("python-pool") == []


# ── The balloon width, and what makes it usable ──────────────────────────────

def test_the_declared_width_is_the_sandbox_balloons_not_the_first_ones(apis):
    """`router-balloon` is 64 and comes first in the list; picking by position would
    gate sandbox runs against the router's cpuset."""
    cpus, basis = pool_api.balloon_capacity_cpus()

    assert cpus == 288
    assert basis["balloon"] == "sandbox-balloon"
    assert basis["logical_cpus_per_node"] == 288


def test_the_unit_is_recorded_because_it_is_not_the_density_basis(apis):
    """Density's basis is physical cores (144 here). Nothing converts between them,
    so a stored row that omits the unit cannot be compared to a density figure."""
    _, basis = pool_api.balloon_capacity_cpus()

    assert basis["unit"] == "logical_cpus"
    assert basis["basis"] == "declared_balloon_policy"


def test_acceptance_travels_with_the_number(apis):
    """`kubectl apply` reports success for a policy no node can implement, so the
    declared width is only trustworthy alongside the nodes' own verdicts."""
    _, basis = pool_api.balloon_capacity_cpus()

    assert basis["all_nodes_accepted"] is True
    assert basis["generations"] == [17]
    assert set(basis["node_status"]) == {"master1", "worker1", "worker2"}


def test_a_node_that_rejected_the_policy_is_visible(apis, monkeypatch):
    """Still returns the number — the caller decides — but never silently."""
    _, custom = apis
    broken = {**POLICY, "status": {"nodes": {
        "worker1": {"generation": 17, "status": "Success"},
        "worker2": {"generation": 16, "status": "Error", "errors": "no such cpus"},
    }}}
    custom.policy = broken

    cpus, basis = pool_api.balloon_capacity_cpus()
    assert cpus == 288
    assert basis["all_nodes_accepted"] is False
    assert basis["generations"] == [16, 17]


def test_an_elastic_balloon_refuses_to_report_a_width(apis):
    """`vllm-balloon` is 1..1024. A declared width means nothing when the balloon
    resizes, so it would be a guess wearing a fact's clothing."""
    _, custom = apis
    custom.policy = {"metadata": {}, "spec": {"balloonTypes": [
        {"name": "sandbox-balloon", "minCPUs": 1, "maxCPUs": 1024},
    ]}, "status": {}}

    cpus, basis = pool_api.balloon_capacity_cpus()
    assert cpus is None
    assert basis["basis"] == "elastic_balloon"
    assert (basis["min_cpus"], basis["max_cpus"]) == (1, 1024)


def test_a_missing_sandbox_balloon_is_unavailable_not_zero(apis):
    _, custom = apis
    custom.policy = {"metadata": {}, "spec": {"balloonTypes": [
        {"name": "router-balloon", "minCPUs": 64, "maxCPUs": 64},
    ]}}

    cpus, basis = pool_api.balloon_capacity_cpus()
    assert cpus is None
    assert "sandbox-balloon" in basis["reason"]


def test_an_unreadable_policy_names_why(apis):
    """The likeliest cause is RBAC on kube-system, which is worth reading in the
    recorded basis rather than rediscovering."""
    _, custom = apis
    custom.policy = None

    cpus, basis = pool_api.balloon_capacity_cpus()
    assert cpus is None
    assert basis["basis"] == "unavailable"
    assert "403" in basis["reason"]


# ── Cleanup is a barrier, so it fails loudly ─────────────────────────────────

def test_sandboxes_are_filtered_by_prefix(apis):
    _, custom = apis
    custom.sandboxes = ["run-a-s0", "run-a-s1", "run-b-s0", "python-pool-worker1-2lkxl"]

    assert pool_api.list_sandboxes("run-a") == ["run-a-s0", "run-a-s1"]


def test_listing_sandboxes_raises_when_it_cannot_run(no_cluster):
    """An empty list would read as "nothing to clean", which is the one wrong answer
    a cleanup barrier can give."""
    with pytest.raises(RuntimeError, match="no Kubernetes client"):
        pool_api.list_sandboxes("run-a")


def test_deleting_an_already_absent_sandbox_counts_as_gone(apis):
    """Cleanup runs between slots and may re-run after a partial teardown; a 404
    means the desired state was reached, not that the delete failed."""
    _, custom = apis
    custom.sandboxes = ["run-a-s0"]

    assert pool_api.delete_sandbox("run-a-s0") is True
    assert pool_api.delete_sandbox("run-a-s0") is True
    assert custom.deleted == ["run-a-s0"]


# ── No cluster is a skipped gate, not a crash ────────────────────────────────

def test_every_non_barrier_read_degrades_quietly_without_a_cluster(no_cluster):
    """These run on hosts with no kubeconfig — `default_backend()` is constructed
    before anything knows whether a cluster is in play."""
    assert pool_api.list_warm_pools() == []
    assert pool_api.pool_ready("python-pool-worker1") == 0
    assert pool_api.pool_pod_names("python-pool-worker1") == []
    assert pool_api.pool_nodes("python-pool-worker1") == []
    assert pool_api.balloon_capacity_cpus()[0] is None
    assert pool_api.delete_sandbox("run-a-s0") is False


# ── The API version: v1beta1 for agent-sandbox, NRI's own for the policy ──────

def _every_read_and_delete():
    pool_api.list_warm_pools()
    pool_api.pool_ready("python-pool-worker1")
    pool_api.balloon_capacity_cpus()
    pool_api.list_sandboxes("run-a", label_selector="x=y")
    pool_api.list_claims("x=y")
    pool_api.delete_sandbox("run-a-s0")
    pool_api.delete_claim("run-a-s0")


def test_agent_sandbox_crs_are_asked_for_at_v1beta1_and_the_nri_policy_at_its_own(apis):
    """agent-sandbox v1.0.x serves only v1beta1, and v0.5.x serves it too (as its
    storage version), so v1beta1 is the one version both answer. The BalloonsPolicy
    is the NRI plugin's API, whose version has nothing to do with agent-sandbox's."""
    _, custom = apis
    _every_read_and_delete()

    versions = {(g, p): v for g, v, p in custom.calls}
    assert versions == {
        ("extensions.agents.x-k8s.io", "sandboxwarmpools"): "v1beta1",
        ("extensions.agents.x-k8s.io", "sandboxclaims"): "v1beta1",
        ("agents.x-k8s.io", "sandboxes"): "v1beta1",
        ("config.nri", "balloonspolicies"): "v1alpha1",
    }


def test_the_in_flight_count_asks_for_sandboxes_at_v1beta1(monkeypatch):
    """The dashboard's "Sandboxes now" reads the same CRs, by the same constant."""
    from kubernetes import client

    from agentsysperf.benchmarks.environments.sandbox import RUN_ID_LABEL
    from agentsysperf.launch import k8s_jobs

    seen = []

    class _Custom:
        def __init__(self, api_client):
            pass

        def list_namespaced_custom_object(self, group, version, namespace, plural, **kw):
            seen.append((group, version, plural))
            return {"items": [{"metadata": {"labels": {RUN_ID_LABEL: "lad-n1-s0"}}}]}

    monkeypatch.setattr(client, "CustomObjectsApi", _Custom)
    assert k8s_jobs.sandboxes_in_flight("lad", core=SimpleNamespace(api_client=None)) == 1
    assert seen == [("agents.x-k8s.io", "v1beta1", "sandboxes")]


@pytest.fixture
def unserved(monkeypatch):
    """An agent-sandbox older than v0.5.0: it serves v1alpha1 only, so every v1beta1
    call is a 404 and v1beta1 discovery is one too."""
    core, custom = _FakeCore(), _FakeCustom(sandboxes=["run-a-s0"], served={})
    monkeypatch.setattr(pool_api, "_apis", lambda: (core, custom))
    return custom


@pytest.mark.parametrize("call", [
    lambda: pool_api.list_warm_pools(),
    lambda: pool_api.pool_ready("python-pool-worker1"),
    lambda: pool_api.pool_pod_names("python-pool-worker1"),
    lambda: pool_api.list_sandboxes("run-a"),
    lambda: pool_api.list_claims("x=y"),
], ids=["list_warm_pools", "pool_ready", "pool_pod_names", "list_sandboxes", "list_claims"])
def test_an_unserved_api_version_is_named_not_read_as_an_empty_pool(unserved, call):
    """Read as "no such pool", the 404 surfaced as "no warm pool has ready pods" or
    "0 ready pod(s)": true, and no help. The refusal says what is missing and what
    serves it. Still a RuntimeError, which is what the callers already refuse on."""
    with pytest.raises(pool_api.SandboxApiUnavailable) as raised:
        call()
    message = str(raised.value)
    assert "does not serve" in message and "/v1beta1" in message
    assert "v0.5.0 or later" in message
    assert isinstance(raised.value, RuntimeError)


@pytest.mark.parametrize("delete", [pool_api.delete_sandbox, pool_api.delete_claim])
def test_a_delete_against_an_unserved_api_is_not_counted_as_gone(unserved, delete):
    """A 404 means "already gone" only when it is about the object. About the API, a
    True here would report a cleanup that deleted nothing."""
    with pytest.raises(pool_api.SandboxApiUnavailable, match="does not serve"):
        delete("run-a-s0")
    assert unserved.deleted == []


def test_a_served_version_without_the_resource_says_which_resource(monkeypatch):
    """The core manifest installed without the extensions one, say: the group answers,
    but has no warm pools in it."""
    served = {("extensions.agents.x-k8s.io", "v1beta1"): ["sandboxtemplates"]}
    custom = _FakeCustom(served=served)
    custom._ask = lambda *a: (_ for _ in ()).throw(_ApiError(404))
    monkeypatch.setattr(pool_api, "_apis", lambda: (_FakeCore(), custom))

    with pytest.raises(pool_api.SandboxApiUnavailable,
                       match="serves extensions.agents.x-k8s.io/v1beta1 but no sandboxwarmpools"):
        pool_api.list_warm_pools()


def test_a_404_for_one_object_on_a_served_api_is_still_that_object(apis):
    """Discovery says the API is there, so the 404 is the pool's or the Sandbox's own:
    no such pool reads 0, an absent Sandbox is gone. Unchanged from before."""
    assert pool_api.pool_ready("no-such-pool") == 0
    assert pool_api.delete_sandbox("never-existed") is True


def test_when_discovery_itself_fails_a_404_keeps_its_old_meaning(monkeypatch):
    """Discovery denied or unreachable: nothing can be concluded about the API, so the
    reading is what it was before rather than a guess in either direction."""
    custom = _FakeCustom(served={})

    def denied(**_kw):
        raise _ApiError(403)

    custom.get_api_resources = denied
    monkeypatch.setattr(pool_api, "_apis", lambda: (_FakeCore(), custom))
    assert pool_api.list_warm_pools() == []
    assert pool_api.pool_ready("python-pool-worker1") == 0
# ── Whose NRI policy the sandboxes ran under ─────────────────────────────────
#
# On an Agent Toolkit cluster the toolkit's nri_cpu_balloons role owns the node.<name>
# policies: its `default` (a Helm release) has model balloons only, and its per-node
# policies put every pod without a balloon annotation in one reserved pool
# (reservedPoolNamespaces ["*", kube-system]). The shapes below are its templates'.

#: The toolkit's Helm-rendered `default`: annotation-selected model balloons, no sandbox one.
TOOLKIT_DEFAULT = {"metadata": {"name": "default"}, "spec": {
    "reservedResources": {"cpu": "16"},
    "reservedPoolNamespaces": ["*", "kube-system"],
    "balloonTypes": [{"name": "model-balloon-tp1", "minCPUs": 96, "maxCPUs": 96}],
}}


def _toolkit_node(node):
    """advanced-balloon-policy-node.yaml.j2, as the toolkit renders it for *node*."""
    return {"metadata": {"name": f"node.{node}", "labels": {
                "app.kubernetes.io/managed-by": "nri_cpu_balloons-role",
                "nri.intel.com/node": node, "nri.intel.com/max-tp": "2"}},
            "spec": {"reservedResources": {"cpu": "cpuset:192-383"},
                     "reservedPoolNamespaces": ["*", "kube-system"],
                     "balloonTypes": [{"name": "model-balloon-tp1", "minCPUs": 96,
                                       "maxCPUs": 96, "preferIsolCpus": False}]}}


def _profile_node(node):
    """deploy/cluster/profile.py's policy for a sandbox node, applied over the toolkit's:
    it can keep the toolkit's label, which was never in its own manifest."""
    doc = _toolkit_node(node)
    doc["spec"] = {"reservedResources": {"cpu": "96"}, "balloonTypes": [
        {"name": "sandbox-balloon", "minCPUs": 288, "maxCPUs": 288, "maxBalloons": 1,
         "matchExpressions": [{"key": "name", "operator": "In", "values": ["runtime"]}]},
        {"name": "reserved", "namespaces": ["*"]}]}
    return doc


class _PolicyCustom:
    """BalloonsPolicies by name; a missing one is a 404. Records what was read."""

    def __init__(self, policies):
        self.policies = policies
        self.read = []

    def get_namespaced_custom_object(self, *, group, version, namespace, plural, name):
        assert (group, version, namespace, plural) == (
            "config.nri", "v1alpha1", "kube-system", "balloonspolicies")
        self.read.append(name)
        if name not in self.policies:
            raise _ApiError(404)
        return self.policies[name]


@pytest.fixture
def policies(monkeypatch):
    """Install a BalloonsPolicy-only fake; the test fills in the policies."""
    monkeypatch.delenv("AGENTSYSPERF_NRI_OWNER", raising=False)
    custom = _PolicyCustom({})
    monkeypatch.setattr(pool_api, "_apis", lambda: (None, custom))
    return custom


def test_a_cluster_with_a_sandbox_balloon_reads_as_before_without_the_key(policies):
    """The classic cluster: the profile's sandbox balloon is the basis, and the node
    policies are not even read."""
    policies.policies = {"default": POLICY, "node.worker1": _profile_node("worker1")}
    assert pool_api.sandbox_cpu_basis(["worker1"]) == pool_api.balloon_capacity_cpus()
    assert set(policies.read) == {"default"}


def test_the_toolkits_node_policies_are_recorded_as_its_reserved_pool(policies):
    """No key, no sandbox balloon, and the sandbox node's policy is the toolkit's: the
    run ran in the toolkit's reserved pool, and says so instead of `unavailable`."""
    policies.policies = {"default": TOOLKIT_DEFAULT, "node.worker2": _toolkit_node("worker2")}
    cpus, basis = pool_api.sandbox_cpu_basis(["worker2"])
    assert cpus is None
    assert basis["basis"] == "toolkit_reserved_pool"
    assert (basis["nri_owner"], basis["nri_owner_source"]) == ("toolkit", "detected")
    assert basis["unit"] == "logical_cpus" and "reserved pool" in basis["reason"]
    assert basis["node_policies"] == {"worker2": {
        "policy_reserved_cpus": "cpuset:192-383", "reserved_pool_namespaces": ["*", "kube-system"]}}


def test_the_toolkit_pool_basis_does_not_pass_the_policy_set_off_as_the_pools_width(policies):
    """On a Toolkit Manager node the policy's reservedResources named 192 CPUs while the task
    pods shared 13 to 15, resized during the run. The basis keeps the policy's set under a
    name that says what it is, and points at where the width a task pod had is recorded."""
    policies.policies = {"default": TOOLKIT_DEFAULT, "node.worker2": _toolkit_node("worker2")}
    _, basis = pool_api.sandbox_cpu_basis(["worker2"])
    assert "reserved_cpu" not in basis["node_policies"]["worker2"]
    assert basis["live_cpus"] == "environment_provisions.payload.cpus_allowed_list, per provision"


def test_the_contract_key_decides_whatever_the_policies_say(policies, monkeypatch):
    """`toolkit` wins even over a sandbox balloon in `default`; `agentsysperf` turns the
    detection off, so a toolkit policy then reads `unavailable`, as before."""
    policies.policies = {"default": POLICY, "node.worker1": _profile_node("worker1")}
    monkeypatch.setenv("AGENTSYSPERF_NRI_OWNER", "Toolkit")
    cpus, basis = pool_api.sandbox_cpu_basis(["worker1"])
    assert cpus is None and basis["basis"] == "toolkit_reserved_pool"
    assert basis["nri_owner_source"] == "contract"
    assert "default" not in policies.read

    policies.policies = {"default": TOOLKIT_DEFAULT, "node.worker2": _toolkit_node("worker2")}
    monkeypatch.setenv("AGENTSYSPERF_NRI_OWNER", "agentsysperf")
    cpus, basis = pool_api.sandbox_cpu_basis(["worker2"])
    assert cpus is None and basis["basis"] == "unavailable"


def test_a_profile_policy_that_kept_the_toolkits_label_is_the_profiles(policies):
    """The label alone would misread a classic cluster whose profile was applied over the
    toolkit's policy; its container-name balloons say whose it is."""
    assert pool_api.is_toolkit_nri_policy(_toolkit_node("worker1"))
    assert not pool_api.is_toolkit_nri_policy(_profile_node("worker1"))
    unlabelled = _toolkit_node("worker1")
    unlabelled["metadata"]["labels"] = {}
    assert not pool_api.is_toolkit_nri_policy(unlabelled), "someone else's, not the toolkit's"
    assert not pool_api.is_toolkit_nri_policy(None)

    policies.policies = {"default": TOOLKIT_DEFAULT, "node.worker1": _profile_node("worker1")}
    assert pool_api.sandbox_cpu_basis(["worker1"])[1]["basis"] == "unavailable"


def test_detection_needs_the_toolkits_policy_on_every_sandbox_node(policies):
    policies.policies = {"default": TOOLKIT_DEFAULT, "node.worker1": _toolkit_node("worker1")}
    assert pool_api.sandbox_cpu_basis(["worker1", "worker2"])[1]["basis"] == "unavailable"
    assert pool_api.sandbox_cpu_basis([])[1]["basis"] == "unavailable"


def test_an_unknown_owner_is_refused_rather_than_read_as_unset(policies, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_NRI_OWNER", "tk")
    with pytest.raises(ValueError, match="AGENTSYSPERF_NRI_OWNER='tk'.*agentsysperf or toolkit"):
        pool_api.sandbox_cpu_basis(["worker1"])


def test_a_toolkit_basis_without_a_cluster_still_says_whose(no_cluster, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_NRI_OWNER", "toolkit")
    cpus, basis = pool_api.sandbox_cpu_basis(["worker1"])
    assert cpus is None and basis["basis"] == "toolkit_reserved_pool"
    assert basis["node_policies"] == {"worker1": None}
