#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What the image-mode task pod carries for the network it lands in.

Offline: ``_image_pod_template`` is pure, so the rendered pod is asserted directly.

Why this exists: on an Agent Toolkit cluster the NetworkPolicy ``eat-sandbox-pool-egress``
selects every Sandbox pod and lets it reach public addresses only, which blocks cluster
DNS and a proxy on a private address, and the toolkit enrols the sandbox namespace in an
Istio ambient mesh, whose DNS capture forwards from inside the pod and so is blocked too.
The pod's bootstrap then cannot pip-install the runtime's server and never answers. The
labels here are what keep it out of the mesh and what the driver chart's ``sandboxEgress``
allow policy selects.
"""

from __future__ import annotations

import pytest

from agentsysperf.benchmarks.environments import sandbox as sb


def _template(**overrides):
    cfg = sb.SandboxEnvironmentConfig(
        router_url="http://router.invalid:8080", provision="image", image="task/img:1",
        propagate_proxy=False, **overrides)
    env = sb.SandboxPodEnvironment.__new__(sb.SandboxPodEnvironment)
    env.config = cfg
    return env._image_pod_template()


def test_the_task_pod_is_out_of_the_mesh_and_selectable_by_the_egress_allow():
    labels = _template()["metadata"]["labels"]
    assert labels == {"istio.io/dataplane-mode": "none",
                      "app.kubernetes.io/managed-by": "agentsysperf"}


def test_the_pod_labels_carry_no_run_identity_and_no_reserved_prefix():
    """Run identity stays on the Sandbox CR, where cleanup selects it; agents.x-k8s.io/
    keys are the controller's own and it drops them from a podTemplate."""
    labels = _template(run_id="w0_n4_s0_fix-git", run_group="w0_n4")["metadata"]["labels"]
    assert sb.RUN_ID_LABEL not in labels and sb.RUN_GROUP_LABEL not in labels
    assert not any(k.startswith(("agents.x-k8s.io/", "extensions.agents.x-k8s.io/"))
                   for k in labels)


def test_the_task_pod_mounts_no_service_account_token():
    """The runtime and the task's commands never call the Kubernetes API, so an agent's
    code in the pod gets no token to call it with (the toolkit's own pool does the same)."""
    assert _template()["spec"]["automountServiceAccountToken"] is False
    assert _template(node="node2")["spec"]["automountServiceAccountToken"] is False


def test_the_task_pod_cannot_gain_privileges_or_count_the_node():
    """Agent-written code runs here as the image's user (root for TB2): no setuid
    escalation, and the runtime's default seccomp profile, which denies perf_event_open
    without CAP_PERFMON although sandbox nodes keep perf_event_paranoid low."""
    spec = _template()["spec"]
    assert spec["securityContext"] == {"seccompProfile": {"type": "RuntimeDefault"}}
    for c in spec["containers"] + spec["initContainers"]:
        assert c["securityContext"]["allowPrivilegeEscalation"] is False, c["name"]


def test_the_task_pod_is_not_handed_the_namespaces_service_addresses():
    assert _template()["spec"]["enableServiceLinks"] is False


def test_each_pod_gets_its_own_copy_of_the_labels():
    _template()["metadata"]["labels"]["extra"] = "x"
    assert "extra" not in _template()["metadata"]["labels"]
    assert "extra" not in sb.TASK_POD_LABELS


# ─── AGENTSYSPERF_SANDBOX_NAMESERVERS: public resolvers instead of the cluster's ───


@pytest.fixture(autouse=True)
def _no_nameservers_env(monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_SANDBOX_NAMESERVERS", raising=False)


def test_by_default_the_pod_uses_the_clusters_dns_as_before():
    spec = _template()["spec"]
    assert "dnsPolicy" not in spec and "dnsConfig" not in spec


def test_named_resolvers_replace_the_clusters(monkeypatch):
    """eat-sandbox-pool-egress allows public addresses, so public resolvers answer where
    the cluster's (NodeLocal DNSCache, CoreDNS) are blocked; no cluster name leaks."""
    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_NAMESERVERS", " 1.1.1.1, 8.8.8.8 ,")
    spec = _template()["spec"]
    assert spec["dnsPolicy"] == "None"
    assert spec["dnsConfig"] == {"nameservers": ["1.1.1.1", "8.8.8.8"]}
    # given in the config, they win over the env
    spec = _template(nameservers=("2606:4700:4700::1111",))["spec"]
    assert spec["dnsConfig"] == {"nameservers": ["2606:4700:4700::1111"]}


@pytest.mark.parametrize("value, message", [
    ("dns.example", "'dns.example' is not an IP address"),
    ("1.1.1.1,1.0.0.1,8.8.8.8,8.8.4.4", "4 given; a pod takes at most 3"),
])
def test_resolvers_a_pod_cannot_take_are_refused_before_any_pod_exists(monkeypatch, value, message):
    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_NAMESERVERS", value)
    with pytest.raises(ValueError, match=message):
        _template()
