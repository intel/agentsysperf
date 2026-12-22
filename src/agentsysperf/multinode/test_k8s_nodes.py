#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Node facts from the Kubernetes API, for a dashboard running in a pod (no kubectl, no ssh)."""
from __future__ import annotations

from types import SimpleNamespace as NS

from agentsysperf.multinode import k8s_nodes as K


def _node(name, *, cp=False, governor="powersave", images=""):
    labels = {"kubernetes.io/hostname": name,
              "feature.node.kubernetes.io/cpu-model.vendor_id": "Intel",
              "feature.node.kubernetes.io/cpu-model.family": "6",
              "feature.node.kubernetes.io/cpu-model.id": "173",
              "feature.node.kubernetes.io/cpu-pstate.scaling_governor": governor,
              "feature.node.kubernetes.io/cpu-pstate.turbo": "true",
              "feature.node.kubernetes.io/cpu-hardware_multithreading": "true"}
    if cp:
        labels["node-role.kubernetes.io/control-plane"] = ""
    if images:
        labels[K.IMAGES_LABEL] = images
    return NS(
        metadata=NS(name=name, labels=labels),
        spec=NS(taints=[NS(key="node-role.kubernetes.io/control-plane")] if cp else None),
        status=NS(capacity={"cpu": "512", "memory": "1073741824Ki", "pods": "110"},
                  allocatable={"pods": "110"},
                  addresses=[NS(type="InternalIP", address="10.0.0.5")],
                  node_info=NS(kernel_version="6.8.0-100-generic", os_image="Ubuntu 24.04.4 LTS",
                               architecture="amd64", kubelet_version="v1.31.4",
                               container_runtime_version="containerd://1.7.24")))


def test_facts_use_the_probes_keys_and_state_only_what_the_cluster_states():
    f = K.facts_from_node(_node("master2"))
    assert f["cpu_model"] == "Intel family 6, model 173"   # numbers, never a product name
    assert f["governor"] == "powersave" and f["turbo"] == "on" and f["smt"] == "on"
    assert f["logical_cpus"] == "512" and f["mem_total_mb"] == "1048576"
    assert f["kernel"] == "6.8.0-100-generic"
    for host_only in ("sockets", "physical_cores", "numa_nodes", "microcode"):
        assert host_only not in f   # left for "—", not guessed


def test_list_nodes_gives_roles_placement_and_facts():
    core = NS(list_node=lambda: NS(items=[_node("worker1"), _node("master1", cp=True, images="t")]))
    nodes = K.list_nodes(core)
    assert [n["name"] for n in nodes] == ["master1", "worker1"]
    assert nodes[0]["role"] == "control-plane" and nodes[1]["role"] == "worker"
    assert nodes[0]["images"] == "t" and nodes[1]["images"] == ""
    assert nodes[0]["taints"] == ["node-role.kubernetes.io/control-plane"]


def test_an_unreadable_api_lists_nothing_instead_of_raising():
    def boom():
        raise RuntimeError("403 nodes is forbidden")
    assert K.list_nodes(NS(list_node=boom)) == []


def test_task_container_cpus_are_the_newest_measurement_per_node(store_factory):
    """Per node, from one store query: the newest runs may all have used one node (a
    ladder pinned to it), and the others must still show what they measured."""
    from agentsysperf.benchmarks.environments.base import ProvisionFacts

    store = store_factory()

    def provision(run_id, node, payload):
        store.store_run_metadata(run_id=run_id, metadata={"start_time": 1})
        store.store_provisions(run_id=run_id, provisions=[("t", ProvisionFacts(
            backend="k8s_sandbox", outcome="ok", mode="image", node=node, payload=payload))])

    provision("old", "master1", {"cpus_allowed": 512, "cpus_allowed_list": "0-511"})
    provision("w1", "worker1", {"namespace": "agent-sandbox-system"})          # no affinity recorded
    provision("new", "master1", {"cpus_allowed": 16, "cpus_allowed_list": "40-42"})
    for i in range(70):                                                        # a ladder on master2
        provision(f"ladder_{i}", "master2", {"cpus_allowed": 512, "cpus_allowed_list": "0-511"})

    got = K.task_container_cpus(store)
    assert got["master1"] == (16, "40-42", "new")
    assert got["master2"][:2] == (512, "0-511")
    assert "worker1" not in got
