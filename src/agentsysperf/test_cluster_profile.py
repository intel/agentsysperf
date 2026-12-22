#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""deploy/cluster finds the router the cluster runs, whichever agent-sandbox installed it.

agent-sandbox v0.5.x's router is Deployment ``sandbox-router-deployment`` with container
``router``; v1.x's names both ``sandbox-router``. Hard-coding the first broke two ways
on v1.x: ``apply.sh`` could not place the router, and the router balloon matched no
container, so the router's CPU fell into ``reserved`` and out of every role, without
an error. What these pin:

* ``profile.py router`` reads which router exists, refuses none and refuses two;
* a profile may name either container, and the router balloon is rendered for the
  container the live router runs, byte-identical to before on a v0.5.x cluster;
* ``apply.sh --verify`` (run here against a fake ``kubectl``) places, counts and probes
  that router, and reports a missing one as drift rather than stopping.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

CLUSTER = Path(__file__).resolve().parents[2] / "deploy" / "cluster"
EXAMPLE = CLUSTER / "profiles" / "example.yaml"


def _module():
    # Not imported as `profile`: that name is the standard library's profiler.
    spec = importlib.util.spec_from_file_location("asp_cluster_profile", CLUSTER / "profile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prof = _module()


def _deploy(name, *containers):
    return {"metadata": {"name": name},
            "spec": {"template": {"spec": {"containers": [{"name": c} for c in containers]}}}}


V05_ROUTER = _deploy("sandbox-router-deployment", "router")
V1_ROUTER = _deploy("sandbox-router", "sandbox-router")
CONTROLLER = _deploy("agent-sandbox-controller", "agent-sandbox-controller")


@pytest.fixture
def cluster(monkeypatch):
    """A fake `kubectl ... -o json`: deployments in agent-sandbox-system, the default
    BalloonsPolicy and the nodes. Hand back the deployments list to edit."""
    state = {"deployments": [CONTROLLER, V05_ROUTER]}

    def kubectl_json(*args):
        if args == ("-n", "agent-sandbox-system", "get", "deployments"):
            if state.get("unreachable"):
                raise subprocess.CalledProcessError(1, "kubectl", stderr="connection refused")
            return {"items": state["deployments"]}
        if args == ("-n", "kube-system", "get", "balloonspolicy", "default"):
            return {"spec": {"pinCPU": True}}
        if args == ("get", "nodes"):
            return {"items": [{"metadata": {"name": n}, "status": {"allocatable": {"cpu": "383400m"}}}
                              for n in ("node1", "node2", "node3")]}
        raise AssertionError(f"unexpected kubectl {args}")

    monkeypatch.setattr(prof, "_kubectl_json", kubectl_json)
    return state


def _profile(tmp_path, edit=None):
    p = yaml.safe_load(EXAMPLE.read_text())
    if edit:
        edit(p)
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(p))
    return prof.load(str(path))


def _router_values(policies):
    return {item["metadata"]["name"]: [bt["matchExpressions"][0]["values"]
                                       for bt in item["spec"]["balloonTypes"]
                                       if bt["name"] == "router-balloon"]
            for item in policies["items"]}


def _balloons(capsys, p, *args):
    capsys.readouterr()
    prof.cmd_balloons(p, *args)
    return json.loads(capsys.readouterr().out)


# ── which router ─────────────────────────────────────────────────────────────

def test_the_v0_5_router_is_found_by_its_deployment_and_container(cluster):
    assert prof.live_router() == ("sandbox-router-deployment", "router")


def test_the_v1_router_is_found_by_its_deployment_and_container(cluster):
    cluster["deployments"] = [CONTROLLER, V1_ROUTER]
    assert prof.live_router() == ("sandbox-router", "sandbox-router")


def test_no_router_is_refused_naming_both_names(cluster):
    cluster["deployments"] = [CONTROLLER]
    with pytest.raises(prof.ProfileError) as raised:
        prof.live_router()
    assert "sandbox-router-deployment" in str(raised.value) and "sandbox-router" in str(raised.value)


def test_two_routers_are_refused_rather_than_one_picked(cluster):
    """An upgrade can leave the old router running beside the new one. Placing either
    would measure a topology nobody chose."""
    cluster["deployments"] = [V05_ROUTER, V1_ROUTER]
    with pytest.raises(prof.ProfileError, match="two sandbox routers"):
        prof.live_router()


def test_a_router_deployment_without_the_router_container_is_refused(cluster):
    cluster["deployments"] = [_deploy("sandbox-router", "proxy")]
    with pytest.raises(prof.ProfileError, match=r"container\(s\) \['proxy'\], not 'sandbox-router'"):
        prof.live_router()


def test_the_router_command_prints_a_problem_instead_of_failing(cluster, capsys, tmp_path):
    """apply.sh evals this; --verify must be able to report a missing router as drift."""
    p = _profile(tmp_path)
    prof.cmd_router(p)
    assert capsys.readouterr().out.split() == [
        "ROUTER_DEPLOY=sandbox-router-deployment", "ROUTER_CONTAINER=router", "ROUTER_PROBLEM=''"]
    cluster["unreachable"] = True
    prof.cmd_router(p)
    out = capsys.readouterr().out
    assert "ROUTER_DEPLOY=''" in out and "ROUTER_CONTAINER=''" in out
    assert "cannot list Deployments in agent-sandbox-system: connection refused" in out


# ── the router balloon ───────────────────────────────────────────────────────

def test_a_profile_may_name_either_router_container(tmp_path):
    def rename(p):
        for t in p["balloons"]["node1"]["types"]:
            if t["container"] == "router":
                t["container"] = "sandbox-router"
    assert _profile(tmp_path, rename)["_by_role"]["router"] == ["node1"]


def test_a_router_node_with_no_router_balloon_is_still_refused(tmp_path):
    def drop(p):
        p["balloons"]["node1"]["types"] = [t for t in p["balloons"]["node1"]["types"]
                                           if t["container"] != "router"]
    with pytest.raises(prof.ProfileError, match="container 'router' or 'sandbox-router'"):
        _profile(tmp_path, drop)


def test_on_a_v0_5_cluster_the_balloons_render_exactly_as_before(cluster, capsys, tmp_path):
    """Classic clusters keep working unchanged: with the live router's container passed,
    the render is identical to the one without it."""
    p = _profile(tmp_path)
    assert _balloons(capsys, p, "router") == _balloons(capsys, p)
    assert _router_values(_balloons(capsys, p, "router")) == {
        "node.node1": [["router"]], "node.node2": [], "node.node3": []}


def test_on_a_v1_cluster_the_router_balloon_matches_its_container(cluster, capsys, tmp_path):
    """The profile was written for v0.5.x (`container: router`); the router balloon must
    still catch the v1.x router's CPU, and nothing else in the policy changes."""
    p = _profile(tmp_path)
    before, after = _balloons(capsys, p), _balloons(capsys, p, "sandbox-router")
    assert _router_values(after)["node.node1"] == [["sandbox-router"]]
    for item in before["items"]:
        for bt in item["spec"]["balloonTypes"]:
            if bt["name"] == "router-balloon":
                bt["matchExpressions"][0]["values"] = ["sandbox-router"]
    assert before == after


def test_a_container_that_is_no_router_is_refused(cluster, capsys, tmp_path):
    with pytest.raises(prof.ProfileError, match="not one of"):
        prof.cmd_balloons(_profile(tmp_path), "vllm")


# ── apply.sh --verify, against a fake kubectl ────────────────────────────────

FAKE_KUBECTL = textwrap.dedent('''\
    import json, os, sys, time
    state = json.load(open(os.environ["FAKE_KUBE_STATE"]))
    args = sys.argv[1:]
    with open(os.environ["FAKE_KUBE_LOG"], "a") as log:
        log.write(json.dumps(args) + "\\n")
    ns = args[1] if args[:1] == ["-n"] else ""
    rest = args[2:] if ns else args
    out = lambda v: print(v if isinstance(v, str) else json.dumps(v))
    jp = next((a.split("=", 1)[1] for a in args if a.startswith("jsonpath=")), "")
    if rest[:2] == ["get", "deployments"]:
        out({"items": state["deployments"]})
    elif rest[:2] == ["get", "node"] and "json" in args:
        out({"metadata": {"labels": state["labels"][rest[2]]}})
    elif rest[:2] == ["get", "nodes"]:
        out({"items": [{"metadata": {"name": n}, "status": {"allocatable": {"cpu": "384"}}}
                       for n in state["labels"]]})
    elif rest[:2] == ["get", "pods"] and any(a.startswith("custom-columns") for a in args):
        print("\\n".join(state["pods"]))
    elif rest[:2] == ["get", "balloonspolicy"]:
        out({"spec": {}} if rest[2] == "default" else {"spec": {}, "status": {}})
    elif rest[:2] == ["get", "cm"] and "json" in args:
        out({"data": {}})
    elif rest[:2] == ["get", "cm"] and "CONTRACT_VERSION" in jp:
        print(state.get("contract_version", ""))
    elif rest[:2] == ["get", "pod"] and jp == "{.status.phase}":
        print("Succeeded")
    elif rest[:1] == ["logs"]:
        print(f"8 performance performance {int(time.time())}")
    elif "jsonpath" in " ".join(args) and "podIP" in jp:
        print("127.0.0.1")
''')


def _apply_verify(tmp_path, deployments, pods, contract_version=""):
    """Run `apply.sh --verify` on the example profile:
    (exit status, output, kubectl calls, profile.py command lines)."""
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "fake_kubectl.py").write_text(FAKE_KUBECTL)
    for name, body in {
        "kubectl": f'exec "{sys.executable}" "{bin_dir / "fake_kubectl.py"}" "$@"\n',
        # The script runs `python3 -I`: this interpreter, which has PyYAML.
        "python3": f'[[ "$2" == */profile.py ]] && echo "${{*:2}}" >> "$FAKE_PY_LOG"\n'
                   f'exec "{sys.executable}" "$@"\n',
        "curl": "echo '{\"pmu\": true}'\n",
    }.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + body)
        (bin_dir / name).chmod(0o755)
    profile = yaml.safe_load(EXAMPLE.read_text())
    labels = {n: {f"agentsysperf.intel.com/{r}": "true" for r in roles}
              for n, roles in profile["nodes"].items()}
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"deployments": deployments, "pods": pods, "labels": labels,
                                 "contract_version": contract_version}))
    log, py_log = tmp_path / "kubectl.log", tmp_path / "profile_py.log"
    py_log.touch()
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
           "FAKE_KUBE_STATE": str(state), "FAKE_KUBE_LOG": str(log), "FAKE_PY_LOG": str(py_log)}
    done = subprocess.run(["bash", str(CLUSTER / "apply.sh"), "--verify", str(EXAMPLE)],
                          capture_output=True, text=True, env=env, timeout=120)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    return done.returncode, done.stdout + done.stderr, calls, py_log.read_text().splitlines()


def _router_pods(deploy, n=28, node="node1"):
    return [f"{deploy}-7c9d5b6f4-p{i:04d} {node} Running" for i in range(n)]


def _probes(calls):
    return sorted({c[3] for c in calls if c[2:3] == ["run"]})


def _balloons_rendered_for(py_lines):
    return [line.split(" ")[3:] for line in py_lines if line.split(" ")[1:2] == ["balloons"]]


def test_verify_counts_and_probes_the_v0_5_router(tmp_path):
    rc, out, calls, py = _apply_verify(tmp_path, [CONTROLLER, V05_ROUTER],
                                       _router_pods("sandbox-router-deployment"))
    assert "ok     deploy/sandbox-router-deployment: 28 running" in out, out
    assert "asp-probe-router-node1" in _probes(calls)
    assert _balloons_rendered_for(py) == [["router"]]


def test_verify_counts_and_probes_the_v1_router(tmp_path):
    """The same profile on a v1.x cluster: the router is found, counted by its own pods,
    and probed under its own container name so NRI puts the probe in its balloon."""
    pods = _router_pods("sandbox-router") + [
        # a pod of the old router's name must not count as one of the new one's
        "sandbox-router-deployment-5f6d7c8b9-zzzzz node1 Running"]
    rc, out, calls, py = _apply_verify(tmp_path, [CONTROLLER, V1_ROUTER], pods)
    assert "ok     deploy/sandbox-router: 28 running" in out, out
    probes = _probes(calls)
    assert "asp-probe-sandbox-router-node1" in probes and "asp-probe-router-node1" not in probes
    assert "node1/sandbox-router: 8 CPUs, governor performance/performance (profile says 32)" in out
    assert _balloons_rendered_for(py) == [["sandbox-router"]]


def test_verify_reports_a_missing_router_as_drift_and_goes_on(tmp_path):
    rc, out, _, py = _apply_verify(tmp_path, [CONTROLLER], [])
    assert rc == 1
    assert "DRIFT  no sandbox router in agent-sandbox-system" in out, out
    assert "9. Measured cpusets" in out       # the later steps still ran
    assert _balloons_rendered_for(py) == [[""]]   # the profile's own name, as before


# ── the contract version apply.sh writes ─────────────────────────────────────

def _contract(capsys, tmp_path, version):
    capsys.readouterr()
    prof.cmd_contract(_profile(tmp_path), "{}", "", version)
    return json.loads(capsys.readouterr().out)


def test_the_contract_version_is_the_one_the_package_reads():
    """profile.py runs as `python3 -I` with no package to import, so it keeps its own copy."""
    from agentsysperf.cluster_config import CONTRACT_VERSION, CONTRACT_VERSION_KEY

    assert (prof.CONTRACT_VERSION, prof.CONTRACT_VERSION_KEY) == (CONTRACT_VERSION, CONTRACT_VERSION_KEY)


def test_a_contract_without_a_version_is_given_one(capsys, tmp_path):
    assert _contract(capsys, tmp_path, "")["AGENTSYSPERF_CONTRACT_VERSION"] == "1"


@pytest.mark.parametrize("version", ["1", "1.2"])
def test_a_version_1_contract_keeps_the_version_it_has(capsys, tmp_path, version):
    """A newer writer may have stated 1.2; writing 1 over it would lose that."""
    assert "AGENTSYSPERF_CONTRACT_VERSION" not in _contract(capsys, tmp_path, version)


@pytest.mark.parametrize("version", ["2", "v1"])
def test_a_contract_of_another_version_is_not_patched(capsys, tmp_path, version):
    with pytest.raises(prof.ProfileError, match=f"declares contract version '{version}'"):
        _contract(capsys, tmp_path, version)


def test_verify_reads_a_contract_without_a_version_as_version_1(tmp_path):
    """Absent is version 1, so verifying a contract from before the key is not drift."""
    rc, out, _, py = _apply_verify(tmp_path, [CONTROLLER, V05_ROUTER],
                                   _router_pods("sandbox-router-deployment"))
    contract = [line for line in out.splitlines() if "agent-sandbox-system: " in line]
    assert contract and all("CONTRACT_VERSION" not in line for line in contract), out
    assert any(line.split(" ")[1] == "contract" for line in py)


def test_apply_sh_stops_at_a_contract_of_another_major(tmp_path):
    rc, out, _, _ = _apply_verify(tmp_path, [CONTROLLER, V05_ROUTER],
                                  _router_pods("sandbox-router-deployment"), contract_version="2")
    assert rc != 0
    assert "declares contract version '2'" in out and "apply.sh writes contract version 1" in out
    assert "1. Role labels" not in out        # refused before anything was changed


def test_the_role_observer_runs_unprivileged_and_reads_only_pods(capsys, tmp_path):
    """Its port answers any pod that can reach it, so what it may do is the guard: no
    root, nothing writable, no capabilities, and an API grant of reading pods only."""
    capsys.readouterr()
    prof.cmd_observer(_profile(tmp_path), "img")
    items = {d["kind"]: d for d in json.loads(capsys.readouterr().out)["items"]}
    assert items["ClusterRole"]["rules"] == [
        {"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list"]}]
    pod = items["DaemonSet"]["spec"]["template"]["spec"]
    assert pod["securityContext"] == {"runAsUser": 65534, "runAsGroup": 65534, "runAsNonRoot": True}
    assert not any(pod.get(k) for k in ("hostNetwork", "hostPID", "hostIPC"))
    (c,) = pod["containers"]
    assert c["securityContext"] == {"allowPrivilegeEscalation": False,
                                    "readOnlyRootFilesystem": True,
                                    "capabilities": {"drop": ["ALL"]}}
    host = [m for m in c["volumeMounts"] if m["mountPath"].startswith("/host")]
    assert host and all(m["readOnly"] for m in host)
    vols = {v["name"]: v for v in pod["volumes"]}
    assert all("hostPath" in vols[m["name"]] for m in host)


def test_the_role_observer_can_start_and_count(capsys, tmp_path):
    """Measured on a toolkit node: with a read-only root and no scratch directory, importing
    agentsysperf raised "No usable temporary directory" and the observer crash-looped; under
    the runtime's default seccomp profile, perf_event_open returned EPERM for a non-root
    process while the same process without a profile could count itself."""
    capsys.readouterr()
    prof.cmd_observer(_profile(tmp_path), "img")
    items = {d["kind"]: d for d in json.loads(capsys.readouterr().out)["items"]}
    pod = items["DaemonSet"]["spec"]["template"]["spec"]
    (c,) = pod["containers"]
    (tmp,) = [m for m in c["volumeMounts"] if m["mountPath"] == "/tmp"]
    assert not tmp.get("readOnly")
    assert "emptyDir" in {v["name"]: v for v in pod["volumes"]}[tmp["name"]]
    assert "seccompProfile" not in pod["securityContext"]
    assert "seccompProfile" not in c["securityContext"]


def test_the_warm_pool_pods_get_the_task_pods_hardening(capsys, tmp_path):
    """The pool's pods run agent code like image-mode task pods do."""
    capsys.readouterr()
    prof.cmd_warm_pool(_profile(tmp_path))
    docs = json.loads(capsys.readouterr().out)["items"]
    (template,) = [d for d in docs if d["kind"] == "SandboxTemplate"]
    spec = template["spec"]["podTemplate"]["spec"]
    assert spec["enableServiceLinks"] is False
    assert spec["securityContext"] == {"seccompProfile": {"type": "RuntimeDefault"}}

