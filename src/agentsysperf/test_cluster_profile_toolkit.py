#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""deploy/cluster/profile.py renders what apply.sh applies.

The script runs on the operator's host with ``python3 -I`` and imports nothing from this
package, so it is loaded here from its path. Nothing here reaches a cluster: the commands
that read live objects get them from a fake ``kubectl``.
"""
from __future__ import annotations

import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from agentsysperf.benchmarks.environments.sandbox import TASK_POD_LABELS

CLUSTER = Path(__file__).resolve().parents[2] / "deploy" / "cluster"
EXAMPLE = CLUSTER / "profiles" / "example.yaml"


@pytest.fixture(scope="module")
def profile():
    spec = importlib.util.spec_from_file_location("asp_cluster_profile", CLUSTER / "profile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _out(fn, *args) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn(*args)
    return json.loads(buf.getvalue())


def test_the_warm_pool_pods_carry_the_task_pod_labels(profile):
    """Out of the mesh and selected by the sandboxEgress allow, like the image-mode pods:
    a pool pod in the mesh would have its public-DNS lookups captured and forwarded to
    the cluster resolver, which the toolkit's egress policy blocks."""
    p = profile.load(str(EXAMPLE))
    (template,) = [d for d in _out(profile.cmd_warm_pool, p)["items"]
                   if d["kind"] == "SandboxTemplate"]
    pod = template["spec"]["podTemplate"]
    assert pod["metadata"]["labels"] == TASK_POD_LABELS
    # the rest of the template is as it was
    assert pod["spec"]["nodeSelector"] == {"kubernetes.io/hostname": "node2"}
    assert [c["name"] for c in pod["spec"]["containers"]] == ["runtime"]
    # and no API token: the runtime never calls the API
    assert pod["spec"]["automountServiceAccountToken"] is False


# ─── who owns the node.<name> BalloonsPolicies ───────────────────────────────

def _toolkit_policy(node):
    """advanced-balloon-policy-node.yaml.j2, as the toolkit's nri_cpu_balloons role renders it."""
    return {"metadata": {"name": f"node.{node}", "labels": {
                "app.kubernetes.io/managed-by": "nri_cpu_balloons-role",
                "nri.intel.com/node": node, "nri.intel.com/max-tp": "2"}},
            "spec": {"reservedResources": {"cpu": "cpuset:192-383"},
                     "reservedPoolNamespaces": ["*", "kube-system"],
                     "balloonTypes": [{"name": "model-balloon-tp1", "minCPUs": 96, "maxCPUs": 96}]}}


def _profile_policy(profile, node, stale_toolkit_label=True):
    """What cmd_balloons writes for *node*, as it reads after `kubectl apply` over the
    toolkit's: the toolkit's labels can survive, since the profile's manifest has none."""
    p = profile.load(str(EXAMPLE))
    doc = {"metadata": {"name": f"node.{node}"},
           "spec": {"balloonTypes": [profile._balloon_type(t) for t in p["balloons"][node]["types"]]
                    + [profile.RESERVED]}}
    if stale_toolkit_label:
        doc["metadata"]["labels"] = _toolkit_policy(node)["metadata"]["labels"]
    return doc


def _live(*docs):
    return {d["metadata"]["name"]: d for d in docs}


def test_without_the_key_the_profile_owns_its_nodes_policies_as_before(profile):
    p = profile.load(str(EXAMPLE))
    assert profile.nri_owner(p, "", {})[0] == "agentsysperf"
    # The classic cluster: the profile's own policies, even under a leftover toolkit label.
    classic = _live(*(_profile_policy(profile, n) for n in ("node1", "node2", "node3")))
    assert profile.nri_owner(p, "", classic)[0] == "agentsysperf"
    # A toolkit policy on a node the profile does not name is not the profile's business.
    assert profile.nri_owner(p, "", _live(_toolkit_policy("elsewhere")))[0] == "agentsysperf"


def test_a_toolkit_policy_on_a_profile_node_is_not_overwritten_until_the_key_says(profile):
    """Without the key a toolkit cluster and a classic cluster the toolkit has just
    re-run over look the same, so neither is guessed: the key decides."""
    p = profile.load(str(EXAMPLE))
    live = _live(_profile_policy(profile, "node1"), _toolkit_policy("node2"), _toolkit_policy("node3"))
    owner, why = profile.nri_owner(p, "", live)
    assert owner == "conflict"
    assert why.startswith("node.node2, node.node3 are the toolkit's") and "AGENTSYSPERF_NRI_OWNER" in why
    assert profile.nri_owner(p, "toolkit", live) == ("toolkit", "AGENTSYSPERF_NRI_OWNER=toolkit")
    assert profile.nri_owner(p, " AgentSysPerf ", live)[0] == "agentsysperf"
    with pytest.raises(profile.ProfileError, match="expected agentsysperf or toolkit"):
        profile.nri_owner(p, "tk", live)


def test_the_script_and_the_driver_agree_on_what_the_toolkit_wrote(profile):
    """Two copies of one test (the script imports nothing from the package)."""
    from agentsysperf.benchmarks.environments import pool

    docs = [_toolkit_policy("node2"), _profile_policy(profile, "node2"),
            _profile_policy(profile, "node2", stale_toolkit_label=False),
            {"metadata": {"name": "node.node2"}, "spec": _toolkit_policy("node2")["spec"]}]
    assert [profile.is_toolkit_policy(d) for d in docs] == [True, False, False, False]
    assert [pool.is_toolkit_nri_policy(d) for d in docs] == [True, False, False, False]
    assert (profile.NRI_OWNER_KEY, profile.NRI_OWNERS, profile.TOOLKIT_NRI_LABEL) == (
        pool.NRI_OWNER_ENV, pool.NRI_OWNERS, pool.TOOLKIT_NRI_LABEL)


# ─── apply.sh, against a fake kubectl ────────────────────────────────────────

FAKE_KUBECTL = r'''
import json, os, sys, time
world = json.load(open(os.environ["FAKE_K8S_WORLD"]))
args, ns, i = [], None, 1
while i < len(sys.argv):
    if sys.argv[i] == "-n":
        ns, i = sys.argv[i + 1], i + 2
        continue
    args.append(sys.argv[i])
    i += 1
entry = {"ns": ns, "args": args}
if args[:1] == ["apply"]:
    entry["stdin"] = sys.stdin.read()
with open(os.environ["FAKE_K8S_LOG"], "a") as log:
    log.write(json.dumps(entry) + "\n")
out = args[args.index("-o") + 1] if "-o" in args else ""
verb, kind = args[0], (args[1] if len(args) > 1 else "")
name = args[2] if len(args) > 2 and not args[2].startswith("-") else ""
policies = world["policies"]
if verb == "logs":
    print(f"{world['probe_cpus']} performance performance {int(time.time())}")
elif verb != "get":
    pass
elif kind == "node" and out == "json":
    print(json.dumps({"metadata": {"labels": {}}}))
elif kind == "nodes":
    print(json.dumps({"items": [{"metadata": {"name": n}, "status": {"allocatable": {"cpu": "384"}}}
                                for n in world["nodes"]]}))
elif kind == "cm" and out == "json":
    print(json.dumps({"data": world["contract"]}))
elif kind == "cm":
    print(world["contract"].get(out.split(".data.", 1)[-1].rstrip("}"), ""), end="")
elif kind == "deployments" and out == "json":
    print(json.dumps({"items": world["deployments"]}))
elif kind == "balloonspolicies":
    print(json.dumps({"items": list(policies.values())}))
elif kind == "balloonspolicy":
    if name not in policies:
        sys.exit(f'Error from server (NotFound): balloonspolicies "{name}" not found')
    print(json.dumps(policies[name]))
elif kind == "sandboxwarmpool":
    print("0" if name == "python-pool" else "8", end="")
elif kind == "pod" and "phase" in out:
    print("Succeeded", end="")
elif kind == "pods" and "asp-role-observer" in " ".join(args):
    print("192.0.2.1" if "podIP" in out else "true/", end="")
'''


@pytest.fixture
def apply_sh(tmp_path, monkeypatch):
    """Run deploy/cluster/apply.sh against a fake cluster; returns (run, world, calls)."""
    import shutil
    import subprocess
    import sys

    if shutil.which("bash") is None:
        pytest.skip("apply.sh needs bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {"kubectl": f"#!{sys.executable}\n{FAKE_KUBECTL}",
               # apply.sh runs `python3 -I profile.py`, which needs PyYAML: this interpreter.
               "python3": f'#!/bin/sh\nexec "{sys.executable}" "$@"\n',
               "curl": "#!/bin/sh\necho '{\"pmu\": true}'\n",
               "sleep": "#!/bin/sh\nexit 0\n",
               "helm": "#!/bin/sh\nexit 0\n"}
    for name, body in scripts.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    world_file, log_file = tmp_path / "world.json", tmp_path / "kubectl.log"
    # agent-sandbox v0.5.x's router, which apply.sh step 2 finds (profile.py router)
    router = {"metadata": {"name": "sandbox-router-deployment"},
              "spec": {"template": {"spec": {"containers": [{"name": "router"}]}}}}
    world = {"nodes": ["node1", "node2", "node3"], "contract": {}, "probe_cpus": 16,
             "deployments": [router],
             "policies": {"default": {"metadata": {"name": "default"},
                                      "spec": {"pinCPU": True, "balloonTypes": []}}}}
    monkeypatch.delenv("TOOLKIT", raising=False)

    def run(*args):
        world_file.write_text(json.dumps(world))
        log_file.write_text("")
        env = {**__import__("os").environ, "PATH": f"{bin_dir}:{__import__('os').environ['PATH']}",
               "FAKE_K8S_WORLD": str(world_file), "FAKE_K8S_LOG": str(log_file)}
        res = subprocess.run(["bash", str(CLUSTER / "apply.sh"), *args, str(EXAMPLE)],
                             capture_output=True, text=True, env=env, timeout=180)
        calls = [json.loads(line) for line in log_file.read_text().splitlines()]
        return res, calls

    return run, world


def _balloons_written(calls):
    return [c for c in calls if c["args"][:1] == ["apply"] and "BalloonsPolicy" in c["stdin"]]


def _step(output, n):
    """The lines apply.sh printed for step *n*."""
    lines, on = [], False
    for line in output.splitlines():
        if line.startswith("\x1b[1m"):
            on = line.startswith(f"\x1b[1m{n}. ")
        if on:
            lines.append(line)
    return "\n".join(lines)


def test_apply_writes_the_profiles_balloons_where_they_are_its_own(apply_sh, profile):
    """The classic cluster, unchanged: its policies are the profile's (with a leftover
    toolkit label), so step 4 writes them, and step 9 still checks the profile's widths."""
    run, world = apply_sh
    world["policies"].update(_live(*(_profile_policy(profile, n) for n in ("node1", "node2", "node3"))))
    res, calls = run()
    assert len(_balloons_written(calls)) == 1, res.stdout + res.stderr
    assert "REFUSED: set TOOLKIT" in res.stderr, "the run goes on past step 4 as before"
    res, _ = run("--verify")
    assert "(profile says 288)" in _step(res.stdout, 9)


def test_apply_leaves_a_toolkit_policy_alone_and_says_which_key_to_set(apply_sh):
    run, world = apply_sh
    world["policies"].update(_live(*(_toolkit_policy(n) for n in ("node1", "node2", "node3"))))
    res, calls = run()
    assert not _balloons_written(calls)
    step4 = _step(res.stdout, 4)
    assert "DRIFT  not written: node.node1, node.node2, node.node3 are the toolkit's" in step4
    assert "Set AGENTSYSPERF_NRI_OWNER in asp-cluster-env (agent-sandbox-system)" in step4
    assert "REFUSED: set TOOLKIT" in res.stderr, "the other steps still run"


def test_apply_under_the_toolkits_nri_writes_no_balloons_and_checks_no_profile_width(apply_sh):
    run, world = apply_sh
    world["policies"].update(_live(*(_toolkit_policy(n) for n in ("node1", "node2", "node3"))))
    world["contract"]["AGENTSYSPERF_NRI_OWNER"] = "toolkit"
    res, calls = run()
    assert not _balloons_written(calls)
    assert "ok     not written (AGENTSYSPERF_NRI_OWNER=toolkit)" in _step(res.stdout, 4)
    assert "REFUSED: set TOOLKIT" in res.stderr
    res, calls = run("--verify")
    assert "toolkit_reserved_pool" in _step(res.stdout, 4)
    step9 = _step(res.stdout, 9)
    assert "node2/runtime: 16 CPUs" in step9 and "profile says" not in step9


def test_apply_stops_on_an_owner_it_does_not_know(apply_sh, profile):
    run, world = apply_sh
    world["policies"].update(_live(*(_profile_policy(profile, n) for n in ("node1", "node2", "node3"))))
    world["contract"]["AGENTSYSPERF_NRI_OWNER"] = "tk"
    res, calls = run()
    assert res.returncode != 0 and not _balloons_written(calls)
    assert "expected agentsysperf or toolkit" in res.stderr
    assert "REFUSED: set TOOLKIT" not in res.stderr, "it stops at step 4"
