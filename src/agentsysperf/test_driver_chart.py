#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The driver chart renders the Job each mode promises, and refuses the ones it can't.

Rendered with ``helm template`` (skipped without helm). Toolkit mode reads its contract
ConfigMap with ``lookup``, which ``helm template`` cannot see, so these tests pass the
same keys through ``toolkit.clusterEnvValues``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[2] / "deploy" / "chart"
NS = "agent-sandbox-system"
CONTRACT = {
    "AGENTSYSPERF_DRIVER_IMAGE": "agentsysperf-driver:mn024-test",
    "AGENTSYSPERF_DRIVER_SA": "asp-runner",
    "AGENTSYSPERF_NODE_SELECTOR": json.dumps({"agentsysperf.intel.com/images": "mn024-test"}),
}

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")

# The image ships no fixture (fixtures/ is a placeholder), so a ladder names the one the
# operator mounted or it does not render. Every ladder here names this stand-in.
REPLAY = ("--set", "streams.replay=/fixtures/x.jsonl")


def _render(*args, namespace=NS):
    out = subprocess.run(["helm", "template", "t", str(CHART), "-n", namespace, *args],
                         capture_output=True, text=True)
    return out.returncode, out.stdout, out.stderr


def _docs(*args):
    rc, out, err = _render(*args)
    assert rc == 0, err
    return [d for d in yaml.safe_load_all(out) if d]


def _job(*args):
    (job,) = [d for d in _docs(*args) if d["kind"] == "Job"]
    return job["spec"]["template"]["spec"]


def _env(pod):
    return {e["name"]: e.get("value", e.get("valueFrom")) for e in pod["containers"][0]["env"]}


def _ladder(*args):
    return _job("--set", "streams.enabled=true", *REPLAY, *args)


def _toolkit(*args):
    return ("-f", str(CHART / "presets" / "streams-replay.yaml"),
            "--set-json", f"toolkit.clusterEnvValues={json.dumps(CONTRACT)}", *REPLAY, *args)


def _bundled_postgres_secret(*args):
    docs = _docs("--set", "postgresql.deploy=true", *args)
    pod = _job("--set", "postgresql.deploy=true", *args)
    ref = _env(pod)["PGPASSWORD"]["secretKeyRef"]
    (secret,) = [d for d in docs if d["kind"] == "Secret" and d["metadata"]["name"] == ref["name"]]
    return secret["stringData"], ref


def test_host_paths_are_the_operators_and_so_have_no_default():
    """hostPath mode and dev mode mount directories that belong to whoever runs the
    cluster; a shipped default would be somebody else's home. Unset refuses, set renders."""
    rc, _, err = _render("--set", "persistence.mode=hostPath")
    assert rc != 0 and "persistence.hostPath.results" in err
    pod = _job("--set", "persistence.mode=hostPath",
               "--set", "persistence.hostPath.results=/srv/asp/store",
               "--set", "persistence.hostPath.harborCache=/srv/asp/harbor")
    paths = {v["name"]: v["hostPath"]["path"] for v in pod["volumes"] if "hostPath" in v}
    assert paths == {"results": "/srv/asp/store", "harbor-cache": "/srv/asp/harbor"}
    rc, _, err = _render("--set", "devRepoMount.enabled=true")
    assert rc != 0 and "devRepoMount.hostPath" in err


def test_the_bundled_postgres_password_is_minted_not_published():
    """values.yaml used to ship a fixed default, so every standalone install had a
    database password that is public. Unset, it is generated per release (and kept
    across upgrades by lookup, which helm template cannot exercise)."""
    data, ref = _bundled_postgres_secret()
    assert ref["key"] == "POSTGRES_PASSWORD"
    pw = data["POSTGRES_PASSWORD"]
    assert len(pw) == 32 and pw.isalnum() and pw != "agentsysperf"
    assert _bundled_postgres_secret()[0]["POSTGRES_PASSWORD"] != pw, "nothing in the chart fixes it"
    # the derived store URL carries no password; libpq reads PGPASSWORD from the Secret
    url = _env(_job("--set", "postgresql.deploy=true"))["AGENTSYSPERF_STORE_URL"]
    assert url.startswith("postgresql://agentsysperf@") and pw not in url
    # a pinned value is honoured verbatim
    pinned, _ = _bundled_postgres_secret("--set", "postgresql.auth.password=pinned-by-operator")
    assert pinned["POSTGRES_PASSWORD"] == "pinned-by-operator"


def test_the_default_image_is_the_release_the_documented_build_tags():
    """Not `:dev`: that tag already named some other build on a shared node, and the
    documented build now tags the release (KUBERNETES.md §5)."""
    version = yaml.safe_load((CHART / "Chart.yaml").read_text())["appVersion"]
    assert _job()["containers"][0]["image"] == f"agentsysperf-driver:{version}"
    assert _job("--set", "image.tag=mine")["containers"][0]["image"] == "agentsysperf-driver:mine"


def test_releases_get_their_own_service_account():
    pod = _job()
    assert pod["serviceAccountName"] == "t-agentsysperf-driver"


def _job_spec(*args):
    (job,) = [d for d in _docs(*args) if d["kind"] == "Job"]
    return job["spec"]


def test_a_failed_shard_does_not_stop_the_other_shards():
    """`run` exits 1 when a task ended in an execution error. Under a Job-wide
    backoffLimit of 0, the first shard to do so failed the Job, and the Job controller
    then terminated every other shard mid-task. Per index, only that shard fails; it is
    not retried (a retry writes a second run row), and the Job still ends Failed."""
    spec = _job_spec("--set", "run.parallelism=4")
    assert spec["completionMode"] == "Indexed"
    assert (spec["completions"], spec["parallelism"]) == (4, 4)
    assert (spec["backoffLimitPerIndex"], spec["maxFailedIndexes"]) == (0, 4)
    # Beside backoffLimitPerIndex a backoffLimit still counts every pod's failure.
    assert "backoffLimit" not in spec
    single = _job_spec()
    assert single["backoffLimit"] == 0
    assert (single["completions"], single["parallelism"]) == (1, 1)
    assert not {"completionMode", "backoffLimitPerIndex", "maxFailedIndexes"} & set(single)


def test_the_shards_of_a_fan_out_job_hold_the_experiment_lease_under_the_jobs_name():
    """Each shard took Lease asp-experiment under its own run-<second>, so shards that
    started a second apart refused each other (exit 75). The chart names the Job as the
    holder in every shard; a one-pod Job keeps its run id as the holder people see."""
    (job,) = [d for d in _docs("--set", "run.parallelism=4") if d["kind"] == "Job"]
    env = _env(job["spec"]["template"]["spec"])
    assert env["AGENTSYSPERF_EXPERIMENT_HOLDER"] == job["metadata"]["name"]
    assert "AGENTSYSPERF_EXPERIMENT_HOLDER" not in _env(_job())
    assert "AGENTSYSPERF_EXPERIMENT_HOLDER" not in _env(_ladder())


def test_fan_out_is_refused_where_a_shard_cannot_fail_alone():
    # An API server before 1.29 drops backoffLimitPerIndex, and the Job would then retry
    # a failed shard (backoffLimit defaults to 6) and write its run again.
    rc, _, err = _render("--set", "run.parallelism=4", "--kube-version", "1.28.3")
    assert rc != 0 and "Kubernetes 1.29" in err and "run.parallelism=1" in err
    assert _render("--set", "run.parallelism=4", "--kube-version", "1.29.0")[0] == 0
    assert _render("--kube-version", "1.28.3")[0] == 0, "one driver pod needs neither field"


def _grants(docs, prefix):
    """``{(kind, name without prefix, namespace): sorted rules}`` for every Role/ClusterRole."""
    out = {}
    for d in docs:
        if d and d["kind"] in ("Role", "ClusterRole"):
            meta = d["metadata"]
            rules = [{k: sorted(v) for k, v in r.items()} for r in d["rules"]]
            out[(d["kind"], meta["name"].removeprefix(prefix), meta.get("namespace"))] = sorted(
                rules, key=lambda r: json.dumps(r, sort_keys=True))
    return out


def test_the_chart_grants_exactly_what_the_hand_applied_manifest_grants():
    """The chart's RBAC says it is deploy/driver/rbac.yaml, parameterized: the same grants,
    not new ones. A rule added to one and not the other (the experiment Lease once was) gives
    a driver installed one way a 403 the other way never sees."""
    manifest = yaml.safe_load_all((CHART.parent / "driver" / "rbac.yaml").read_text())
    # The chart names what it creates outside its namespace <namespace>-<release>-driver-…
    # and the rest <release>-agentsysperf-driver…; the manifest calls both
    # agentsysperf-driver….
    prefixes = (f"{NS}-t-driver", "t-agentsysperf-driver")
    chart = {(kind, next((name.removeprefix(p) for p in prefixes if name.startswith(p)), name),
              ns): rules
             for (kind, name, ns), rules in _grants(_docs(), "").items()}
    assert chart == _grants(manifest, "agentsysperf-driver")


def _release(release, namespace, *args):
    """The driver chart rendered as *release* in *namespace*, every RBAC object on."""
    out = subprocess.run(["helm", "template", release, str(CHART), "-n", namespace,
                          "--set", "rbac.imageMode=true", *args],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def _outside(docs, namespace):
    """What a release creates outside its own namespace: the cluster-scoped objects, and
    the balloon-reader Role and binding in rbac.balloonPolicy.namespace."""
    return {(d["kind"], d["metadata"].get("namespace"), d["metadata"]["name"]) for d in docs
            if d["kind"] in ("ClusterRole", "ClusterRoleBinding")
            or d["metadata"].get("namespace") not in (None, namespace)}


def test_one_release_name_in_two_namespaces_shares_no_object_outside_them():
    """<release>-agentsysperf-driver-node-reader and the kube-system
    <release>-agentsysperf-driver-balloon-reader were release-qualified only, so the
    second install of one release name in another namespace failed on objects the first
    one owned."""
    first, second = _release("asp", "team-a"), _release("asp", "team-b")
    assert {k for k, _, _ in _outside(first, "team-a")} == {
        "ClusterRole", "ClusterRoleBinding", "Role", "RoleBinding"}
    assert not _outside(first, "team-a") & _outside(second, "team-b")
    for docs, namespace in ((first, "team-a"), (second, "team-b")):
        roles = {d["metadata"]["name"] for d in docs if d["kind"] in ("Role", "ClusterRole")}
        bindings = [d for d in docs if d["kind"].endswith("Binding")]
        assert {b["roleRef"]["name"] for b in bindings} <= roles
        assert {s["namespace"] for b in bindings for s in b["subjects"]} == {namespace}
    assert {n for _, _, n in _outside(first, "team-a")} == {
        "team-a-asp-driver-node-reader", "team-a-asp-driver-balloon-reader"}


def test_names_outside_the_namespace_stay_within_63_characters_and_apart():
    """The longest namespace (63) and release name (53) Helm accepts. Two namespaces that
    differ only in their last character must still get different names, every time."""
    long_ns = "n" * 50 + "-abcdefghijkl"
    release = "r" * 53

    def names(namespace):
        return {n for _, _, n in _outside(_release(release, namespace), namespace)}

    a, b = names(long_ns), names(long_ns[:-1] + "m")
    assert all(len(n) <= 63 for n in a | b), a | b
    assert sorted(n.split("-")[-2:] for n in a) == [["balloon", "reader"], ["node", "reader"]]
    assert not a & b
    assert names(long_ns) == a, "the same release must get the same names on an upgrade"


@pytest.mark.parametrize("release", ["r" * 53, "asp"], ids=["53-characters", "short"])
def test_the_job_name_fits_the_job_name_label(release):
    """The Job controller copies the Job's name into its pods' job-name label, whose value
    may hold 63 characters. <fullname>-<revision> was 65 for a 53-character release (the
    longest Helm accepts), so such a release's Job would have been refused."""
    out = subprocess.run(["helm", "template", release, str(CHART), "-n", NS],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    (job,) = [d for d in yaml.safe_load_all(out.stdout) if d and d["kind"] == "Job"]
    name = job["metadata"]["name"]
    assert len(name) <= 63 and name.endswith("-1") and not name.endswith("--1"), name
    if release == "asp":
        assert name == "asp-agentsysperf-driver-1", "a short release keeps its full name"


def test_the_downward_api_comes_first_so_later_entries_can_reference_it():
    pod = _job()
    names = [e["name"] for e in pod["containers"][0]["env"]]
    assert names[:4] == ["NODE_NAME", "POD_NAME", "POD_UID", "POD_NAMESPACE"]
    env = _env(pod)
    assert env["AGENTSYSPERF_HOST_ID"] == "$(NODE_NAME)/$(POD_NAME)"
    assert env["AGENTSYSPERF_OWNER_POD_UID"] == "$(POD_UID)"
    assert pod["terminationGracePeriodSeconds"] == 120


def test_a_pinned_ladder_renders_backend_ladders_command_and_sizes_the_pod():
    pod = _ladder("--set", "streams.nodes={master1}", "--set", "streams.rungs={1,8,16}")
    ctr = pod["containers"][0]
    args = ctr["args"]
    assert ctr["command"] == ["agentsysperf"]
    assert args[:3] == ["run-streams", "--rungs", "1,8,16"]
    assert args[args.index("--run-id") + 1] == "t"
    assert args[args.index("--replay") + 1] == "/fixtures/x.jsonl"
    env = _env(pod)
    assert env["AGENTSYSPERF_STREAM_NODE"] == "master1"
    assert env["AGENTSYSPERF_STREAM_PROVISION"] == "image"
    assert env["AGENTSYSPERF_PROXY_AS_IP"] == "1"
    # base + perSlot x the largest rung, and no CPU limit (CFS throttling)
    assert ctr["resources"]["requests"] == {"cpu": "2600m", "memory": "6912Mi"}
    assert "cpu" not in ctr["resources"]["limits"]


def test_pinned_with_no_node_means_the_drivers_own_node():
    env = _env(_ladder())
    assert env["AGENTSYSPERF_STREAM_NODE"] == "$(NODE_NAME)"


def test_spread_round_robins_over_the_named_nodes():
    env = _env(_ladder("--set", "streams.placement=spread", "--set", "streams.nodes={master1,master2}"))
    assert env["AGENTSYSPERF_STREAM_NODES"] == "master1,master2"
    assert "AGENTSYSPERF_STREAM_NODE" not in env


def _with_contract(preset="streams-replay", **keys):
    return ("-f", str(CHART / "presets" / f"{preset}.yaml"),
            "--set-json", f"toolkit.clusterEnvValues={json.dumps({**CONTRACT, **keys})}",
            *(REPLAY if preset == "streams-replay" else ()))


SANDBOX_W1 = {"AGENTSYSPERF_SANDBOX_NODES": '["worker1"]',
              "AGENTSYSPERF_SANDBOX_POOL": "python-pool-worker1"}


def test_the_contract_places_a_ladders_task_pods():
    # Without this the default — the driver's own node — put the sandboxes on the
    # driver node of a role-separated cluster, and only a per-run values file fixed it.
    env = _env(_job(*_with_contract(**SANDBOX_W1)))
    assert env["AGENTSYSPERF_STREAM_NODE"] == "worker1"
    assert env["AGENTSYSPERF_STREAM_POOL"] == "python-pool-worker1"


def test_two_contract_nodes_derive_spread():
    env = _env(_job(*_with_contract(AGENTSYSPERF_SANDBOX_NODES='["worker1","worker2"]')))
    assert env["AGENTSYSPERF_STREAM_NODES"] == "worker1,worker2"
    assert "AGENTSYSPERF_STREAM_NODE" not in env


def test_streams_values_win_over_the_contract():
    env = _env(_job(*_with_contract(**SANDBOX_W1),
                    "--set", "streams.nodes={master1}", "--set", "streams.pool=other"))
    assert env["AGENTSYSPERF_STREAM_NODE"] == "master1"
    assert env["AGENTSYSPERF_STREAM_POOL"] == "other"


def test_a_contract_without_sandbox_keys_renders_as_before():
    env = _env(_job(*_with_contract()))
    assert env["AGENTSYSPERF_STREAM_NODE"] == "$(NODE_NAME)"
    assert env["AGENTSYSPERF_STREAM_POOL"] == ""


def test_a_plain_run_lands_on_the_contracts_sandbox_node():
    assert _env(_job(*_with_contract("tb2-gateway", **SANDBOX_W1)))["AGENTSYSPERF_STREAM_NODE"] == "worker1"
    # With no sandbox node named, a plain run's task pod stays unpinned, as it was.
    assert "AGENTSYSPERF_STREAM_NODE" not in _env(_job(*_with_contract("tb2-gateway")))


def test_pinning_several_contract_nodes_is_refused_naming_the_contract():
    rc, _, err = _render(*_with_contract(AGENTSYSPERF_SANDBOX_NODES='["worker1","worker2"]'),
                         "--set", "streams.placement=pinned")
    assert rc != 0 and "AGENTSYSPERF_SANDBOX_NODES" in err


@pytest.mark.parametrize("args, message", [
    (("--set", "streams.enabled=true", "--set", "streams.placement=lockstep"),
     "multinode_lockstep.sh"),
    (("--set", "streams.enabled=true", "--set", "streams.placement=spread",
      "--set", "streams.nodes={master1}"), "two or more"),
    (("--set", "streams.enabled=true", "--set", "streams.replay="), "streams.model is not set"),
    (("--set", "toolkit.enabled=true",), "--dry-run=server"),
])
def test_what_the_chart_cannot_honour_is_refused_with_the_fix(args, message):
    rc, _, err = _render(*args)
    assert rc != 0 and message in err


def test_the_replay_preset_refuses_to_render_without_a_fixture():
    """The repository ships only a placeholder fixture, and from 2.0 a miss ends the trial;
    a quickstart that rendered without a fixture would run a ladder of nothing but
    misses. The refusal names the fix, not the live-LLM message."""
    rc, _, err = _render("-f", str(CHART / "presets" / "streams-replay.yaml"),
                         "--set-json", f"toolkit.clusterEnvValues={json.dumps(CONTRACT)}")
    assert rc != 0
    assert "ships no fixture" in err and "--record" in err and "streams.replay=" in err
    assert "streams.model is not set" not in err
    assert _render(*_toolkit())[0] == 0


def test_the_toolkit_contract_needs_the_sandbox_namespace():
    rc, _, err = _render(*_toolkit(), namespace="default")
    assert rc != 0 and "install into agent-sandbox-system" in err


def _versioned(version):
    return ("-f", str(CHART / "presets" / "smoke.yaml"), "--set-json",
            "toolkit.clusterEnvValues=" + json.dumps({**CONTRACT, "AGENTSYSPERF_CONTRACT_VERSION": version}))


@pytest.mark.parametrize("version", ["1", 1, "1.3", ""])
def test_a_version_1_contract_renders_as_one_without_the_key(version):
    assert _job(*_versioned(version)) == _job(*_with_contract("smoke"))


def test_another_contract_major_is_refused_naming_both_versions():
    """A contract written for another major may have renamed or redefined keys, which
    this chart would read under their old meaning, without an error."""
    from agentsysperf.cluster_config import CONTRACT_VERSION

    rc, _, err = _render(*_versioned(str(CONTRACT_VERSION + 1)))
    assert rc != 0
    assert f"declares contract version {CONTRACT_VERSION + 1}" in err
    assert f"reads contract version {CONTRACT_VERSION}" in err
    assert _render(*_versioned(str(CONTRACT_VERSION)))[0] == 0   # the chart reads the package's


def test_a_contract_version_that_is_no_version_is_refused():
    rc, _, err = _render(*_versioned("v2"))
    assert rc != 0 and 'AGENTSYSPERF_CONTRACT_VERSION="v2", which is not a contract version' in err


def _without(key, *args):
    contract = {k: v for k, v in CONTRACT.items() if k != key}
    return ("-f", str(CHART / "presets" / "smoke.yaml"),
            "--set-json", f"toolkit.clusterEnvValues={json.dumps(contract)}", *args)


@pytest.mark.parametrize("key", ["AGENTSYSPERF_DRIVER_IMAGE", "AGENTSYSPERF_DRIVER_SA"])
def test_a_contract_without_a_required_key_is_refused_naming_it(key):
    """docs/TOOLKIT_ONBOARDING.md section 3 marks these two keys required."""
    rc, _, err = _render(*_without(key))
    assert rc != 0 and f"asp-cluster-env has no {key}" in err


def test_toolkit_image_stands_in_for_the_contracts_driver_image():
    pod = _job(*_without("AGENTSYSPERF_DRIVER_IMAGE", "--set", "toolkit.image=x:1"))
    assert pod["containers"][0]["image"] == "x:1"
    assert pod["serviceAccountName"] == CONTRACT["AGENTSYSPERF_DRIVER_SA"]


_DEV = ("--set", "devRepoMount.enabled=true", "--set", "devRepoMount.hostPath=/srv/asp/src",
        "--set", "devRepoMount.harborCacheHostPath=/srv/asp/harbor")
_CONTRACT_COPY = {"configMapKeyRef": {"name": "asp-cluster-env", "key": "AGENTSYSPERF_DRIVER_IMAGE",
                                      "optional": True}}


@pytest.mark.parametrize("args, image, contract_copy", [
    ((), "agentsysperf-driver:{version}", None),
    (("--set", "image.tag=mine"), "agentsysperf-driver:mine", None),
    (("--set", "image.repository=reg.example/asp", "--set", "image.tag=mine"), "reg.example/asp:mine", None),
    (_DEV, "python:3.12-slim", None),
    (_with_contract("smoke"), CONTRACT["AGENTSYSPERF_DRIVER_IMAGE"], _CONTRACT_COPY),
    ((*_with_contract("smoke"), "--set", "toolkit.image=agentsysperf-driver:pr-89abcdef"),
     "agentsysperf-driver:pr-89abcdef", _CONTRACT_COPY),
    ((*_with_contract("smoke"), *_DEV), "python:3.12-slim", _CONTRACT_COPY),
])
def test_the_run_records_the_image_its_container_runs_and_the_contracts_beside_it(
        args, image, contract_copy):
    """runs.metadata.provenance.driver_image was the contract's AGENTSYSPERF_DRIVER_IMAGE
    (from envFrom), so a Job run on toolkit.image was stored under the contract's image.
    The Job now names the image its container runs, which wins over the envFrom copy, and
    under the toolkit passes the contract's under its own name, so a mismatch is kept.
    The driver takes the env for the running image only from a chart that sets it,
    which it knows by AGENTSYSPERF_CHART: this chart must be one of those."""
    from agentsysperf.storage.provenance import chart_sets_driver_image

    version = yaml.safe_load((CHART / "Chart.yaml").read_text())["appVersion"]
    pod = _job(*args)
    env = _env(pod)
    assert env["AGENTSYSPERF_DRIVER_IMAGE"] == pod["containers"][0]["image"] == image.format(version=version)
    assert env.get("AGENTSYSPERF_CONTRACT_DRIVER_IMAGE") == contract_copy
    assert chart_sets_driver_image(env["AGENTSYSPERF_CHART"])


def test_under_the_toolkit_a_run_is_only_a_job_wired_to_the_contract():
    docs = _docs(*_toolkit())
    assert [d["kind"] for d in docs] == ["Job"]  # SA + RBAC are the toolkit's, installed once
    pod = docs[0]["spec"]["template"]["spec"]
    ctr = pod["containers"][0]
    assert ctr["image"] == CONTRACT["AGENTSYSPERF_DRIVER_IMAGE"]
    assert ctr["imagePullPolicy"] == "IfNotPresent"
    assert pod["serviceAccountName"] == "asp-runner"
    assert pod["nodeSelector"] == {"agentsysperf.intel.com/images": "mn024-test"}
    assert ctr["envFrom"] == [{"configMapRef": {"name": "asp-cluster-env"}}]
    env = _env(pod)
    assert env["AGENTSYSPERF_STORE_URL"]["secretKeyRef"] == {"name": "asp-pg-dsn", "key": "dsn"}
    assert env["OPENAI_API_KEY"]["secretKeyRef"]["optional"] is True
    assert "volumes" not in pod or all("persistentVolumeClaim" not in v for v in pod["volumes"])


@pytest.mark.parametrize("run_enabled", ["true", "false"])
@pytest.mark.parametrize("store, named", [
    ("postgresql.deploy=true", "postgresql.deploy=true"),
    ("postgresql.url=postgresql://u@db:5432/trial", "postgresql.url"),
    ("postgresql.urlSecret.secretName=trial-dsn", "postgresql.urlSecret.secretName"),
])
def test_under_the_toolkit_a_postgresql_store_is_refused_not_overridden(store, named, run_enabled):
    """The toolkit's Secret is the Job's store. Adding postgresql.deploy=true to a preset
    to keep test rows apart once rendered a bundled server, its Secret and a wait for it,
    while the Job wrote to the shared store. Refused, naming the value and the way to a
    separate store, and without a run too (the bundled server would still come up)."""
    rc, _, err = _render(*_with_contract("smoke"), "--set", store, "--set", f"run.enabled={run_enabled}")
    assert rc != 0
    assert named in err and "--set toolkit.storeSecret=" in err and "asp-pg-dsn" in err


def test_a_separate_store_under_the_toolkit_is_another_store_secret():
    args = (*_with_contract("smoke"), "--set", "toolkit.storeSecret=trial-dsn")
    assert [d["kind"] for d in _docs(*args)] == ["Job"]   # no bundled server beside it
    pod = _job(*args)
    env = _env(pod)
    assert env["AGENTSYSPERF_STORE_URL"]["secretKeyRef"] == {"name": "trial-dsn", "key": "dsn"}
    assert "PGPASSWORD" not in env and "initContainers" not in pod
    # Without the toolkit, postgresql.* is the store, as before.
    standalone = _env(_job("--set", "postgresql.urlSecret.secretName=trial-dsn"))
    assert standalone["AGENTSYSPERF_STORE_URL"]["secretKeyRef"] == {"name": "trial-dsn", "key": "dsn"}


def test_a_toolkit_run_hands_its_task_pods_the_proxy():
    """tb2-gateway's first run: without these the task pod's runtime bootstrap could not
    reach PyPI through the cluster proxy, never answered, and the task errored."""
    pod = _job("-f", str(CHART / "presets" / "tb2-gateway.yaml"),
               "--set-json", f"toolkit.clusterEnvValues={json.dumps(CONTRACT)}")
    env = _env(pod)
    assert env["AGENTSYSPERF_SANDBOX_PROXY_ENV"] == "1" and env["AGENTSYSPERF_PROXY_AS_IP"] == "1"
    assert "AGENTSYSPERF_STREAM_BACKEND" not in env and "AGENTSYSPERF_ENGINE" not in env


@pytest.mark.parametrize("preset", sorted(p.stem for p in (CHART / "presets").glob("*.yaml")))
def test_every_preset_renders_against_the_contract(preset):
    """A preset is what a new user types; one that does not render is a broken quickstart.
    streams-live needs its model and streams-replay its fixture, which the user must name."""
    extra = {"streams-live": ("--set", "streams.model=openai/example"),
             "streams-replay": REPLAY}.get(preset, ())
    rc, _, err = _render("-f", str(CHART / "presets" / f"{preset}.yaml"),
                         "--set-json", f"toolkit.clusterEnvValues={json.dumps(CONTRACT)}", *extra)
    assert rc == 0, err


def test_a_ladder_records_each_rungs_window_unless_told_not_to():
    assert _env(_ladder())["AGENTSYSPERF_STREAM_NODE_WINDOW"] == "1"
    off = _env(_ladder("--set", "streams.nodeWindow=false"))
    assert "AGENTSYSPERF_STREAM_NODE_WINDOW" not in off


TODAYS_ROUTER_TOKEN = {"secretKeyRef": {"name": "sandbox-router-auth", "key": "ROUTER_AUTH_TOKEN",
                                        "optional": False}}


def test_the_router_token_comes_from_the_same_secret_as_before_by_default():
    """agent-sandbox v0.5.x's router Secret, required, with and without the toolkit, and
    under a contract that names no router Secret."""
    assert _env(_job())["SANDBOX_ROUTER_TOKEN"] == TODAYS_ROUTER_TOKEN
    assert _env(_job(*_with_contract("smoke")))["SANDBOX_ROUTER_TOKEN"] == TODAYS_ROUTER_TOKEN


def test_the_contract_names_the_router_token_secret():
    """agent-sandbox v1.x's router takes any ServiceAccount token and creates no Secret,
    so a toolkit on it publishes the Secret that holds one; without these keys the Job
    could not start (CreateContainerConfigError on sandbox-router-auth)."""
    named = _with_contract("smoke", AGENTSYSPERF_ROUTER_TOKEN_SECRET="asp-runner-token",
                           AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY="token")
    assert _env(_job(*named))["SANDBOX_ROUTER_TOKEN"] == {
        "secretKeyRef": {"name": "asp-runner-token", "key": "token", "optional": False}}
    # Each key falls back on its own value.
    name_only = _with_contract("smoke", AGENTSYSPERF_ROUTER_TOKEN_SECRET="asp-runner-token")
    assert _env(_job(*name_only))["SANDBOX_ROUTER_TOKEN"]["secretKeyRef"]["key"] == "ROUTER_AUTH_TOKEN"
    # optional and enabled stay the values' own.
    assert _env(_job(*named, "--set", "router.token.optional=true"))[
        "SANDBOX_ROUTER_TOKEN"]["secretKeyRef"]["optional"] is True
    assert "SANDBOX_ROUTER_TOKEN" not in _env(_job(*named, "--set", "router.token.enabled=false"))


def test_without_the_toolkit_the_router_token_is_the_values_and_never_the_contracts():
    pod = _job("--set", "router.token.secretName=mine", "--set", "router.token.secretKey=k",
               "--set-json", 'toolkit.clusterEnvValues={"AGENTSYSPERF_ROUTER_TOKEN_SECRET":"x"}')
    assert _env(pod)["SANDBOX_ROUTER_TOKEN"]["secretKeyRef"] == {
        "name": "mine", "key": "k", "optional": False}


def test_every_job_names_the_chart_and_release_that_rendered_it():
    env = _env(_job())
    assert env["AGENTSYSPERF_CHART"] == "agentsysperf-driver-0.2.8"
    assert env["AGENTSYSPERF_RELEASE"] == "t/1"


def test_the_chart_and_the_launcher_name_the_toolkit_engine_the_2_0_way():
    """--engine k8s-sandbox and AGENTSYSPERF_ENGINE=k8s-sandbox, which select the engine the
    pre-2.0 spellings (--environment sandbox, AGENTSYSPERF_STREAM_BACKEND=sandbox) select,
    and those are still accepted. Covers the launcher's own argv too."""
    from agentsysperf.engines import resolve_engine
    from agentsysperf.launch import k8s_jobs
    from agentsysperf.launch.presets import LAUNCH_PRESETS

    env = {k: v for k, v in _env(_ladder()).items() if isinstance(v, str)}
    assert env["AGENTSYSPERF_ENGINE"] == "k8s-sandbox" and "AGENTSYSPERF_STREAM_BACKEND" not in env
    choice = resolve_engine("run-streams", environ=env)
    assert (choice.name, choice.source) == ("k8s-sandbox", "AGENTSYSPERF_ENGINE")
    assert resolve_engine("run-streams",
                          environ={"AGENTSYSPERF_STREAM_BACKEND": "sandbox"}).name == choice.name
    run_args = _job("-f", str(CHART / "presets" / "tb2-gateway.yaml"),
                    "--set-json", f"toolkit.clusterEnvValues={json.dumps(CONTRACT)}")["containers"][0]["args"]
    for argv in (run_args, k8s_jobs._TB2_ARGS, LAUNCH_PRESETS["scored"].argv):
        argv = list(argv)
        assert "--environment" not in argv, argv
        assert argv[argv.index("--engine") + 1] == "k8s-sandbox", argv
        assert argv[argv.index("--sandbox-provision") + 1] == "image", argv
    assert resolve_engine("run", engine="k8s-sandbox", environ={}).name == \
        resolve_engine("run", environment="sandbox", environ={}).name == "k8s-sandbox"


_ENGINE_ENV = ("AGENTSYSPERF_ENGINE", "AGENTSYSPERF_STREAM_BACKEND")
_ENGINE_FLAGS = ("--engine", "-e", "--environment")


@pytest.mark.parametrize("preset", ["tb2-gateway", "streams-replay", "streams-live"])
def test_a_toolkit_job_carries_exactly_one_engine_selector(preset):
    """Two selectors at one tier that name different engines are refused, and a flag hides
    the variables, so a second one in the Job would be a refusal or a silent override.
    The toolkit contract (envFrom) sets no engine variable; the Job's own env and args
    are the rest."""
    extra = {"streams-live": ("--set", "streams.model=openai/example"),
             "streams-replay": REPLAY}.get(preset, ())
    container = _job("-f", str(CHART / "presets" / f"{preset}.yaml"),
                     "--set-json", f"toolkit.clusterEnvValues={json.dumps(CONTRACT)}",
                     *extra)["containers"][0]
    named = [e["name"] for e in container["env"] if e["name"] in _ENGINE_ENV]
    flags = [a for a in container["args"] if a in _ENGINE_FLAGS]
    assert len(named) + len(flags) == 1, (named, flags)
    assert not set(CONTRACT) & set(_ENGINE_ENV)


def _notes(tmp_path, *args):
    """The chart's NOTES as `helm install` prints them. `helm template` renders no NOTES
    and a client-side --dry-run still asks for a cluster, so a copy of the chart wraps
    NOTES.txt in a named template and renders it into a ConfigMap."""
    chart = tmp_path / "chart"
    shutil.copytree(CHART, chart)
    notes = chart / "templates" / "NOTES.txt"
    (chart / "templates" / "_notes_under_test.tpl").write_text(
        '{{- define "notes-under-test" -}}\n' + notes.read_text() + "\n{{- end -}}\n")
    notes.unlink()
    (chart / "templates" / "notes-under-test.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata: {name: notes}\n"
        'data:\n  text: {{ include "notes-under-test" . | toJson }}\n')
    out = subprocess.run(["helm", "template", "t", str(chart), "-n", NS,
                          "--show-only", "templates/notes-under-test.yaml", *args],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return yaml.safe_load(out.stdout)["data"]["text"]


HOSTPATH = ("--set", "persistence.mode=hostPath", "--set", "nodeName=node-a",
            "--set", "persistence.hostPath.results=/srv/asp/store",
            "--set", "persistence.hostPath.harborCache=/srv/asp/harbor")


def test_hostpath_notes_promise_dashboard_rows_only_when_the_rows_land_there(tmp_path):
    """The replay recipe (toolkit store + hostPath for the fixture) printed both "Results
    go to the toolkit's result store" and "the run appears in the dashboard with no
    import step" for the hostPath directory, which received no row."""
    def flat(*args):
        return " ".join(_notes(*args).split())

    plain = flat(tmp_path / "plain", *HOSTPATH)
    assert "the run appears in the dashboard with no import step" in plain
    assert "NOT into" not in plain

    toolkit = flat(tmp_path / "toolkit", *_with_contract(), *HOSTPATH)
    assert "Results go to the toolkit's result store (Secret asp-pg-dsn)" in toolkit
    assert "no import step" not in toolkit
    assert "(Secret asp-pg-dsn), so the rows go there, NOT into /srv/asp/store" in toolkit

    standalone = flat(tmp_path / "pg", *HOSTPATH, "--set", "postgresql.urlSecret.secretName=trial-dsn")
    assert "no import step" not in standalone
    assert "(postgresql.*), so the rows go there, NOT into /srv/asp/store" in standalone


def test_notes_do_not_offer_kubectl_get_jobs_as_a_run_history(tmp_path):
    """Measured: after `helm upgrade --reuse-values`, the previous revision's Job was
    NotFound. Helm deletes what the new manifest no longer has, so the Jobs never
    accumulate, and an upgrade during a run deletes the running Job."""
    notes = " ".join(_notes(tmp_path).split())
    assert "reads as a run history" not in notes
    assert "DELETES this one" in notes and "an upgrade during a run stops that run" in notes


@pytest.mark.parametrize("mode", ["image", "dev"])
def test_the_job_sets_the_network_probe_switches_itself(mode):
    """Dev mode runs a stock python image that carries neither ENV, so the Job sets both
    rather than relying on the driver image."""
    dev = ("--set", "devRepoMount.enabled=true", "--set", "devRepoMount.hostPath=/srv/asp/src",
           "--set", "devRepoMount.harborCacheHostPath=/srv/asp/harbor") if mode == "dev" else ()
    env = _env(_job(*dev))
    assert env["AWS_EC2_METADATA_DISABLED"] == "true"
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


# ─── sandboxEgress: what the task pods may reach ─────────────────────────────────

EGRESS = ("--set", "run.enabled=false", "--set", "sandboxEgress.enabled=true")
PROXY = ("--set-json", 'sandboxEgress.proxyCidrs=["10.0.0.0/8"]',
         "--set-json", "sandboxEgress.proxyPorts=[912]")
PUBLIC = ("--set", "sandboxEgress.publicInternet=true")
RESOLVERS = ("--set-json", 'sandboxEgress.nameserverCidrs=["8.8.8.8/32"]')


def _policies(*args):
    return [d for d in _docs(*args) if d["kind"] == "NetworkPolicy"]


def _selects(selector, labels):
    """NetworkPolicy podSelector semantics for the two forms used here."""
    if any(labels.get(k) != v for k, v in selector.get("matchLabels", {}).items()):
        return False
    for e in selector.get("matchExpressions", []):
        assert e["operator"] == "Exists", e
        if e["key"] not in labels:
            return False
    return True


@pytest.mark.parametrize("args", [(), ("--set", "run.enabled=false"), _toolkit(),
                                  ("--set", "streams.enabled=true", *REPLAY)],
                         ids=["run", "rbac-only", "toolkit", "ladder"])
def test_no_egress_policy_unless_asked_so_a_cluster_without_the_toolkit_renders_as_before(args):
    """On a cluster where nothing else selects the task pods, the first egress policy that
    does would close their egress to what it lists. So it is never on by default."""
    assert not _policies(*args)


@pytest.mark.parametrize("allow", [PROXY, PUBLIC, RESOLVERS, PROXY + PUBLIC + RESOLVERS],
                         ids=["proxy", "public", "resolvers", "all"])
def test_the_task_pods_never_get_the_clusters_resolver(allow):
    """The cluster resolver answers every internal Service name, and the task pods run
    agent-written code. No rule may reach kube-dns or NodeLocal DNSCache, and none may be
    an allow-all (a rule without `to`)."""
    (np,) = _policies(*EGRESS, *allow)
    assert np["metadata"]["name"] == "t-agentsysperf-driver-sandbox-egress"
    spec = np["spec"]
    assert spec["policyTypes"] == ["Egress"] and "ingress" not in spec
    for rule in spec["egress"]:
        assert rule.get("to"), rule
        for peer in rule["to"]:
            assert "podSelector" not in peer and "namespaceSelector" not in peer, peer
            assert peer["ipBlock"]["cidr"] != "169.254.25.10/32", peer


def test_behind_a_proxy_only_the_proxy_is_reachable():
    (np,) = _policies(*EGRESS, *PROXY)
    assert np["spec"]["egress"] == [{"to": [{"ipBlock": {"cidr": "10.0.0.0/8"}}],
                                     "ports": [{"port": 912, "protocol": "TCP"}]}]


def test_named_resolvers_get_port_53_and_nothing_else():
    (np,) = _policies(*EGRESS, *RESOLVERS)
    assert np["spec"]["egress"] == [{"to": [{"ipBlock": {"cidr": "8.8.8.8/32"}}],
                                     "ports": [{"port": 53, "protocol": "UDP"},
                                               {"port": 53, "protocol": "TCP"}]}]


def test_public_internet_leaves_out_private_link_local_and_cgnat_ranges():
    """The Agent Toolkit's own containment, for a cluster without the toolkit."""
    (np,) = _policies(*EGRESS, *PUBLIC)
    (rule,) = np["spec"]["egress"]
    assert "ports" not in rule
    v4, v6 = rule["to"]
    assert v4["ipBlock"] == {"cidr": "0.0.0.0/0", "except": [
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10"]}
    assert v6["ipBlock"] == {"cidr": "::/0", "except": ["fc00::/7", "fe80::/10"]}


def test_enabled_with_nothing_to_allow_is_refused():
    """It would close the task pods' egress entirely: the runtime never answers."""
    rc, _, err = _render(*EGRESS)
    assert rc != 0 and "nothing to allow" in err


@pytest.mark.parametrize("value", ['["10.0.0.10/32"]', "[]"], ids=["a-resolver", "kube-dns-only"])
def test_a_chosen_dns_allow_is_refused_naming_what_replaces_it(value):
    rc, _, err = _render(*EGRESS, *PROXY, "--set-json", f"sandboxEgress.dnsCidrs={value}")
    assert rc != 0 and "dnsCidrs is gone" in err
    assert "proxyCidrs" in err and "AGENTSYSPERF_SANDBOX_NAMESERVERS" in err


def test_an_upgrade_that_reuses_rc3s_default_dns_allow_still_renders_without_dns():
    """`helm upgrade --reuse-values` carries rc3's dnsCidrs default into the release; it is
    ignored, and the cluster's resolver is not opened."""
    (np,) = _policies(*EGRESS, *PROXY, "--set-json", 'sandboxEgress.dnsCidrs=["169.254.25.10/32"]')
    assert np["spec"]["egress"] == [{"to": [{"ipBlock": {"cidr": "10.0.0.0/8"}}],
                                     "ports": [{"port": 912, "protocol": "TCP"}]}]


def test_the_proxy_rule_opens_only_the_proxys_ports_on_its_cidrs():
    (np,) = _policies(*EGRESS, *PROXY, "--set-json", 'sandboxEgress.proxyPorts=[912, "3128"]')
    (proxy,) = np["spec"]["egress"]
    assert proxy == {"to": [{"ipBlock": {"cidr": "10.0.0.0/8"}}],
                     "ports": [{"port": 912, "protocol": "TCP"}, {"port": 3128, "protocol": "TCP"}]}


@pytest.mark.parametrize("half", [PROXY[:2], PROXY[2:]], ids=["cidrs-only", "ports-only"])
def test_proxy_cidrs_and_ports_are_refused_apart(half):
    """CIDRs without a port would open every port on them; ports without CIDRs nothing."""
    rc, _, err = _render(*EGRESS, *half)
    assert rc != 0 and "proxyCidrs and proxyPorts together" in err


def test_the_egress_policy_goes_where_the_task_pods_are():
    rc, _, err = _render(*EGRESS, namespace="default")
    assert rc != 0 and "sandboxEgress.enabled: install into agent-sandbox-system" in err


def test_the_egress_policy_selects_the_task_pods_and_never_the_driver():
    """The driver Job carries managed-by=agentsysperf too: selected, its egress would be
    cut to DNS and the proxy. sandbox-name-hash, which the controller stamps on Sandbox
    pods only, keeps it out. The labels are the ones the code really puts on its pods."""
    from agentsysperf.benchmarks.environments.sandbox import TASK_POD_LABELS

    (np,) = _policies("--set", "sandboxEgress.enabled=true", *PUBLIC)
    selector = np["spec"]["podSelector"]
    task_pod = {**TASK_POD_LABELS, "agents.x-k8s.io/sandbox-name-hash": "a1b2c3"}
    assert _selects(selector, task_pod)
    (job,) = [d for d in _docs("--set", "sandboxEgress.enabled=true", *PUBLIC) if d["kind"] == "Job"]
    assert not _selects(selector, job["spec"]["template"]["metadata"]["labels"])
    # the toolkit's own pool pods are not AgentSysPerf's to open up
    assert not _selects(selector, {"agents.x-k8s.io/sandbox-name-hash": "a1b2c3",
                                   "app.kubernetes.io/managed-by": "agentic-ai-stack"})


def _args(*args):
    return _job(*args)["containers"][0]["args"]


def _model(args):
    assert args.count("--model") <= 1, args
    return args[args.index("--model") + 1] if "--model" in args else None


def test_tb2_gateway_calls_the_classic_gateways_model_unless_the_contract_names_one():
    """The model is a cluster fact: the classic GenAI gateway serves the Hugging Face name,
    the Intel Agent Toolkit's LiteLLM a catalog id. The contract's AGENTSYSPERF_LLM_MODEL
    names it; without one the preset's run.defaultModel keeps the classic cluster running."""
    classic = _args(*_with_contract("tb2-gateway"))
    assert _model(classic) == "openai/Qwen/Qwen2.5-Coder-14B-Instruct"
    assert _model(_args(*_with_contract("tb2-gateway", AGENTSYSPERF_LLM_MODEL="openai/qwen2-5-coder-14b"))) \
        == "openai/qwen2-5-coder-14b"
    assert _model(_args(*_with_contract("tb2-gateway"),
                        "--set", "run.defaultModel=openai/qwen2-5-coder-14b")) == "openai/qwen2-5-coder-14b"
    # Everything but the model is the preset's run, as before.
    assert classic[:classic.index("--model")] == [
        "run", "-b", "terminal-bench", "--tasks", "fix-git", "--agent", "litellm",
        "--engine", "k8s-sandbox", "--sandbox-provision", "image",
        "--measurement-profile", "cluster", "--timeout", "1800", "--max-turns", "200"]


@pytest.mark.parametrize("given", [["--model", "openai/mine"], ["--model=openai/mine"]])
def test_a_model_in_run_args_wins_over_the_contract_and_the_preset(given):
    args = ["run", "-b", "terminal-bench", "--agent", "litellm", *given]
    got = _args(*_with_contract("tb2-gateway", AGENTSYSPERF_LLM_MODEL="openai/qwen2-5-coder-14b"),
                "--set-json", f"run.args={json.dumps(args)}")
    assert got == args


def test_a_run_without_a_default_model_gets_no_model_appended():
    """run.defaultModel is "" by default: the smoke preset, the chart's default run and any
    run.args of one's own are left as they were, contract model or not."""
    assert "--model" not in _args()
    assert "--model" not in _args(*_with_contract("smoke", AGENTSYSPERF_LLM_MODEL="openai/qwen2-5-coder-14b"))


def test_notes_print_the_command_the_job_runs(tmp_path):
    notes = " ".join(_notes(tmp_path, *_with_contract("tb2-gateway", AGENTSYSPERF_LLM_MODEL="openai/x")).split())
    assert "--max-turns 200 --model openai/x" in notes


# ─── the driver runs as a non-root user ─────────────────────────────────────────────

OWN_STORE = ("--set", "persistence.mode=hostPath", "--set", "persistence.hostPath.results=/r",
            "--set", "persistence.hostPath.harborCache=/h")


def test_the_driver_runs_unprivileged_by_default():
    pod = _job()
    assert pod["securityContext"] == {"runAsNonRoot": True, "runAsUser": 10001,
                                      "runAsGroup": 10001, "fsGroup": 10001,
                                      "seccompProfile": {"type": "RuntimeDefault"}}
    assert pod["containers"][0]["securityContext"] == {"allowPrivilegeEscalation": False,
                                                       "capabilities": {"drop": ["ALL"]}}


def test_under_hostpath_the_driver_runs_as_the_directorys_owner():
    """The directories are the operator's: as root by default, as before, keeping root's
    capabilities so it can write files it does not own; as their owner when named."""
    pod = _job(*OWN_STORE)
    assert pod["securityContext"]["runAsUser"] == 0 and pod["securityContext"]["runAsNonRoot"] is False
    assert "capabilities" not in pod["containers"][0]["securityContext"]
    pod = _job(*OWN_STORE, "--set", "persistence.hostPathRunAs=1000:100")
    sc = pod["securityContext"]
    assert (sc["runAsUser"], sc["runAsGroup"], sc["runAsNonRoot"]) == (1000, 100, True)
    assert "fsGroup" not in sc
    assert pod["containers"][0]["securityContext"]["capabilities"] == {"drop": ["ALL"]}


def test_under_hostpath_home_is_writable_whatever_the_uid():
    pod = _job(*OWN_STORE, "--set", "persistence.hostPathRunAs=1000:100")
    mounts = {m["mountPath"]: m["name"] for m in pod["containers"][0]["volumeMounts"]}
    assert mounts["/work/harbor-home"] == "home"
    assert {"name": "home", "emptyDir": {}} in pod["volumes"]


def test_dev_mode_runs_as_the_checkouts_owner():
    """The checkout is the operator's, often under a 0750 home directory the image's
    non-root user cannot enter: dev mode runs as persistence.hostPathRunAs, root by default."""
    dev = ("--set", "devRepoMount.enabled=true", "--set", "devRepoMount.hostPath=/srv/op/asp",
           "--set", "devRepoMount.harborCacheHostPath=/srv/op/harbor")
    sc = _job(*dev)["securityContext"]
    assert (sc["runAsUser"], sc["runAsNonRoot"]) == (0, False)
    sc = _job(*dev, "--set", "persistence.hostPathRunAs=1000:1000")["securityContext"]
    assert (sc["runAsUser"], sc["runAsGroup"], sc["runAsNonRoot"]) == (1000, 1000, True)


def test_a_hostpath_owner_that_is_not_uid_gid_is_refused():
    rc, _, err = _render(*OWN_STORE, "--set", "persistence.hostPathRunAs=operator")
    assert rc != 0 and "hostPathRunAs must be uid:gid" in err
