#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The dashboard's experiments: closed packages, rendered from the real chart, one at a time.

No cluster: the Kubernetes APIs, the lease and the store are stubs. Rendering uses the real
``helm template`` on the real chart (skipped without helm), because an experiment that drifts
from ``helm install -f presets/<x>.yaml`` is the failure this module exists to prevent.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.parse import urlsplit

import pytest
import yaml

from agentsysperf.launch import k8s_jobs as K
from agentsysperf.launch.packages import PACKAGES

CHART = Path(__file__).resolve().parents[3] / "deploy" / "chart"
DASH_CHART = CHART.parent / "dashboard" / "chart"
INGRESS_NGINX = "k8s.io/ingress-nginx"
CONTRACT = {"AGENTSYSPERF_DRIVER_IMAGE": "agentsysperf-driver:t", "AGENTSYSPERF_DRIVER_SA": "asp-runner",
            "AGENTSYSPERF_SANDBOX_NODES": '["worker1", "worker2"]',
            "AGENTSYSPERF_SANDBOX_POOL": "python-pool-worker1",
            "AGENTSYSPERF_NODE_SELECTOR": '{"agentsysperf.intel.com/images": "t", "agentsysperf.intel.com/driver": "true"}',
            "AGENTSYSPERF_PROFILE": "example-cluster sha=abc commit=def"}
needs_helm = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_CHART_DIR", str(CHART))
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_NAMESPACE", "agent-sandbox-system")
    monkeypatch.delenv("AGENTSYSPERF_LAUNCH_LIVE_MODEL", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", raising=False)
    monkeypatch.setattr(K.lease, "current", lambda api=None: None)   # no lease held


def _job(name, *, active=0, succeeded=0, failed=0, package="ladder", run_id="r"):
    return NS(metadata=NS(name=name, deletion_timestamp=None,
                          labels={K.EXPERIMENT_LABEL: "true", K.PACKAGE_LABEL: package},
                          annotations={K.RUN_ID_ANNOTATION: run_id, K.CHOICES_ANNOTATION: "{}"},
                          creation_timestamp=datetime.now(timezone.utc)),
              status=NS(active=active, succeeded=succeeded, failed=failed,
                        start_time=datetime.now(timezone.utc), completion_time=None))


class _Batch:
    def __init__(self, jobs=()):
        self.jobs, self.created = list(jobs), []

    def list_namespaced_job(self, ns, label_selector):
        return NS(items=self.jobs if label_selector == f"{K.EXPERIMENT_LABEL}=true" else [])

    def create_namespaced_job(self, ns, body):
        self.created.append((ns, body))


class _Core:
    def read_namespaced_config_map(self, name, ns):
        assert (name, ns) == ("asp-cluster-env", "agent-sandbox-system")
        return NS(data=CONTRACT)


def _env_of(job):
    return {e["name"]: e.get("value") for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}


@needs_helm
@pytest.mark.parametrize("key, picked", [
    ("smoke", {}), ("characterize", {}), ("characterize", {"task": "regex-chess", "agent": "live"}),
    ("ladder", {}), ("ladder", {"rungs": "full"}),
])
def test_every_experiment_renders_from_the_chart_as_a_labelled_bounded_job(key, picked, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_LIVE_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct")
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", "/work/results/fixture.jsonl")
    package = PACKAGES[key]
    name, run_id = K.mint(package, picked, now=1)
    job = K.render_job(package, picked, name, run_id, CONTRACT, requester="10.0.0.9")
    assert job["kind"] == "Job" and job["metadata"]["labels"][K.EXPERIMENT_LABEL] == "true"
    assert job["metadata"]["annotations"][K.RUN_ID_ANNOTATION] == run_id
    assert not run_id.startswith("demo_") and run_id.startswith(key)
    assert job["spec"]["activeDeadlineSeconds"] == package.deadline_s
    pod = job["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == "asp-runner"
    # The run records the image its container runs: here the contract's.
    assert pod["containers"][0]["image"] == CONTRACT["AGENTSYSPERF_DRIVER_IMAGE"]
    assert _env_of(job)["AGENTSYSPERF_DRIVER_IMAGE"] == CONTRACT["AGENTSYSPERF_DRIVER_IMAGE"]
    # placement comes from the contract, never from the launcher
    assert pod["nodeSelector"]["agentsysperf.intel.com/driver"] == "true"
    env = _env_of(job)
    experiment = json.loads(env["AGENTSYSPERF_EXPERIMENT"])
    assert experiment["package"] == key and experiment["requested_by"] == "10.0.0.9"
    # The 2.0 spelling and one of it, where the experiment runs on k8s-sandbox; smoke is
    # synthetic_cpu, which runs on host and names no engine.
    args = pod["containers"][0]["args"]
    selectors = ([a for a in args if a in ("--engine", "-e", "--environment")]
                 + [n for n in env if n in ("AGENTSYSPERF_ENGINE", "AGENTSYSPERF_STREAM_BACKEND")])
    if key == "smoke":
        assert selectors == []
    elif package.kind == "run":
        assert selectors == ["--engine"] and args[args.index("--engine") + 1] == "k8s-sandbox"
    else:
        assert selectors == ["AGENTSYSPERF_ENGINE"] and env["AGENTSYSPERF_ENGINE"] == "k8s-sandbox"
    if package.kind == "run":
        assert args[args.index("--run-id") + 1] == run_id
        if picked.get("agent") == "live":
            assert "openai/Qwen/Qwen2.5-Coder-14B-Instruct" in args and "litellm" in args
        else:
            assert "--model" not in args
    else:
        assert env["AGENTSYSPERF_STREAM_NODES"] == "worker1,worker2"
        assert env["AGENTSYSPERF_STREAM_POOL"] == "python-pool-worker1"
        rungs = json.loads(env.get("AGENTSYSPERF_STREAM_RUNGS") or "null") if "AGENTSYSPERF_STREAM_RUNGS" in env else None
        args = pod["containers"][0]["args"]
        assert args[args.index("--rungs") + 1] == ",".join(map(str, K.RUNGS[picked.get("rungs", "quick")]))
        assert args[args.index("--replay") + 1] == "/work/results/fixture.jsonl"


@needs_helm
def test_an_experiment_takes_the_router_token_secret_the_contract_names():
    """The page renders the chart with the contract as values, so a toolkit whose router
    authenticates with a ServiceAccount token needs no launcher setting of its own."""
    def router_token(contract):
        name, run_id = K.mint(PACKAGES["smoke"], {}, now=1)
        job = K.render_job(PACKAGES["smoke"], {}, name, run_id, contract)
        (env,) = [e for e in job["spec"]["template"]["spec"]["containers"][0]["env"]
                  if e["name"] == "SANDBOX_ROUTER_TOKEN"]
        return env["valueFrom"]["secretKeyRef"]

    assert router_token(CONTRACT) == {"name": "sandbox-router-auth", "key": "ROUTER_AUTH_TOKEN",
                                      "optional": False}
    assert router_token({**CONTRACT, "AGENTSYSPERF_ROUTER_TOKEN_SECRET": "asp-runner-token",
                         "AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY": "token"}) == {
        "name": "asp-runner-token", "key": "token", "optional": False}


@needs_helm
@pytest.mark.parametrize("agent, model", [("noop", None), ("live", "openai/Qwen/Qwen2.5-Coder-14B-Instruct")])
def test_a_characterized_task_calls_the_model_the_launcher_names_and_no_other(agent, model, monkeypatch):
    """The launcher hands the chart the whole argv. The tb2-gateway preset's fallback model
    (run.defaultModel) and the contract's AGENTSYSPERF_LLM_MODEL would otherwise add a
    model to the noop agent's run, or a second one to the live one's."""
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_LIVE_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct")
    package, picked = PACKAGES["characterize"], {"agent": agent}
    name, run_id = K.mint(package, picked, now=1)
    contract = {**CONTRACT, "AGENTSYSPERF_LLM_MODEL": "openai/qwen2-5-coder-14b"}
    args = K.render_job(package, picked, name, run_id, contract)["spec"]["template"]["spec"][
        "containers"][0]["args"]
    assert args.count("--model") == (1 if model else 0)
    assert model is None or args[args.index("--model") + 1] == model


def test_the_run_id_names_the_experiment_and_its_choices_and_the_job_name_stays_short():
    assert K.mint(PACKAGES["ladder"], {"rungs": "full"}, now=5) == ("exp-ladder-5", "ladder_full_5")
    assert K.mint(PACKAGES["characterize"], {}, now=5)[1] == "characterize_fix-git_noop_5"


def _longest(package):
    return {c.key: max(c.options, key=lambda o: len(o.key)).key for c in package.choices}


@needs_helm
@pytest.mark.parametrize("key", sorted(PACKAGES))
def test_the_longest_choices_still_fit_every_kubernetes_name_and_label(key, monkeypatch):
    # video-processing + the chart's -agentsysperf-driver-1 suffix once made a pod-template
    # label of 64 characters, and the API server refused the Job when Start was pressed.
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_LIVE_MODEL", "Qwen/Qwen2.5-Coder-14B-Instruct")
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", "/work/results/fixture.jsonl")
    package = PACKAGES[key]; picked = _longest(package)
    name, run_id = K.mint(package, picked, now=1791598063)
    job = K.render_job(package, picked, name, run_id, CONTRACT)
    assert len(job["metadata"]["name"]) <= 63
    for where in (job["metadata"], job["spec"]["template"]["metadata"]):
        for k, v in (where.get("labels") or {}).items():
            assert len(v) <= 63, f"label {k}={v!r} is {len(v)} chars"


def test_a_replay_ladder_is_unavailable_until_the_operator_names_a_fixture(monkeypatch):
    """The driver image ships no fixture, and the chart refuses the replay preset without
    one, so the page must say so before Start rather than fail in helm."""
    why = K.unavailable(PACKAGES["ladder"], {})
    assert why and "launch.jobs.replayFixture" in why and "ships none" in why
    batch = _Batch()
    got = K.launch("ladder", apis=(_Core(), batch))
    assert isinstance(got, K.Rejection) and "replay fixture" in got.reason and batch.created == []
    assert K.unavailable(PACKAGES["smoke"], {}) is None
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", "/work/results/fixture.jsonl")
    assert K.unavailable(PACKAGES["ladder"], {}) is None


def test_a_start_is_refused_while_a_driver_holds_the_lease(monkeypatch):
    monkeypatch.setattr(K.lease, "current", lambda api=None: {
        "holder": "ladder_full_1791600000", "since": None, "renewed": None, "expired": False})
    batch = _Batch()
    got = K.launch("smoke", apis=(_Core(), batch))
    assert isinstance(got, K.Rejection) and "ladder_full_1791600000" in got.reason
    assert batch.created == []


def test_a_start_is_refused_while_an_experiment_job_is_in_flight():
    batch = _Batch([_job("exp-ladder-quick-1", active=1)])
    got = K.launch("smoke", apis=(_Core(), batch))
    assert isinstance(got, K.Rejection) and "in flight" in got.reason


def test_a_finished_experiment_and_an_expired_lease_do_not_block(monkeypatch):
    monkeypatch.setattr(K.lease, "current", lambda api=None: {
        "holder": "died", "since": None, "renewed": None, "expired": True})
    batch = _Batch([_job("old", succeeded=1), _job("older", failed=1)])
    monkeypatch.setattr(K, "render_job", lambda p, c, n, r, ct, requester="": {"metadata": {"name": n}})
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", "/work/results/fixture.jsonl")
    got = K.launch("ladder", {"rungs": "standard"}, apis=(_Core(), batch))
    assert got["package"] == "ladder" and got["choices"] == {"rungs": "standard"}
    assert got["run_id"].startswith("ladder_standard_")
    assert len(batch.created) == 1


def test_a_live_agent_is_not_offered_without_a_gateway_model():
    got = K.launch("characterize", {"agent": "live"}, apis=(_Core(), _Batch()))
    assert isinstance(got, K.Rejection) and "gateway model" in got.reason


def test_unknown_experiments_and_choices_cannot_start_anything():
    assert isinstance(K.launch("rm -rf /", apis=(_Core(), _Batch())), K.Rejection)
    got = K.launch("ladder", {"rungs": "1,2,3"}, apis=(_Core(), _Batch()))
    assert isinstance(got, K.Rejection) and "no option" in got.reason


class _KubeAPI(BaseHTTPRequestHandler):
    """The two requests helm's ``lookup`` of an IngressClass makes: the group's discovery
    document, then the object. ``server.classes`` maps a class name to its controller."""

    def _reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path, group = urlsplit(self.path).path, "/apis/networking.k8s.io/v1"
        if path == group:
            return self._reply(200, {"kind": "APIResourceList", "apiVersion": "v1",
                                     "groupVersion": "networking.k8s.io/v1",
                                     "resources": [{"name": "ingressclasses", "singularName": "ingressclass",
                                                    "namespaced": False, "kind": "IngressClass",
                                                    "verbs": ["get", "list"]}]})
        if self.server.forbidden and path.startswith(f"{group}/ingressclasses/"):
            return self._reply(403, {"kind": "Status", "apiVersion": "v1", "status": "Failure",
                                     "reason": "Forbidden", "code": 403,
                                     "message": "ingressclasses.networking.k8s.io is forbidden"})
        for name, controller in self.server.classes.items():
            if path == f"{group}/ingressclasses/{name}":
                return self._reply(200, {"apiVersion": "networking.k8s.io/v1", "kind": "IngressClass",
                                         "metadata": {"name": name}, "spec": {"controller": controller}})
        return self._reply(404, {"kind": "Status", "apiVersion": "v1", "status": "Failure",
                                 "reason": "NotFound", "code": 404, "message": "not found"})

    def log_message(self, *args):
        pass


@pytest.fixture
def kube_api(tmp_path):
    """A stand-in API server holding the classic cluster's IngressClass, and a kubeconfig
    for it. ``helm template --dry-run=server`` then looks classes up there, as an install
    does against the cluster; a test edits ``.classes`` for another cluster."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _KubeAPI)
    server.classes, server.forbidden = {"nginx": INGRESS_NGINX}, False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text(json.dumps({
        "apiVersion": "v1", "kind": "Config", "current-context": "stub",
        "clusters": [{"name": "stub", "cluster": {"server": f"http://127.0.0.1:{server.server_address[1]}"}}],
        "users": [{"name": "stub", "user": {}}],
        "contexts": [{"name": "stub", "context": {"cluster": "stub", "user": "stub"}}]}))
    kubeconfig.chmod(0o600)
    yield NS(server=server, classes=server.classes, kubeconfig=kubeconfig)
    server.shutdown()
    server.server_close()


def _render_dashboard(release, namespace, *args, api=None):
    """``helm template`` of the dashboard chart; with *api*, against that API server."""
    cmd = ["helm", "template", release, str(DASH_CHART), "-n", namespace, *args]
    if api is not None:
        cmd += ["--dry-run=server", "--kubeconfig", str(api.kubeconfig)]
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("http_proxy", "https_proxy", "all_proxy") and k != "KUBECONFIG"}
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


@needs_helm
def test_every_variable_the_dashboard_chart_sets_is_read_by_the_package(kube_api):
    """A value that renders into the dashboard pod but that no code reads is a knob that
    does nothing (`launch.jobs.spreadNodes` was one). Render with every optional block on
    and look each AGENTSYSPERF_* name up in the package source."""
    out = _render_dashboard("d", "default", "--set", "launch.jobs.enabled=true",
                            "--set", "ingress.basicAuth.secretName=auth",
                            "--set", "postgresql.url=postgresql://u@h/db", api=kube_api)
    assert out.returncode == 0, out.stderr
    names = set(re.findall(r"- name: (AGENTSYSPERF_\w+)", out.stdout))
    assert "AGENTSYSPERF_LAUNCH_JOBS" in names, "the launch block did not render"
    pkg = Path(K.__file__).resolve().parents[1]
    source = "\n".join(p.read_text() for p in pkg.rglob("*.py") if not p.name.startswith("test_"))
    unread = sorted(n for n in names if not re.search(rf"\b{n}\b", source))
    assert not unread, f"the dashboard chart sets {unread}, which nothing in the package reads"


def _dashboard(api, release, namespace, *args):
    """The dashboard chart rendered with every RBAC object on (the launch Role too), on a
    cluster whose ingress-nginx enforces the login."""
    out = _render_dashboard(release, namespace, "--set", "launch.jobs.enabled=true",
                            "--set", "ingress.basicAuth.secretName=auth", *args, api=api)
    assert out.returncode == 0, out.stderr
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def _outside(docs, namespace):
    """What a release creates outside its own namespace: cluster-scoped objects, and the
    launch Role in the driver's namespace. Two releases must never share one of these."""
    return {(d["kind"], d["metadata"].get("namespace"), d["metadata"]["name"]) for d in docs
            if d["metadata"].get("namespace") != namespace}


@needs_helm
@pytest.mark.parametrize("a, b", [
    (("agent-sysperf", "agent-sysperf"), ("dash-test", "asp-test")),
    (("agent-sysperf", "agent-sysperf"), ("agent-sysperf", "asp-test")),          # same release name
    (("agent-sysperf", "agent-sysperf", "--set", "fullnameOverride=agent-sysperf-dashboard"),
     ("dash-test", "asp-test", "--set", "fullnameOverride=agent-sysperf-dashboard")),  # same fixed name
], ids=["two-releases", "same-release-name", "same-fullnameOverride"])
def test_two_dashboard_releases_never_share_a_name_outside_their_namespaces(kube_api, a, b):
    """The default fullnameOverride used to fix the node-reader ClusterRole's name, so a
    second dashboard on a cluster failed to install on the first one's object."""
    first, second = _dashboard(kube_api, *a), _dashboard(kube_api, *b)
    kinds = {k for k, _, _ in _outside(first, a[1])}
    assert kinds == {"ClusterRole", "ClusterRoleBinding", "Role", "RoleBinding"}
    assert not _outside(first, a[1]) & _outside(second, b[1])
    for docs in (first, second):   # every binding still points at its own release's role
        roles = {d["metadata"]["name"] for d in docs if d["kind"] in ("Role", "ClusterRole")}
        assert {d["roleRef"]["name"] for d in docs if d["kind"].endswith("Binding")} <= roles


@needs_helm
def test_the_dashboards_own_objects_are_release_qualified_unless_a_deploy_fixes_the_name(kube_api):
    """The toolkit's deploy passes fullnameOverride=<release>-dashboard; its Deployment,
    Service, Ingress and ServiceAccount keep that name, and the RBAC binds that account."""
    def own(docs):
        return {d["kind"]: d["metadata"]["name"] for d in docs
                if d["kind"] in ("Deployment", "Service", "Ingress", "ServiceAccount")}

    assert set(own(_dashboard(kube_api, "dash-test", "asp-test")).values()) == {"dash-test-agentsysperf-dashboard"}
    toolkit = _dashboard(kube_api, "agent-sysperf", "agent-sysperf",
                         "--set", "fullnameOverride=agent-sysperf-dashboard")
    assert set(own(toolkit).values()) == {"agent-sysperf-dashboard"}
    subjects = [s for d in toolkit if d["kind"].endswith("Binding") for s in d["subjects"]]
    assert subjects and all((s["name"], s["namespace"]) == ("agent-sysperf-dashboard", "agent-sysperf")
                            for s in subjects)


@needs_helm
def test_the_dashboards_default_image_is_the_release_the_documented_build_tags(kube_api):
    version = yaml.safe_load((DASH_CHART / "Chart.yaml").read_text())["appVersion"]
    (deploy,) = [d for d in _dashboard(kube_api, "d", "ns") if d["kind"] == "Deployment"]
    assert deploy["spec"]["template"]["spec"]["containers"][0]["image"] == f"agentsysperf-dashboard:{version}"


#: The Ingress's basic-auth Secret: without one (or ingress.allowAnonymous) nothing renders.
_LOGIN = ("--set", "ingress.basicAuth.secretName=asp-demo-auth")
_LAUNCH = ("--set", "launch.jobs.enabled=true", *_LOGIN)


@needs_helm
def test_with_ingress_nginx_enforcing_the_login_the_launcher_is_served_behind_it(kube_api):
    """The classic cluster: IngressClass nginx is ingress-nginx's, so the Ingress's
    basic-auth is enforced and the launcher, its Role and its pod switch all render."""
    out = _render_dashboard("agent-sysperf", "agent-sysperf", *_LAUNCH, api=kube_api)
    assert out.returncode == 0, out.stderr
    docs = [d for d in yaml.safe_load_all(out.stdout) if d]
    (ing,) = [d for d in docs if d["kind"] == "Ingress"]
    assert ing["spec"]["ingressClassName"] == "nginx"
    assert ing["metadata"]["annotations"]["nginx.ingress.kubernetes.io/auth-type"] == "basic"
    assert ing["metadata"]["annotations"]["nginx.ingress.kubernetes.io/auth-secret"] == "asp-demo-auth"
    assert {d["kind"] for d in docs if d["metadata"].get("namespace") == "agent-sandbox-system"} \
        == {"Role", "RoleBinding"}
    (deploy,) = [d for d in docs if d["kind"] == "Deployment"]
    env = {e["name"]: e.get("value") for e in deploy["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["AGENTSYSPERF_LAUNCH_JOBS"] == "on"


@needs_helm
@pytest.mark.parametrize("classes, why", [
    ({}, 'no IngressClass "nginx"'),                                         # Gateway only
    ({"nginx": "nginx.org/ingress-controller"}, 'controller "nginx.org/ingress-controller"'),
    ({"eg": INGRESS_NGINX}, 'no IngressClass "nginx"'),                      # not the one named
], ids=["no-ingress-class", "another-controller", "another-class"])
def test_where_nothing_enforces_the_login_the_launcher_is_refused(kube_api, classes, why):
    """The public toolkit serves through Envoy Gateway and has no ingress-nginx: the
    Secret name would satisfy the old gate while no controller asks for the login."""
    kube_api.classes.clear()
    kube_api.classes.update(classes)
    out = _render_dashboard("agent-sysperf", "agent-sysperf", *_LAUNCH, api=kube_api)
    assert out.returncode != 0 and why in out.stderr, out.stderr
    assert out.stdout == ""


@needs_helm
def test_helm_template_cannot_look_the_class_up_so_it_refuses_the_launcher():
    """No cluster, no lookup: an offline render fails closed. Without the launcher, the same
    render needs no cluster and has no launch Role."""
    out = _render_dashboard("d", "ns", *_LAUNCH)
    assert out.returncode != 0 and "helm template and a client-side --dry-run" in out.stderr
    plain = _render_dashboard("d", "ns", *_LOGIN)
    assert plain.returncode == 0, plain.stderr
    assert "-launch" not in plain.stdout and "AGENTSYSPERF_LAUNCH_JOBS" not in plain.stdout


_GATEWAY_LOGIN = ("--set", "launch.jobs.enabled=true", "--set", "launch.jobs.gatewayLogin=true")
#: The gateway's own proxy pods: `app.kubernetes.io/name: envoy` alone also matches the
#: inference gateway's proxy in that namespace.
_GATEWAY_PEER = {"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": "envoy-gateway-system"}},
                 "podSelector": {"matchLabels": {"app.kubernetes.io/name": "envoy",
                                                 "gateway.envoyproxy.io/owning-gateway-name": "eg-gateway"}}}


@needs_helm
def test_where_a_gateway_signs_people_in_the_launcher_renders_without_an_ingress():
    """The Intel Agent Toolkit: no ingress-nginx, Keycloak sign-on on the dashboard's route at
    its gateway. gatewayLogin skips the Ingress checks, so an offline render needs no lookup,
    and only the gateway's proxy pods may reach the pod."""
    out = _render_dashboard("agent-sysperf", "agent-sysperf", *_GATEWAY_LOGIN, "--set", "ingress.enabled=false",
                            "--set-json", "networkPolicy.from=" + json.dumps([_GATEWAY_PEER]))
    assert out.returncode == 0, out.stderr
    docs = [d for d in yaml.safe_load_all(out.stdout) if d]
    assert not [d for d in docs if d["kind"] == "Ingress"]
    assert {d["kind"] for d in docs if d["metadata"].get("namespace") == "agent-sandbox-system"} \
        == {"Role", "RoleBinding"}
    (policy,) = [d for d in docs if d["kind"] == "NetworkPolicy"]
    assert policy["spec"]["ingress"][0]["from"] == [_GATEWAY_PEER]
    (deploy,) = [d for d in docs if d["kind"] == "Deployment"]
    env = {e["name"]: e.get("value") for e in deploy["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["AGENTSYSPERF_LAUNCH_JOBS"] == "on"


@needs_helm
def test_a_gateway_login_with_the_charts_ingress_on_is_refused():
    """That Ingress would have no basic-auth: under ingress-nginx it would serve the launcher
    without a login, past the gateway."""
    out = _render_dashboard("d", "ns", *_GATEWAY_LOGIN)
    assert out.returncode != 0 and "ingress.enabled=false" in out.stderr, out.stderr


@needs_helm
def test_a_lookup_the_installer_may_not_make_refuses_the_launcher(kube_api):
    kube_api.server.forbidden = True
    out = _render_dashboard("d", "ns", *_LAUNCH, api=kube_api)
    assert out.returncode != 0 and "forbidden" in out.stderr, out.stderr


@needs_helm
@pytest.mark.parametrize("args", [("--set", "ingress.enabled=false"), ("--set", "ingress.className=")],
                         ids=["no-ingress", "no-class"])
def test_without_the_dashboards_ingress_the_launcher_is_refused(kube_api, args):
    """The basic-auth annotations exist only on the Ingress: with none, port-forward or
    the Service would serve the launcher with no login, whatever the cluster runs."""
    out = _render_dashboard("d", "ns", *_LAUNCH, *args, api=kube_api)
    assert out.returncode != 0 and "needs the dashboard's Ingress" in out.stderr, out.stderr


def test_placement_is_read_from_the_contract():
    p = K.placement(CONTRACT)
    assert p["sandbox_nodes"] == ["worker1", "worker2"]
    assert p["driver_pinned_to"] == {"agentsysperf.intel.com/driver": "true"}
    assert p["profile"].startswith("example-cluster")


def test_a_contract_of_another_major_is_refused_before_anything_starts(monkeypatch):
    """The page reads the contract for placement before it offers Start, so a contract
    this release cannot read stops there, saying which versions are involved."""
    from agentsysperf.cluster_config import ContractVersionError

    assert K.read_contract(_Core()) == CONTRACT           # no key: version 1, as before
    monkeypatch.setitem(CONTRACT, "AGENTSYSPERF_CONTRACT_VERSION", "2")
    with pytest.raises(ContractVersionError) as raised:
        K.read_contract(_Core())
    assert "ConfigMap agent-sandbox-system/asp-cluster-env declares contract version 2" in str(raised.value)
    batch = _Batch()
    with pytest.raises(ContractVersionError):
        K.launch("smoke", apis=(_Core(), batch))
    assert batch.created == []


def test_the_ladder_plan_is_the_orchestrators_arithmetic():
    """repeats = max(1, ceil(multiple x slots / tasks)), every task each repeat
    (streams/orchestrator.py); the chart defaults are 10 tasks at x3.0."""
    assert K.ladder_plan((4, 16)) == [(4, 20), (16, 50)]
    assert K.ladder_plan((64, 128, 192)) == [(64, 200), (128, 390), (192, 580)]


def test_progress_counts_only_finished_task_runs_of_this_ladder():
    rows = [
        {"run_id": "ladder_quick_7_n4_s0_fix-git", "end_time": 5},
        {"run_id": "ladder_quick_7_n4_s1_fix-git_r1", "end_time": 6},
        {"run_id": "ladder_quick_7_n16_s3_regex-chess", "end_time": 7},
        {"run_id": "ladder_quick_7_n16_s4_regex-chess", "end_time": None},   # still running
        {"run_id": "ladder_quick_70_n4_s0_fix-git", "end_time": 8},          # another ladder
    ]
    store = NS(list_runs=lambda limit: rows)
    assert K.completed_by_rung("ladder_quick_7", (4, 16), store=store) == {4: 2, 16: 1}


# ── The page shows and cancels only Jobs it started ─────────────────────────
#
# The Job to show comes from the page's URL (?experiment=), and the page's role may
# read pod logs and delete any Job in the namespace. So a name the page did not mint
# is treated as gone: no pod, no log, no Cancel button.

class _JobApi:
    def __init__(self, jobs):
        self.jobs = {j.metadata.name: j for j in jobs}
        self.deleted, self.reads = [], []

    def read_namespaced_job(self, name, ns):
        from kubernetes.client.exceptions import ApiException

        self.reads.append(name)
        if name not in self.jobs:
            raise ApiException(status=404)
        return self.jobs[name]

    def delete_namespaced_job(self, name, ns, body=None):
        self.deleted.append(name)


class _PodApi:
    def __init__(self):
        self.selectors = []

    def list_namespaced_pod(self, ns, label_selector):
        self.selectors.append(label_selector)
        return NS(items=[NS(metadata=NS(name="p-1"), spec=NS(node_name="n1"),
                            status=NS(phase="Running"))])


def _other_job(name):
    job = _job(name, active=1)
    job.metadata.labels = {"app": "someone-elses"}
    return job


def test_a_job_the_page_did_not_start_reads_as_gone():
    batch, core = _JobApi([_other_job("asp-runner-db-migrate")]), _PodApi()
    assert K.job_status("asp-runner-db-migrate", apis=(core, batch)) == {"state": "gone"}
    assert core.selectors == [], "its pod (and so its log) must not be looked up"


def test_a_job_the_page_started_is_shown():
    batch, core = _JobApi([_job("ladder-1", active=1)]), _PodApi()
    s = K.job_status("ladder-1", apis=(core, batch))
    assert s["state"] == "running" and s["pod"] == "p-1"


@pytest.mark.parametrize("name", ["", "Bad_Name", "a`b", "x" * 64, "-lead", "../etc"])
def test_a_name_that_cannot_be_a_job_is_never_looked_up(name):
    batch, core = _JobApi([]), _PodApi()
    assert K.job_status(name, apis=(core, batch)) == {"state": "gone"}
    assert batch.reads == []


def test_cancel_refuses_a_job_the_page_did_not_start():
    batch = _JobApi([_other_job("asp-runner-db-migrate")])
    msg = K.cancel("asp-runner-db-migrate", batch=batch)
    assert batch.deleted == [] and "not an experiment" in msg


def test_cancel_still_cancels_an_experiment():
    batch = _JobApi([_job("ladder-1", active=1)])
    K.cancel("ladder-1", batch=batch)
    assert batch.deleted == ["ladder-1"]



# ── Only the ingress controller reaches the dashboard ───────────────────────
#
# Its login is the controller's basic-auth on the Ingress; the app has none. A pod
# that reached the Service directly would skip it, launcher included.

@needs_helm
def test_only_the_ingress_controller_may_reach_the_dashboard():
    out = _render_dashboard("d", "ns", *_LOGIN)
    assert out.returncode == 0, out.stderr
    (policy,) = [d for d in yaml.safe_load_all(out.stdout) if d and d["kind"] == "NetworkPolicy"]
    spec = policy["spec"]
    assert spec["policyTypes"] == ["Ingress"]
    assert spec["podSelector"]["matchLabels"]["app.kubernetes.io/instance"] == "d"
    (rule,) = spec["ingress"]
    assert rule["from"] == [{
        "namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": "ingress-nginx"}},
        "podSelector": {"matchLabels": {"app.kubernetes.io/name": "ingress-nginx"}},
    }]
    assert rule["ports"] == [{"protocol": "TCP", "port": 7870}]


@needs_helm
@pytest.mark.parametrize("launcher", [("--set", "launchEnabled=true", *_LOGIN), _LAUNCH,
                                      (*_GATEWAY_LOGIN, "--set", "ingress.enabled=false")])
def test_the_launcher_refuses_to_render_without_the_policy(launcher):
    out = _render_dashboard("d", "ns", *launcher, "--set", "networkPolicy.enabled=false")
    assert out.returncode != 0 and "networkPolicy.enabled" in out.stderr, out.stderr


@needs_helm
@pytest.mark.parametrize("launcher", [("--set", "launchEnabled=true", *_LOGIN), _LAUNCH,
                                      (*_GATEWAY_LOGIN, "--set", "ingress.enabled=false")])
@pytest.mark.parametrize("no_one", ["[]", "null"])
def test_the_launcher_refuses_a_policy_that_names_no_one(launcher, no_one):
    """Kubernetes reads an empty `from` as no restriction: every pod would reach the launcher."""
    out = _render_dashboard("d", "ns", *launcher, "--set-json", f"networkPolicy.from={no_one}")
    assert out.returncode != 0 and "networkPolicy.from" in out.stderr, out.stderr


@needs_helm
def test_without_a_launcher_an_empty_policy_still_renders():
    """Unchanged for a dashboard that starts nothing."""
    out = _render_dashboard("d", "ns", *_LOGIN, "--set-json", "networkPolicy.from=[]")
    assert out.returncode == 0, out.stderr


@needs_helm
def test_a_read_only_dashboard_may_turn_the_policy_off():
    out = _render_dashboard("d", "ns", *_LOGIN, "--set", "networkPolicy.enabled=false")
    assert out.returncode == 0, out.stderr
    assert "kind: NetworkPolicy" not in out.stdout


# ── The dashboard runs as a non-root user ───────────────────────────────────

def _dashboard_pod(*args):
    out = _render_dashboard("d", "ns", *_LOGIN, *args)
    assert out.returncode == 0, out.stderr
    (dep,) = [d for d in yaml.safe_load_all(out.stdout) if d and d["kind"] == "Deployment"]
    return dep["spec"]["template"]["spec"]


@needs_helm
@pytest.mark.parametrize("mode", ["ephemeral", "pvc"])
def test_the_dashboard_runs_unprivileged_off_hostpath(mode):
    pod = _dashboard_pod("--set", f"persistence.mode={mode}")
    assert pod["securityContext"]["runAsNonRoot"] is True and pod["securityContext"]["runAsUser"] == 10001
    assert pod["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod["containers"][0]["securityContext"] == {"allowPrivilegeEscalation": False,
                                                       "capabilities": {"drop": ["ALL"]}}


@needs_helm
def test_under_hostpath_the_dashboard_runs_as_the_images_user_and_root_is_asked_for():
    pod = _dashboard_pod()          # the default: hostPath, as the image's own user
    assert pod["securityContext"]["runAsUser"] == 10001 and pod["securityContext"]["runAsGroup"] == 10001
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["containers"][0]["securityContext"] == {"allowPrivilegeEscalation": False,
                                                       "capabilities": {"drop": ["ALL"]}}
    pod = _dashboard_pod("--set", "persistence.hostPathRunAs=1000:1000")
    assert pod["securityContext"]["runAsUser"] == 1000 and pod["securityContext"]["runAsNonRoot"] is True
    assert {m["mountPath"] for m in pod["containers"][0]["volumeMounts"]} == {"/data", "/work/home"}
    pod = _dashboard_pod("--set", "persistence.hostPathRunAs=0:0")      # root, by name only
    assert pod["securityContext"]["runAsUser"] == 0 and pod["securityContext"]["runAsNonRoot"] is False
    assert pod["containers"][0]["securityContext"] == {"allowPrivilegeEscalation": False}


@needs_helm
def test_a_hostpath_directory_the_pod_cannot_write_stops_it_with_the_reason(tmp_path):
    """The kubelet creates a missing hostPath as root, which the non-root default cannot
    write: the pod says so and exits, before Streamlit starts."""
    script = _dashboard_pod()["containers"][0]["args"][0]
    assert "not writable by uid" in script and "persistence.hostPathRunAs" in script
    guard = script.split("exec streamlit", 1)[0] + "echo started"
    unwritable = tmp_path / "store"
    unwritable.mkdir()
    unwritable.chmod(0o555)
    run = lambda home: subprocess.run(["bash", "-c", guard], capture_output=True, text=True,  # noqa: E731
                                      env={"AGENTSYSPERF_HOME": str(home), "PATH": os.environ["PATH"]})
    if os.geteuid() != 0:           # root writes anywhere, so there is nothing to refuse
        refused = run(unwritable)
        assert refused.returncode == 1 and "started" not in refused.stdout
        assert "not writable by uid" in refused.stderr
    ok = run(tmp_path / "mine")
    assert ok.returncode == 0 and ok.stdout.strip() == "started", ok.stderr
    # Off hostPath the volume is the pod's own (fsGroup, emptyDir): no check.
    assert "not writable" not in _dashboard_pod("--set", "persistence.mode=ephemeral")["containers"][0]["args"][0]


# ── No Ingress without a login ──────────────────────────────────────────────
#
# The app has no login; the Ingress's basic-auth is the only one this chart can give it.

def _ingress(out):
    return [d for d in yaml.safe_load_all(out.stdout) if d and d["kind"] == "Ingress"]


@needs_helm
def test_the_default_values_refuse_to_serve_the_dashboard_without_a_login():
    out = _render_dashboard("d", "ns")
    assert out.returncode != 0
    for way_out in ("ingress.basicAuth.secretName", "ingress.enabled=false", "ingress.allowAnonymous=true"):
        assert way_out in out.stderr, out.stderr


@needs_helm
def test_with_a_basic_auth_secret_the_ingress_asks_for_it():
    (ingress,) = _ingress(_render_dashboard("d", "ns", *_LOGIN))
    notes = ingress["metadata"]["annotations"]
    assert notes["nginx.ingress.kubernetes.io/auth-type"] == "basic"
    assert notes["nginx.ingress.kubernetes.io/auth-secret"] == "asp-demo-auth"


@needs_helm
def test_an_anonymous_ingress_has_to_be_asked_for_by_name():
    out = _render_dashboard("d", "ns", "--set", "ingress.allowAnonymous=true")
    assert out.returncode == 0, out.stderr
    (ingress,) = _ingress(out)
    assert not any("auth" in k for k in ingress["metadata"]["annotations"])


@needs_helm
@pytest.mark.parametrize("launcher", ["launchEnabled=true", "launch.jobs.enabled=true"])
def test_an_anonymous_ingress_is_refused_with_a_launcher(launcher):
    out = _render_dashboard("d", "ns", "--set", "ingress.allowAnonymous=true", "--set", launcher)
    assert out.returncode != 0, "a dashboard that starts work rendered with no login"
    assert "allowAnonymous" in out.stderr or "basicAuth" in out.stderr, out.stderr


@needs_helm
def test_without_the_ingress_the_dashboard_renders_and_nothing_serves_it():
    out = _render_dashboard("d", "ns", "--set", "ingress.enabled=false")
    assert out.returncode == 0, out.stderr
    assert not _ingress(out)
    assert any(d and d["kind"] == "NetworkPolicy" for d in yaml.safe_load_all(out.stdout))


# ── The chart says what the dashboard is ────────────────────────────────────

def _dashboard_notes(tmp_path, *args):
    """NOTES.txt as `helm install` prints it. `helm template` renders no NOTES, so a copy
    of the chart wraps it in a named template and renders that into a ConfigMap."""
    chart = tmp_path / "chart"
    shutil.copytree(DASH_CHART, chart)
    notes = chart / "templates" / "NOTES.txt"
    (chart / "templates" / "_notes_under_test.tpl").write_text(
        '{{- define "notes-under-test" -}}\n' + notes.read_text() + "\n{{- end -}}\n")
    notes.unlink()
    (chart / "templates" / "notes-under-test.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata: {name: notes}\n"
        'data:\n  text: {{ include "notes-under-test" . | toJson }}\n')
    out = subprocess.run(["helm", "template", "d", str(chart), "-n", "ns",
                          "--show-only", "templates/notes-under-test.yaml", *args],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return yaml.safe_load(out.stdout)["data"]["text"]


@needs_helm
def test_helm_install_prints_that_the_dashboard_is_a_reference_implementation(tmp_path):
    notes = _dashboard_notes(tmp_path, *_LOGIN)
    assert notes.startswith("REFERENCE IMPLEMENTATION ONLY.")
    assert _SUPPORTED in " ".join(notes.split())
    assert "Secret asp-demo-auth" in notes and "WARNING" not in notes


@needs_helm
@pytest.mark.parametrize("args, warning", [
    (("--set", "ingress.allowAnonymous=true"), "There is NO login"),
    ((*_LOGIN, "--set", "persistence.hostPathRunAs=0:0"), "runs as root"),
    ((*_LOGIN, "--set", "networkPolicy.enabled=false"), "Every pod in the cluster can reach the dashboard"),
])
def test_the_install_notes_warn_about_each_protection_turned_off(tmp_path, args, warning):
    assert warning in _dashboard_notes(tmp_path, *args)


#: The sentence that positions the UI, in every place a user meets the dashboard.
_SUPPORTED = "It is not part of the supported AgentSysPerf product, which is the command-line tool."


@pytest.mark.parametrize("path", [
    "README.md", "deploy/dashboard/README.md", "docs/KUBERNETES.md", "SECURITY.md", "CHANGELOG.md",
    "deploy/dashboard/chart/values.yaml", "deploy/dashboard/chart/templates/NOTES.txt",
    "src/agentsysperf/dashboard/notice.py",
])
def test_every_place_a_user_meets_the_dashboard_says_it_is_a_reference_implementation(path):
    text = (CHART.parents[1] / path).read_text()
    flat = " ".join(re.sub(r"^\s*[#>]\s?", "", line) for line in text.splitlines())
    flat = " ".join(flat.replace('" "', "").replace('"', "").split())
    assert "Reference implementation only" in flat or "REFERENCE IMPLEMENTATION ONLY" in flat, path
    assert _SUPPORTED in flat, path


@pytest.mark.parametrize("app", ["multinode_demo.py", "demo_app.py", "live_dashboard.py"])
def test_every_dashboard_app_draws_the_notice(app):
    assert "show_reference_notice(st)" in (CHART.parents[1] / app).read_text()
