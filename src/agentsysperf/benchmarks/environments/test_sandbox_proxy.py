#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Proxy propagation into the image-mode task pod.

Offline: no cluster, no SDK, no network. ``_image_pod_template`` is pure, so the
rendered spec can be asserted directly.

Why this exists: image-mode provisioning pip-installs the runtime's server
dependencies *inside the task container*, and a scored Terminal-Bench task's
``tests/test.sh`` reaches the network again for ``apt-get`` and ``uv``. On a
proxy-only cluster a pod with no proxy env never answers, which surfaces as
``_RuntimeNeverAnswered`` after the readiness timeout — i.e. as a benchmark
result, not as a misconfiguration. These tests pin the propagation and, more
importantly, pin that it stays *inert* unless asked for: it changes the task's own
environment, so it is opt-in (``AGENTSYSPERF_SANDBOX_PROXY_ENV``), and a proxy
carrying credentials is refused rather than handed to the task.
"""

from __future__ import annotations

import types

import pytest

from agentsysperf.benchmarks.environments import sandbox as sb


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch):
    for name in sb._PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AGENTSYSPERF_SANDBOX_PROXY_ENV", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_PROXY_AS_IP", raising=False)
    sb._resolve_proxy_host.cache_clear()


def _env_of(template: dict) -> dict:
    container = template["spec"]["containers"][0]
    return {e["name"]: e["value"] for e in container.get("env", [])}


def _template(**overrides):
    """A SandboxPodEnvironment with just enough config to render a template.

    Opted in unless the test says otherwise: most cases here are about what gets
    propagated, and the opt-in itself has its own tests below.
    """
    overrides.setdefault("propagate_proxy", True)
    cfg = sb.SandboxEnvironmentConfig(
        router_url="http://router.invalid:8080",
        provision="image",
        image="task/img:1",
        **overrides,
    )
    env = sb.SandboxPodEnvironment.__new__(sb.SandboxPodEnvironment)
    env.config = cfg
    return env._image_pod_template()


def test_no_proxy_env_means_no_env_key_at_all():
    """The whole point: unchanged behaviour on a direct-egress cluster."""
    assert sb._proxy_env() == []
    container = _template()["spec"]["containers"][0]
    assert "env" not in container


def test_proxy_is_propagated_to_the_task_container(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    monkeypatch.setenv("http_proxy", "http://proxy.example:911")
    env = _env_of(_template())
    assert env["https_proxy"] == "http://proxy.example:912"
    assert env["http_proxy"] == "http://proxy.example:911"


def test_loopback_is_bypassed_even_when_operator_set_no_no_proxy(monkeypatch):
    """The runtime binds 0.0.0.0 and is reached from inside its own pod.

    Without this, the first in-pod call to the runtime is sent to the proxy and
    the pod reports a connection error against itself.
    """
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    env = _env_of(_template())
    for host in ("localhost", "127.0.0.1"):
        assert host in env["no_proxy"]
        assert host in env["NO_PROXY"]


def test_operator_no_proxy_is_extended_not_replaced(monkeypatch):
    """In-cluster destinations the operator listed must survive."""
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    monkeypatch.setenv("no_proxy", "192.0.2.21,192.0.2.22,.svc")
    env = _env_of(_template())
    for kept in ("192.0.2.21", "192.0.2.22", ".svc"):
        assert kept in env["no_proxy"]
    assert "127.0.0.1" in env["no_proxy"]


def test_loopback_is_not_duplicated(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,::1,10.0.0.5")
    env = _env_of(_template())
    assert env["no_proxy"].count("127.0.0.1") == 1
    assert env["no_proxy"].count("localhost") == 1


@pytest.mark.parametrize("driver", [
    {"no_proxy": "*"}, {"NO_PROXY": "*"}, {"no_proxy": "*", "NO_PROXY": "*"},
    {"no_proxy": "corp.example, *"}])
def test_a_wildcard_no_proxy_reaches_the_pod_alone(monkeypatch, driver):
    """'*' already bypasses every host. With loopback appended, pip, requests,
    urllib and curl read it as a host list and send every unlisted host (the
    package index, an in-cluster IP) through the proxy."""
    import urllib.request

    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    for name, value in driver.items():
        monkeypatch.setenv(name, value)
    env = _env_of(_template())
    assert {k: v for k, v in env.items() if k.lower() == "no_proxy"} == dict.fromkeys(driver, "*")
    for name in driver:
        assert urllib.request.proxy_bypass_environment("10.233.0.9", {"no": env[name]})


def test_a_partial_wildcard_is_extended_like_any_entry(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    monkeypatch.setenv("no_proxy", "*.example.com")
    assert _env_of(_template())["no_proxy"] == "*.example.com,localhost,127.0.0.1,::1"


def test_both_spellings_are_carried(monkeypatch):
    """pip/requests read the lowercase pair; some apt tooling only reads upper."""
    monkeypatch.setenv("HTTPS_PROXY", "http://upper.example:912")
    monkeypatch.setenv("https_proxy", "http://lower.example:912")
    env = _env_of(_template())
    assert env["HTTPS_PROXY"] == "http://upper.example:912"
    assert env["https_proxy"] == "http://lower.example:912"


def test_empty_string_proxy_is_ignored(monkeypatch):
    """An exported-but-empty var must not produce a proxy of ''."""
    monkeypatch.setenv("https_proxy", "")
    assert sb._proxy_env() == []


def test_proxy_does_not_disturb_the_rest_of_the_spec(monkeypatch):
    """Adding env must not move the runtime mount, command, or resources."""
    before = _template()
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    after = _template()

    bc, ac = before["spec"]["containers"][0], after["spec"]["containers"][0]
    assert bc["command"] == ac["command"]
    assert bc["volumeMounts"] == ac["volumeMounts"]
    assert bc["resources"] == ac["resources"]
    assert bc["image"] == ac["image"]
    # The init container copies a file from its own image and needs no network.
    assert before["spec"]["initContainers"] == after["spec"]["initContainers"]


def test_a_proxy_is_not_propagated_unless_asked_for(monkeypatch):
    """Every Intel shell exports a proxy. Propagating it implicitly would hand the
    verifier network it did not have before, and move pass rates between runs
    that differ in nothing a reader can see."""
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    assert sb.SandboxEnvironmentConfig().propagate_proxy is False
    assert "env" not in _template(propagate_proxy=False)["spec"]["containers"][0]


@pytest.mark.parametrize("value, expected", [("true", True), ("1", True), ("yes", True),
                                             ("false", False), ("", False)])
def test_the_opt_in_is_read_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_PROXY_ENV", value)
    assert sb.SandboxEnvironmentConfig().propagate_proxy is expected


@pytest.mark.parametrize("value", ["http://user:secret@proxy.example:912",
                                   "user:secret@proxy.example:912"])
def test_a_proxy_with_credentials_is_refused_not_copied(monkeypatch, value):
    """The task's commands can read the pod env, and the agent's model reads
    their output. Stripping the credentials instead would 407 and fail as the
    timeout this module exists to prevent, with nothing saying why."""
    monkeypatch.setenv("https_proxy", value)
    with pytest.raises(RuntimeError, match="carries credentials"):
        sb._proxy_env()


def test_credentials_are_refused_before_any_pod_exists(monkeypatch):
    import asyncio
    import sys
    import types

    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox", types.ModuleType("k8s_agent_sandbox"))
    monkeypatch.setenv("https_proxy", "http://user:secret@proxy.example:912")
    env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
        router_url="http://router.invalid:8080", provision="image",
        image="task/img:1", propagate_proxy=True))
    created = []
    monkeypatch.setattr(env, "_start_image", lambda: created.append("pod"))

    with pytest.raises(RuntimeError, match="carries credentials"):
        asyncio.run(env.start())
    assert created == []


def test_proxy_as_ip_puts_the_drivers_resolution_in_the_url(monkeypatch):
    """A new pod's first DNS query is lost (5 s retry); with the proxy as an IP
    nothing in the pod has to resolve it. Port, scheme and path are kept."""
    monkeypatch.setenv("https_proxy", "http://proxy.example:912/")
    monkeypatch.setenv("no_proxy", "intel.com")
    monkeypatch.setenv("AGENTSYSPERF_PROXY_AS_IP", "1")
    monkeypatch.setattr(sb.socket, "getaddrinfo",
                        lambda host, *a, **kw: [(2, 1, 6, "", ("10.1.2.3", 0))])
    env = {e["name"]: e["value"] for e in sb._proxy_env()}
    assert env["https_proxy"] == "http://10.1.2.3:912/"
    assert env["no_proxy"].startswith("intel.com"), "no_proxy is never rewritten"


def test_proxy_as_ip_is_off_by_default_and_falls_back_to_the_name(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    assert {e["name"]: e["value"] for e in sb._proxy_env()}["https_proxy"] == \
        "http://proxy.example:912"

    def _fail(*a, **kw):
        raise OSError("no resolver")
    monkeypatch.setenv("AGENTSYSPERF_PROXY_AS_IP", "1")
    monkeypatch.setattr(sb.socket, "getaddrinfo", _fail)
    assert {e["name"]: e["value"] for e in sb._proxy_env()}["https_proxy"] == \
        "http://proxy.example:912", "an unresolvable name is passed through, not dropped"


@pytest.mark.parametrize("duration, attempts, resolution_us, lower", [
    (6.70, 6, 1, 6.70 - 2.53125),      # legacy backoff row: previous sleep 2.53 s
    (11.53, 7, 1, 11.53 - 3.796875),   # the live run that read as 11 s
    (3.0, 1, 1, 0.0),                  # answered on the first poll: up any time before
    (8.30, 30, 270_000, 8.03),         # fine-polled row: its own recorded gap
])
def test_runtime_ready_lower_bound(duration, attempts, resolution_us, lower):
    assert sb.runtime_ready_lower_bound_s(duration, attempts, resolution_us) == \
        pytest.approx(lower, abs=1e-6)


def test_the_sdk_session_ignores_proxy_variables(monkeypatch):
    """The SDK's file transfers go to the in-cluster router, never to a proxy.

    ``requests`` reads ``*_proxy`` from the environment unless told not to; with a site
    proxy the verifier's ``tests/`` upload went there and came back 403, and the task run
    was stored unscored. Exec already opts out (exec_client.py); the SDK session must too.
    """
    pytest.importorskip("k8s_agent_sandbox")
    # The SDK loads a kube config when it is constructed, and CI has none.
    monkeypatch.setattr("kubernetes.config.load_incluster_config", lambda *a, **k: None)
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    monkeypatch.setenv("http_proxy", "http://proxy.example:911")
    cfg = sb.SandboxEnvironmentConfig(router_url="http://router.invalid:8080", router_token="t")
    env = sb.SandboxPodEnvironment.__new__(sb.SandboxPodEnvironment)
    env.config = cfg
    session = env._sdk_connect("sbx-1").connector.session
    assert session.trust_env is False
    assert session.headers["Authorization"] == "Bearer t"


def test_the_pool_claims_sdk_session_ignores_proxy_variables_too(monkeypatch):
    """A pool pod's handle comes from ``create_sandbox``, not ``_sdk_connect``, and
    the verifier's upload and download ride its session, so it must opt out too."""
    sdk = pytest.importorskip("k8s_agent_sandbox")
    from k8s_agent_sandbox.sandbox import Sandbox

    class Client:
        """``create_sandbox`` without a cluster: the SDK's own handle, as it builds it."""

        def __init__(self, connection_config):
            self.connection_config = connection_config

        def create_sandbox(self, warmpool, namespace, **_):
            return Sandbox(claim_name="c", sandbox_id="sbx-1", namespace=namespace,
                           connection_config=self.connection_config,
                           k8s_helper=types.SimpleNamespace())
    monkeypatch.setattr(sdk, "SandboxClient", Client)
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    monkeypatch.setenv("http_proxy", "http://proxy.example:911")
    env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
        router_url="http://router.invalid:8080", router_token="t", provision="pool",
        warmpool="p"))
    env._start_pool()
    session = env._sandbox.connector.session
    # What requests itself resolves for a request to the router.
    settings = session.merge_environment_settings(
        "http://router.invalid:8080/download/x", {}, None, None, None)
    assert settings["proxies"] == {}
    assert session.headers["Authorization"] == "Bearer t"


def _serve_script(template: dict) -> str:
    return template["spec"]["containers"][0]["command"][-1]


def _pip_requirements(script: str) -> list:
    """The requirements pip gets from the pod's ``sh -c``, as that shell parses them.

    The held boot runs pip from its ``python3 -c`` program, so there the program runs as
    the shell delivers it, with its socket and its ``subprocess.call`` stubbed, and
    reports the pip command it was about to run.
    """
    import json
    import os
    import subprocess
    import sys
    import tempfile

    if "run(sockets=[s])" in script:
        with tempfile.TemporaryDirectory() as bindir:
            stub = os.path.join(bindir, "stub.py")
            with open(stub, "w") as f:
                f.write(
                    "import json, os, socket, subprocess, sys\n"
                    "class _Socket:\n"
                    "    def __init__(self, *a, **kw): pass\n"
                    "    def __getattr__(self, name): return lambda *a, **kw: None\n"
                    "def _call(argv, **kw):\n"
                    "    print(json.dumps(argv[1:]), flush=True)\n"
                    "    os._exit(0)\n"
                    "socket.socket, subprocess.call = _Socket, _call\n"
                    "assert sys.argv[1] == '-c'\n"
                    "program, sys.argv = sys.argv[2], ['-c'] + sys.argv[3:]\n"
                    "exec(compile(program, '<held boot>', 'exec'), {'__name__': '__main__'})\n")
            fake = os.path.join(bindir, "python3")
            with open(fake, "w") as f:
                f.write(f'#!/bin/sh\nexec {sys.executable} {stub} "$@"\n')
            os.chmod(fake, 0o755)
            out = subprocess.run(
                ["sh", "-c", script[script.index("exec python3 -c "):]], capture_output=True,
                text=True, check=True, env={"PATH": f"{bindir}:/usr/bin:/bin"}).stdout
        argv = json.loads(out)
        head = ["-m", "pip", "install", "--quiet", "--no-warn-script-location",
                "--target", f"{sb._RUNTIME_MOUNT}/pydeps"]
        assert argv[:len(head)] == head
        return argv[len(head):]
    (line,) = [ln for ln in script.splitlines() if "pip install" in ln]
    head = (f"python3 -m pip install --quiet --no-warn-script-location "
            f"--target {sb._RUNTIME_MOUNT}/pydeps ")
    assert line.startswith(head)
    return subprocess.run(["sh", "-c", "printf '%s\\n' " + line[len(head):]],
                          capture_output=True, text=True, check=True).stdout.splitlines()


@pytest.mark.parametrize("held", ["1", "0"])
def test_the_runtime_deps_are_pinned_with_the_capped_list_behind_it(monkeypatch, held):
    """Unpinned, a release broke every pod mid-experiment (opentelemetry-api 1.46.0
    under fastapi's telemetry). Pinned where the pins install, the capped list on any
    other Python: one pip invocation, the interpreter's markers pick."""
    monkeypatch.delenv("AGENTSYSPERF_RUNTIME_DEPS", raising=False)
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", held)
    assert _pip_requirements(_serve_script(_template())) == (
        [f"{r}; {sb._PINNED_PYTHONS}" for r in sb._RUNTIME_PINS]
        + [f"{r}; {sb._UNPINNED_PYTHONS}" for r in
           ("fastapi", "uvicorn", "python-multipart", "opentelemetry-api<1.46")])


def test_exactly_one_set_applies_on_any_python():
    from packaging.markers import Marker

    pinned, unpinned = Marker(sb._PINNED_PYTHONS), Marker(sb._UNPINNED_PYTHONS)
    for minor in range(6, 21):
        v = {"python_version": f"3.{minor}"}
        assert pinned.evaluate(v) != unpinned.evaluate(v), v
        assert pinned.evaluate(v) == (11 <= minor <= 15), v


def test_the_pins_are_exact_and_keep_the_cap():
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    pins = [Requirement(r) for r in sb._RUNTIME_PINS]
    assert all(str(p.specifier).startswith("==") for p in pins)
    assert len({p.name for p in pins}) == len(pins)
    versions = {p.name: next(iter(p.specifier)).version for p in pins}
    for r in map(Requirement, sb._RUNTIME_DEPS):
        assert r.name in versions and versions[r.name] in (r.specifier or SpecifierSet())


@pytest.mark.parametrize("held", ["1", "0"])
def test_the_runtime_deps_can_be_replaced(monkeypatch, held):
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", held)
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_DEPS", "fastapi==0.165.1 uvicorn python-multipart")
    script = _serve_script(_template())
    assert _pip_requirements(script) == ["fastapi==0.165.1", "uvicorn", "python-multipart"]
