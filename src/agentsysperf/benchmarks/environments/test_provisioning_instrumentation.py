#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What each backend reports about how it provisioned — migration 0013, step 2.

The store-side tests (``storage/test_provisioning_telemetry.py``) prove the
schema can hold the four states. These prove the backends produce the *right*
one, which is where the interesting mistakes are:

* a timed-out provision must say ``deadline`` **with the deadline it consumed**,
  and a failure that merely happened to occur while waiting must say ``failed``
  — the SDK's ``SandboxError`` is a ``RuntimeError``, so type alone cannot tell
  a dead router from a slow image pull;
* ``warm_start`` must be *observed*. ``mode == "pool"`` is the request, and the
  request is wrong exactly when it matters: when the pool is short, the claim
  waits for a pod to be created from scratch;
* a sub-step the backend cannot see must produce no stage row at all, never one
  with duration 0.

Run: pytest src/agentsysperf/benchmarks/environments/test_provisioning_instrumentation.py -q
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
import types
from pathlib import Path
from typing import Any, List, Optional

import pytest

from agentsysperf.benchmarks.environments import sandbox as sandbox_mod

# The Agent Sandbox SDK is an optional backend dependency, and the pool-mode
# tests below monkeypatch inside it. Same convention as test_harbor_dataset.py:
# skip where the backend is absent rather than error at fixture setup.
pytest.importorskip("k8s_agent_sandbox")

from agentsysperf.benchmarks.environments.base import (
    EnvironmentResult,
    SupportsProvisionFacts,
)
from agentsysperf.benchmarks.environments.harbor import HarborEnvironmentAdapter
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
    _RuntimeNeverAnswered,
)
from agentsysperf.benchmarks.phase_spans import env_cgroup_cpu, env_provision_facts
from agentsysperf.runner import RunContext


@pytest.fixture(autouse=True)
def no_cluster_calls(monkeypatch):
    """Nothing here may reach the cluster; the node runtime is pre-seeded.

    The guard used to patch ``sandbox_mod.subprocess.run``, because cluster reads
    were ``kubectl`` shellouts. They now go through the Kubernetes client, so the
    seam to close is ``_core_v1`` — same intent, current mechanism. Raising rather
    than returning ``None`` keeps this a tripwire: a test that starts depending on
    a live cluster fails loudly here instead of silently degrading to the
    unavailable path and passing for the wrong reason.
    """
    monkeypatch.setattr(
        sandbox_mod, "_NODE_RUNTIME_CACHE", {"worker1": "containerd://1.7.24"}
    )

    def _forbidden(*a, **kw):
        raise AssertionError("test tried to reach the cluster")

    monkeypatch.setattr(sandbox_mod, "_core_v1", _forbidden)


def _pool_env(*, pod_age_s: Optional[float] = 90000.0, **kw: Any):
    """A pool-mode env whose pod facts are already known (no kubectl)."""
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(router_url="http://router", provision="pool", **kw)
    )
    env._pod_facts = {
        "node": "worker1",
        "created_at": None if pod_age_s is None else time.time() - pod_age_s,
        "runtime_class": None,
    }
    return env


# --------------------------------------------------------------- pool: outcome


def test_a_successful_claim_reports_the_runtime_it_ran_on(monkeypatch):
    env = _pool_env()

    def claim() -> None:
        env._sandbox_id = "sbx-1"

    monkeypatch.setattr(env, "_start_pool", claim)
    asyncio.run(env.start())

    facts = env.provision_facts()
    assert (facts.backend, facts.mode, facts.outcome) == ("k8s_sandbox", "pool", "ok")
    assert (facts.runtime, facts.runtime_version) == ("containerd", "1.7.24")
    assert facts.node == "worker1"
    assert facts.duration_us > 0
    assert facts.timeout_kind is None and facts.timeout_s is None
    # One opaque SDK call: no sub-step is observable, so no stage row exists.
    assert facts.stages == ()


def test_a_claim_that_expires_reports_the_deadline_it_consumed(monkeypatch):
    """The row this table exists for. `deadline` *and* which deadline."""
    env = _pool_env(sandbox_ready_timeout=45)

    def claim() -> None:
        raise TimeoutError("timed out waiting for sandbox to become ready")

    monkeypatch.setattr(env, "_start_pool", claim)
    with pytest.raises(TimeoutError):
        asyncio.run(env.start())

    facts = env.provision_facts()
    assert facts.outcome == "deadline"
    assert (facts.timeout_kind, facts.timeout_s) == ("sandbox_ready", 45.0)
    assert facts.error_kind == "TimeoutError"
    # Not 0. A failed provision reporting a 0 duration reads as a free one.
    assert facts.duration_us > 0


def test_an_sdk_error_while_claiming_is_failed_not_a_deadline(monkeypatch):
    """`SandboxError` subclasses `RuntimeError`, so classifying by exception type
    alone would file a rejected bearer token as an expired 60 s deadline and send
    someone off tuning pool sizes."""
    env = _pool_env()

    class SandboxError(RuntimeError):  # shape of the real SDK's base error
        pass

    def claim() -> None:
        raise SandboxError("401 Unauthorized from sandbox-router")

    monkeypatch.setattr(env, "_start_pool", claim)
    with pytest.raises(RuntimeError):
        asyncio.run(env.start())

    facts = env.provision_facts()
    assert facts.outcome == "failed"
    assert (facts.timeout_kind, facts.timeout_s) == (None, None)
    assert facts.error_kind == "SandboxError"
    assert "401" in facts.error_text


# ------------------------------------------------------------ pool: warm_start


@pytest.mark.parametrize(
    "pod_age_s,expected",
    [
        (90000.0, True),   # the 12 pool pods are days old — demonstrably reused
        (-0.5, False),     # created after we asked: the controller built it for us
        (1.0, None),       # inside the 1 s timestamp quantisation — cannot say
        (None, None),      # no creationTimestamp read at all
    ],
)
def test_warm_start_is_observed_from_the_pod_not_assumed_from_the_mode(
    monkeypatch, pod_age_s, expected
):
    env = _pool_env(pod_age_s=pod_age_s)
    monkeypatch.setattr(
        env, "_start_pool", lambda: setattr(env, "_sandbox_id", "sbx-1")
    )
    asyncio.run(env.start())
    assert env.provision_facts().warm_start is expected


def test_a_pool_claim_that_had_to_wait_for_a_new_pod_is_not_called_warm(monkeypatch):
    """The whole reason `warm_start` is not `mode == "pool"`.

    A short pool makes `create_sandbox` block while the controller creates a pod
    and waits for it to be Ready — a cold provision reached through the warm-pool
    API. Calling that warm hides the exact cost being measured.
    """
    env = _pool_env(pod_age_s=None)

    def claim() -> None:
        env._sandbox_id = "sbx-new"
        # The pod the controller made for us, stamped after we started asking.
        env._pod_facts = {
            "node": "worker1", "created_at": time.time() + 1.0, "runtime_class": None,
        }

    monkeypatch.setattr(env, "_start_pool", claim)
    asyncio.run(env.start())

    facts = env.provision_facts()
    assert facts.mode == "pool", "still the pool API"
    assert facts.warm_start is False, "but nothing was reused"


# --------------------------------------------------------------- image: stages


class _FakeHelper:
    """Stands in for the SDK's K8sHelper. Records what it was asked to do."""

    created: List[str] = []
    waited: List[str] = []
    ready_error: Optional[BaseException] = None

    def __init__(self) -> None:
        self.custom_objects_api = self

    def create_namespaced_custom_object(self, **kw: Any) -> None:
        type(self).created.append(kw["body"]["metadata"]["name"])

    def wait_for_sandbox_ready(self, name: str, ns: str, timeout: int) -> None:
        type(self).waited.append(name)
        if type(self).ready_error is not None:
            raise type(self).ready_error


@pytest.fixture
def image_env(monkeypatch):
    # The held probe is the default these tests read; an operator's exported A/B arm
    # (the poll, a hold cap) must not decide it.
    monkeypatch.delenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S", raising=False)
    _FakeHelper.created, _FakeHelper.waited, _FakeHelper.ready_error = [], [], None
    monkeypatch.setattr("k8s_agent_sandbox.k8s_helper.K8sHelper", _FakeHelper)
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(
            router_url="http://router", provision="image", image="task:latest",
            node="worker1", cpus=4.0, memory_mb=8192, runtime_ready_timeout=1,
        )
    )
    env._pod_facts = {"node": "worker1", "created_at": time.time(),
                      "runtime_class": "kata"}
    monkeypatch.setattr(env, "_sdk_connect", lambda name: object())
    monkeypatch.setattr(env, "_delete_owned_sandbox", lambda: None)
    # No pod API by default: the stepped image-ready wait reads the pod between steps,
    # and a test that wants a kubelet verdict installs its own (see _PodApi).
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: None)
    return env


def test_image_mode_reports_each_step_it_can_actually_see(image_env):
    ok = EnvironmentResult(return_code=0)
    image_env.exec = lambda *a, **kw: _done(ok)  # type: ignore[method-assign]
    asyncio.run(image_env.start())

    facts = image_env.provision_facts()
    assert facts.outcome == "ok"
    assert [st.name for st in facts.stages] == [
        "cr_create", "image_ready", "sdk_connect", "runtime_ready",
    ]
    assert all(st.outcome == "ok" for st in facts.stages)
    assert all(st.source == "driver_clock" for st in facts.stages)
    assert all(st.resolution_us == 1 for st in facts.stages if st.name != "runtime_ready")
    # runtime_ready is only known to within its last poll interval; it is recorded.
    assert next(st for st in facts.stages if st.name == "runtime_ready").resolution_us >= 1
    assert facts.warm_start is False, "this class created the CR itself"
    assert (facts.cpus_requested, facts.memory_mb_requested) == (4.0, 8192)
    assert facts.payload["runtime_class"] == "kata", "the isolation-backend axis"
    assert facts.payload["image_ready_timeout"] == 300, "the budget the duration raced"
    assert facts.payload["runtime_probe"] == "held", "what runtime_ready's value means"


def test_the_stage_that_expired_is_the_one_marked_deadline(image_env):
    # The wait honours the environment's own budget in steps (the SDK's single call
    # used to be the whole deadline), so a short budget keeps the test short.
    image_env.config = dataclasses.replace(image_env.config, image_ready_timeout=1)
    _FakeHelper.ready_error = TimeoutError("sandbox not ready after 1s")
    with pytest.raises(TimeoutError):
        asyncio.run(image_env.start())

    facts = image_env.provision_facts()
    assert facts.outcome == "deadline"
    assert (facts.timeout_kind, facts.timeout_s) == ("image_ready", 1.0)
    stages = {st.name: st.outcome for st in facts.stages}
    assert stages == {"cr_create": "ok", "image_ready": "deadline"}
    assert "sdk_connect" not in stages, "a step never reached has no row"


def test_a_pod_that_never_came_up_still_names_its_node(image_env, monkeypatch):
    """The node must be read *before* the CR is deleted — afterwards there is no
    pod left to ask, and "the image never pulled" is only actionable with a node
    attached to it."""
    order: List[str] = []
    image_env.config = dataclasses.replace(image_env.config, image_ready_timeout=1)
    _FakeHelper.ready_error = TimeoutError("nope")
    monkeypatch.setattr(image_env, "_probe_pod",
                        lambda: (order.append("probe"), image_env._pod_facts)[1])
    monkeypatch.setattr(image_env, "_delete_owned_sandbox",
                        lambda: order.append("delete"))
    with pytest.raises(TimeoutError):
        asyncio.run(image_env.start())

    assert order[:2] == ["probe", "delete"]
    assert image_env.provision_facts().node == "worker1"


def test_a_runtime_that_never_answers_is_its_own_deadline(image_env):
    """Not a generic RuntimeError: `_await_runtime` polls through `exec`, so an
    HTTP error out of the SDK arrives as the same base type. Recording "the
    runtime never came up" when the truth was "the router refused us" aims
    optimization work at the wrong subsystem."""
    image_env.exec = lambda *a, **kw: _done(  # type: ignore[method-assign]
        EnvironmentResult(stderr="Sandbox router error: 502", return_code=1)
    )
    with pytest.raises(_RuntimeNeverAnswered):
        asyncio.run(image_env.start())

    facts = image_env.provision_facts()
    assert facts.outcome == "deadline"
    assert (facts.timeout_kind, facts.timeout_s) == ("runtime_ready", 1.0)
    assert {st.name: st.outcome for st in facts.stages}["runtime_ready"] == "deadline"
    assert facts.payload["attempts"] >= 1, "how many polls it took to give up"


def test_a_runtime_whose_container_exited_is_a_failure_not_a_deadline(image_env, monkeypatch):
    """A failed install or a crashed runtime ends the container. The wait reads that
    from the pod instead of running out its budget, and no timer expired."""
    image_env.exec = lambda *a, **kw: _done(  # type: ignore[method-assign]
        EnvironmentResult(stderr="Sandbox router error: 502", return_code=1)
    )
    monkeypatch.setattr(sandbox_mod, "_RUNTIME_LOOK_S", 0.2)
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: _PodApi("Failed"))
    image_env.config = dataclasses.replace(image_env.config, runtime_ready_timeout=60)
    with pytest.raises(sandbox_mod.SandboxRuntimeExited):
        asyncio.run(image_env.start())

    facts = image_env.provision_facts()
    assert facts.outcome == "failed" and facts.error_kind == "SandboxRuntimeExited"
    assert facts.timeout_kind is None and facts.timeout_s is None
    assert {st.name: st.outcome for st in facts.stages}["runtime_ready"] == "failed"
    assert facts.duration_us < 5_000_000, "not the 60 s budget"
    # Where the container's log reaches the pod's status, for the error to quote.
    container = image_env._image_pod_template()["spec"]["containers"][0]
    assert container["terminationMessagePolicy"] == "FallbackToLogsOnError"


async def _done(value: Any) -> Any:
    return value


def _runtime_up_on_attempt(env, n: int) -> None:
    """exec fails until the n-th call, like a runtime that is still pip-installing."""
    calls = {"n": 0}

    async def _exec(*a, **kw):
        calls["n"] += 1
        return EnvironmentResult(return_code=0 if calls["n"] >= n else 1, stderr="502")
    env.exec = _exec  # type: ignore[method-assign]


def test_fine_runtime_poll_bounds_runtime_ready_to_its_interval(image_env, monkeypatch):
    """AGENTSYSPERF_RUNTIME_POLL_S polls at a fixed interval, so runtime_ready is
    known to ~that interval instead of the backoff's up-to-5 s step."""
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_POLL_S", "0.05")
    image_env.config.runtime_ready_timeout = 5
    _runtime_up_on_attempt(image_env, 3)
    asyncio.run(image_env.start())
    stage = next(st for st in image_env.provision_facts().stages if st.name == "runtime_ready")
    assert image_env._runtime_attempts == 3
    assert 0.09 <= stage.duration_us / 1e6 < 0.5, "two 0.05 s sleeps, not 0.5 + 0.75 s"
    assert 40_000 <= stage.resolution_us < 300_000


def test_default_runtime_poll_is_unchanged_without_the_opt_in(image_env, monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_RUNTIME_POLL_S", raising=False)
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", "0")
    image_env.config.runtime_ready_timeout = 5
    _runtime_up_on_attempt(image_env, 2)
    asyncio.run(image_env.start())
    facts = image_env.provision_facts()
    stage = next(st for st in facts.stages if st.name == "runtime_ready")
    assert stage.duration_us / 1e6 >= 0.5, "the backoff's first 0.5 s sleep"
    assert stage.resolution_us >= 500_000
    assert (facts.payload["runtime_probe"], facts.payload["attempts"]) == ("poll", 2)


def test_a_held_probe_records_how_late_it_ran_as_the_resolution(image_env, monkeypatch):
    """Not the probe's own wait, which is the boot: the in-pod time from the runtime's
    serve stamp to the probe running, read by the probe itself."""
    monkeypatch.delenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", raising=False)
    ok = EnvironmentResult(return_code=0, stdout=(
        "Cpus_allowed_list:\t0-3\nasp-serve-uptime:1234.50\nasp-probe-uptime:1234.56\n"))
    image_env.exec = lambda *a, **kw: _done(ok)  # type: ignore[method-assign]
    asyncio.run(image_env.start())
    facts = image_env.provision_facts()
    stage = next(st for st in facts.stages if st.name == "runtime_ready")
    assert stage.resolution_us == 60_000
    assert (facts.payload["runtime_probe"], facts.payload["attempts"]) == ("held", 1)
    assert facts.payload["cpus_allowed"] == 4, "the same probe still reads the affinity"


# ------------------------------------------------------------------- pod hook


def test_the_pod_hook_runs_once_the_pod_is_up_and_before_the_runtime_boots(image_env):
    """So what it starts (l3_cgroup's counter set) overlaps runtime_ready."""
    seen: List[List[str]] = []
    image_env.set_pod_hook(lambda: seen.append([st.name for st in image_env._provision_stages]))
    _runtime_up_on_attempt(image_env, 1)
    asyncio.run(image_env.start())
    assert seen == [["cr_create", "image_ready", "sdk_connect"]]
    assert [st.name for st in image_env.provision_facts().stages][-1] == "runtime_ready"


def test_a_pod_that_never_came_up_is_not_announced(image_env):
    image_env.config = dataclasses.replace(image_env.config, image_ready_timeout=1)
    _FakeHelper.ready_error = TimeoutError("nope")
    seen: List[int] = []
    image_env.set_pod_hook(lambda: seen.append(1))
    with pytest.raises(TimeoutError):
        asyncio.run(image_env.start())
    assert seen == []


def test_a_failing_pod_hook_does_not_fail_the_provision(image_env):
    image_env.set_pod_hook(lambda: 1 / 0)
    _runtime_up_on_attempt(image_env, 1)
    asyncio.run(image_env.start())
    assert image_env.provision_facts().outcome == "ok"


def test_a_pool_claim_announces_its_pod_when_it_returns(monkeypatch):
    env = _pool_env()

    def claim() -> None:
        env._sandbox_id = "sbx-1"

    monkeypatch.setattr(env, "_start_pool", claim)
    seen: List[Optional[str]] = []
    env.set_pod_hook(lambda: seen.append(env.sandbox_id))
    asyncio.run(env.start())
    assert seen == ["sbx-1"]


def test_the_task_binds_the_pod_hook_to_its_run_context_and_unbinds_it(image_env, tmp_path):
    ctx = RunContext(output_dir=tmp_path)
    with env_cgroup_cpu(image_env, ctx):
        assert image_env._pod_hook == ctx.env_pod_known
    assert image_env._pod_hook is None


# ------------------------------------------------------------------- _pod_node


def test_sandbox_node_is_not_trusted_on_the_pool_path():
    """`cli.py` sets `node=` for both modes but only image mode acts on it, so
    trusting it in pool mode stamped a node name onto `net` records for a pod
    the scheduler may have placed elsewhere."""
    env = _pool_env(node="worker1")
    env._pod_facts = {"node": "worker2", "created_at": None, "runtime_class": None}
    env._sandbox_id = "sbx-1"
    assert env._pod_node() == "worker2", "must report where the pod actually is"


def test_two_threads_asking_for_the_pod_at_once_read_it_once(monkeypatch):
    """As a pool claim returns, l3_cgroup's pod thread and the task's thread both ask
    (pod_identity, the provision facts): one read against the API server, not one each."""
    reads: List[str] = []

    class _Api:
        def read_namespaced_pod(self, name, ns):
            reads.append(name)
            time.sleep(0.05)
            return types.SimpleNamespace(
                spec=types.SimpleNamespace(node_name="worker2", runtime_class_name=None),
                metadata=types.SimpleNamespace(creation_timestamp=None))

    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: _Api())
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(router_url="http://router", provision="pool"))
    env._sandbox_id = "sbx-1"
    other = threading.Thread(target=env.pod_identity)
    other.start()
    assert env._probe_pod()["node"] == "worker2"
    other.join()
    assert reads == ["sbx-1"]
    assert env.pod_identity() == {"pod": "sbx-1", "node": "worker2"}


def test_sandbox_node_is_authoritative_on_the_image_path():
    """Image mode writes it into `spec.nodeName`, so no lookup is needed."""
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(router_url="http://r", provision="image",
                                 image="t:1", node="worker1")
    )
    assert env._pod_node() == "worker1"


# ---------------------------------------------------------------------- harbor


def test_harbor_reports_the_runtime_that_actually_answers_to_docker(monkeypatch):
    """On these nodes `docker` is a shell shim over nerdctl. A duration labelled
    "docker" that was containerd via `sudo nerdctl` is a comparison waiting to go
    wrong, so the version string and the resolved binary are both recorded."""
    from agentsysperf.benchmarks.environments import harbor as harbor_mod

    monkeypatch.setattr(harbor_mod, "_DOCKER_RUNTIME", None)
    monkeypatch.setattr(harbor_mod.shutil, "which",
                        lambda _: "/repo/scripts/nerdctl_shim/docker")

    class _Proc:
        returncode = 0
        stdout = "nerdctl version 1.7.7\n"

    monkeypatch.setattr(harbor_mod.subprocess, "run", lambda *a, **kw: _Proc())
    assert harbor_mod._docker_runtime() == (
        "nerdctl", "1.7.7", "/repo/scripts/nerdctl_shim/docker"
    )

    env = HarborEnvironmentAdapter(Path("/tmp"), "terminal-bench/fix-git",
                                   force_build=False)
    env._record_provision(2.5, harbor_mod._docker_runtime(),
                          task_id="fix-git", error=None)
    facts = env.provision_facts()
    assert (facts.backend, facts.mode, facts.outcome) == ("harbor", "prebuilt", "ok")
    assert (facts.runtime, facts.runtime_version) == ("nerdctl", "1.7.7")
    assert facts.runtime_binary.endswith("nerdctl_shim/docker")
    assert facts.duration_us == 2_500_000
    assert facts.warm_start is False, "harbor creates containers every start()"
    assert facts.stages == (), "image pull is not observable through one start()"


def test_harbor_never_claims_a_deadline_it_does_not_own():
    """Nothing on this path carries a timeout we set: a hung pull blocks until the
    daemon gives up. Reporting that as our expired deadline would invent a budget.
    """
    env = HarborEnvironmentAdapter(Path("/tmp"), "t", force_build=True)
    env._record_provision(9.0, (None, None, None), task_id="t",
                          error=TimeoutError("read timeout"))
    facts = env.provision_facts()
    assert facts.outcome == "failed"
    assert (facts.timeout_kind, facts.timeout_s) == (None, None)
    assert facts.mode == "build"


# ------------------------------------------------------------------- the seam


class _FailingEnv:
    """An environment that raises out of start() and still describes itself."""

    def provision_facts(self):
        from agentsysperf.benchmarks.environments.base import ProvisionFacts

        return ProvisionFacts(backend="k8s_sandbox", outcome="deadline",
                              timeout_kind="image_ready", timeout_s=300.0)


def test_the_collector_keeps_the_facts_of_a_provision_that_raised(tmp_path):
    """A success-only hook would drop exactly the row a reader needs."""
    ctx = RunContext(run_id="r", output_dir=tmp_path)
    env = _FailingEnv()
    assert isinstance(env, SupportsProvisionFacts)
    with pytest.raises(RuntimeError):
        with env_provision_facts(env, ctx, "t1"):
            raise RuntimeError("start failed")
    assert [(t, f.outcome) for t, f in ctx.provisions] == [("t1", "deadline")]


def test_a_broken_reporter_does_not_break_the_run(tmp_path, caplog):
    class _Broken:
        def provision_facts(self):
            raise ValueError("telemetry bug")

    ctx = RunContext(run_id="r", output_dir=tmp_path)
    with env_provision_facts(_Broken(), ctx, "t1"):
        pass
    assert ctx.provisions == []
    assert "provisioning facts" in caplog.text


def test_an_environment_without_the_protocol_produces_no_row(tmp_path):
    """No row is the schema's "not observable here" — never a zero."""
    ctx = RunContext(run_id="r", output_dir=tmp_path)
    with env_provision_facts(object(), ctx, "t1"):
        pass
    assert ctx.provisions == []


class _PodApi:
    """A CoreV1Api that answers one pod status."""

    def __init__(self, phase, reason=None, message=""):
        self.phase, self.reason, self.message = phase, reason, message

    def read_namespaced_pod(self, name, ns, **kw):
        return types.SimpleNamespace(status=types.SimpleNamespace(
            phase=self.phase, reason=self.reason, message=self.message))


def test_a_kubelet_rejected_pod_fails_the_provision_at_once(image_env, monkeypatch):
    # The SDK watch never sees a Failed pod: it would run the whole 300 s budget.
    _FakeHelper.ready_error = TimeoutError("step expired")
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: _PodApi(
        "Failed", "OutOfpods", "Node didn't have enough resource: pods, requested: 1, used: 120, capacity: 120"))
    image_env.config = dataclasses.replace(image_env.config, image_ready_timeout=300)
    with pytest.raises(sandbox_mod.SandboxPodRejected, match="OutOfpods.*capacity: 120"):
        asyncio.run(image_env.start())
    assert len(_FakeHelper.waited) == 1, "one 10 s step, then the pod was read"
    facts = image_env.provision_facts()
    assert facts.outcome == "failed" and facts.error_kind == "SandboxPodRejected"
    assert next(st for st in facts.stages if st.name == "image_ready").outcome != "ok"


def test_a_pod_that_is_merely_slow_keeps_waiting_to_the_deadline(image_env, monkeypatch):
    _FakeHelper.ready_error = TimeoutError("step expired")
    monkeypatch.setattr(sandbox_mod, "_core_v1", lambda: _PodApi("Pending"))
    monkeypatch.setattr(type(image_env), "_IMAGE_READY_STEP_S", 1)
    image_env.config = dataclasses.replace(image_env.config, image_ready_timeout=2)
    with pytest.raises(TimeoutError, match="did not become ready within 2 seconds"):
        asyncio.run(image_env.start())
    assert len(_FakeHelper.waited) == 2, "two 1 s steps across a 2 s budget"
    assert image_env.provision_facts().outcome == "deadline", "a real timeout is still a deadline"


def test_the_provision_row_names_resolvers_other_than_the_clusters(image_env):
    """A task resolving through public resolvers is not resolving what the cluster's would;
    recorded when set, absent otherwise (so a row without them reads as before)."""
    ok = EnvironmentResult(return_code=0)
    image_env.exec = lambda *a, **kw: _done(ok)  # type: ignore[method-assign]
    asyncio.run(image_env.start())
    assert "nameservers" not in image_env.provision_facts().payload

    image_env.config.nameservers = ("1.1.1.1", "8.8.8.8")
    image_env._started = False
    asyncio.run(image_env.start())
    assert image_env.provision_facts().payload["nameservers"] == ["1.1.1.1", "8.8.8.8"]
