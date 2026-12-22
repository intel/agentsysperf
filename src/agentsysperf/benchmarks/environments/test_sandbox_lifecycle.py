#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Sandbox pod lifecycle: when it can be talked to, and with what client.

Every case here comes from the first SWE-bench control run, where the pod was
fine and the harness was not:

* the Sandbox CR reported ready 23 s in, the injected runtime was not listening
  yet, and the router's 502 was first swallowed by the tooling probe (an empty
  stdout read as "nothing missing") and then surfaced as a staging mkdir failure;
* one cached ``httpx.AsyncClient`` was reused across ``asyncio.run`` boundaries —
  which is how every sync caller reaches this env — and the second loop got
  "Event loop is closed" instead of a pod.
"""

from __future__ import annotations

import asyncio
from typing import Any, List, Optional

import pytest

from agentsysperf.benchmarks.environments.base import EnvironmentResult
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)


def _env(**kw: Any) -> SandboxPodEnvironment:
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(
            router_url="http://router", provision="image", image="task:latest", **kw
        )
    )
    env._sandbox_id = "asp-fake"  # normally set by _start_image
    return env


class _Exec:
    """Fails the first *fail_times* execs the way a 502 does, then succeeds."""

    def __init__(self, fail_times: int, stdout: str = "") -> None:
        self.fail_times = fail_times
        self.stdout = stdout
        self.calls: List[str] = []

    async def __call__(self, command: str, timeout_sec: float = 120.0,
                       cwd: Optional[str] = None, polled: bool = False) -> EnvironmentResult:
        self.calls.append(command)
        if len(self.calls) <= self.fail_times:
            return EnvironmentResult(stderr="Sandbox router error: 502", return_code=1)
        return EnvironmentResult(stdout=self.stdout, return_code=0)


def test_it_waits_for_the_runtime_instead_of_failing_the_first_exec():
    env = _env(runtime_ready_timeout=30)
    env.exec = _Exec(fail_times=2)  # type: ignore[method-assign]
    asyncio.run(env._await_runtime())
    assert len(env.exec.calls) == 3


def test_a_runtime_that_never_answers_aborts_with_the_reason():
    env = _env(runtime_ready_timeout=1)
    env.exec = _Exec(fail_times=99)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="never answered"):
        asyncio.run(env._await_runtime())
    assert "502" in str(env.exec.calls) or env.exec.calls, "must have tried"


def test_an_unreachable_pod_is_not_reported_as_fully_equipped():
    """The probe's own exit code is always 0, so a non-zero one means no pod."""
    env = _env()
    env.exec = _Exec(fail_times=99)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="could not probe tooling"):
        asyncio.run(env._missing_binaries(("bash", "tar")))


def test_a_reachable_pod_still_reports_what_it_lacks():
    env = _env()
    env.exec = _Exec(fail_times=0, stdout="tar\n")  # type: ignore[method-assign]
    assert asyncio.run(env._missing_binaries(("bash", "tar"))) == ["tar"]


# ── HTTP client vs. event loops ─────────────────────────────────────────────

def test_the_client_is_rebuilt_for_a_new_event_loop():
    """A client from a closed loop cannot be used; it must not be handed out."""
    env = _env()
    first = asyncio.run(_get_client(env))
    second = asyncio.run(_get_client(env))
    assert first is not second


def test_one_loop_keeps_one_client():
    """Connection reuse must survive within an async block; only loops differ."""
    env = _env()

    async def _twice():
        return env._http(), env._http()

    a, b = asyncio.run(_twice())
    assert a is b


async def _get_client(env: SandboxPodEnvironment) -> Any:
    return env._http()


# ── the pod must not contaminate the task ───────────────────────────────────

def _serve_script(env: SandboxPodEnvironment) -> str:
    return env._image_pod_template()["spec"]["containers"][0]["command"][-1]


def test_the_runtimes_dependencies_are_invisible_to_the_task():
    """The measured defect: ``export PYTHONPATH`` reached every task command.

    The injected server installs its own fastapi/uvicorn/anyio, and exporting
    their directory put them on the import path of everything the pod later ran.
    On ``swebench/sweb.eval…astropy-7606`` the task's python 3.6 then imported
    our python 3.11 ``anyio``, pytest died in plugin loading before collecting a
    single test, and the oracle scored the gold patch 0 — a harness-manufactured
    failure that looks exactly like a model failure.
    """
    serve = _serve_script(_env())
    assert "PYTHONPATH" not in serve
    # ...and the server can still find them, in-process.
    assert "sys.path" in serve and "/pydeps" in serve


@pytest.mark.parametrize("mode, server", [
    ("1", "uvicorn.Server(uvicorn.Config(main.app"), ("0", "uvicorn.run(main.app")])
def test_the_server_still_serves_the_injected_runtime(monkeypatch, mode, server):
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", mode)
    serve = _serve_script(_env())
    assert server in serve
    assert "/opt/asp-runtime/app" in serve


# ── fetching files back out of the pod ──────────────────────────────────────
#
# The runtime's file API is jailed to /app in BOTH directions, so a tree at
# /logs/verifier (which is what Harbor's Verifier downloads) has to be tarred
# into /app first and read from there.

class _Files:
    """The SDK's ``sandbox.files`` surface, reduced to what fetch_* uses."""

    def __init__(self, payload: bytes = b"tar-bytes") -> None:
        self.payload = payload
        self.reads: List[str] = []

    def read(self, path: str) -> bytes:
        self.reads.append(path)
        return self.payload


def _fetch_env(files: _Files, *, rc: int = 0) -> SandboxPodEnvironment:
    env = _env()
    env._sandbox = type("S", (), {"files": files})()
    env.exec = _Exec(fail_times=0) if rc == 0 else _Exec(fail_times=99)  # type: ignore[method-assign]
    return env


def test_a_directory_comes_back_through_app_and_is_cleaned_up():
    files = _Files()
    env = _fetch_env(files)

    assert asyncio.run(env.fetch_dir("/logs/verifier")) == b"tar-bytes"

    pack, cleanup = env.exec.calls
    assert pack.startswith("tar -czf /app/asp_fetch_")
    assert pack.endswith("-C '/logs/verifier' .")
    # The name read back is /app-relative: the download endpoint normalizes it
    # against /app, so an absolute path would be rejected.
    assert files.reads == [pack.split()[2].removeprefix("/app/")]
    assert cleanup == f"rm -f /app/{files.reads[0]}"


def test_a_file_comes_back_the_same_way():
    files = _Files(b"reward")
    env = _fetch_env(files)

    assert asyncio.run(env.fetch_file("/logs/verifier/reward.txt")) == b"reward"
    assert env.exec.calls[0].startswith("cp '/logs/verifier/reward.txt' /app/asp_fetch_")


def test_a_failed_pack_raises_instead_of_returning_an_empty_archive():
    """An empty tar extracts cleanly, which would read as "the task wrote nothing"."""
    env = _fetch_env(_Files(), rc=1)

    with pytest.raises(RuntimeError, match="fetch_dir"):
        asyncio.run(env.fetch_dir("/logs/verifier"))


def test_the_temporary_archive_is_removed_even_when_the_read_fails():
    """A pool-mode pod is handed to the next claim with whatever we left in /app."""
    files = _Files()
    files.read = lambda path: (_ for _ in ()).throw(OSError("connection reset"))
    env = _fetch_env(files)

    with pytest.raises(OSError):
        asyncio.run(env.fetch_dir("/logs/verifier"))
    assert env.exec.calls[-1].startswith("rm -f /app/asp_fetch_")


def test_a_start_after_stop_provisions_a_new_pod(monkeypatch):
    """stop() must clear the prefetch "already started" mark along with the pod.

    Otherwise the second start() returns early, as if a lookahead had provisioned
    for it, and the task runs against the pod the first stop() released.
    """
    import sys
    import types

    monkeypatch.setitem(sys.modules, "k8s_agent_sandbox", types.ModuleType("k8s_agent_sandbox"))
    env = _env()
    provisioned: List[str] = []

    def _start_image() -> None:
        provisioned.append("pod")
        env._sandbox_id = f"asp-fake-{len(provisioned)}"

    async def _await_runtime() -> None:
        return None

    monkeypatch.setattr(env, "_start_image", _start_image)
    monkeypatch.setattr(env, "_await_runtime", _await_runtime)

    async def _cycle() -> None:
        await env.start()
        await env.stop()
        await env.start()

    asyncio.run(_cycle())

    assert provisioned == ["pod", "pod"]
    assert env._sandbox_id == "asp-fake-2"
    assert env._prestarted is False


@pytest.mark.parametrize("mode", ["1", "0"])
def test_the_ready_probe_records_the_containers_cpu_affinity(monkeypatch, mode):
    """Which CPUs a task container could use is a node property the pod spec does not
    show: master1's containerd pins every container to 16 of 512 CPUs. The probe that
    already answers runtime_ready reads it, in the same round trip, held or polled."""
    from agentsysperf.benchmarks.environments.sandbox import (
        _RUNTIME_PROBE, _RUNTIME_PROBE_HELD)

    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", mode)
    env = _env(runtime_ready_timeout=30)
    env.exec = _Exec(fail_times=1, stdout=(  # type: ignore[method-assign]
        "Cpus_allowed_list:\t40-42,83-85,126-127\nMems_allowed_list:\t0-2\n"))
    asyncio.run(env._await_runtime())
    probe = _RUNTIME_PROBE_HELD if mode == "1" else _RUNTIME_PROBE
    assert env.exec.calls == [probe, probe]
    assert env._container_affinity == {"cpus_allowed_list": "40-42,83-85,126-127",
                                       "mems_allowed_list": "0-2", "cpus_allowed": 8}


def test_the_ready_probe_records_the_runtimes_packages(tmp_path):
    """Image mode: which server code answered the task's requests, from the same probe."""
    import subprocess

    from agentsysperf.benchmarks.environments.sandbox import (
        _RUNTIME_MOUNT, _RUNTIME_PROBE, _parse_affinity)

    pydeps = tmp_path / "pydeps"
    for d in ("fastapi", "fastapi-0.166.0.dist-info", "pydantic_core-2.50.5.dist-info",
              "typing_extensions-4.16.0.dist-info", "bin"):
        (pydeps / d).mkdir(parents=True)
    probe = _RUNTIME_PROBE.replace(f"{_RUNTIME_MOUNT}/pydeps", str(pydeps))
    res = subprocess.run(["bash", "-c", probe], capture_output=True, text=True)
    fields = _parse_affinity(res.stdout)
    assert res.returncode == 0 and "cpus_allowed" in fields
    assert fields["runtime_deps"] == {"fastapi": "0.166.0", "pydantic-core": "2.50.5",
                                      "typing-extensions": "4.16.0"}

    # A pool pod has no pydeps: the probe still answers, and records none.
    res = subprocess.run(["bash", "-c", probe.replace(str(pydeps), str(tmp_path / "none"))],
                         capture_output=True, text=True)
    assert res.returncode == 0 and "runtime_deps" not in _parse_affinity(res.stdout)


def test_a_probe_that_prints_nothing_records_nothing():
    from agentsysperf.benchmarks.environments.sandbox import _parse_affinity

    assert _parse_affinity("") == {}
    assert _parse_affinity("Cpus_allowed_list:\tnonsense") == {
        "cpus_allowed_list": "nonsense", "cpus_allowed": None}
