#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``exec(env=...)``: the per-command environment, across the backends.

A Harbor task states what its test script needs in ``[verifier.env]``, and for
an LLM-judged task (tau3-bench's retail/airline tasks) that is the difference
between a verdict and no verdict at all: no ``OPENAI_API_KEY``, no judge, and a
harness that drops the mapping silently reports 0.0 as if the model had failed.
So every backend on the exec path has to carry it, and these tests pin that.

The sandbox case additionally pins the *quoting*: the pod runtime's
``/execute`` accepts one ``command`` string and ``shlex.split``s it with no
shell, so the assignments travel inside the command as ``export``s and a value
with a space or a quote in it would otherwise split the command.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

from agentsysperf.benchmarks.environments.base import (
    EnvironmentResult,
    StandaloneEnvironment,
    SyncEnvironmentWrapper,
)
from agentsysperf.benchmarks.environments.harbor import HarborEnvironmentAdapter
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)


# ── StandaloneEnvironment: a real subprocess ────────────────────────────────

def test_the_variable_is_visible_to_the_command(tmp_path):
    env = StandaloneEnvironment(work_dir=tmp_path)
    res = asyncio.run(env.exec('printf %s "$ASP_JUDGE_KEY"', env={"ASP_JUDGE_KEY": "sk-x"}))
    assert res.stdout == "sk-x"


def test_the_variable_overrides_the_hosts_own(tmp_path, monkeypatch):
    """Harbor's merge order puts the task's value last; ours has to agree."""
    monkeypatch.setenv("ASP_JUDGE_KEY", "host-value")
    env = StandaloneEnvironment(work_dir=tmp_path)
    res = asyncio.run(env.exec('printf %s "$ASP_JUDGE_KEY"', env={"ASP_JUDGE_KEY": "task"}))
    assert res.stdout == "task"


def test_the_rest_of_the_host_environment_survives(tmp_path):
    """It is a merge, not a replacement: PATH still has to work."""
    env = StandaloneEnvironment(work_dir=tmp_path)
    res = asyncio.run(env.exec("bash --version >/dev/null && echo ok", env={"X": "1"}))
    assert res.stdout.strip() == "ok"
    assert os.environ.get("X") is None, "must not leak into our own process"


# ── SyncEnvironmentWrapper: the sync agent loops' path ──────────────────────

class _RecordingBackend:
    def __init__(self) -> None:
        self.envs: List[Optional[Mapping[str, str]]] = []

    async def exec(self, command: str, timeout_sec: float = 120.0,
                   cwd: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> EnvironmentResult:
        self.envs.append(env)
        return EnvironmentResult()

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


def test_the_sync_wrapper_forwards_it():
    backend = _RecordingBackend()
    SyncEnvironmentWrapper(backend).exec("true", env={"A": "1"})
    assert backend.envs == [{"A": "1"}]


def test_the_sync_wrapper_forwards_it_from_inside_a_running_loop():
    """The oracle can be driven from an async caller; that branch is separate."""
    backend = _RecordingBackend()

    async def _call() -> None:
        SyncEnvironmentWrapper(backend).exec("true", env={"A": "1"})

    asyncio.run(_call())
    assert backend.envs == [{"A": "1"}]


# ── SandboxPodEnvironment: exports inside the command ───────────────────────

class _FakeResponse:
    """The two attributes ``exec_client._post_httpx`` reads off a real response.

    ``status_code``/``text`` rather than ``raise_for_status``/``json``: the status
    decision moved out of the library and into ``exec_client.exec_once``, which is
    the only way the aiohttp and httpx paths can agree on it.
    """

    status_code = 200
    text = '{"stdout": "", "stderr": "", "exit_code": 0}'


class _CapturingHTTP:
    """Captures the /execute payload instead of reaching the router."""

    def __init__(self) -> None:
        self.payloads: List[Dict[str, Any]] = []

    async def post(self, url: str, **kw: Any) -> _FakeResponse:
        # ``content=`` raw bytes, not ``json=``: exec_client encodes the body once
        # so both transports put the *same* bytes on the wire. Decoding here means
        # this fixture now inspects exactly what the pod would receive.
        self.payloads.append(json.loads(kw["content"]))
        return _FakeResponse()


def _sandbox_payload(command: str, **kw: Any) -> str:
    env = SandboxPodEnvironment(
        SandboxEnvironmentConfig(
            router_url="http://router", provision="image", image="task:latest"
        )
    )
    env._sandbox_id = "asp-fake"  # normally set by _start_image
    http = _CapturingHTTP()
    env._http = lambda: http  # type: ignore[method-assign]
    asyncio.run(env.exec(command, **kw))
    (payload,) = http.payloads
    return payload["command"]


def test_the_pod_command_carries_the_exports(tmp_path):
    sent = _sandbox_payload("true", cwd=str(tmp_path), env={"OPENAI_API_KEY": "sk-x"})
    assert "export OPENAI_API_KEY=" in sent


def test_a_value_with_shell_metacharacters_arrives_intact(tmp_path):
    """Replayed the way the pod runtime does it: shlex.split, no shell.

    ``$(id -u)`` in the value has to come back as those eight characters, not as
    a number — the runtime hands the argv straight to ``subprocess.run``, so
    anything mis-quoted here executes in the pod.
    """
    secret = "sk-a b'c\"d$(id -u)"
    sent = _sandbox_payload(
        'printf %s "$OPENAI_API_KEY"',
        cwd=str(tmp_path),
        env={"OPENAI_API_KEY": secret},
    )
    out = subprocess.run(shlex.split(sent), capture_output=True, text=True)
    assert out.stdout == secret, out.stderr


def test_no_env_leaves_the_command_alone(tmp_path):
    sent = _sandbox_payload("true", cwd=str(tmp_path))
    assert "export" not in sent


# ── HarborEnvironmentAdapter: out of band, via docker exec -e ───────────────

class _RecordingHarborEnv:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def exec(self, **kw: Any) -> SimpleNamespace:
        self.calls.append(kw)
        return SimpleNamespace(stdout="", stderr="", return_code=0)


def _harbor_call(**kw: Any) -> Dict[str, Any]:
    adapter = HarborEnvironmentAdapter(task_path=Path("/unused"), session_id="t")
    rec = _RecordingHarborEnv()
    adapter._harbor_env = rec
    asyncio.run(adapter.exec("bash /tests/test.sh", **kw))
    (call,) = rec.calls
    return call


def test_the_docker_backend_keeps_the_value_off_the_command_line():
    """Harbor's exec takes ``env`` and turns it into ``docker exec -e``.

    Unlike the sandbox pod, nothing has to be spliced into the command — so a
    key is not visible in the container's /proc/*/cmdline.
    """
    call = _harbor_call(env={"OPENAI_API_KEY": "sk-x"})
    assert call["env"] == {"OPENAI_API_KEY": "sk-x"}
    assert "sk-x" not in call["command"]


def test_the_docker_backend_sends_no_env_when_there_is_none():
    assert _harbor_call()["env"] is None
