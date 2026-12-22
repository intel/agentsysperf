#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

from __future__ import annotations

import asyncio
import json

import pytest

from agentsysperf.benchmarks.terminal_bench.adapter import TerminalBenchAdapter
from agentsysperf.benchmarks.environments.harbor import (
    HarborEnvironmentAdapter,
    sanitize_compose_project_name,
)
from agentsysperf.protocols import TaskSpec
from agentsysperf.streams.resources import ResourceBudget


def test_harbor_resource_override_contains_only_cpuset_and_memory(tmp_path):
    env = HarborEnvironmentAdapter(tmp_path, "stream/task", force_build=False)
    env.pin(ResourceBudget((4, 5), memory_mb=3072))
    path = env._write_resource_override(tmp_path)
    assert path is not None
    assert json.loads(path.read_text()) == {
        "services": {"main": {"cpuset": "4-5", "mem_limit": "3072m"}}
    }


def test_harbor_unpinned_override_retains_memory_without_cpuset(tmp_path):
    env = HarborEnvironmentAdapter(tmp_path, "stream/task", force_build=False)
    env.pin(ResourceBudget((), memory_mb=3072))
    path = env._write_resource_override(tmp_path)
    assert path is not None
    assert json.loads(path.read_text()) == {
        "services": {"main": {"mem_limit": "3072m"}}
    }


def test_harbor_override_carries_proxy_env_only_when_opted_in(monkeypatch, tmp_path):
    """Docker task containers get the same proxy env as image-mode sandbox pods.

    Off by default, so an unset variable writes the override byte-for-byte as before.
    """
    monkeypatch.setenv("https_proxy", "http://proxy.example:912/")
    monkeypatch.setenv("no_proxy", "intel.com")
    for name in ("http_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    env = HarborEnvironmentAdapter(tmp_path, "stream/task", force_build=False)
    env.pin(ResourceBudget((), memory_mb=3072))

    monkeypatch.delenv("AGENTSYSPERF_SANDBOX_PROXY_ENV", raising=False)
    main = json.loads(env._write_resource_override(tmp_path).read_text())["services"]["main"]
    assert "environment" not in main

    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_PROXY_ENV", "1")
    main = json.loads(env._write_resource_override(tmp_path).read_text())["services"]["main"]
    assert main["environment"] == {
        "https_proxy": "http://proxy.example:912/",
        "no_proxy": "intel.com,localhost,127.0.0.1,::1",
    }


def test_harbor_override_joins_shared_bridge_only_when_opted_in(monkeypatch, tmp_path):
    """Opt-in: no per-task compose network (nerdctl's network create races)."""
    env = HarborEnvironmentAdapter(tmp_path, "stream/task", force_build=False)
    env.pin(ResourceBudget((), memory_mb=3072))

    monkeypatch.delenv("AGENTSYSPERF_DOCKER_SHARED_NETWORK", raising=False)
    assert "networks" not in json.loads(env._write_resource_override(tmp_path).read_text())

    # The project's default network is the existing `bridge`, declared external so
    # compose neither creates nor deletes it. `network_mode` on the service is not
    # enough: nerdctl compose still creates the project default network.
    monkeypatch.setenv("AGENTSYSPERF_DOCKER_SHARED_NETWORK", "1")
    override = json.loads(env._write_resource_override(tmp_path).read_text())
    assert override["networks"] == {"default": {"name": "bridge", "external": True}}
    assert "network_mode" not in override["services"]["main"]


def test_harbor_override_opt_ins_apply_without_a_pinned_budget(monkeypatch, tmp_path):
    """A serial `agentsysperf run` never calls pin(); the proxy and shared network
    must still reach the container, or every verifier fails to install its tools."""
    monkeypatch.setenv("https_proxy", "http://proxy.example:912/")
    for name in ("http_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    env = HarborEnvironmentAdapter(tmp_path, "serial/task", force_build=False)

    monkeypatch.delenv("AGENTSYSPERF_SANDBOX_PROXY_ENV", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_DOCKER_SHARED_NETWORK", raising=False)
    assert env._write_resource_override(tmp_path) is None

    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_PROXY_ENV", "1")
    monkeypatch.setenv("AGENTSYSPERF_DOCKER_SHARED_NETWORK", "1")
    override = json.loads(env._write_resource_override(tmp_path).read_text())
    assert override["services"]["main"]["environment"]["https_proxy"] == "http://proxy.example:912/"
    assert "cpuset" not in override["services"]["main"]
    assert override["networks"]["default"]["external"] is True


@pytest.mark.parametrize("opt_in, policy", [(None, "IGNORE"), ("1", "LIMIT")])
def test_harbor_start_disables_harbors_own_cpu_quota(monkeypatch, tmp_path, opt_in, policy):
    """The cpuset must be the only CPU allocator, not a 1-CPU CFS quota on top.

    Harbor rewrites its resource compose override from task.toml on every
    start(), and 84/89 TB2 tasks declare ``cpus = 1``. Under the default AUTO
    policy that lands as ``cpus: 1.0`` — a quota that throttled every past
    Docker trial to one CPU-second/second regardless of the cpuset we pinned.
    """
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.config import ResourceMode

    captured: dict = {}

    class _Recorder:
        async def start(self, force_build: bool = False) -> None:
            return None

        async def upload_dir(self, source_dir, target_dir: str) -> None:
            return None

        async def exec(self, command: str, **kw):
            from agentsysperf.benchmarks.environments.base import EnvironmentResult

            return EnvironmentResult(return_code=0)

    def _create(**kwargs):
        captured.update(kwargs)
        return _Recorder()

    monkeypatch.setattr(
        EnvironmentFactory, "create_environment", staticmethod(_create), raising=True,
    )

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        'version = "1.0"\n'
        "[task]\n"
        'name = "terminal-bench/fake"\n'
        'description = "fake"\n'
        "[environment]\n"
        'docker_image = "example/fake:latest"\n'
        "cpus = 1\n"
        "memory_mb = 1024\n"
    )
    (task_dir / "instruction.md").write_text("do the thing\n")
    (task_dir / "environment").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text("FROM example/fake:latest\n")
    (task_dir / "tests").mkdir()
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")

    # AGENTSYSPERF_DOCKER_CPU_LIMIT=1 restores the declared cpus as a hard limit,
    # matching the `limits.cpu` image-mode sandbox pods get from the same value.
    if opt_in is None:
        monkeypatch.delenv("AGENTSYSPERF_DOCKER_CPU_LIMIT", raising=False)
    else:
        monkeypatch.setenv("AGENTSYSPERF_DOCKER_CPU_LIMIT", opt_in)
    env = HarborEnvironmentAdapter(task_dir, "t", force_build=False)
    env.pin(ResourceBudget((0, 1, 2, 3), memory_mb=2048))
    asyncio.run(env.start())

    assert captured["cpu_enforcement_policy"] == ResourceMode[policy]
    # The task still declares cpus=1; the point is that Harbor must not enforce
    # it. Nothing overrides memory, which is a correctness constraint.
    assert captured["task_env_config"].cpus == 1
    assert "memory_enforcement_policy" not in captured
    override = json.loads(
        (env._trial_dir / "docker-compose-resource.json").read_text()
    )
    assert override == {"services": {"main": {"cpuset": "0-3", "mem_limit": "2048m"}}}


def test_adapter_uses_worker_cpus_and_task_memory():
    captured = []

    class Environment:
        def pin(self, budget):
            captured.append(budget)

    adapter = TerminalBenchAdapter(resource_budget=ResourceBudget((8, 9)))
    adapter._pin_environment(
        Environment(),
        TaskSpec(id="task", instruction="", cpu_budget=2, memory_mb=6144),
    )
    assert captured == [ResourceBudget((8, 9), memory_mb=6144)]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Run/ABC", "run-abc"),
        ("run.with punctuation", "run-with-punctuation"),
        ("!leading-symbol", "0-leading-symbol"),
    ],
)
def test_compose_project_sanitizer_matches_harbor_session_name(raw, expected):
    assert sanitize_compose_project_name(raw) == expected


def test_harbor_session_uses_shared_compose_project_sanitizer(tmp_path):
    env = HarborEnvironmentAdapter(tmp_path, "!Run/ABC")
    assert env.session_id == "0-run-abc"


@pytest.mark.parametrize(
    ("force_build", "expected_delete"),
    [(True, True), (False, False)],
)
def test_harbor_stop_deletes_only_locally_built_environments(
    tmp_path, force_build, expected_delete
):
    calls = []

    class Environment:
        async def stop(self, *, delete):
            calls.append(delete)

    env = HarborEnvironmentAdapter(tmp_path, "task", force_build=force_build)
    env._harbor_env = Environment()
    asyncio.run(env.stop())
    assert calls == [expected_delete]
