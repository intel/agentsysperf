#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for how the sandbox factory resolves a task's pod configuration.

The factory is the only hook that sees both a task and the Kubernetes backend,
so it is where "which image" and "what to stage" get decided. Dockerfile parsing
itself is tested in ``benchmarks/test_harbor_staging.py``; what matters here is
which of its answers the factory acts on, and when it refuses to act at all.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsysperf.benchmarks.terminal_bench import sandbox_factory

#: A Dockerfile the staging path cannot reproduce (COPY needs build context),
#: which is what makes a task unrunnable on a pod without a prebuilt image.
UNREPLAYABLE = "FROM x\nWORKDIR /app\nCOPY payload /app/payload\n"


def _task_dir(tmp_path: Path, dockerfile: str) -> Path:
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "Dockerfile").write_text(dockerfile)
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text("exit 0\n")
    return task


def _task(
    tmp_path,
    image: str,
    *,
    nested: bool = False,
    dockerfile: str = "FROM x\nWORKDIR /app\n",
):
    """A TaskSpec-shaped stub carrying a Harbor handle."""
    handle = SimpleNamespace(task_path=_task_dir(tmp_path, dockerfile))
    extra = (
        {"raw": SimpleNamespace(extra={"harbor": handle})}
        if nested
        else {"harbor": handle}
    )
    return SimpleNamespace(id="terminal-bench/demo", extra=extra,
                           cpu_budget=2.0, memory_mb=4096), image


@pytest.fixture()
def stub_image(monkeypatch):
    """Stub the image lookup so no Harbor task model is needed."""

    def _set(image: str):
        monkeypatch.setattr(
            "agentsysperf.benchmarks.terminal_bench.prebuild."
            "docker_image_for_task_path",
            lambda _path: image,
        )

    return _set


def test_auto_picks_image_mode_when_the_task_declares_one(tmp_path, stub_image):
    stub_image("alexgshaw/fix-git:20251031")
    task, image = _task(tmp_path, "alexgshaw/fix-git:20251031")
    env = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="auto"
    )(task)
    assert env.config.provision == "image"
    assert env.config.image == image
    # A declared image is already built: nothing to replay on top of it.
    assert env.staging_plan.commands == ()


def test_auto_falls_back_to_the_dockerfiles_base_image_and_replays_it(
    tmp_path, stub_image, caplog
):
    # SWE-bench Verified's shape: no docker_image, the image named only in FROM,
    # and a RUN the oracle depends on (tests/test.sh calls `uv run`).
    stub_image("")
    task, _ = _task(
        tmp_path,
        "",
        dockerfile=(
            "FROM swebench/sweb.eval.x86_64.astropy_1776_astropy-7606:latest\n"
            "RUN curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh\n"
            "WORKDIR /testbed\n"
        ),
    )
    with caplog.at_level("WARNING"):
        env = sandbox_factory.make_sandbox_environment_factory(
            router_url="http://router", provision="auto"
        )(task)
    assert env.config.provision == "image"
    assert env.config.image.startswith("swebench/sweb.eval.x86_64.astropy")
    assert env.staging_plan.commands == (
        "curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh",
    )
    assert env.staging_plan.workdir == "/testbed"
    # Not byte-identical to a built image, so it must not happen quietly.
    assert "replaying 1 RUN step" in caplog.text


def test_auto_falls_back_to_pool_when_the_dockerfile_is_not_replayable(
    tmp_path, stub_image, caplog
):
    stub_image("")
    task, _ = _task(tmp_path, "", dockerfile=UNREPLAYABLE)
    with caplog.at_level("WARNING"):
        env = sandbox_factory.make_sandbox_environment_factory(
            router_url="http://router", provision="auto"
        )(task)
    assert env.config.provision == "pool"
    assert "cannot score it" in caplog.text


def test_auto_falls_back_to_pool_when_there_is_no_resolvable_image(
    tmp_path, stub_image
):
    stub_image("")
    task, _ = _task(tmp_path, "", dockerfile="FROM golang AS build\nFROM alpine\n")
    env = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="auto"
    )(task)
    assert env.config.provision == "pool"


def test_explicit_image_mode_aborts_when_the_dockerfile_is_not_replayable(
    tmp_path, stub_image
):
    # abort-don't-degrade: falling back to the pool image here would produce a
    # run that looks fine and scores 0 on every task.
    stub_image("")
    task, _ = _task(tmp_path, "", dockerfile=UNREPLAYABLE)
    factory = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="image"
    )
    with pytest.raises(RuntimeError, match="staging cannot reproduce"):
        factory(task)


def test_explicit_image_mode_aborts_when_no_image_can_be_resolved(
    tmp_path, stub_image
):
    stub_image("")
    task, _ = _task(tmp_path, "", dockerfile="FROM golang AS build\nFROM alpine\n")
    factory = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="image"
    )
    with pytest.raises(RuntimeError, match="declares no docker_image"):
        factory(task)


def test_pool_mode_never_resolves_an_image(tmp_path, monkeypatch):
    def boom(_path):
        raise AssertionError("pool mode must not need Harbor's task model")

    monkeypatch.setattr(
        "agentsysperf.benchmarks.terminal_bench.prebuild.docker_image_for_task_path",
        boom,
    )
    task, _ = _task(tmp_path, "")
    env = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="pool"
    )(task)
    assert env.config.provision == "pool"
    assert env.config.image == ""


def test_factory_finds_the_harbor_handle_nested_under_raw(tmp_path, stub_image):
    # list_tasks() stashes the source task under extra["raw"]; checking only the
    # outer key is the bug that silently fell back to host execution.
    stub_image("alexgshaw/fix-git:20251031")
    task, _ = _task(tmp_path, "alexgshaw/fix-git:20251031", nested=True)
    env = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="auto"
    )(task)
    assert env.config.provision == "image"
    # The plan came from the nested handle: /logs and the WORKDIR are read out
    # of that task directory, not defaulted.
    assert env.staging_plan is not None
    assert "/logs/verifier" in env.staging_plan.mkdirs


def test_factory_passes_the_tasks_declared_size_and_node_to_the_pod(
    tmp_path, stub_image
):
    stub_image("alexgshaw/fix-git:20251031")
    task, _ = _task(tmp_path, "alexgshaw/fix-git:20251031")
    env = sandbox_factory.make_sandbox_environment_factory(
        router_url="http://router", provision="auto", node="worker1"
    )(task)
    assert (env.config.cpus, env.config.memory_mb) == (2.0, 4096)
    assert env.config.node == "worker1"
    assert env.config.name_hint == "terminal-bench/demo"


def test_factory_rejects_an_unknown_provision_mode_at_construction():
    with pytest.raises(ValueError, match="auto|pool|image"):
        sandbox_factory.make_sandbox_environment_factory(provision="warmpool")


@pytest.mark.parametrize("unset", ["", "auto"])
def test_the_factory_resolves_an_unset_router_before_the_task_starts(
        tmp_path, stub_image, monkeypatch, unset):
    """Where start() did it, the lookup (Kubernetes client + SDK import) became
    0.23-0.35 s of unattributed admit on a lab cluster, where the pre-regression code had
    ~8 ms: the factory call precedes the admit phase, start() does not."""
    from agentsysperf.benchmarks.environments import sandbox as sandbox_mod

    monkeypatch.delenv("SANDBOX_ROUTER_URL", raising=False)
    monkeypatch.setattr(sandbox_mod, "_discover_router_url", lambda: "http://10.0.0.9:8080")
    task, image = _task(tmp_path, "img:1")
    stub_image(image)

    env = sandbox_factory.make_sandbox_environment_factory(
        router_url=unset, provision="image")(task)

    assert env.config.router_url == "http://10.0.0.9:8080"


def test_the_exec_clients_once_per_process_costs_are_paid_before_any_task(monkeypatch):
    """Left to the first httpx client and request in a process (the SSL context,
    httpcore's import, anyio's backend), they land in the first task's admit and
    in no other's: 112 ms against 2.9 ms on a loopback server, once per
    run-streams slot. The factory pays them where it is built and where a worker
    unpickles it, both before any task."""
    import pickle

    from agentsysperf.benchmarks.environments import exec_client

    calls: list = []
    monkeypatch.setattr(exec_client, "warm", lambda: calls.append(1))
    factory = sandbox_factory.make_sandbox_environment_factory(router_url="http://r")
    assert calls == [1]
    clone = pickle.loads(pickle.dumps(factory))
    assert calls == [1, 1]
    assert vars(clone) == vars(factory)
