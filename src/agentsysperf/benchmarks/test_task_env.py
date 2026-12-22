#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A task's env templates may not read the driver's credentials.

A task's ``[environment.env]`` and ``[verifier.env]`` are third-party content, and
their values reach a pod that runs agent-written code with the public internet. A
template there used to be resolved against the driver's whole environment, so a task
naming ``${SANDBOX_ROUTER_TOKEN}`` was handed the router token.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.benchmarks import task_env
from agentsysperf.benchmarks.harbor_dataset import SKIP_ENV_NOT_ALLOWED, screen_task

harbor = pytest.importorskip("harbor")

SECRETS = {
    "SANDBOX_ROUTER_TOKEN": "router-secret",
    "AGENTSYSPERF_STORE_URL": "postgresql://u:pw@db/x",
    "PGPASSWORD": "pw",
    "LANGFUSE_SECRET_KEY": "sk-lf",
    "STORE_DSN": "postgresql://u:pw@db/y",
}


def _task_dir(root: Path, *, environment_env: str = "", verifier_env: str = "") -> Path:
    task_dir = root / "task"
    task_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'version = "1.0"\n[task]\nname = "asp-test/task"\ndescription = "env policy"\n'
        '[environment]\ndocker_image = "example/fake:latest"\n'
        + (f"[environment.env]\n{environment_env}" if environment_env else "")
        + (f"[verifier.env]\n{verifier_env}" if verifier_env else "")
    )
    (task_dir / "instruction.md").write_text("do the thing\n")
    (task_dir / "environment").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text("FROM example/fake:latest\n")
    (task_dir / "tests").mkdir()
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    return task_dir


def _env(**extra):
    return {**SECRETS, "PATH": "/usr/bin", **extra}


@pytest.mark.parametrize("name", sorted(SECRETS))
def test_the_drivers_own_credentials_are_refused_even_when_listed(name):
    environ = _env(AGENTSYSPERF_TASK_ENV_ALLOW=name)
    with pytest.raises(task_env.TaskEnvRefused, match="driver's own credentials"):
        task_env.resolve({"X": f"${{{name}}}"}, task_id="t", section="verifier", environ=environ)


def test_a_variable_nobody_listed_is_refused_naming_how_to_allow_it():
    environ = _env(OPENAI_API_KEY="sk-llm")
    with pytest.raises(task_env.TaskEnvRefused) as exc:
        task_env.resolve({"OPENAI_API_KEY": "${OPENAI_API_KEY}"}, task_id="tau3/retail-1",
                         section="verifier", environ=environ)
    assert "AGENTSYSPERF_TASK_ENV_ALLOW" in str(exc.value) and "OPENAI_API_KEY" in str(exc.value)


def test_a_listed_variable_resolves_and_literals_pass_through():
    environ = _env(OPENAI_API_KEY="sk-llm", AGENTSYSPERF_TASK_ENV_ALLOW="OPENAI_API_KEY, OTHER")
    got = task_env.resolve({"KEY": "${OPENAI_API_KEY}", "MODEL": "gpt-4o"},
                           task_id="t", section="verifier", environ=environ)
    assert got == {"KEY": "sk-llm", "MODEL": "gpt-4o"}


def test_a_template_that_may_not_be_read_falls_back_to_its_default():
    got = task_env.resolve({"TOKEN": "${SANDBOX_ROUTER_TOKEN:-none}"}, task_id="t",
                           section="environment", environ=_env())
    assert got == {"TOKEN": "none"}


def test_a_listed_variable_that_is_not_set_is_refused():
    environ = {"AGENTSYSPERF_TASK_ENV_ALLOW": "JUDGE_KEY"}
    with pytest.raises(task_env.TaskEnvRefused, match="not set"):
        task_env.resolve({"K": "${JUDGE_KEY}"}, task_id="t", section="verifier", environ=environ)


def test_sanitize_leaves_harbor_nothing_to_resolve(tmp_path, monkeypatch):
    """Harbor resolves the task's own templates from os.environ when it builds an
    environment or runs its verifier; after sanitize there are none left, so it reads
    nothing from the driver's environment."""
    from harbor.models.task.task import Task
    from harbor.utils.env import resolve_env_vars

    for k, v in SECRETS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-llm")
    monkeypatch.setenv("AGENTSYSPERF_TASK_ENV_ALLOW", "OPENAI_API_KEY")
    task = Task(_task_dir(
        tmp_path,
        environment_env='MODE = "fast"\nTOK = "${SANDBOX_ROUTER_TOKEN:-unset}"\n',
        verifier_env='OPENAI_API_KEY = "${OPENAI_API_KEY}"\n',
    ))
    task_env.sanitize(task)
    assert task.config.environment.env == {"MODE": "fast", "TOK": "unset"}
    assert task.config.verifier.env == {"OPENAI_API_KEY": "sk-llm"}
    for section in (task.config.environment.env, task.config.verifier.env):
        assert resolve_env_vars(section) == section
        assert not set(section.values()) & set(SECRETS.values())


def test_admission_refuses_a_task_that_asks_for_the_router_token(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDBOX_ROUTER_TOKEN", "router-secret")
    skip = screen_task(_task_dir(tmp_path, verifier_env='T = "${SANDBOX_ROUTER_TOKEN}"\n'))
    assert skip is not None and skip.reason == SKIP_ENV_NOT_ALLOWED
    assert "SANDBOX_ROUTER_TOKEN" in skip.detail and "router-secret" not in skip.detail


def test_a_task_with_only_literals_is_admitted(tmp_path):
    assert screen_task(_task_dir(tmp_path, environment_env='MODE = "fast"\n')) is None


def test_the_verifier_path_cannot_be_handed_the_router_token(tmp_path, monkeypatch):
    """The delegated Harbor verifier: the task is sanitized before Harbor sees it."""
    from agentsysperf.benchmarks import harbor_verifier

    monkeypatch.setenv("SANDBOX_ROUTER_TOKEN", "router-secret")
    monkeypatch.setenv("AGENTSYSPERF_TASK_ENV_ALLOW", "SANDBOX_ROUTER_TOKEN")
    task_dir = _task_dir(tmp_path, verifier_env='T = "${SANDBOX_ROUTER_TOKEN}"\n')

    class _NoEnv:
        def harbor_verifier_target(self, **_):  # pragma: no cover - must not be reached
            raise AssertionError("the verifier must refuse before touching the pod")

    with pytest.raises(task_env.TaskEnvRefused):
        harbor_verifier.verify_with_harbor(_NoEnv(), task_path=task_dir, task_id="t",
                                           trial_dir=tmp_path / "trial", session_id="s")
