#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for reading a Harbor task's environment out of its packaging.

Everything here is pure parsing plus plan construction: no cluster, no Docker,
no Harbor task model. What it guards is the two ways this can go silently wrong
— an agent started in the wrong directory, and an environment that is *nearly*
the declared one — plus the one way it can leak the answer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.benchmarks import harbor_staging


def _task_dir(tmp_path: Path, dockerfile: str | None = None, tests: bool = True) -> Path:
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    if dockerfile is not None:
        (task / "environment" / "Dockerfile").write_text(dockerfile)
    if tests:
        (task / "tests").mkdir()
        (task / "tests" / "test.sh").write_text("exit 0\n")
    return task


# ─── dockerfile_workdir ───────────────────────────────────────────────────────
# The sandbox runtime execs everything with a hardcoded cwd=/app, so this value
# is the only thing standing between the agent and an empty directory.


def test_workdir_defaults_when_no_dockerfile(tmp_path):
    assert harbor_staging.dockerfile_workdir(_task_dir(tmp_path)) == "/app"


def test_workdir_defaults_when_dockerfile_declares_none(tmp_path):
    task = _task_dir(tmp_path, "FROM python:3.12\nRUN echo hi\n")
    assert harbor_staging.dockerfile_workdir(task) == "/app"


def test_last_workdir_wins(tmp_path):
    # fix-git's real shape: /app first, then the repo it clones into.
    task = _task_dir(
        tmp_path, "FROM x\nWORKDIR /app\nRUN git clone . site\nWORKDIR /app/personal-site\n"
    )
    assert harbor_staging.dockerfile_workdir(task) == "/app/personal-site"


def test_relative_workdir_resolves_against_the_previous_one(tmp_path):
    task = _task_dir(tmp_path, "FROM x\nWORKDIR /srv\nWORKDIR app\n")
    assert harbor_staging.dockerfile_workdir(task) == "/srv/app"


def test_workdir_with_build_arg_is_skipped_not_used_literally(tmp_path):
    # "/opt/$NAME" as a literal path is a directory that does not exist; the
    # last resolvable value is the safer answer.
    task = _task_dir(tmp_path, "FROM x\nWORKDIR /opt/keep\nWORKDIR /opt/$NAME\n")
    assert harbor_staging.dockerfile_workdir(task) == "/opt/keep"


def test_workdir_parsing_is_case_and_quote_insensitive(tmp_path):
    task = _task_dir(tmp_path, 'FROM x\nworkdir "/opt/quoted"\n')
    assert harbor_staging.dockerfile_workdir(task) == "/opt/quoted"


# ─── dockerfile_base_image ───────────────────────────────────────────────────
# The fallback for SWE-bench Verified, which declares no docker_image at all.


def test_base_image_reads_the_single_from(tmp_path):
    task = _task_dir(
        tmp_path,
        "FROM swebench/sweb.eval.x86_64.astropy_1776_astropy-7606:latest\n"
        "RUN curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh\n",
    )
    assert harbor_staging.dockerfile_base_image(task) == (
        "swebench/sweb.eval.x86_64.astropy_1776_astropy-7606:latest"
    )


def test_base_image_ignores_platform_flags(tmp_path):
    task = _task_dir(tmp_path, "FROM --platform=linux/amd64 python:3.12\n")
    assert harbor_staging.dockerfile_base_image(task) == "python:3.12"


def test_multi_stage_has_no_single_base_image(tmp_path):
    # The last FROM names an intermediate stage, not something pullable.
    task = _task_dir(tmp_path, "FROM golang AS build\nFROM alpine\nRUN true\n")
    assert harbor_staging.dockerfile_base_image(task) == ""


def test_named_stage_is_not_a_base_image(tmp_path):
    task = _task_dir(tmp_path, "FROM alpine AS build\n")
    assert harbor_staging.dockerfile_base_image(task) == ""


def test_base_image_from_build_arg_is_not_resolvable(tmp_path):
    task = _task_dir(tmp_path, "FROM $BASE_IMAGE\n")
    assert harbor_staging.dockerfile_base_image(task) == ""


def test_base_image_absent_without_a_dockerfile(tmp_path):
    assert harbor_staging.dockerfile_base_image(_task_dir(tmp_path)) == ""


# ─── dockerfile_replay ───────────────────────────────────────────────────────
# Abort-don't-degrade: replaying only *some* of a build produces a number
# attributable to nothing.


def test_replay_returns_run_commands_in_order(tmp_path):
    task = _task_dir(
        tmp_path,
        "FROM x\nWORKDIR /testbed\nRUN first\nCMD ['sleep']\nRUN second\n",
    )
    assert harbor_staging.dockerfile_replay(task) == ("first", "second")


def test_replay_joins_line_continuations_into_one_command(tmp_path):
    task = _task_dir(tmp_path, "FROM x\nRUN apt-get update \\\n && apt-get install -y git\n")
    (cmd,) = harbor_staging.dockerfile_replay(task)
    assert "apt-get update" in cmd and "install -y git" in cmd


def test_replay_of_an_empty_dockerfile_is_empty(tmp_path):
    assert harbor_staging.dockerfile_replay(_task_dir(tmp_path)) == ()


@pytest.mark.parametrize(
    "directive",
    ["COPY app /app", "ADD x.tar /", "ENV FOO=1", "ARG V=1", "USER nobody"],
)
def test_replay_refuses_directives_it_cannot_reproduce(tmp_path, directive):
    task = _task_dir(tmp_path, f"FROM x\n{directive}\n")
    with pytest.raises(RuntimeError, match="staging cannot"):
        harbor_staging.dockerfile_replay(task)


def test_replay_refuses_run_with_build_flags(tmp_path):
    # `RUN --mount=type=cache …` needs a builder; a plain shell drops the mount
    # and the command may still exit 0.
    task = _task_dir(tmp_path, "FROM x\nRUN --mount=type=cache,target=/c pip install .\n")
    with pytest.raises(RuntimeError, match="build flags"):
        harbor_staging.dockerfile_replay(task)


def test_replay_refuses_an_unrecognised_directive(tmp_path):
    task = _task_dir(tmp_path, "FROM x\nFROMAGE brie\n")
    with pytest.raises(RuntimeError, match="unrecognised"):
        harbor_staging.dockerfile_replay(task)


def test_replay_ignores_runtime_contract_directives(tmp_path):
    task = _task_dir(
        tmp_path,
        "FROM x\nEXPOSE 8080\nLABEL a=b\nVOLUME /data\nENTRYPOINT ['sh']\nRUN only\n",
    )
    assert harbor_staging.dockerfile_replay(task) == ("only",)


# ─── harbor_staging_plan ─────────────────────────────────────────────────────


def test_pre_agent_plan_carries_the_log_tree_and_workdir_but_no_tests(tmp_path):
    task = _task_dir(tmp_path, "FROM x\nWORKDIR /app/repo\n")
    plan = harbor_staging.harbor_staging_plan(task)
    # The oracle is the answer key for SWE-bench; it must not be present while
    # the agent is running. See harbor_verify_plan.
    assert plan.uploads == ()
    assert "/logs/verifier" in plan.mkdirs
    assert plan.workdir == "/app/repo"
    # tar unpacks the payload, bash runs the oracle — both must exist first.
    assert set(plan.requires) == {"bash", "tar"}
    assert plan.commands == ()


def test_pre_agent_plan_replays_the_build_when_asked(tmp_path):
    task = _task_dir(tmp_path, "FROM x\nWORKDIR /testbed\nRUN install-uv\n")
    plan = harbor_staging.harbor_staging_plan(task, replay_dockerfile=True)
    assert plan.commands == ("install-uv",)
    assert plan.workdir == "/testbed"


def test_pre_agent_plan_propagates_extra_required_tools(tmp_path):
    plan = harbor_staging.harbor_staging_plan(
        _task_dir(tmp_path, "FROM x\n"), requires=("bash", "git")
    )
    assert plan.requires == ("bash", "tar", "git")  # deduped, order preserved


# ─── harbor_verify_plan ──────────────────────────────────────────────────────


def test_verify_plan_stages_tests_at_the_absolute_oracle_path(tmp_path):
    task = _task_dir(tmp_path, "FROM x\n")
    plan = harbor_staging.harbor_verify_plan(task)
    assert plan.uploads == ((task / "tests", "/tests"),)
    # /logs may be gone if the agent cleaned up; the redirect in test.sh dies
    # without it, so the verify plan recreates it rather than assuming.
    assert "/logs/verifier" in plan.mkdirs


def test_verify_plan_is_none_without_a_tests_dir(tmp_path):
    # Not an error here — the caller decides, and logs, because a
    # separate-verifier task legitimately scores elsewhere.
    assert harbor_staging.harbor_verify_plan(_task_dir(tmp_path, tests=False)) is None
