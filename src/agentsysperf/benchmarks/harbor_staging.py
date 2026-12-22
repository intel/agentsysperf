#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Staging plans for Harbor tasks, on any backend.

A Harbor task states its environment three ways at once, and which one a backend
can use depends on what that backend can do:

* ``[environment].docker_image`` — a prebuilt, pullable image. Terminal-Bench 2
  declares one for 84 of 89 tasks, so the Kubernetes backend can run the exact
  image Docker would have run.
* ``environment/Dockerfile`` — the recipe. The Docker backend builds it; a pod
  cannot, because there is no builder in the cluster.
* ``tests/`` — the oracle, which is *not* in either of the above. Harbor uploads
  it inside its own ``Verifier.verify()``, which this repo never calls.

SWE-bench Verified declares **no** ``docker_image``: its image is named only in
its Dockerfile's ``FROM`` line, and two ``RUN`` steps (install ``uv``, create
``/logs``) are needed on top of it — ``tests/test.sh`` invokes ``uv run``. That is
what :func:`dockerfile_replay` is for: when no built image exists, provision from
the base image and replay the directives the build would have applied. It
**refuses** to replay a Dockerfile whose directives cannot be reproduced by
running commands (``COPY``, ``ENV``, ``USER``, …) rather than producing an
environment that differs from the one the task declares.

Why the oracle is staged separately (:func:`harbor_verify_plan`): SWE-bench's
``tests/config.json`` contains the *gold patch*, ``FAIL_TO_PASS`` and
``hints_text``. Uploading ``tests/`` before the agent runs hands it the answer —
``cat /tests/config.json`` resolves the instance. So the pre-agent plan carries
the log tree and the environment, and the oracle lands only in the ``commit``
phase, matching where Harbor itself puts it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from agentsysperf.benchmarks.staging import StagingPlan

logger = logging.getLogger(__name__)

#: Harbor's test scripts redirect reward/CTRF output into /logs/verifier. When
#: the tree is missing the script dies on the redirect, not the assertion.
_LOG_DIRS = ("/logs/verifier", "/logs/agent", "/logs/artifacts")

#: Needed by staging itself (tar extracts the payload) and by the oracle
#: (``bash /tests/test.sh``). Probed in the pod before anything is copied.
_REQUIRED_TOOLS = ("bash", "tar")

#: Directives whose effect a shell command cannot reproduce after the fact.
#: ``ENV`` and ``USER`` are here because neither exec channel in this repo takes
#: an environment or a user, so honouring them would be a silent no-op; ``COPY``
#: and ``ADD`` need build context we do not have.
_UNREPLAYABLE = ("COPY", "ADD", "ENV", "ARG", "USER", "SHELL", "ONBUILD")

#: Directives that describe the image's runtime contract, not its contents. The
#: sandbox runtime replaces the entrypoint anyway, so dropping these is exact.
_IGNORABLE = (
    "CMD", "ENTRYPOINT", "EXPOSE", "LABEL", "MAINTAINER", "VOLUME",
    "HEALTHCHECK", "STOPSIGNAL",
)


def _dockerfile_directives(task_path: Path) -> list[tuple[str, str]]:
    """Return ``(DIRECTIVE, argument)`` pairs from a task's Dockerfile.

    Comments are dropped and backslash continuations joined, so a multi-line
    ``RUN`` arrives as one command exactly as the builder would run it.
    """
    dockerfile = Path(task_path) / "environment" / "Dockerfile"
    if not dockerfile.is_file():
        return []
    joined: list[str] = []
    pending = ""
    for raw in dockerfile.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + "\n"
            continue
        joined.append(pending + line)
        pending = ""
    if pending:
        joined.append(pending)

    out: list[tuple[str, str]] = []
    for line in joined:
        parts = line.split(None, 1)
        if not parts:
            continue
        out.append((parts[0].upper(), parts[1].strip() if len(parts) > 1 else ""))
    return out


def dockerfile_base_image(task_path: Path) -> str:
    """Return the image a task's Dockerfile builds ``FROM``, or ``""``.

    The fallback for tasks that declare no ``docker_image``. Only single-stage
    builds are resolvable: a multi-stage Dockerfile's last ``FROM`` names an
    intermediate stage, not a pullable image, so it returns ``""`` and the
    caller aborts rather than provisioning the wrong thing.
    """
    froms = [arg for name, arg in _dockerfile_directives(task_path) if name == "FROM"]
    if len(froms) != 1:
        if froms:
            logger.warning(
                "%s has %d FROM directives (multi-stage); no single base image "
                "to provision from", task_path, len(froms),
            )
        return ""
    tokens = [t for t in froms[0].split() if not t.startswith("--")]
    if not tokens or len(tokens) > 1:  # `FROM x AS builder` is multi-stage
        return ""
    image = tokens[0]
    if "$" in image:
        logger.warning("%s: FROM %r uses build args; not resolvable", task_path, image)
        return ""
    return image


def dockerfile_workdir(task_path: Path, default: str = "/app") -> str:
    """Return the effective ``WORKDIR`` of a Harbor task's environment image.

    The agent must start where the task expects — fix-git's Dockerfile ends
    with ``WORKDIR /app/personal-site``, and an agent that starts in ``/app``
    instead sees no repository at all. Docker applies the image's WORKDIR
    automatically; the sandbox runtime hardcodes ``cwd=/app`` for every command,
    so the value has to be read here and re-applied per exec.

    Later directives win, and a relative WORKDIR is resolved against the one
    before it, per Dockerfile semantics.
    """
    workdir = default
    for name, arg in _dockerfile_directives(task_path):
        if name != "WORKDIR":
            continue
        value = arg.strip().strip('"').strip("'")
        if "$" in value:
            # Build-arg interpolation is not resolvable without a build; using
            # the literal would silently put the agent in a nonexistent dir.
            logger.warning(
                "WORKDIR %r in %s uses build args; falling back to %s",
                value, task_path, workdir,
            )
            continue
        workdir = value if value.startswith("/") else f"{workdir.rstrip('/')}/{value}"
    return workdir


def dockerfile_replay(task_path: Path) -> tuple[str, ...]:
    """Return the ``RUN`` commands needed to reproduce a task's build.

    Raises
    ------
    RuntimeError
        If the Dockerfile contains a directive that running commands cannot
        reproduce. Abort-don't-degrade: an agent in an environment that is
        *nearly* the declared one produces a number attributable to nothing.
    """
    commands: list[str] = []
    for name, arg in _dockerfile_directives(task_path):
        if name == "RUN":
            if arg.lstrip().startswith("--"):
                raise RuntimeError(
                    f"{task_path}: RUN with build flags ({arg.split()[0]}) cannot "
                    "be replayed outside a builder; prebuild and push the image"
                )
            commands.append(arg)
        elif name in _UNREPLAYABLE:
            raise RuntimeError(
                f"{task_path}: Dockerfile uses {name}, which staging cannot "
                f"reproduce (no build context, and this repo's exec channels take "
                f"neither an environment nor a user). Prebuild the image and "
                f"declare it as [environment].docker_image, or run this task on "
                f"the Docker backend, which builds the Dockerfile."
            )
        elif name in ("FROM", "WORKDIR") or name in _IGNORABLE:
            continue
        else:
            raise RuntimeError(
                f"{task_path}: unrecognised Dockerfile directive {name!r}; "
                "refusing to guess whether it affects the environment"
            )
    return tuple(commands)


def harbor_staging_plan(
    task_path: Path,
    *,
    replay_dockerfile: bool = False,
    requires: tuple[str, ...] = (),
) -> StagingPlan:
    """The plan for what a task needs in place **before the agent starts**.

    Deliberately *not* in the plan: the task's ``tests/`` (see
    :func:`harbor_verify_plan`) and, unless ``replay_dockerfile`` is set, the
    task environment itself — most Harbor tasks declare a prebuilt
    ``docker_image`` and ``provision='image'`` gives the environment for free.

    Parameters
    ----------
    replay_dockerfile:
        Replay the Dockerfile's ``RUN`` steps as setup commands. Needed when the
        pod was provisioned from the task's *base* image because no built image
        was declared. Raises if the Dockerfile is not replayable.
    requires:
        Extra binaries to probe for, on top of the ones staging itself needs.
    """
    task_path = Path(task_path)
    commands = dockerfile_replay(task_path) if replay_dockerfile else ()
    return StagingPlan(
        mkdirs=_LOG_DIRS,
        commands=commands,
        requires=tuple(dict.fromkeys(_REQUIRED_TOOLS + requires)),
        workdir=dockerfile_workdir(task_path),
    )


def harbor_verify_plan(task_path: Path) -> Optional[StagingPlan]:
    """The plan for the oracle: ``tests/`` at ``/tests``, staged at verify time.

    Returns ``None`` when the task has no ``tests/`` — not fatal (a
    separate-verifier task scores elsewhere) but the caller should say so,
    because the alternative is a silent 0 for every trial.
    """
    tests_dir = Path(task_path) / "tests"
    if not tests_dir.is_dir():
        return None
    return StagingPlan(uploads=((tests_dir, "/tests"),), mkdirs=_LOG_DIRS)


__all__ = [
    "dockerfile_base_image",
    "dockerfile_replay",
    "dockerfile_workdir",
    "harbor_staging_plan",
    "harbor_verify_plan",
]
