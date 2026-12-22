#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep's task images, made ready once before its first cell.

A cell times its trials, so what it measures should not include making an image.
By default every task runs the prebuilt image its ``task.toml`` declares
(``docker_image``): each is required locally and pulled when missing, with the
helper ``run-streams`` uses (:func:`~agentsysperf.benchmarks.terminal_bench.prebuild.ensure_task_images`).

``--force-build`` makes Harbor build every trial's image from the task's
Dockerfile inside the cell. Each task's environment is then built once here
first, from the same build context Harbor uses (the task's ``environment/``
directory and its Dockerfile), so the cells' builds find a warm layer cache and
a task whose Dockerfile no longer builds refuses the sweep instead of failing
inside it.

Either way a task that cannot be made ready refuses the whole sweep, naming every
such task, before any cell runs or any row is stored.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from agentsysperf.sweep.spec import SweepRefused, SweepSpec

logger = logging.getLogger(__name__)

# The registry dataset `harbor run -d` names when the sweep has no --dataset-path.
TB2_DATASET = "terminal-bench/terminal-bench-2"

# A cold build of a large task image can take many minutes; this one is outside
# every measured cell, so it is given far longer than Harbor's per-trial default.
_BUILD_TIMEOUT_S = 3600
_BUILD_TAIL_LINES = 20

_NO_DOCKER = "`docker` was not found on PATH; a sweep runs its tasks' images under Docker"


def _refuse(what: str, failed: List[str]) -> None:
    raise SweepRefused(
        f"{len(failed)} task(s) {what}, so the sweep was not started:\n"
        + "\n".join(f"  {line}" for line in failed)
    )


def resolve_tasks(spec: SweepSpec) -> Dict[str, Any]:
    """The sweep's tasks as Harbor task handles, keyed by the name the spec gives.

    From ``--dataset-path`` when set (the task directory named like the task), else
    from the registry dataset, the same source ``harbor run`` will use.
    """
    from agentsysperf.benchmarks.harbor_task import HarborTaskHandle

    if spec.dataset_path:
        from harbor.models.task.task import Task

        out: Dict[str, Any] = {}
        failed: List[str] = []
        for name in spec.tasks:
            path = Path(spec.dataset_path) / name.split("/")[-1]
            if not Task.is_valid_dir(path):
                failed.append(f"{name}: no Harbor task directory at {path}")
                continue
            out[name] = SimpleNamespace(
                task_id=name,
                extra={"harbor": HarborTaskHandle(task_path=path, task_id_str=f"local:{path}")},
            )
        if failed:
            _refuse("could not be found under --dataset-path", failed)
        return out

    from agentsysperf.run_driver import _load_harbor_tasks_cached

    short = [name.split("/")[-1] for name in spec.tasks]
    try:
        loaded = _load_harbor_tasks_cached(
            dataset_name=TB2_DATASET, ref=None, task_names=short, limit=None,
        )
    except Exception as e:  # registry, network or dataset errors alike: nothing can run
        raise SweepRefused(
            f"could not resolve the sweep's tasks from {TB2_DATASET}: "
            f"{type(e).__name__}: {e}"
        ) from e
    by_short = {task.task_id.split("/")[-1]: task for task in loaded}
    missing = [f"{name}: not admitted from {TB2_DATASET}"
               for name, s in zip(spec.tasks, short) if s not in by_short]
    if missing:
        _refuse("could not be resolved", missing)
    return {name: by_short[s] for name, s in zip(spec.tasks, short)}


def ensure_prebuilt(tasks: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Require every task's prebuilt image locally, pulling what is missing.

    Returns ``{task: {"source": "prebuilt", "image": <reference>}}``.
    """
    from agentsysperf.benchmarks.terminal_bench.prebuild import (
        docker_image_for_task_path,
        ensure_task_images,
    )

    used: Dict[str, Dict[str, str]] = {}
    failed: List[str] = []
    for name, task in tasks.items():
        image = docker_image_for_task_path(task.extra["harbor"].task_path)
        if not image:
            failed.append(f"{name}: declares no prebuilt docker_image (--force-build "
                          "builds it from its Dockerfile instead)")
            continue
        logger.info("sweep images: %s needs %s", name, image)
        try:
            ensure_task_images([task])
        except FileNotFoundError as e:
            raise SweepRefused(_NO_DOCKER) from e
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as e:
            failed.append(f"{name}: {e}")
            continue
        used[name] = {"source": "prebuilt", "image": image}
    if failed:
        _refuse("have no usable prebuilt image", failed)
    return used


def build_locally(tasks: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Build every task's environment once, as Harbor's ``--force-build`` will.

    Returns ``{task: {"source": "local_build"}}``.
    """
    from harbor.models.task.paths import TaskPaths

    failed: List[str] = []
    for name, task in tasks.items():
        context = TaskPaths(task.extra["harbor"].task_path).environment_dir
        dockerfile = context / "Dockerfile"
        if not dockerfile.is_file():
            failed.append(f"{name}: no Dockerfile in {context} to build (drop "
                          "--force-build to run its prebuilt image)")
            continue
        logger.info("sweep images: building %s from %s", name, dockerfile)
        try:
            proc = subprocess.run(
                ["docker", "build", "--file", str(dockerfile), str(context)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=_BUILD_TIMEOUT_S, check=False,
            )
        except FileNotFoundError as e:
            raise SweepRefused(_NO_DOCKER) from e
        except subprocess.TimeoutExpired:
            failed.append(f"{name}: docker build did not finish in {_BUILD_TIMEOUT_S} s")
            continue
        if proc.returncode != 0:
            tail = (proc.stdout or "").splitlines()[-_BUILD_TAIL_LINES:]
            failed.append(f"{name}: docker build exited {proc.returncode}; its last "
                          f"{len(tail)} line(s):\n" + "\n".join(f"    {t}" for t in tail))
    if failed:
        _refuse("did not build", failed)
    return {name: {"source": "local_build"} for name in tasks}


def prepare(spec: SweepSpec) -> Dict[str, Any]:
    """Make the sweep's task images ready; the sweep metadata that says how."""
    tasks = resolve_tasks(spec)
    if spec.force_build:
        return {"image_source": "local_build", "task_images": build_locally(tasks)}
    return {"image_source": "prebuilt", "task_images": ensure_prebuilt(tasks)}


__all__ = ["TB2_DATASET", "build_locally", "ensure_prebuilt", "prepare", "resolve_tasks"]
