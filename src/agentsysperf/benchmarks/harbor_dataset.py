#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Registry-agnostic Harbor task supply with screened admission.

Harbor 0.21 ships two dataset registries that cannot see each other:

* the **legacy** registry (flat names like ``swebench-verified``), served by
  ``HarborRegistryClient`` / ``JsonRegistryClient`` / ``GitRepoRegistryClient``
  and yielding :class:`~harbor.models.task.id.GitTaskId` or ``LocalTaskId``;
* the **package** registry (``org/name`` names like
  ``terminal-bench/terminal-bench-2``), served by ``PackageDatasetClient`` and
  yielding ``PackageTaskId`` pinned by ``sha256:`` digest.

This module routes on the dataset name the same way ``harbor datasets download``
does (``harbor/cli/download.py``), so any dataset either registry can serve is
loadable here. It deliberately knows nothing about Terminal-Bench: it returns
Harbor-native :class:`HarborTaskRecord` objects and leaves the mapping to a
benchmark-specific loader.

**Screened admission.** Not every Harbor task is something AgentSysPerf can
measure honestly. A task that needs a GPU, a Windows container, multiple steps,
a separate verifier container, or MCP servers would either crash the environment
or silently produce a number that means something else. Rather than degrade,
:func:`screen_task` refuses it and :func:`load_harbor_dataset` reports the
refusals alongside the admitted tasks, so the count that reaches a run is
attributable.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# SKIP REASONS
# ═══════════════════════════════════════════════════════════════════

SKIP_INVALID_TASK_DIR = "invalid_task_dir"
SKIP_GPUS = "gpus"
SKIP_TPU = "tpu"
SKIP_NON_LINUX = "non_linux"
SKIP_MULTI_STEP = "multi_step"
SKIP_SEPARATE_VERIFIER = "separate_verifier"
SKIP_MCP_SERVERS = "mcp_servers"
SKIP_NO_TEST_SCRIPT = "no_test_script"
SKIP_ENV_NOT_ALLOWED = "env_not_allowed"


@dataclass(frozen=True)
class SkippedTask:
    """One task refused at admission, with the reason it was refused."""

    name: str
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class HarborTaskRecord:
    """An admitted Harbor task, with its provenance pin.

    ``task`` is a live ``harbor.models.task.task.Task``; ``task_ref`` is the
    canonical reference string for the source (digest-pinned for package tasks,
    commit-pinned for git tasks) and is what belongs in a results store.
    """

    task: Any
    task_path: Path
    name: str          # Harbor Task.name — "org/name" for package tasks
    short_name: str    # name without the org prefix
    task_ref: str
    content_hash: Optional[str] = None
    has_solution: bool = False


@dataclass
class HarborDatasetLoad:
    """Result of loading one dataset: what was admitted, what was refused."""

    tasks: List[HarborTaskRecord] = field(default_factory=list)
    skipped: List[SkippedTask] = field(default_factory=list)
    dataset_name: str = ""
    dataset_ref: str = ""
    resolved_ref: str = ""

    @property
    def skip_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.skipped:
            counts[entry.reason] = counts.get(entry.reason, 0) + 1
        return counts


# ═══════════════════════════════════════════════════════════════════
# REGISTRY ROUTING
# ═══════════════════════════════════════════════════════════════════


def resolve_dataset_client(
    dataset_name: str,
    *,
    registry_url: Optional[str] = None,
    registry_path: Optional[Path] = None,
    repo: Optional[str] = None,
) -> Any:
    """Return the registry client that can serve *dataset_name*.

    Routing mirrors ``harbor/cli/download.py``: an explicit ``repo`` or local
    registry wins, then an ``org/name`` dataset goes to the package registry,
    and anything else to the legacy registry.
    """
    if repo is not None:
        from harbor.registry.client.factory import RegistryClientFactory

        return RegistryClientFactory.create(repo=repo, registry_path=registry_path)

    if registry_url is not None or registry_path is not None:
        from harbor.registry.client.factory import RegistryClientFactory

        return RegistryClientFactory.create(
            registry_url=registry_url, registry_path=registry_path
        )

    if "/" in dataset_name:
        from harbor.registry.client.package import PackageDatasetClient

        return PackageDatasetClient()

    from harbor.registry.client.factory import RegistryClientFactory

    return RegistryClientFactory.create()


def dataset_ref_arg(dataset_name: str, ref: Optional[str]) -> str:
    """Build the ``name[@version]`` string a registry client expects.

    The package registry requires a version (it defaults to ``latest``); the
    legacy registry resolves the best version itself when none is given, and
    ``PackageReference.parse`` semantics do not apply to it.
    """
    if ref:
        return f"{dataset_name}@{ref}"
    if "/" in dataset_name:
        return f"{dataset_name}@latest"
    return dataset_name


def task_ref_str(task_id: Any) -> str:
    """Canonical, fully-pinned reference string for any Harbor task id.

    Structural rather than ``isinstance``-based so it works without Harbor
    importable (and so a new task-id type degrades to ``str`` instead of
    raising).
    """
    org = getattr(task_id, "org", None)
    if org is not None:
        return f"{org}/{task_id.name}@{getattr(task_id, 'ref', None) or 'latest'}"

    git_url = getattr(task_id, "git_url", None)
    if git_url is not None:
        commit = getattr(task_id, "git_commit_id", None) or "HEAD"
        return f"{git_url}#{task_id.path}@{commit}"

    path = getattr(task_id, "path", None)
    if path is not None:
        return f"local:{path}"

    return str(task_id)


def task_short_name(task_id: Any) -> str:
    """Bare task name (no org prefix) for an unresolved task id.

    Usable *before* download, so a name filter need not pull payloads it will
    immediately discard.
    """
    get_name = getattr(task_id, "get_name", None)
    name = get_name() if callable(get_name) else str(task_id)
    return name.split("/")[-1]


# ═══════════════════════════════════════════════════════════════════
# ADMISSION SCREENING
# ═══════════════════════════════════════════════════════════════════


def screen_task(task_path: Path) -> Optional[SkippedTask]:
    """Return why *task_path* cannot be measured here, or ``None`` if it can.

    Every check is a property of the task on disk, so this runs offline against
    the task cache.
    """
    from harbor.models.task.config import TaskOS
    from harbor.models.task.paths import TaskPaths
    from harbor.models.task.task import Task
    from harbor.models.task.verifier_mode import task_has_any_separate_verifier

    name = task_path.name

    if not Task.is_valid_dir(task_path):
        return SkippedTask(name, SKIP_INVALID_TASK_DIR, str(task_path))

    try:
        task = Task(task_path)
    except Exception as e:  # pragma: no cover — is_valid_dir should catch these
        return SkippedTask(name, SKIP_INVALID_TASK_DIR, f"{type(e).__name__}: {e}")

    name = task.name
    config = task.config
    env = config.environment

    if config.steps:
        # Harbor sets Task.instruction to "" for multi-step tasks, so an agent
        # would be handed nothing to do.
        return SkippedTask(name, SKIP_MULTI_STEP, f"{len(config.steps)} steps")

    if (env.gpus or 0) > 0:
        return SkippedTask(name, SKIP_GPUS, f"gpus={env.gpus}")

    if env.tpu is not None:
        return SkippedTask(name, SKIP_TPU, str(env.tpu))

    if env.os != TaskOS.LINUX:
        return SkippedTask(name, SKIP_NON_LINUX, env.os.value)

    if task_has_any_separate_verifier(config):
        # Scoring would need a second container we do not provision.
        return SkippedTask(name, SKIP_SEPARATE_VERIFIER, "verifier runs separately")

    if env.mcp_servers:
        # Our agent loop exposes only `shell` and `submit`; an MCP-shaped task
        # would score 0 for a reason that has nothing to do with the hardware.
        return SkippedTask(
            name,
            SKIP_MCP_SERVERS,
            ",".join(s.name for s in env.mcp_servers),
        )

    if TaskPaths(task_path).discovered_test_path_for(env.os) is None:
        return SkippedTask(name, SKIP_NO_TEST_SCRIPT, f"os={env.os.value}")

    from agentsysperf.benchmarks import task_env

    why = task_env.refusal(task)
    if why:
        # Its env templates ask for a variable the driver will not hand to a task.
        return SkippedTask(name, SKIP_ENV_NOT_ALLOWED, why)

    return None


# ═══════════════════════════════════════════════════════════════════
# LOADING
# ═══════════════════════════════════════════════════════════════════


def load_harbor_dataset(
    dataset_name: str = "terminal-bench/terminal-bench-2",
    ref: Optional[str] = None,
    *,
    limit: Optional[int] = None,
    task_names: Optional[Sequence[str]] = None,
    registry_url: Optional[str] = None,
    registry_path: Optional[Path] = None,
    repo: Optional[str] = None,
    overwrite: bool = False,
) -> HarborDatasetLoad:
    """Load a Harbor dataset from whichever registry can serve it.

    Parameters
    ----------
    dataset_name:
        ``org/name`` for a package dataset, a flat name for a legacy one.
    ref:
        Dataset version, tag, or ``sha256:`` digest. ``None`` means ``latest``
        for package datasets and "let the registry resolve it" for legacy ones.
    limit:
        Cap on tasks *requested*. Screening happens after download, so the
        admitted count can be lower; the shortfall is logged.
    task_names:
        Bare task names (org prefix optional). Applied before download.
    registry_url / registry_path / repo:
        Force a specific legacy registry source (``registry_path`` is the
        air-gapped ``registry.json`` route).
    """
    try:
        import harbor  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Harbor is required to load registry datasets. Install with:\n"
            "  pip install 'harbor>=0.21'\n"
            f"Original error: {e}"
        ) from e

    return asyncio.run(
        _load_harbor_dataset_async(
            dataset_name=dataset_name,
            ref=ref,
            limit=limit,
            task_names=task_names,
            registry_url=registry_url,
            registry_path=registry_path,
            repo=repo,
            overwrite=overwrite,
        )
    )


async def _load_harbor_dataset_async(
    *,
    dataset_name: str,
    ref: Optional[str],
    limit: Optional[int],
    task_names: Optional[Sequence[str]],
    registry_url: Optional[str],
    registry_path: Optional[Path],
    repo: Optional[str],
    overwrite: bool,
) -> HarborDatasetLoad:
    client = resolve_dataset_client(
        dataset_name,
        registry_url=registry_url,
        registry_path=registry_path,
        repo=repo,
    )
    ref_arg = dataset_ref_arg(dataset_name, ref)

    logger.info("Loading Harbor dataset %s via %s", ref_arg, type(client).__name__)
    metadata = await client.get_dataset_metadata(ref_arg)

    task_ids = list(metadata.task_ids)
    total = len(task_ids)

    if task_names:
        wanted = {name.split("/")[-1] for name in task_names}
        task_ids = [tid for tid in task_ids if task_short_name(tid) in wanted]
        found = {task_short_name(tid) for tid in task_ids}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(
                f"task(s) not in {dataset_name}: {missing} "
                f"({total} tasks in the dataset)"
            )

    if limit is not None:
        task_ids = task_ids[:limit]

    logger.info("Dataset %s has %d tasks; downloading %d", dataset_name, total, len(task_ids))

    from harbor.tasks.client import TaskClient

    download = await TaskClient().download_tasks(
        task_ids=task_ids,
        overwrite=overwrite,
        export=False,  # cache layout — content-addressed, shared across runs
    )

    load = HarborDatasetLoad(
        dataset_name=dataset_name,
        dataset_ref=ref or "",
        resolved_ref=(
            metadata.dataset_version_content_hash or metadata.version or ""
        ),
    )

    from harbor.models.task.paths import TaskPaths
    from harbor.models.task.task import Task

    for task_id, result in zip(task_ids, download.results):
        task_path = result.path
        skip = screen_task(task_path)
        if skip is not None:
            load.skipped.append(skip)
            continue

        task = Task(task_path)
        load.tasks.append(
            HarborTaskRecord(
                task=task,
                task_path=task_path,
                name=task.name,
                short_name=task.short_name,
                task_ref=task_ref_str(task_id),
                content_hash=result.content_hash or result.resolved_git_commit_id,
                has_solution=(
                    TaskPaths(task_path).discovered_solve_path is not None
                ),
            )
        )

    if load.skipped:
        logger.warning(
            "Harbor dataset %s: admitted %d task(s), refused %d (%s)",
            dataset_name,
            len(load.tasks),
            len(load.skipped),
            ", ".join(f"{k}={v}" for k, v in sorted(load.skip_counts.items())),
        )
    else:
        logger.info("Harbor dataset %s: admitted %d task(s)", dataset_name, len(load.tasks))

    return load


__all__ = [
    "HarborDatasetLoad",
    "HarborTaskRecord",
    "SkippedTask",
    "dataset_ref_arg",
    "load_harbor_dataset",
    "resolve_dataset_client",
    "screen_task",
    "task_ref_str",
    "task_short_name",
    "SKIP_GPUS",
    "SKIP_INVALID_TASK_DIR",
    "SKIP_MCP_SERVERS",
    "SKIP_MULTI_STEP",
    "SKIP_NON_LINUX",
    "SKIP_NO_TEST_SCRIPT",
    "SKIP_SEPARATE_VERIFIER",
    "SKIP_TPU",
]
