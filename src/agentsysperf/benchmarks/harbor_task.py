#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A Harbor task as AgentSysPerf sees it.

Every field here mirrors something in Harbor's ``task.toml`` +
``instruction.md`` — resource budget, network posture, timeouts, ``[metadata]``
— so this dataclass is the right shape for *any* Harbor-packaged benchmark, not
just Terminal-Bench. It was originally written as ``TerminalBenchTask``; that
name is still an alias in
:mod:`agentsysperf.benchmarks.terminal_bench.dataset`.

Harbor owns the container lifecycle; we own metrics and comparison. The three
fields that are *not* from ``task.toml`` are ``oracle_command`` and
``setup_commands`` (used only by synthetic sample tasks, which have no Harbor
package behind them) and ``extra``, where the loader stashes the Harbor handle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from agentsysperf.benchmarks.harbor_dataset import (
        HarborDatasetLoad,
        HarborTaskRecord,
    )

logger = logging.getLogger(__name__)


@dataclass
class HarborTask:
    """One task instance from a Harbor dataset (or a synthetic stand-in)."""

    task_id: str
    instruction: str  # markdown task description

    # Classification. Harbor's ``[metadata]`` is free-form; these two keys are
    # conventional, and absent keys stay empty rather than being guessed.
    category: str = ""     # e.g. "coding", "sysadmin", "ml", "crypto"
    difficulty: str = ""   # e.g. "easy", "medium", "hard"

    # Resource budget declared by the task. Informational for measurement
    # purposes: the CPU count is deliberately NOT enforced as a Docker quota
    # (see environments/harbor.py), and the cpuset comes from the run's
    # ResourceBudget instead.
    cpus: int = 1
    memory_mb: int = 2048
    storage_mb: int = 4096
    gpus: int = 0

    # Network posture. Harbor's ``allow_internet`` is deprecated and reads back
    # as None from >=0.21; ``network_mode`` ("no-network" | "public" |
    # "allowlist") is the authoritative field, and allow_internet is derived.
    network_mode: str = "public"
    allow_internet: bool = False

    # Timeouts
    agent_timeout_sec: float = 900.0
    verifier_timeout_sec: float = 600.0

    # Environment the verifier's test script needs, from ``[verifier.env]``.
    # Values may be ``${VAR}`` / ``${VAR:-default}`` templates resolved against
    # the *host* environment at oracle time, exactly as Harbor's own Verifier
    # does — so this dict holds templates, never resolved secrets. tau3-bench's
    # LLM-judged tasks are the live case: their test.sh needs OPENAI_API_KEY and
    # OPENAI_BASE_URL to reach a verdict at all.
    verifier_env: Dict[str, str] = field(default_factory=dict)

    # Metadata
    has_solution: bool = False
    authors: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    dataset_name: str = ""  # Harbor dataset this task came from

    # Oracle: shell command run in the env after the agent finishes.
    # Exit code 0 → task passed. Empty string → no inline oracle, which is the
    # case for every Harbor-packaged task: those are scored by tests/test.sh
    # through :mod:`agentsysperf.benchmarks.harbor_scoring`.
    oracle_command: str = ""

    # Optional: setup commands run in the env before the agent starts
    # (e.g. seed input files). Each is a shell command; failures abort.
    setup_commands: List[str] = field(default_factory=list)

    # Extra metadata; the Harbor loader stores its task handle under "harbor".
    extra: Dict[str, Any] = field(default_factory=dict)

    # ──────────────────────────────────────────────────────────────
    # Constructors
    # ──────────────────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarborTask":
        """Create from a plain dictionary (e.g. loaded from JSONL)."""
        network_mode = data.get("network_mode", "public")
        return cls(
            task_id=data["task_id"],
            instruction=data.get("instruction", ""),
            category=data.get("category", ""),
            difficulty=data.get("difficulty", ""),
            cpus=data.get("cpus", 1),
            memory_mb=data.get("memory_mb", 2048),
            storage_mb=data.get("storage_mb", 4096),
            gpus=data.get("gpus", 0),
            network_mode=network_mode,
            # Derived from network_mode unless a JSONL row states it outright.
            allow_internet=data.get("allow_internet", network_mode != "no-network"),
            agent_timeout_sec=data.get("agent_timeout_sec", 900.0),
            verifier_timeout_sec=data.get("verifier_timeout_sec", 600.0),
            has_solution=data.get("has_solution", False),
            authors=data.get("authors", []),
            keywords=data.get("keywords", []),
            dataset_name=data.get("dataset_name", ""),
            oracle_command=data.get("oracle_command", ""),
            setup_commands=data.get("setup_commands", []),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a dictionary for JSONL export.

        Deliberately omits ``verifier_env`` (as it does ``oracle_command`` and
        ``setup_commands``): a JSONL-loaded task carries no Harbor handle, so it
        can never run the Harbor oracle that would use it, and round-tripping a
        credential template through a file we write has no upside.
        """
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "category": self.category,
            "difficulty": self.difficulty,
            "cpus": self.cpus,
            "memory_mb": self.memory_mb,
            "storage_mb": self.storage_mb,
            "gpus": self.gpus,
            "network_mode": self.network_mode,
            "allow_internet": self.allow_internet,
            "agent_timeout_sec": self.agent_timeout_sec,
            "verifier_timeout_sec": self.verifier_timeout_sec,
            "has_solution": self.has_solution,
            "authors": self.authors,
            "keywords": self.keywords,
            "dataset_name": self.dataset_name,
        }


@dataclass
class HarborTaskHandle:
    """Opaque handle carrying Harbor task provenance.

    Stored in ``HarborTask.extra['harbor']`` so the adapter can find the task
    directory later, and so a results row can name the exact source it ran.
    """

    task_path: Path
    task_id_str: str                       # canonical, pinned source reference
    resolved_commit: Optional[str] = None  # content hash (package) or git commit


def tasks_from_load(
    load: "HarborDatasetLoad",
    *,
    categories: Optional[List[str]] = None,
) -> List[HarborTask]:
    """Map an already-loaded Harbor dataset to :class:`HarborTask` objects.

    Splitting this from :func:`~agentsysperf.benchmarks.harbor_dataset.load_harbor_dataset`
    keeps download and caching separate from mapping, so a driver can cache the
    download once and map it per run.
    """
    tasks = [task_from_record(record, load.dataset_name) for record in load.tasks]
    if categories:
        tasks = [task for task in tasks if task.category in categories]
    logger.info("Mapped %d Harbor task(s) from %s", len(tasks), load.dataset_name)
    return tasks


def task_from_record(record: "HarborTaskRecord", dataset_name: str) -> HarborTask:
    """Map one admitted Harbor task to a :class:`HarborTask`."""
    config = record.task.config
    env_cfg = config.environment
    metadata = config.metadata or {}
    task_cfg = config.task

    authors = [
        a.name if hasattr(a, "name") else str(a)
        for a in (task_cfg.authors if task_cfg else [])
    ]

    task = HarborTask(
        task_id=record.name,
        instruction=record.task.instruction,
        # Harbor carries these in [metadata], which is free-form: absent keys
        # stay empty rather than being guessed from keywords.
        category=str(metadata.get("category", "")),
        difficulty=str(metadata.get("difficulty", "")),
        cpus=env_cfg.cpus or 1,
        memory_mb=env_cfg.memory_mb or 2048,
        storage_mb=env_cfg.storage_mb or 4096,
        gpus=env_cfg.gpus or 0,
        network_mode=env_cfg.network_mode.value,
        # allow_internet is unconditionally None in Harbor >=0.21; network_mode
        # is the field that carries the real posture.
        allow_internet=env_cfg.network_mode.value != "no-network",
        agent_timeout_sec=config.agent.timeout_sec or 900.0,
        verifier_timeout_sec=config.verifier.timeout_sec,
        verifier_env=dict(config.verifier.env or {}),
        has_solution=record.has_solution,
        authors=authors,
        keywords=list(task_cfg.keywords if task_cfg else []),
        dataset_name=dataset_name,
        # Harbor tasks are scored by tests/test.sh, not an inline oracle.
        oracle_command="",
        setup_commands=[],
    )

    task.extra["harbor"] = HarborTaskHandle(
        task_path=record.task_path,
        task_id_str=record.task_ref,
        resolved_commit=record.content_hash,
    )
    return task


__all__ = [
    "HarborTask",
    "HarborTaskHandle",
    "task_from_record",
    "tasks_from_load",
]
