#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Harbor-backed task loader for Terminal-Bench.

Both halves of the work are benchmark-neutral and live elsewhere:
:mod:`agentsysperf.benchmarks.harbor_dataset` owns registry routing, download
and admission screening, and :mod:`agentsysperf.benchmarks.harbor_task` owns the
mapping from an admitted Harbor task to a :class:`HarborTask`. This module is the
Terminal-Bench-facing entry point over the two, kept because existing callers
(examples, scripts) import ``load_tasks_from_harbor_registry`` from here.

Requires Harbor >=0.21 and Python >=3.12.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from agentsysperf.benchmarks.harbor_dataset import load_harbor_dataset
from agentsysperf.benchmarks.harbor_task import (
    HarborTask,
    HarborTaskHandle,
    tasks_from_load,
)

TB2_DATASET = "terminal-bench/terminal-bench-2"


def load_tasks_from_harbor_registry(
    dataset_name: str = TB2_DATASET,
    ref: Optional[str] = None,
    limit: Optional[int] = None,
    categories: Optional[List[str]] = None,
    task_names: Optional[List[str]] = None,
) -> Iterable[HarborTask]:
    """Load tasks from any Harbor dataset the registries can serve.

    Downloads to Harbor's content-addressed cache and returns
    :class:`HarborTask` dataclasses with Harbor handles attached. Tasks we
    cannot measure honestly (GPU, Windows, multi-step, separate verifier, MCP)
    are refused at admission rather than run — see
    :func:`~agentsysperf.benchmarks.harbor_dataset.screen_task`.

    Parameters
    ----------
    dataset_name:
        ``org/name`` for a package dataset (``terminal-bench/terminal-bench-2``)
        or a flat name for a legacy one (``swebench-verified``).
    ref:
        Dataset version, tag, or ``sha256:`` digest. ``None`` means ``latest``.
    limit:
        Maximum tasks to request.
    categories:
        Keep only tasks whose ``[metadata].category`` is in this list.
    task_names:
        Filter by task name (org prefix optional), applied before download.
    """
    load = load_harbor_dataset(
        dataset_name=dataset_name,
        ref=ref,
        limit=limit,
        task_names=task_names,
    )
    return tasks_from_load(load, categories=categories)


__all__ = [
    "TB2_DATASET",
    "HarborTaskHandle",
    "load_tasks_from_harbor_registry",
    "tasks_from_load",
]
