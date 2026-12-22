#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""SWE-bench Verified as a Harbor-packaged benchmark.

This is the **scored** SWE-bench path. Its whole substance is inherited: task
supply from :mod:`agentsysperf.benchmarks.harbor_dataset`, environment and phase
spans from :class:`~agentsysperf.benchmarks.harbor_adapter.HarborAdapter`, and
scoring from :mod:`agentsysperf.benchmarks.harbor_scoring` — the instance's own
``tests/test.sh`` runs ``FAIL_TO_PASS``/``PASS_TO_PASS`` inside the instance
image and writes ``/logs/verifier/reward.txt``. What is specific to this
benchmark is its name and its default dataset, which is all this file contains.

Contrast :mod:`agentsysperf.benchmarks.swe_bench.adapter` (the older
mini-swe-agent path), which never executes a test: it scores the agent's own
report that it submitted a patch. That adapter is now explicitly UNSCORED and
carries a different ``name`` so no stored run can conflate the two.

Packaging facts measured on 2026-08-18 against the live registry, because they
shape what this path can and cannot do:

* ``swebench-verified`` lives in Harbor's **legacy** registry (flat name, 500
  tasks, resolved at commit ``86723674f04e4209ac479d0fb75d9d9f44b4377e``), not
  the content-addressed package registry.
* It declares **no** ``[environment].docker_image``. The image is named only in
  ``environment/Dockerfile``'s ``FROM swebench/sweb.eval.x86_64.<instance>``, and
  two ``RUN`` steps on top of it matter (``tests/test.sh`` calls ``uv run``).
  On Kubernetes that is handled by the base-image + replay fallback in
  :mod:`agentsysperf.benchmarks.terminal_bench.sandbox_factory`; on Docker,
  Harbor builds the Dockerfile as usual.
* ``tests/config.json`` carries the gold ``patch``, ``FAIL_TO_PASS`` and
  ``hints_text``, which is why ``HarborAdapter`` stages ``tests/`` only in the
  ``commit`` phase. Running this benchmark against a build that stages tests
  before the agent would silently hand it the answer.
* Every task declares ``cpus = 1`` and a 3000 s agent timeout.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional

from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
from agentsysperf.benchmarks.harbor_dataset import load_harbor_dataset
from agentsysperf.benchmarks.harbor_task import HarborTask, tasks_from_load

#: Legacy-registry dataset name. Routing is by name shape, so the flat form is
#: what selects the legacy client (see ``harbor_dataset.resolve_dataset_client``).
SWEBENCH_VERIFIED = "swebench-verified"


def load_swe_bench_verified(
    ref: Optional[str] = None,
    limit: Optional[int] = None,
    task_names: Optional[List[str]] = None,
) -> Iterable[HarborTask]:
    """Load SWE-bench Verified instances as :class:`HarborTask` objects.

    ``limit`` caps tasks *requested* from the registry, so it also caps the
    download; with no limit this fetches all 500 instance directories.
    """
    load = load_harbor_dataset(
        dataset_name=SWEBENCH_VERIFIED,
        ref=ref,
        limit=limit,
        task_names=task_names,
    )
    return tasks_from_load(load)


class SweBenchVerifiedAdapter(HarborAdapter):
    """Drives Harbor-packaged SWE-bench Verified through any ``AgentInvoker``."""

    name = "swe_bench"
    version = "0.1.0"

    def _default_dataset_loader(self) -> Optional[Any]:
        """All 500 instances. No synthetic fallback exists for this benchmark.

        Unlike Terminal-Bench there is nothing to stand in for a real instance —
        a SWE-bench task *is* a repository at a commit — so a caller with no
        network gets an error from the loader rather than a sample that would
        look like a result.
        """
        return load_swe_bench_verified


__all__ = [
    "SWEBENCH_VERIFIED",
    "SweBenchVerifiedAdapter",
    "load_swe_bench_verified",
]
