#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Access the packaged default task selection for task-sized streams.

``data/clean_tasks_23.txt`` holds 19 tasks. The name is kept from 1.0, which documented
it, so a script that reads the file still finds it. Four tasks whose images have no
``pip`` (extract-elf, path-tracing, prove-plus-comm, winning-avg-corewars) left the set:
each cost a full timeout in an image-mode sandbox. Under image provisioning ``run-streams``
drops the ones that still fail ``data/tb2_screen.json`` (:mod:`agentsysperf.image_screen`);
docs/STREAMS.md names them.
"""

from __future__ import annotations

from importlib.resources import files

DEFAULT_TASK_RESOURCE = "data/clean_tasks_23.txt"


def load_default_task_text() -> str:
    """Read the curated task selection from the installed package."""
    return (
        files("agentsysperf")
        .joinpath(DEFAULT_TASK_RESOURCE)
        .read_text(encoding="utf-8")
    )
