#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
TerminalBench dataset loading and task representation.

Loads tasks from the Harbor framework's TerminalBench dataset
(``terminal-bench/terminal-bench-2``) or from local JSONL files.

TerminalBench tasks are containerised terminal challenges — each task
provides a Docker environment, a natural-language instruction, and
a test script that verifies the outcome.

The task dataclass itself lives in :mod:`agentsysperf.benchmarks.harbor_task`:
every field mirrors ``task.toml``, so there was nothing Terminal-Bench-specific
about it and a second Harbor-packaged benchmark reuses it unchanged.
``TerminalBenchTask`` is kept as an alias for the existing call sites.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from agentsysperf.benchmarks.harbor_task import HarborTask

logger = logging.getLogger(__name__)


#: Terminal-Bench's task representation. Identical to :class:`HarborTask` —
#: the Harbor task format *is* the schema — so this is an alias, not a subclass.
TerminalBenchTask = HarborTask


# ═══════════════════════════════════════════════════════════════════
# LOADING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════


def load_tasks_from_jsonl(
    path: str,
    limit: Optional[int] = None,
) -> List[TerminalBenchTask]:
    """Load tasks from a local JSONL file.

    Each line must be a JSON object with at least ``task_id`` and
    ``instruction``.
    """
    tasks: List[TerminalBenchTask] = []
    with open(path, "r") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if line:
                tasks.append(TerminalBenchTask.from_dict(json.loads(line)))
    logger.info("Loaded %d tasks from %s", len(tasks), path)
    return tasks


def load_tasks_from_harbor(
    dataset_name: str = "terminal-bench/terminal-bench-2",
    ref: str = "latest",
    limit: Optional[int] = None,
    categories: Optional[List[str]] = None,
    task_names: Optional[List[str]] = None,
) -> List[TerminalBenchTask]:
    """Load TerminalBench tasks from the Harbor registry.

    **REMOVED in Phase A**: Harbor integration deferred to Phase C.
    This function is a stub to maintain API compatibility.

    Raises
    ------
    NotImplementedError:
        Harbor loading is not available in Phase A.
    """
    raise NotImplementedError(
        "Harbor integration is not available in Phase A. "
        "Use load_tasks_from_jsonl() or generate_sample_tasks() instead."
    )


# ═══════════════════════════════════════════════════════════════════
# SAMPLE TASKS (for development / testing without Harbor)
# ═══════════════════════════════════════════════════════════════════


def generate_sample_tasks(n: int = 5) -> List[TerminalBenchTask]:
    """Generate synthetic sample tasks for development and testing.

    These do NOT require Docker or Harbor — they describe simple
    terminal tasks that can be tested with :class:`StandaloneEnvironment`.
    Each task includes ``setup_commands`` (seeded files in the env)
    and an ``oracle_command`` (exit 0 = pass) for Phase B scoring.

    Note: tasks operate in the env's working directory (cwd of the
    StandaloneEnvironment temp dir). The ``$PWD`` variable is the
    canonical reference.
    """
    _SAMPLES = [
        TerminalBenchTask(
            task_id="sample/count-lines",
            instruction=(
                "There are several `.py` files in the current working "
                "directory. Count the total number of lines across all of "
                "them and write the integer count (just the number, no "
                "other text) to a file named `result.txt` in the current "
                "working directory."
            ),
            category="coding",
            difficulty="easy",
            cpus=1,
            memory_mb=512,
            setup_commands=[
                # Seed three small .py files; total = 3 + 5 + 2 = 10 lines.
                "printf 'a=1\\nb=2\\nc=3\\n' > foo.py",
                "printf 'def f():\\n    pass\\n\\ndef g():\\n    pass\\n' > bar.py",
                "printf 'x=1\\ny=2\\n' > baz.py",
            ],
            # Oracle: result.txt exists, contains exactly "10".
            oracle_command="test -f result.txt && [ \"$(cat result.txt | tr -d '[:space:]')\" = '10' ]",
        ),
        TerminalBenchTask(
            task_id="sample/find-largest-file",
            instruction=(
                "There are several files in the current working "
                "directory. Identify the file with the largest size in "
                "bytes and write the file's name (just the basename, no "
                "directory prefix) to `largest.txt` in the current "
                "working directory."
            ),
            category="sysadmin",
            difficulty="easy",
            cpus=1,
            memory_mb=512,
            setup_commands=[
                # Seed files of differing sizes; biggest.bin is largest.
                "printf 'small' > small.txt",
                "head -c 200 /dev/urandom > medium.bin",
                "head -c 5000 /dev/urandom > biggest.bin",
            ],
            oracle_command="test -f largest.txt && [ \"$(cat largest.txt | tr -d '[:space:]')\" = 'biggest.bin' ]",
        ),
        TerminalBenchTask(
            task_id="sample/parse-json-logs",
            instruction=(
                "The file `app.log` in the current working directory "
                "contains one JSON object per line. Extract every entry "
                "whose `level` field equals `ERROR` and write them as a "
                "JSON array to `errors.json` in the current working "
                "directory."
            ),
            category="coding",
            difficulty="easy",
            cpus=1,
            memory_mb=512,
            setup_commands=[
                # Two ERROR entries among four lines.
                "printf '%s\\n' "
                "'{\"level\":\"INFO\",\"msg\":\"start\"}' "
                "'{\"level\":\"ERROR\",\"msg\":\"oops\"}' "
                "'{\"level\":\"WARN\",\"msg\":\"hmm\"}' "
                "'{\"level\":\"ERROR\",\"msg\":\"bad\"}' > app.log",
            ],
            # Oracle: errors.json parses as JSON array of length 2 with
            # both entries having level=ERROR.
            oracle_command=(
                "test -f errors.json && "
                "python3 -c \"import json,sys; "
                "d=json.load(open('errors.json')); "
                "assert isinstance(d,list) and len(d)==2 and "
                "all(e['level']=='ERROR' for e in d)\""
            ),
        ),
    ]
    return _SAMPLES[:n]
