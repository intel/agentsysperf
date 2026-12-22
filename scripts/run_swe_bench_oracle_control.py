#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Oracle control run for SWE-bench Verified on the Kubernetes sandbox backend.

The control question is not "how good is the agent" but "can anything pass at
all". It drives each instance's own ``solution/solve.sh`` through the real
adapter, the real pod, and the real oracle, and requires reward 1.0. A 0 here is
a harness fault — every agent number measured afterwards would have been capped
at that same 0.

What one pass proves, all of it first-time-tested for SWE-bench:

* the legacy-registry ``swebench-verified`` supply reaches ``list_tasks()``;
* the Dockerfile ``FROM`` fallback provisions a pod (these tasks declare no
  ``docker_image``) and its ``RUN`` steps are replayed at pod start;
* ``/testbed`` (the image's WORKDIR) is re-applied per exec;
* the answer key is absent while the agent runs and staged in the commit phase;
* ``tests/test.sh`` grades with the task's own declared verifier budget.

The router token is read from the cluster at run time and kept in process memory
only — never written to disk.

    .venv/bin/python scripts/run_swe_bench_oracle_control.py --node worker1
    .venv/bin/python scripts/run_swe_bench_oracle_control.py -n 2 --task astropy__astropy-7606
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


def kubectl(*args: str) -> str:
    return subprocess.run(
        ["kubectl", *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def discover_router() -> tuple[str, str]:
    """Return ``(router_url, router_token)`` read live from the cluster."""
    ip = kubectl(
        "get", "svc", "-n", "agent-sandbox-system", "sandbox-router-svc",
        "-o", "jsonpath={.spec.clusterIP}",
    )
    # The Secret and key the contract names, else agent-sandbox v0.5.x's defaults.
    secret = os.environ.get("AGENTSYSPERF_ROUTER_TOKEN_SECRET") or "sandbox-router-auth"
    key = os.environ.get("AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY") or "ROUTER_AUTH_TOKEN"
    token = kubectl(
        "get", "secret", "-n", "agent-sandbox-system", secret,
        "-o", f"jsonpath={{.data.{key}}}",
    )
    return f"http://{ip}:8080", base64.b64decode(token).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", "--num-tasks", type=int, default=1)
    ap.add_argument(
        "--task", action="append", default=None,
        help="instance id (repeatable); default is the first -n of the dataset",
    )
    ap.add_argument("--node", default=os.environ.get("AGENTSYSPERF_SANDBOX_NODE", ""))
    ap.add_argument(
        "--solve-timeout", type=float, default=900.0,
        help="ceiling on solve.sh; the oracle uses the task's declared budget",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    url, token = discover_router()
    print(f"router: {url}  token: {len(token)} chars  node: {args.node or 'any'}")

    from agentsysperf.benchmarks.swe_bench import (
        SweBenchVerifiedAdapter,
        load_swe_bench_verified,
    )
    from agentsysperf.benchmarks.terminal_bench.sandbox_factory import (
        harbor_handle,
        make_sandbox_environment_factory,
    )
    from agentsysperf.testing.oracle_invoker import OracleAgentInvoker, solution_script

    factory = make_sandbox_environment_factory(
        router_url=url, router_token=token, provision="image", node=args.node,
    )
    adapter = SweBenchVerifiedAdapter(
        dataset_loader=lambda: load_swe_bench_verified(
            limit=None if args.task else args.num_tasks, task_names=args.task,
        ),
        environment_factory=factory,
    )
    tasks = list(adapter.list_tasks(limit=args.num_tasks))
    if not tasks:
        print("no tasks matched", file=sys.stderr)
        return 2

    solutions: dict[str, Optional[Path]] = {}
    for task in tasks:
        handle = harbor_handle(task)
        solutions[task.id] = (
            solution_script(handle.task_path) if handle is not None else None
        )
        print(
            f"task {task.id}: cpus={task.cpu_budget} mem={task.memory_mb}MB "
            f"verifier_budget={getattr(task.extra['raw'], 'verifier_timeout_sec', '?')}s "
            f"solution={'yes' if solutions[task.id] else 'MISSING'}"
        )
    if not all(solutions.values()):
        # Without a solution there is no control: a 0 would be uninterpretable.
        print("aborting: some tasks ship no solution script", file=sys.stderr)
        return 2

    invoker = OracleAgentInvoker(
        solution_for=solutions.get, timeout_sec=args.solve_timeout
    )

    failures = 0
    for task in tasks:
        print(f"\n=== {task.id}")
        t0 = time.monotonic()
        result = adapter.run_task(task, agent_invoker=invoker)
        wall = time.monotonic() - t0
        extra = result.extra or {}
        print(
            f"reward={result.reward} passed={result.passed} "
            f"source={extra.get('oracle_reward_source')} "
            f"oracle_run={extra.get('oracle_run')} wall={wall:.0f}s"
        )
        if result.error:
            print(f"error: {result.error}")
        if result.reward != 1.0:
            failures += 1

    if failures:
        print(
            f"\nCONTROL FAILED for {failures}/{len(tasks)} task(s) — the harness "
            "cannot score a known-correct solution, so no agent number from this "
            "path is meaningful yet.",
            file=sys.stderr,
        )
        return 1
    print(f"\nCONTROL PASSED: {len(tasks)}/{len(tasks)} at reward 1.0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
