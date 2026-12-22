#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Sandbox-backend end-to-end: staged pod must score the task's own solution.

The sibling ``test_oracle_scoring.py`` pins this for the Docker backend. The
sandbox backend needs its own proof because it shares none of the machinery:
Docker gets the environment from the task image and ``tests/`` from Harbor's
``upload_dir``, while a sandbox pod starts with neither and must be provisioned
and staged by this package.

What it proves, on real cluster hardware, through the shipped factory:

1. ``provision='image'`` brings up the task's declared image with the upstream
   sandbox runtime injected, so the task's tooling and root are present;
2. ``StagingPlan`` staging creates ``/logs`` at pod start, and puts ``tests/`` at
   ``/tests`` only at verify time — ``tests/`` is the answer key, so it must not
   exist while the agent (here, the solution script) runs;
3. the task's ``WORKDIR`` is re-applied per exec (the runtime pins ``cwd=/app``);
4. ``bash /tests/test.sh`` then scores a known-correct solution as reward 1.

Opt-in, like the Docker e2e: it creates a pod and pulls an image (~1 min).

    SANDBOX_ROUTER_URL=http://<router-svc>:8080 \\
    SANDBOX_ROUTER_TOKEN=<token> \\
    AGENTSYSPERF_SANDBOX_E2E=1 \\
    pytest src/agentsysperf/benchmarks/terminal_bench/test_sandbox_oracle_e2e.py -q -s

The token is read from the environment and never written to disk; the router
rejects unauthenticated calls, so there is no unauthenticated variant to run.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from agentsysperf.benchmarks.harbor_staging import harbor_verify_plan
from agentsysperf.benchmarks.staging import StagingPlan
from agentsysperf.benchmarks.terminal_bench.sandbox_factory import (
    make_sandbox_environment_factory,
)

_E2E = os.environ.get("AGENTSYSPERF_SANDBOX_E2E") == "1"
_ROUTER = os.environ.get("SANDBOX_ROUTER_URL", "")
_TOKEN = os.environ.get("SANDBOX_ROUTER_TOKEN", "")
_NODE = os.environ.get("AGENTSYSPERF_SANDBOX_NODE", "")

#: fix-git is the task task #8 targets: it declares its own image, clones a repo
#: at build time, and ends with ``WORKDIR /app/personal-site`` — so it fails
#: loudly if the workdir is not carried through.
_CACHE = Path.home() / ".cache/harbor/tasks/packages/terminal-bench/fix-git"


def _cached_task() -> Optional[Path]:
    if not _CACHE.is_dir():
        return None
    for d in sorted(_CACHE.iterdir()):
        if (d / "task.toml").is_file() and (d / "solution").is_dir():
            return d
    return None


def _solution_script(task_dir: Path) -> Path:
    """Harbor tasks name this ``solve.sh`` or ``solution.sh``."""
    for name in ("solve.sh", "solution.sh"):
        candidate = task_dir / "solution" / name
        if candidate.is_file():
            return candidate
    raise AssertionError(f"no solution script under {task_dir / 'solution'}")


@pytest.mark.skipif(
    not _E2E, reason="set AGENTSYSPERF_SANDBOX_E2E=1 (creates a pod, ~1 min)"
)
@pytest.mark.skipif(not _ROUTER, reason="SANDBOX_ROUTER_URL not set")
@pytest.mark.skipif(_cached_task() is None, reason="fix-git not in the harbor cache")
def test_staged_sandbox_pod_scores_the_tasks_own_solution():
    task_dir = _cached_task()
    assert task_dir is not None

    # Shaped like what list_tasks() hands the adapter: the Harbor handle nested
    # under extra["raw"], which is the path the factory has to cope with.
    task = SimpleNamespace(
        id="terminal-bench/fix-git",
        extra={"raw": SimpleNamespace(extra={"harbor": SimpleNamespace(task_path=task_dir)})},
        cpu_budget=None,
        memory_mb=None,
    )
    factory = make_sandbox_environment_factory(
        router_url=_ROUTER, router_token=_TOKEN, provision="image", node=_NODE,
    )

    async def _run() -> dict:
        env = factory(task)
        try:
            await env.start()  # provisions the pod AND stages the plan
            out: dict = {
                "sandbox": env.sandbox_id,
                "provision_ms": round(env.claim_latency_ms),
                "stage_ms": round(env.stage_latency_ms),
                "workdir": env.workdir,
            }

            # Staging landed where the plan said, at absolute paths — and the
            # answer key is *not* there yet.
            probe = await env.exec(
                "test -d /logs/verifier && test ! -e /tests && pwd", cwd=None
            )
            out["staged_ok"] = probe.return_code == 0
            out["cwd"] = probe.stdout.strip()

            # The task's own solution stands in for a perfect agent. It is
            # written through the same staging primitive the adapter would use.
            solve = _solution_script(task_dir)
            await env.stage(StagingPlan(uploads=((solve, "/solution/solve.sh"),)))
            s = await env.exec("bash /solution/solve.sh", timeout_sec=900)
            out["solve_rc"] = s.return_code
            out["solve_tail"] = (s.stderr or s.stdout)[-400:]

            # Only now does the oracle arrive, the way the commit phase does it.
            verify = harbor_verify_plan(task_dir)
            assert verify is not None, f"no tests/ under {task_dir}"
            await env.stage(verify)
            o = await env.exec("bash /tests/test.sh", timeout_sec=600)
            out["oracle_rc"] = o.return_code
            out["oracle_tail"] = (o.stdout or o.stderr)[-400:]
            r = await env.exec("cat /logs/verifier/reward.txt", timeout_sec=15)
            out["reward"] = (r.stdout or "").strip()
            return out
        finally:
            await env.stop()

    got = asyncio.run(_run())
    print("\nsandbox e2e:", {k: v for k, v in got.items() if not k.endswith("_tail")})

    assert got["staged_ok"], (
        "start() must create /logs/verifier and must NOT create /tests — the "
        "task's tests/ is the answer key and is staged in the commit phase"
    )
    assert got["cwd"] == got["workdir"], (
        f"exec ran in {got['cwd']!r}, task WORKDIR is {got['workdir']!r} — the "
        "runtime pins cwd=/app and the task's workdir was not re-applied"
    )
    assert got["solve_rc"] == 0, f"solution failed in the pod: {got['solve_tail']}"
    assert got["oracle_rc"] == 0, (
        f"oracle rejected a known-correct solution (exit {got['oracle_rc']}): "
        f"{got['oracle_tail']}"
    )
    assert got["reward"] == "1", f"reward.txt = {got['reward']!r}, expected '1'"


async def _provision_and_solve(env, task_dir: Path) -> dict:
    """Bring the pod up and run the task's own solution in it.

    Everything up to (but not including) scoring, so the delegated verifier
    starts from the same state the hand-rolled one does above.
    """
    await env.start()
    probe = await env.exec("test ! -e /tests", cwd=None)
    await env.stage(
        StagingPlan(uploads=((_solution_script(task_dir), "/solution/solve.sh"),))
    )
    solve = await env.exec("bash /solution/solve.sh", timeout_sec=900)
    return {
        "sandbox": env.sandbox_id,
        "tests_absent_before_verify": probe.return_code == 0,
        "solve_rc": solve.return_code,
        "solve_tail": (solve.stderr or solve.stdout)[-400:],
    }


@pytest.mark.skipif(
    not _E2E, reason="set AGENTSYSPERF_SANDBOX_E2E=1 (creates a pod, ~1 min)"
)
@pytest.mark.skipif(not _ROUTER, reason="SANDBOX_ROUTER_URL not set")
@pytest.mark.skipif(_cached_task() is None, reason="fix-git not in the harbor cache")
def test_harbors_own_verifier_scores_the_same_solution_in_a_pod(tmp_path):
    """The delegated path: ``harbor.verifier.Verifier`` drives the pod directly.

    Same task, same solution, same pod backend as the test above — so a
    disagreement between the two verdicts is a defect in one of the two scoring
    paths and nothing else. It additionally proves the two things only
    delegation gives us: Harbor uploads ``tests/`` itself (the pod has no
    ``/tests`` until ``verify()`` runs), and because a pod reports
    ``capabilities.mounted is False`` it downloads the whole ``/logs/verifier``
    tree to the host, where the run's other artifacts live.
    """
    from agentsysperf.benchmarks.harbor_verifier import verify_with_harbor

    task_dir = _cached_task()
    assert task_dir is not None

    task = SimpleNamespace(
        id="terminal-bench/fix-git",
        extra={"raw": SimpleNamespace(extra={"harbor": SimpleNamespace(task_path=task_dir)})},
        cpu_budget=None,
        memory_mb=None,
    )
    env = make_sandbox_environment_factory(
        router_url=_ROUTER, router_token=_TOKEN, provision="image", node=_NODE,
    )(task)
    trial_dir = tmp_path / "trial"

    try:
        got = asyncio.run(_provision_and_solve(env, task_dir))
        # Sync on purpose: this is exactly how the commit phase calls it.
        verdict = verify_with_harbor(
            env,
            task_path=task_dir,
            task_id="terminal-bench/fix-git",
            trial_dir=trial_dir,
            session_id="sandbox-e2e",
        )
    finally:
        asyncio.run(env.stop())

    print("\ndelegated sandbox e2e:", {"verdict": verdict, **{
        k: v for k, v in got.items() if not k.endswith("_tail")}})

    assert got["tests_absent_before_verify"], (
        "/tests existed before verification — the answer key must arrive only "
        "inside Verifier.verify()"
    )
    assert got["solve_rc"] == 0, f"solution failed in the pod: {got['solve_tail']}"
    assert verdict.reward == 1.0, (
        f"harbor's verifier scored a known-correct solution {verdict.reward!r} "
        f"(source {verdict.source!r}); see {trial_dir / 'verifier'}"
    )
    assert verdict.source == "harbor:reward.txt"
    verifier_dir = trial_dir / "verifier"
    assert (verifier_dir / "reward.txt").read_text().strip() == "1"
    assert (verifier_dir / "test-stdout.txt").is_file(), (
        "the verifier dir was not downloaded — that download is the reason to "
        "delegate, and without it the reward was read from somewhere else"
    )
