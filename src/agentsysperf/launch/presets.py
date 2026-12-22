#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The launchable runs, as a closed table. **This file is the security boundary.**

The dashboard it feeds is served at an internal URL with **no authentication of any
kind**, so the browser must not be able to influence what executes beyond naming one of
these entries. Everything that makes that safe is structural rather than advisory:

* ``argv`` is a **list**, never a shell string, and the launcher runs the child with
  ``shell=False``. There is no substrate for injection even if a key were attacker-chosen.
* A request carries **only a preset key**. No task name, flag, count, node or timeout
  crosses the HTTP boundary — so the surface is "start one of these reviewed commands",
  not "run a command".
* Every preset is **credential-free**: `--agent noop` or a replay fixture. No live LLM is
  reachable from the button, so an anonymous click cannot spend money.
* Tasks are pinned to ones **screened for `python3`**. An unscreened Terminal-Bench task
  never goes ready in image mode and blocks until `--timeout`, so a browser must not be
  able to name one (`scripts/screen_task_images.sh`; `dna-insert` fails this screen).
* Profiles are pinned to ones with **no PMU and no power layer** (see
  :data:`_PMU_FREE_PROFILES`), which removes an entire leak class rather than mitigating
  it — no `perf stat` and no `turbostat` is ever started by a browser-triggered run.

Adding a preset is a code review, which is the point. Keep the table short.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

#: Measurement profiles a browser-triggered run may use.
#:
#: Both contain only task-scoped layers — verified 2026-09-18: ``minimal`` is
#: ``[l1_subspan]`` and ``density`` is ``[l1_subspan, cgroup_cpu, net]``. Neither starts
#: a PMU or power sampler, so the SIGTERM gap (measurement teardown runs via ``atexit``,
#: which does not run on SIGTERM) cannot orphan a ``perf stat`` or ``turbostat`` from
#: this surface.
#: ``baseline`` (adds ``l3_perf``) and ``power`` (adds ``power``) are barred for exactly
#: that reason — a leaked ``perf stat -a`` keeps contending the node's PMU until someone
#: kills it.
_PMU_FREE_PROFILES = frozenset({"minimal", "density"})


@dataclass(frozen=True)
class LaunchPreset:
    """One reviewed, fully-formed command.

    ``argv`` omits ``--run-id`` and ``--output``; the launcher injects both so that the
    run id is minted before the child exists (making the loop provable rather than
    inferred) and artifacts land beside the run's status instead of in the shared,
    hardcoded ``/tmp/agentsysperf_scratch``.
    """

    key: str
    label: str
    argv: Tuple[str, ...]
    #: Hard wall-clock ceiling enforced by `timeout -s INT` in the wrapper, independent
    #: of any `--timeout` inside argv. A run that wedges must end without a human.
    cap_s: int
    #: What the operator is told before clicking. Honesty is part of the contract: this
    #: dashboard has previously published fabricated pass rates from a self-report.
    expect: str
    needs_cluster: bool = False
    warns: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def profile(self) -> str:
        """The `--measurement-profile` in ``argv``, for the validation below."""
        try:
            return self.argv[self.argv.index("--measurement-profile") + 1]
        except (ValueError, IndexError):
            return ""


_BENCH_WARN = (
    "This becomes the newest run for its benchmark, and pages that show "
    "'the latest run' (ORDER BY start_time DESC) will show this one instead of the "
    "reference run until a newer one exists."
)

LAUNCH_PRESETS: Dict[str, LaunchPreset] = {
    "smoke": LaunchPreset(
        key="smoke",
        label="Smoke — synthetic CPU, 2 tasks (~20 s, no cluster)",
        # `agentsysperf run` and NOT examples/run_synthetic_l1_l3.py: that script writes
        # JSON artifacts only and never constructs a result store (verified: zero store
        # references), so it would finish without putting a row in the database — i.e. it
        # would not close the loop, which is this whole feature's purpose.
        argv=(
            "run",
            "--benchmark", "synthetic_cpu",
            "--num-tasks", "2",
            "--measurement-profile", "minimal",
            "--agent", "noop",
        ),
        cap_s=300,
        expect="Two synthetic CPU tasks run on this host. Proves the write path into "
               "the dashboard's own database in seconds, with no cluster involvement.",
        needs_cluster=False,
        warns=(_BENCH_WARN,),
    ),
    "scored": LaunchPreset(
        key="scored",
        label="Scored — Terminal-Bench fix-git in a real sandbox pod on a sandbox node (~3 min)",
        # No ``--sandbox-node`` here: the node is a cluster fact, not a preset fact. The
        # launcher appends it from the contract (:func:`placement_args`), so the table
        # stays literal and the browser still names nothing.
        argv=(
            "run",
            "--benchmark", "terminal-bench",
            "--engine", "k8s-sandbox",
            "--sandbox-provision", "image",
            "--tasks", "fix-git",
            "--agent", "noop",
            "--measurement-profile", "density",
            "--timeout", "300",
            # Pinned rather than inherited (the CLI default moved 30 -> 200 in 2.0).
            "--max-turns", "200",
        ),
        cap_s=900,
        # Stated before the click, because a 0.0 here is an honest result and must not be
        # read as a broken harness. `noop` does not edit the repo, so the task's own
        # pytest legitimately fails; what is being demonstrated is that provisioning,
        # execution and the real verifier all ran on another node.
        expect="Provisions a real sandbox pod on the contract's first sandbox node and runs harbor's real verifier "
               "in it. Expect reward 0.0: the `noop` agent changes nothing, so the task's "
               "tests correctly fail. A 0.0 from tests that really ran is the signal — "
               "what this proves is the multinode path, not agent skill.",
        needs_cluster=True,
        warns=(
            _BENCH_WARN,
            # Parenthesised so a reader (and ruff) can see this is one string, not two
            # entries with a missing comma.
            ("Creates a Sandbox custom resource on a sandbox node and adds real CPU load to a "
             "node someone may be measuring."),
        ),
    ),
}


def placement_args(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """``("--sandbox-node", <node>)`` from the cluster contract, or nothing.

    The toolkit publishes where task pods go as ``AGENTSYSPERF_SANDBOX_NODES`` (a JSON
    list, ConfigMap asp-cluster-env), which reaches the dashboard pod as environment.
    The first entry pins the preset's pod the way the contract pins every other run;
    with no contract the scheduler places it. Read from the launcher's own environment,
    never from the request, so this does not widen the browser's surface.
    """
    raw = (environ if environ is not None else os.environ).get("AGENTSYSPERF_SANDBOX_NODES", "")
    try:
        nodes = json.loads(raw) if raw.strip() else []
    except ValueError:
        return ()
    if isinstance(nodes, list) and nodes and isinstance(nodes[0], str) and nodes[0].strip():
        return ("--sandbox-node", nodes[0].strip())
    return ()


def _validate() -> None:
    """Fail at import if a preset violates a rule this file claims to enforce.

    An import-time check rather than a test, because the guarantees here are what make an
    unauthenticated surface defensible: a preset that slipped past review must not be
    reachable merely because the test suite was not run.
    """
    for key, preset in LAUNCH_PRESETS.items():
        if key != preset.key:
            raise ValueError(f"preset registered under {key!r} but keyed {preset.key!r}")
        if preset.profile not in _PMU_FREE_PROFILES:
            raise ValueError(
                f"preset {key!r} uses measurement profile {preset.profile!r}, which is "
                f"not in {sorted(_PMU_FREE_PROFILES)}. A browser-triggered run must not "
                f"start a PMU or power sampler: its teardown runs via atexit, which "
                f"SIGTERM skips, so the sampler could be orphaned."
            )
        if "--record" in preset.argv:
            raise ValueError(f"preset {key!r} would record against a live model")
        if "--agent" in preset.argv:
            agent = preset.argv[preset.argv.index("--agent") + 1]
            if agent != "noop" and "--replay" not in preset.argv:
                raise ValueError(
                    f"preset {key!r} uses agent {agent!r} with no --replay fixture, so it "
                    f"would need live model credentials"
                )
        for reserved in ("--run-id", "--output"):
            if reserved in preset.argv:
                raise ValueError(
                    f"preset {key!r} sets {reserved}, which the launcher must inject"
                )


_validate()

__all__ = ["LAUNCH_PRESETS", "LaunchPreset"]
