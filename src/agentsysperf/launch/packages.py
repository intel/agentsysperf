#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Experiment packages: what the dashboard can start on the cluster, and nothing else.

An experiment answers one part of the question the project asks — *at what agent density
does this cluster stop scaling, which role binds first, and is the work still correct?* —
and a package is one experiment with every argument fixed here, in code, except for a few
**choices from closed lists**. The browser sends a package key and choice keys; it never
sends a command, a flag, a task name or a node. Changing an option is a code review. That
rule is what lets this page be shown, and used, by someone who is not going to read a
command line.

Placement is never a choice: the driver node, the task-pod nodes and the gate's warm pool
come from the toolkit contract, which ``deploy/cluster/apply.sh`` publishes from the
cluster's profile. An experiment started here runs where a ``helm install`` from a shell
would, because both render the same chart against the same contract.

Two experiments, matching the project's two Job-runnable scenarios:

* ``characterize`` — *workload characterization*: one Terminal-Bench task, its time split
  by phase (``agentsysperf run``).
* ``ladder`` — *concurrency with task-sized sandboxes*: the same tasks at rising
  concurrency, model turns replayed from a recording so the cluster is what is measured
  (``agentsysperf run-streams``).

The density sweep (``agentsysperf sweep``) is host-only and is not offered here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

#: Terminal-Bench 2 tasks screened for python3 AND pip (scripts/screen_task_images.sh);
#: an unscreened image hangs its Sandbox until the timeout. The first ten are the
#: ladder's tasks; all 54 are the OK tasks of agentsysperf/data/tb2_screen.json, a screen
#: of all 89 tasks (54 OK, 26 without python3, 8 without pip, 1 image not pulled).
SCREENED_TASKS: Tuple[str, ...] = (
    "fix-git", "regex-chess", "circuit-fibsqrt", "gcode-to-text", "cancel-async-tasks",
    "custom-memory-heap-crash", "distribution-search", "headless-terminal",
    "video-processing", "vulnerable-secret",
    "bn-fit-modify", "break-filter-js-from-html", "build-cython-ext", "chess-best-move",
    "cobol-modernization", "code-from-image", "constraints-scheduling",
    "count-dataset-tokens", "db-wal-recovery", "feal-differential-cryptanalysis",
    "feal-linear-cryptanalysis", "filter-js-from-html", "fix-code-vulnerability",
    "git-multibranch", "hf-model-inference", "kv-store-grpc", "large-scale-text-editing",
    "largest-eigenval", "llm-inference-batching-scheduler", "log-summary-date-ranges",
    "make-doom-for-mips", "make-mips-interpreter", "mcmc-sampling-stan",
    "model-extraction-relu-logits", "modernize-scientific-stack", "mteb-leaderboard",
    "mteb-retrieve", "multi-source-data-merger", "nginx-request-logging",
    "openssl-selfsigned-cert", "portfolio-optimization", "protein-assembly", "pypi-server",
    "pytorch-model-cli", "pytorch-model-recovery", "raman-fitting", "reshard-c4-data",
    "rstan-to-pystan", "sam-cell-seg", "sanitize-git-repo", "schemelike-metacircular-eval",
    "sqlite-db-truncate", "train-fasttext", "tune-mjcf",
)


@dataclass(frozen=True)
class Option:
    """One value of a choice: a key the browser may send, and what it means."""

    key: str
    label: str
    #: Roughly how long the experiment takes with this option, for the person waiting.
    minutes: Optional[int] = None
    #: Shown under the option when it is the one that calls a model, costs money, etc.
    note: str = ""
    #: True when the deployment must provide something (a gateway model) for this option.
    needs_live_model: bool = False


@dataclass(frozen=True)
class Choice:
    """A closed list the operator picks from."""

    key: str
    label: str
    options: Tuple[Option, ...]
    default: str

    def get(self, key: str) -> Optional[Option]:
        return next((o for o in self.options if o.key == key), None)


@dataclass(frozen=True)
class Package:
    key: str
    title: str
    #: The part of the question this experiment answers, in the project's own words.
    answers: str
    #: One paragraph for the person about to press Start.
    summary: str
    #: deploy/chart/presets/<chart_preset>.yaml
    chart_preset: str
    #: "run" or "run-streams": decides how choices become chart values.
    kind: str
    choices: Tuple[Choice, ...] = ()
    #: activeDeadlineSeconds: the Job ends without a human however it wedges.
    deadline_s: int = 1800
    #: Where the result is read.
    result_page: str = ""
    warns: Tuple[str, ...] = ()
    #: True when the deployment must name a recorded replay fixture (the image ships
    #: none; see k8s_jobs.replay_fixture) before this experiment can start.
    needs_replay_fixture: bool = False

    def choice(self, key: str) -> Optional[Choice]:
        return next((c for c in self.choices if c.key == key), None)

    def resolve(self, picked: Mapping[str, str]) -> Dict[str, Option]:
        """Every choice resolved to an Option — the default where none was picked.

        Raises ``ValueError`` for an unknown choice or option: the browser sent something
        this table does not list, which is refused, never guessed at.
        """
        out: Dict[str, Option] = {}
        for c in self.choices:
            key = picked.get(c.key, c.default)
            opt = c.get(key)
            if opt is None:
                raise ValueError(f"{self.key}: {c.key!r} has no option {key!r}")
            out[c.key] = opt
        for k in picked:
            if self.choice(k) is None:
                raise ValueError(f"{self.key}: no choice {k!r}")
        return out

    def minutes(self, picked: Mapping[str, str]) -> Optional[int]:
        mins = [o.minutes for o in self.resolve(picked).values() if o.minutes]
        return max(mins) if mins else None


# ── the two experiments ──────────────────────────────────────────────────────

_TASKS = Choice(
    key="task", label="Task", default="fix-git",
    options=tuple(Option(t, t, minutes=3) for t in SCREENED_TASKS),
)

_AGENT = Choice(
    key="agent", label="Agent", default="noop",
    options=(
        Option("noop", "No agent — provisioning, execution and scoring only", minutes=3,
               note="The noop agent changes nothing, so the task's real tests fail: 0/1 "
                    "is the honest result. This measures the cluster's path, not an agent."),
        Option("live", "Live agent through the GenAI gateway", minutes=8, needs_live_model=True,
               note="Calls the cluster's own model for several minutes. A real agent run."),
    ),
)

_RUNGS = Choice(
    key="rungs", label="How many agents at once", default="quick",
    options=(
        Option("quick", "Quick: 4 → 16", minutes=6,
               note="For a live demonstration. Too few rungs to find a knee."),
        Option("standard", "Standard: 16 → 64 → 128", minutes=10,
               note="Enough to see the curve bend on two sandbox nodes."),
        Option("full", "Full: 64 → 128 → 192", minutes=15,
               note="The published ladder. 192 is the driver's ceiling on this profile."),
    ),
)
RUNGS: Dict[str, Tuple[int, ...]] = {"quick": (4, 16), "standard": (16, 64, 128),
                                     "full": (64, 128, 192)}

#: Ballpark minutes per rung on a three-node cluster with two sandbox nodes, from the
#: ladders run 2026-10-09/10 (wall clocks: N=4 ~3 min incl. the first rung's start-up, 16 ~1.5-2,
#: 64 ~2-3, 128 ~4, 192 ~5-8). For "about how long is left", not for any result.
RUNG_MINUTES: Dict[int, float] = {1: 3.5, 4: 3, 8: 2, 16: 2, 32: 2, 64: 3, 128: 4, 192: 7}
#: The driver Job's own start: image start, admission gates, store checks.
STARTUP_MINUTES = 1.0


def rung_minutes(rung: int) -> float:
    """Ballpark minutes for one rung; the nearest observed rung for one not in the table."""
    if rung in RUNG_MINUTES:
        return RUNG_MINUTES[rung]
    nearest = min(RUNG_MINUTES, key=lambda r: abs(r - rung))
    return RUNG_MINUTES[nearest] * max(1.0, rung / nearest)


def ladder_minutes(rungs: Tuple[int, ...]) -> float:
    return STARTUP_MINUTES + sum(rung_minutes(r) for r in rungs)


def minutes_left(rungs: Tuple[int, ...], done_fraction: Mapping[int, float]) -> float:
    """Ballpark minutes still to run: each rung's typical time times the share of its
    task runs not yet stored. A rung with 0.0 done is fully ahead; 1.0 is finished."""
    return sum(rung_minutes(r) * max(0.0, 1.0 - min(1.0, done_fraction.get(r, 0.0))) for r in rungs)

PACKAGES: Dict[str, Package] = {
    "characterize": Package(
        key="characterize", title="Characterize a task", kind="run", chart_preset="tb2-gateway",
        answers="Where one agent's time goes, by phase — and whether the task still passes.",
        summary="One Terminal-Bench task runs in its own sandbox pod on a sandbox node, "
                "with the real verifier scoring it. Every span is attributed to a stage and "
                "phase: Admit and Context (what the system imposed), Reason (the model), "
                "Act (the tool), Commit.",
        choices=(_TASKS, _AGENT), deadline_s=1800,
        result_page="Terminal-Bench::Where an agent task's wall clock goes",
    ),
    "ladder": Package(
        key="ladder", title="Concurrency ladder", kind="run-streams", chart_preset="streams-replay",
        answers="How many agents the sandbox nodes carry before throughput stops rising, "
                "which role binds first, and whether tasks still pass at density.",
        summary="Ten Terminal-Bench tasks run concurrently in task-sized sandbox pods, at "
                "each rung in turn. Model turns are replayed from a recording, so the "
                "cluster is what is measured, not a model. Each rung records the driver's, "
                "router's, sandboxes' and store's load, read from their own cgroups.",
        choices=(_RUNGS,), deadline_s=3600, needs_replay_fixture=True,
        result_page="Agent Concurrency::Concurrency Ladder",
        warns=("A replay ladder scores nothing: every task reports 0/1, by design.",),
    ),
    "smoke": Package(
        key="smoke", title="Smoke test", kind="run", chart_preset="smoke",
        answers="Does the cluster run a benchmark end to end right now? (~20 s)",
        summary="One synthetic CPU task in a driver Job: proves image, contract and store "
                "before a longer experiment.",
        deadline_s=300, result_page="",
    ),
}


def _validate() -> None:
    for key, p in PACKAGES.items():
        if key != p.key:
            raise ValueError(f"package registered under {key!r} but keyed {p.key!r}")
        if p.kind not in ("run", "run-streams"):
            raise ValueError(f"package {key!r}: kind must be run or run-streams")
        for c in p.choices:
            if c.get(c.default) is None:
                raise ValueError(f"package {key!r}: choice {c.key!r} defaults to an option it lacks")
    for k in RUNGS:
        if _RUNGS.get(k) is None:
            raise ValueError(f"RUNGS has {k!r} but the rungs choice does not offer it")


_validate()

__all__ = ["Choice", "Option", "Package", "PACKAGES", "RUNGS", "RUNG_MINUTES", "SCREENED_TASKS",
           "ladder_minutes", "minutes_left", "rung_minutes"]
