#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""SweepSpec — the parameters of one concurrency-scaling sweep.

A sweep characterizes how a CPU host behaves as agent concurrency rises. The
x-axis is **density = concurrency / vcpu_basis** ("agents per vCPU"), so a knee
found on a large server is directly comparable to one found on a smaller box —
the whole point of normalizing by vCPUs. On a large server CPU (e.g.
256 logical / 128 physical cores) we default the basis to physical cores and
sweep densities into the high tail, because such a host sustains far more
concurrent agents than the 8–16 vCPU AWS instances an earlier study used.

A cell's concurrency is a ceiling, not a count of agents: Harbor runs the cell's
attempts × tasks trials through one semaphore of size ``-n``, so a cell never has
more than that many agents running at once. :meth:`SweepSpec.attempts_for` sizes
each cell's attempts to its concurrency, and :meth:`SweepSpec.check_cells_fill`
refuses a sweep with a cell that cannot reach its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence
import math
import tempfile


# Default Terminal-Bench 2 task list for sweeps. Replay only hits for tasks
# present in the user's fixture, so the --tasks flag (or this default) must
# match the recorded fixture or the sweep aborts under strict-miss.
# Lives here rather than in a driver script because both the CLI
# (`agentsysperf sweep run`) and examples/run_scaling_sweep_tb2.py need it.
DEFAULT_TB2_TASKS = (
    "terminal-bench/reshard-c4-data",
    "terminal-bench/make-doom-for-mips",
    "terminal-bench/constraints-scheduling",
    "terminal-bench/train-fasttext",
    "terminal-bench/video-processing",
    "terminal-bench/schemelike-metacircular-eval",
    "terminal-bench/build-cython-ext",
    "terminal-bench/largest-eigenval",
    "terminal-bench/path-tracing",
    "terminal-bench/write-compressor",
)


class SweepRefused(Exception):
    """The sweep cannot mean what it says; refused before its first cell runs."""


@dataclass
class SweepSpec:
    """One concurrency sweep: densities × replicates over a task set."""

    # The density operating points to sweep. concurrency = round(density × basis).
    densities: Sequence[float] = field(
        default_factory=lambda: [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    )
    replicates: int = 1
    # Harbor -k: passes through the task set in every cell. None sizes each cell
    # from its concurrency (attempts_for); a number is used for every cell.
    attempts: Optional[int] = None
    # Unset attempts: the rounds of trials each concurrency slot gets in a cell.
    waves: float = 2.0
    tasks: Sequence[str] = field(default_factory=list)
    benchmark: str = "tb2"

    # Density normalization basis.
    vcpu_basis: Optional[int] = None      # None → resolved from platform at runtime
    vcpu_basis_kind: str = "physical_cores"  # or "logical_cpus"

    # LLM data plane.
    llm_mode: str = "replay"              # "replay" | "off" | "record"
    fixture: Optional[Path] = None
    # How Terminus-2 waits for commands. "fixed" is stock Harbor (sleep the
    # model's duration; a fast CPU idles, a slow CPU reads the screen early).
    # "completion" runs agentsysperf.agent_loops.terminus2_completion, which waits for
    # each shell command to finish; use it for cross-CPU comparisons. Record
    # and replay must use the same mode (the fixture carries it).
    command_wait: str = "fixed"           # "fixed" | "completion"
    # Replay validity policy (agentsysperf.replay.proxy): abort fails a diverged trial;
    # flag keeps it but the cell is marked invalid.
    on_divergence: str = "abort"
    allow_unverified_fixture: bool = False

    # Dataset resolution. When set, Harbor loads tasks from this local directory
    # (--path) instead of fetching the dataset from the registry (-d). Required
    # on hosts without egress to the Harbor registry (raw.githubusercontent.com).
    dataset_path: Optional[Path] = None

    # NUMA policy. MVP runs unpinned (closest to the single-NUMA AWS baseline)
    # and just RECORDS the effect; pinning is a future swept axis.
    numa_policy: str = "unpinned"         # "unpinned" | "socket_pinned" | "interleaved"

    # Per-cell knobs.
    agent_timeout_multiplier: float = 2.0
    proxy_port: int = 4001
    sample_interval_s: float = 1.0

    emon: bool = False                   # collect EMON EDP per cell (agentsysperf-emon plugin)

    # Task images. False runs each task's declared prebuilt image, made local
    # before the first cell; True passes Harbor --force-build, which builds every
    # trial's image from the task's Dockerfile inside the cell (each task is built
    # once before the first cell). See sweep/images.py.
    force_build: bool = False

    # Scratch root for the cells' artifacts. gettempdir() honours TMPDIR and falls back
    # to /tmp; resolved per spec, not at import, so `sweep run --help` and docs/CLI.md
    # name it as $TMPDIR/agentsysperf_sweep rather than as this host's directory.
    output_dir: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "agentsysperf_sweep")

    def __post_init__(self) -> None:
        if self.attempts is not None and self.attempts < 1:
            raise ValueError(f"attempts must be >= 1 or None, not {self.attempts}")
        # isfinite as well: inf passes `> 0` and then overflows ceil() in attempts_for.
        if not (math.isfinite(self.waves) and self.waves > 0):
            raise ValueError(f"waves must be a finite number > 0, not {self.waves}")

    def concurrency_for(self, density: float) -> int:
        """Agents to run in parallel for a density point (>=1)."""
        basis = self.vcpu_basis or 1
        return max(1, round(density * basis))

    def attempts_for(self, concurrency: int) -> int:
        """Harbor ``-k`` for a cell of this concurrency.

        The explicit ``attempts`` when set; otherwise enough passes through the
        task set to give every concurrency slot ``waves`` rounds of trials:
        ``max(1, ceil(waves × concurrency / tasks))``.
        """
        if self.attempts is not None:
            return self.attempts
        if not self.tasks:
            raise ValueError("a sweep needs at least one task")
        # round() first so 0.1 × 30 / 3 is 1 attempt, not ceil(1.0000000000000002).
        return max(1, math.ceil(round(self.waves * concurrency / len(self.tasks), 9)))

    def trials_for(self, concurrency: int) -> int:
        """Trials Harbor runs in a cell of this concurrency (attempts × tasks)."""
        return self.attempts_for(concurrency) * len(self.tasks)

    def check_cells_fill(self) -> None:
        """Refuse a sweep with a cell whose trials are fewer than its concurrency.

        Harbor never runs more agents at once than a cell has trials, so such a
        cell would run the same agents as a smaller one while its point records
        the concurrency it asked for.
        """
        if not self.tasks:
            raise SweepRefused("a sweep needs at least one task")
        short = sorted({(d, c) for d, c, _ in self.cells() if self.trials_for(c) < c})
        if not short:
            return
        n_tasks = len(self.tasks)
        top = max(c for _, c in short)
        named = ", ".join(
            f"density {d:g} (concurrency {c}, {self.trials_for(c)} trials)" for d, c in short
        )
        if self.attempts is not None:
            given = f"--attempts {self.attempts}"
            remedy = (
                f"Use --attempts {math.ceil(top / n_tasks)} or more (or at least "
                f"{math.ceil(top / self.attempts)} tasks at {given}), or leave "
                "--attempts unset to size each cell's attempts to its concurrency."
            )
        else:
            given = f"--waves {self.waves:g}"
            remedy = "Use --waves 1 or more."
        raise SweepRefused(
            f"{given} with {n_tasks} task(s) gives these cells fewer trials than their "
            f"concurrency, and Harbor runs no more agents at once than a cell has "
            f"trials: {named}. {remedy}"
        )

    def cells(self) -> List[tuple]:
        """Enumerate (density, concurrency, replicate) cells in run order."""
        out = []
        for d in self.densities:
            c = self.concurrency_for(d)
            for r in range(self.replicates):
                out.append((d, c, r))
        return out


__all__ = ["SweepSpec", "SweepRefused", "DEFAULT_TB2_TASKS"]
