#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Single-agent subprocess worker.

This module is the entry point for each agent process. It:
1. Pins itself to the assigned cpuset
2. Waits on a barrier for synchronized start
3. Runs the TB2 workload loop with measurements
4. Returns results via a multiprocessing Queue
"""

from __future__ import annotations

import array
import json
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from .config import AgentConfig
from .workloads import get_workload_spec, run_reason_phase, WorkloadSpec


@dataclass
class AgentResult:
    """Results returned by a single agent worker."""
    agent_id: int
    phase_mix: str
    cpuset: List[int]
    turns_completed: int
    total_duration_s: float
    turn_durations: List[Dict[str, float]]
    perf_events: Dict[str, float]
    error: Optional[str] = None

    def throughput(self) -> float:
        """Turns per second."""
        if self.total_duration_s > 0:
            return self.turns_completed / self.total_duration_s
        return 0.0

    def mean_turn_ms(self) -> float:
        """Mean turn duration in milliseconds."""
        if not self.turn_durations:
            return 0.0
        return 1000 * sum(t["total_s"] for t in self.turn_durations) / len(self.turn_durations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "phase_mix": self.phase_mix,
            "cpuset": self.cpuset,
            "turns_completed": self.turns_completed,
            "total_duration_s": self.total_duration_s,
            "throughput_turns_per_s": self.throughput(),
            "mean_turn_ms": self.mean_turn_ms(),
            "turn_durations": self.turn_durations,
            "perf_events": self.perf_events,
            "error": self.error,
        }


def _pin_to_cpuset(cpuset: set) -> None:
    """Pin the current process to the given CPU set."""
    try:
        os.sched_setaffinity(0, cpuset)
    except (OSError, AttributeError) as e:
        print(f"  WARNING: Could not pin to cpuset {cpuset}: {e}", file=sys.stderr)


def _setup_environment(spec: WorkloadSpec, work_dir: Path) -> None:
    """Run setup commands in the agent's working directory."""
    import subprocess
    for cmd in spec.setup_commands:
        subprocess.run(
            ["bash", "-c", cmd],
            cwd=str(work_dir),
            capture_output=True,
            timeout=30,
        )


def _exec_command(cmd: str, work_dir: Path, timeout: float = 30.0) -> str:
    """Execute a shell command and return output."""
    import subprocess
    try:
        result = subprocess.run(
            ["bash", "-c", cmd],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout[:200]
    except (subprocess.TimeoutExpired, Exception):
        return ""


_PERF_EVENTS = ("cycles,instructions,cache-references,cache-misses,"
                "LLC-load-misses,context-switches")


def _perf_attach(pid: int):
    """Attach ``perf stat`` to this process for the whole workload window.

    Replaces a post-hoc snapshot that could not work: it ran
    ``perf stat -p <pid> -- sleep 0.01`` *after* the turns had finished, and perf
    refuses to combine ``-p`` with a command — every event came back
    ``<not counted>``, so ``perf_events`` was ALWAYS ``{}``. Downstream,
    ``analysis.py`` divided zero by zero into ``ipc = 0.0`` and ``llc_mpki = 0.0``,
    which the dashboard then drew as flat zero lines instead of as missing data.

    Scope caveat, recorded rather than hidden: ``-p`` follows this process's
    threads only, so the ``act`` phase (a ``bash -c`` child) is not counted. For
    these workloads act is well under 1% of turn time, so the counters describe
    the reason phase.

    Returns the Popen, or None if perf is unavailable.
    """
    import subprocess

    try:
        return subprocess.Popen(
            ["perf", "stat", "-e", _PERF_EVENTS, "-x", ",", "-p", str(pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
    except (FileNotFoundError, OSError):
        return None


def _perf_collect(proc) -> Dict[str, float]:
    """Stop an attached ``perf stat`` and parse its counters (best-effort)."""
    import signal
    import subprocess

    if proc is None:
        return {}
    counters: Dict[str, float] = {}
    try:
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=10)
    except (subprocess.SubprocessError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
        return {}
    for line in (err or "").splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 3:
            try:
                # parts[0] is "<not counted>" when the event never ran; float()
                # raises and the key is skipped, so a partial multiplex shows up
                # as a missing metric rather than as a zero.
                name = parts[2].strip()
                counters[name] = float(parts[0])
            except (ValueError, IndexError):
                continue
            # Field 4 is the percentage of the window the counter was enabled.
            # At high density many processes multiplex the same PMU, and perf then
            # SCALES the count up to a full window. Ratios like IPC survive that,
            # absolute counts are estimates — so publish the number instead of
            # letting a scaled estimate pass for a direct measurement.
            if len(parts) >= 5:
                try:
                    counters[f"{name}_enabled_pct"] = float(parts[4])
                except (ValueError, IndexError):
                    pass
    return counters


def agent_worker(
    config: AgentConfig,
    barrier: multiprocessing.Barrier,
    result_queue: multiprocessing.Queue,
    work_dir_base: Path,
) -> None:
    """Entry point for a single agent worker process.

    Pins to cpuset, waits on barrier, runs workload, puts result in queue.
    """
    agent_id = config.agent_id
    work_dir = work_dir_base / f"agent_{agent_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Pin to assigned cores
    _pin_to_cpuset(config.cpuset)

    # Step 2: Get workload spec and setup
    spec = get_workload_spec(config.phase_mix)
    _setup_environment(spec, work_dir)

    # Step 3: Wait for all agents to be ready
    try:
        barrier.wait(timeout=30)
    except Exception as e:
        result_queue.put(AgentResult(
            agent_id=agent_id,
            phase_mix=config.phase_mix.value,
            cpuset=sorted(config.cpuset),
            turns_completed=0,
            total_duration_s=0,
            turn_durations=[],
            perf_events={},
            error=f"Barrier wait failed: {e}",
        ))
        return

    # Step 4: Run workload, with the counters open across the whole window
    turn_durations = []
    pid = os.getpid()
    perf_proc = _perf_attach(pid)
    start_time = time.time()

    try:
        # Cycle the command list to honor the requested turn count. The workload
        # command list is short (~8 entries); slicing to config.turns would cap a
        # run at ~4s, far too short for EMON. Repeating reaches the intended
        # duration (e.g. 600 turns x ~0.5s reason ≈ 5 min) for HW collection.
        commands = [spec.commands[i % len(spec.commands)] for i in range(config.turns)]

        for turn_idx in range(len(commands)):
            turn_start = time.time()

            # Reason phase
            reason_start = time.time()
            run_reason_phase(spec, turn_idx)
            reason_dur = time.time() - reason_start

            # Act phase
            act_start = time.time()
            _exec_command(commands[turn_idx], work_dir)
            act_dur = time.time() - act_start

            total_turn = time.time() - turn_start
            turn_durations.append({
                "turn_idx": turn_idx,
                "reason_s": reason_dur,
                "act_s": act_dur,
                "total_s": total_turn,
            })

    except Exception as e:
        result_queue.put(AgentResult(
            agent_id=agent_id,
            phase_mix=config.phase_mix.value,
            cpuset=sorted(config.cpuset),
            turns_completed=len(turn_durations),
            total_duration_s=time.time() - start_time,
            turn_durations=turn_durations,
            perf_events=_perf_collect(perf_proc),
            error=str(e),
        ))
        return

    total_duration = time.time() - start_time

    # Step 5: Close the counters — the window is exactly the turns above
    perf_events = _perf_collect(perf_proc)

    # Step 6: Return results
    result_queue.put(AgentResult(
        agent_id=agent_id,
        phase_mix=config.phase_mix.value,
        cpuset=sorted(config.cpuset),
        turns_completed=len(turn_durations),
        total_duration_s=total_duration,
        turn_durations=turn_durations,
        perf_events=perf_events,
    ))
