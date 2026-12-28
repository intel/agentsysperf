#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Fixture I/O + validation for the record/replay proxy.

A fixture is a JSONL file, one entry per recorded LLM turn. Each entry is the
unit the proxy serves on replay, keyed by ``(trial_key, turn)``:

    {
      "trial_key": "<16-hex sha256 of canonicalized first user message>",
      "turn": <int, count of assistant messages already in the request>,
      "latency_ms": <int, wall-time of the recorded upstream call>,
      "wants_stream": <bool, whether the recording client asked to stream>,
      "response": { ...full OpenAI chat.completion JSON... },
      "recorded_at": <int, unix seconds>,
      "observation": "<canonicalized text the agent saw before this turn>",
      "observation_sha": "<sha256 of observation>",
      "command_wait": "fixed" | "completion" | "agent",
      "scripted_wait_s": <float, sum of command durations in the response>
    }

``observation`` is what makes a replay VALID rather than merely complete. The
response for (trial, turn) is only the right response if the agent arrived at
that turn having seen the same command output as during recording. Replay
compares each incoming observation against the recorded one and, by default,
aborts the trial on divergence (a slow host whose command had not finished,
a failed command, different tool output). Fixtures recorded before this field
existed carry no observations and are refused for replay unless explicitly
allowed, in which case every trial is reported as unverified.

``command_wait`` records how the recording agent waited for commands:
``fixed`` (Harbor Terminus-2 stock: sleep the model's ``duration``),
``completion`` (agentsysperf.agent_loops.terminus2_completion: wait for the command
to finish) or ``agent`` (an agent that always executes to completion, e.g.
AgentSysPerf's own LiteLLM loop). Replay refuses a fixture whose mode differs
from the run's.

The schema is intentionally response-only: the request is reconstructable from
the agent's deterministic message history during replay, so storing it would
just double the fixture size.

CRITICAL — fixtures are agent-specific. ``trial_key`` hashes the first user
message and ``turn`` counts assistant messages, so a fixture recorded by one
agent (e.g. Harbor/Terminus-2) will MISS on a different agent (e.g. AgentSysPerf's
own LiteLLM loop) whose prompts and turn structure differ. Record the fixture
with the EXACT agent you will replay, and run :func:`validate_fixture` plus a
one-task dry run before a full sweep.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# A fixture miss is PERMANENT: the file on disk does not grow mid-run, so the
# same (trial_key, turn) misses forever. The proxy must therefore report it with
# a NON-retryable status, and consumers must treat it as fatal for the trial.
#
# This was 503, which HTTP defines as transient and which every
# OpenAI-compatible client duly retried: a single miss at turn 0 became 200
# identical retries and the run exhausted max_turns before failing. 400 maps to
# BadRequestError, which no client retries.
#
# These live here rather than in proxy.py so the agent loop can import the
# marker without pulling in fastapi/uvicorn and proxy.py's import-time
# logging.basicConfig().
FIXTURE_MISS_STATUS = 400
FIXTURE_MISS_MARKER = "fixture miss"
# The miss is ALSO said in a response header, so a client tells it from any other 400 (a
# context-window refusal is one) without reading the error message, whose text the
# client library composes. Its value is ASCII JSON: {"fixture": <path>, "trial": <key>,
# "turn": <n>}, the fixture that cannot answer and the request key it was asked for.
FIXTURE_MISS_HEADER = "X-AgentSysPerf-Fixture-Miss"
# A diverged replay is as permanent as a miss: the recorded next response
# answers an observation this run did not produce. 422, not 409: the OpenAI SDK
# retries 409 Conflict. Agent loops that retry every exception (Terminus-2)
# still repeat the request; the proxy re-raises those without re-counting.
REPLAY_DIVERGENCE_STATUS = 422
REPLAY_DIVERGENCE_MARKER = "replay divergence"
# Said in a header too, as a miss is: {"fixture", "trial", "turn", "detail"}, ASCII JSON.
REPLAY_DIVERGENCE_HEADER = "X-AgentSysPerf-Replay-Divergence"
COMMAND_WAIT_MODES = ("fixed", "completion", "agent")


@dataclass(frozen=True)
class FixtureStats:
    """Summary of a fixture's coverage, used for the pre-sweep quality gate."""

    path: Path
    n_entries: int
    n_trials: int
    avg_turns: float
    single_turn_trials: int
    trials: Dict[str, int]  # trial_key -> number of turns
    # Entries carrying an observation fingerprint (0 = legacy fixture).
    n_with_observation: int = 0
    command_wait_modes: Tuple[str, ...] = ()

    @property
    def verifiable(self) -> bool:
        """Every entry carries an observation, so replay can check validity."""
        return self.n_entries > 0 and self.n_with_observation == self.n_entries


def load_fixture(path: Path) -> Dict[str, Dict[int, dict]]:
    """Load a JSONL fixture into the in-memory index ``{trial_key: {turn: entry}}``.

    Skips blank and malformed lines (logged by the proxy at load time); this
    helper is the pure parse used by tooling and tests.
    """
    index: Dict[str, Dict[int, dict]] = defaultdict(dict)
    if not path.exists():
        return index
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
                index[e["trial_key"]][e["turn"]] = e
            except (ValueError, KeyError):
                continue
    return index


def fixture_stats(path: Path) -> FixtureStats:
    """Compute coverage statistics for a fixture file."""
    index = load_fixture(path)
    trials = {k: len(v) for k, v in index.items()}
    n_trials = len(trials)
    n_entries = sum(trials.values())
    avg_turns = (n_entries / n_trials) if n_trials else 0.0
    single = sum(1 for n in trials.values() if n <= 1)
    entries = [e for turns in index.values() for e in turns.values()]
    return FixtureStats(
        path=path,
        n_entries=n_entries,
        n_trials=n_trials,
        avg_turns=avg_turns,
        single_turn_trials=single,
        trials=trials,
        n_with_observation=sum(1 for e in entries if "observation_sha" in e),
        command_wait_modes=tuple(sorted({e.get("command_wait", "unknown") for e in entries})),
    )


def validate_fixture(
    path: Path,
    *,
    min_trials: int = 1,
    min_avg_turns: float = 1.0,
    require_observations: bool = True,
    command_wait: str | None = None,
) -> Tuple[bool, List[str], FixtureStats]:
    """Gate a fixture before replay.

    Returns ``(ok, issues, stats)``. A thin fixture (few trials, ~1 turn each)
    usually means the record pass aborted early — replaying it would silently
    under-exercise the agent loop. Defaults are permissive (MVP records its own
    fixture); raise ``min_trials`` / ``min_avg_turns`` for production fixtures.
    """
    stats = fixture_stats(path)
    issues: List[str] = []
    if not path.exists():
        issues.append(f"fixture file {path} does not exist")
        return False, issues, stats
    if stats.n_entries == 0:
        issues.append("fixture is empty (no parseable entries)")
    if stats.n_trials < min_trials:
        issues.append(f"only {stats.n_trials} trials (want >= {min_trials})")
    if stats.avg_turns < min_avg_turns:
        issues.append(
            f"avg turns/trial {stats.avg_turns:.1f} (want >= {min_avg_turns}) — "
            f"record pass may have aborted early"
        )
    if require_observations and stats.n_entries and not stats.verifiable:
        issues.append(
            f"{stats.n_entries - stats.n_with_observation}/{stats.n_entries} entries "
            f"carry no observation fingerprint, so replay cannot verify that this "
            f"host saw the same command output; re-record, or allow unverified "
            f"replay explicitly"
        )
    declared = set(stats.command_wait_modes) - {"unknown"}  # legacy: undeclared
    if command_wait is not None and declared and declared != {command_wait}:
        issues.append(
            f"fixture was recorded with command_wait={sorted(declared)} "
            f"but this run uses {command_wait!r}; the recorded trajectory does not "
            f"apply"
        )
    return len(issues) == 0, issues, stats


__all__ = [
    "COMMAND_WAIT_MODES", "FIXTURE_MISS_HEADER", "FIXTURE_MISS_MARKER",
    "FIXTURE_MISS_STATUS", "FixtureStats", "REPLAY_DIVERGENCE_HEADER", "REPLAY_DIVERGENCE_MARKER",
    "REPLAY_DIVERGENCE_STATUS", "fixture_stats", "load_fixture", "validate_fixture",
]
