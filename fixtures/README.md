# fixtures/

Replay fixtures for deterministic benchmark replay. A fixture is a recorded
sequence of LLM request/response pairs that the replay proxy serves instead
of calling a live LLM — free, deterministic, and hardware-measurement-only.

## fixtures/tb2_model_replay/

Contains a **placeholder fixture** that demonstrates the format. It is NOT a
real recorded session — every trial_key lookup will miss. To run real replays,
record your own fixture first (see below).

## How fixtures work

1. **Record** — run a benchmark with `--record` to capture LLM trajectories
2. **Replay** — run with `--replay` + `--tasks` to serve recorded responses

The replay proxy canonicalizes prompts (strips timestamps, UUIDs, container
hostnames) and matches by `(trial_key, turn_index)`. Matching is not enough
for a valid replay, so each turn also records the observation the agent saw
(command output), and replay checks that this host produced the same output
before serving the next response. A diverged turn aborts the trial by
default; the run is stored invalid. See
[docs/benchmark/methodology.md](../docs/benchmark/methodology.md#replay-validity).

The placeholder fixture below predates observation fingerprints; replay
refuses such fixtures unless `--allow-unverified-fixture` is passed.

## Recording your own fixture

```bash
export OPENAI_API_KEY=sk-...
agentsysperf run -b terminal-bench --tasks task-a,task-b \
  --record my_fixture.jsonl --model gpt-4o-mini
```

Only replies are recorded: a model call the endpoint refused reaches the agent and is not
written to the fixture. A trial whose last calls were refused therefore has no reply for
that turn, and `--replay` misses the fixture there and stores the trial as an execution
error. Where those refusals were the model's own limit after a command (a context-window
or content-policy error), the record run scored the trial, as a live run does, so its
record and its replay disagree.

## Replaying a recorded fixture

```bash
agentsysperf run -b terminal-bench --tasks task-a,task-b \
  --replay my_fixture.jsonl
```

## Fixture format

Each line is a JSON object with:
- `trial_key` — hash of the canonicalized first user message
- `turn` — turn index within the trial (0, 1, 2, ...)
- `response` — the full OpenAI-compatible chat completion response
- `latency_ms` — original response latency (for optional latency injection)
- `observation` / `observation_sha` — canonical text (and its sha256) of what
  the agent saw before this turn; checked on replay
- `command_wait` — `fixed` | `completion` | `agent`; replay refuses a mismatch
- `scripted_wait_s` — fixed sleeps the response asks for (Terminus-2 `duration`s)
