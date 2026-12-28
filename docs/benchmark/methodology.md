# Methodology

This benchmark measures how CPU silicon performs under real agentic AI
workloads, using a **deterministic record-replay** harness that eliminates
LLM API variance as a confounder.

## What the benchmark does

1. **Record** a single trajectory — one pass of the Terminal-Bench
   2.0 curated task suite running through Terminus-2 against a live LLM.
   Every LLM request and response is captured to `fixture.jsonl`, keyed
   on a canonicalized prompt hash.

2. **Replay** that trajectory deterministically across every CPU under
   test. The replay proxy serves the captured response for any matching
   `(trial_key, turn_index)` lookup, **and only if this host produced the
   command output that was recorded for that turn** (see *Replay validity*).
   A cache miss or a divergence aborts the trial loudly so non-determinism
   cannot silently leak in.

3. **Measure** wall time, p95 trial latency, CPU utilization (1-second
   samples), and per-task timestamps for every cell in the matrix.

## Why record-replay

When agentic benchmarks call live LLM APIs, run-over-run wall-time variance
is dominated by the LLM provider — typically ±15 % on the same hardware.
That noise hides the silicon signal you care about.

Record-replay eliminates the LLM as a variable: every CPU receives the
*same* responses for the *same* turn of the *same* task. Run-over-run
variance drops to ±2 %, which is small enough to make cross-CPU
comparisons defensible.

## What gets measured

| Metric | Captured per cell |
|---|---|
| Wall time | Seconds, total cell duration |
| Per-trial timing | Start / finish per trial; supports p95 latency |
| CPU utilization | 1-second samples via /proc/stat |
| Memory | 1-second samples via /proc/meminfo |
| Trial count | trials per cell × replicates |

Wall time, throughput (trials per minute), and p95 trial latency are the
primary headline metrics. CPU utilization explains *why* the headline
metrics behave the way they do.

## Workload — Terminal-Bench 2.0

[Terminal-Bench 2.0](https://github.com/laude-institute/terminal-bench) is
an open-source benchmark suite of agentic terminal tasks. The default 10
tasks span compile, test, ETL, SAT solve, interpreter, ray-trace,
compression, linear algebra, video transcode, and classical ML.

Each task runs inside a Docker container on the agent host. Terminus-2
operates the container via tmux — it runs commands, observes output,
iterates. The agent exits when it believes the task is complete or when
the per-trial timeout expires.

## Agent — Terminus-2

Terminus-2 is a tmux-based terminal agent shipped with the
[Harbor](https://github.com/laude-institute/harbor) orchestrator. It uses
a single tool — `send_keys` — to drive a terminal session.

**Command waits.** Stock Terminus-2 does not wait for a command to finish:
it sends the keystrokes and sleeps the model-chosen `duration` (capped at
60 s) before reading the screen. Under replay that duration is frozen in the
fixture, which has two effects a cross-CPU study cannot accept:

- a **fast** CPU finishes early and idles for the rest of the recorded
  sleep, so its advantage is hidden in wall time;
- a **slow** CPU has not finished when the screen is read, so it sees
  different output than the recording and falls out of step.

Two controls address this:

1. `--command-wait completion` (sweeps) runs
   `agentsysperf.agent_loops.terminus2_completion:Terminus2Completion`, which sends
   every command that executes at a shell prompt with `block=True`, so the
   agent continues as soon as the command completes (capped at
   `max(duration, 180 s)`; `AGENTSYSPERF_COMPLETION_TIMEOUT_SEC`).
   Keystrokes into an interactive program (REPL, editor) and control keys
   keep the model's duration, because blocking there would type the
   completion hook into the program. Record and replay must use the same
   mode; the fixture stores it and replay refuses a mismatch. Use
   `completion` for any cross-CPU comparison.
2. The per-turn **scripted wait** (sum of recorded `duration`s) is stored in
   the fixture and totalled per trial in the replay report
   (`scripted_wait_s_total`), so the fixed-sleep share of wall time is
   visible in `fixed` mode instead of being read as CPU time.

AgentSysPerf's own LiteLLM terminal loop (`agentsysperf run`) always executes
each command to completion; its fixtures are `command_wait=agent`.

## Replay validity

Keying on `(trial_key, turn)` alone serves "the response for turn N of this
task" regardless of what the agent saw before asking. If a command failed,
timed out, or had not finished, the run has diverged from the recording;
every later response then answers a terminal state that does not exist, and
the run still completes — possibly faster than a correct one.

The record pass therefore stores, for every turn, a canonical fingerprint of
the **observation** (all messages since the agent's previous turn: command
output and terminal state). Canonicalization masks only what legitimately
differs between two correct runs on different hosts — per-trial IDs,
container hostnames, timestamps, elapsed-time and throughput figures,
progress bars, memory addresses, ANSI escapes. Everything else must match.

On replay each incoming observation is compared with the recorded one
(identical hash, else a `difflib` similarity ≥ `--divergence-threshold`,
default 0.95):

| `--on-divergence` | Effect |
|---|---|
| `abort` (default) | The proxy answers with a permanent `422 replay divergence`; the agent ends the trial. |
| `flag` | The turn is served; the divergence is counted. |

Either way the per-trial result (turns checked, diverged turns, first
diverged turn, minimum similarity) is at `GET /replay/stats`, and any
diverged or unverified trial stamps the run `status=invalid` (sweep cells:
`replay_valid=false`) with the reasons. Invalid runs keep their data for
diagnosis but must not be compared.

Fixtures recorded before observation fingerprints existed cannot be verified.
Replay refuses them unless `--allow-unverified-fixture` is given, and such
runs are stored invalid/unverified. Re-record to get a verifiable fixture.

## LLM — User's choice

The benchmark is LLM-agnostic. Record a fixture against any
OpenAI-compatible endpoint (OpenAI, hosted models via Bedrock, local vLLM,
etc.). During replay, the proxy serves the recorded response and never
contacts the LLM.

To record your own fixture:

```bash
export OPENAI_API_KEY=sk-...
agentsysperf run -b terminal-bench --tasks task-a,task-b \
  --record my_fixture.jsonl --model gpt-4o-mini
```

## Determinism

The proxy normalizes prompts before hashing into a `trial_key` so the key
is invariant across CPUs:

- Strips Docker container hostnames (`root@a1b2c3d4e5f6:/app#`)
- Strips UUIDs and timestamps
- Strips terminal-state preamble blocks

This is what makes the same trial reproduce identically on a different
CPU — the trajectory keys match, the responses are byte-equal, only the
host CPU is different. The terminal state stripped here is *not* stripped
from the observation check above: identity ignores it, validity depends on
it.

## Concurrency and density

Each cell runs the task suite at a fixed agent concurrency (`c`), Harbor's
`-n`. It is a ceiling: Harbor runs the cell's attempts × tasks trials
through one semaphore of size `c`, so a cell never has more agents running
than it has trials. `agentsysperf sweep run` therefore sizes each cell's
attempts (Harbor's `-k`, passes through the suite) to its concurrency,
`ceil(waves × c / tasks)` with two rounds of trials per slot by default: a
cell at `c = 20` over 10 tasks has 4 attempts, 40 trials, enough to keep
twenty containers running. Replicates repeat a whole cell.

**Density** is the operating-point metric: `density = c / vCPU`. At
density > 1, the agent count exceeds vCPU count and contention starts to
show up in p95 trial latency. At density > 2, wall time floors and adding
more agents stops producing more throughput.

## Output

Results land in the canonical SQLite store (`$AGENTSYSPERF_HOME/results.db`)
and are immediately visible in the dashboard and CLI:

```bash
agentsysperf db ls              # list runs
agentsysperf db show <run_id>   # inspect measurements + verdicts
agentsysperf report <run_id>    # generate markdown/pptx report
```

The ScalingAnalyzer automatically finds the saturation knee and classifies
the bottleneck (cpu_bound, memory_bound, scheduler_oversubscription, etc.).
