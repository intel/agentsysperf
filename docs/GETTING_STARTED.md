# Getting Started with AgentSysPerf — Day 1 to Day 5

This guide walks you through your first week with AgentSysPerf, from setup to understanding
insights on one host, and then onto a cluster.

## Day 1: Install & Explore

### 1a. Prerequisites

Linux on x86_64, and Python 3.12 or 3.13 (`harbor` and `numpy` publish no wheels below
3.12, so the floor is hard):

```bash
python3 --version
# Not 3.12+? On Ubuntu/Debian:
sudo apt install python3.12-venv
```

### 1b. Clone & Setup

```bash
git clone https://github.com/intel/agentsysperf.git
cd agentsysperf

python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip    # extras need pip 25.1 or newer
pip install -e .
```

### 1c. Discover Plugins

```bash
agentsysperf list
# One table per plugin group: 4 benchmarks, 9 measurements, 6 optimization
# profiles, 1 telemetry source, 9 analyzers, 3 execution engines.
```

See each group:

```bash
agentsysperf benchmarks list      # Available workloads
agentsysperf measurements list    # Available probes (l1_subspan, l3_perf, cgroup_cpu, net, ...)
agentsysperf measurements profiles # Named sets of probes a run collects
agentsysperf analyzers list       # Available insights (cpu_bound, cache, scaling, ...)
agentsysperf agents list          # Which agent drives a run, and where its loop executes
agentsysperf profiles list        # Available tuning profiles
agentsysperf telemetry list       # Counter sources + which profile counters are unverifiable here
```

### 1d. Check the host

```bash
agentsysperf preflight
```

`preflight` checks `kernel.perf_event_paranoid`, the CPU governor, the NMI watchdog, NUMA
tools, PerfSpect availability, `AWS_EC2_METADATA_DISABLED` and, when an LLM key or endpoint
is set, `LITELLM_LOCAL_MODEL_COST_MAP`. Fix what it flags before running benchmarks you
intend to cite: results collected under the `powersave` governor or with
`perf_event_paranoid > 1` are incomplete or misleading. `preflight --fix` applies
the fixable ones (with sudo, after confirming).

---

## Day 2: Run Your First Benchmark

### 2a. Synthetic CPU (No API key, no Docker)

Fastest way to populate the demo app with baseline data:

```bash
agentsysperf run --benchmark synthetic_cpu --num-tasks 9
# Takes a few minutes. Output: Hardware Baselines tab filled.
```

Check the run:

```bash
agentsysperf db ls                      # List runs, newest first
agentsysperf db show <run_id>           # Details of one run (exact id from db ls)
```

`db show` takes an exact run id, not a pattern. The run itself prints its id on the
`Store:` line (`inspect: agentsysperf db show synthetic_cpu_<timestamp>`).

### 2b. Scale Experiment (Still offline)

Populate the Concurrency Sweep tab:

```bash
agentsysperf sweep run --dry-run
# Seconds. Prints the plan, then writes one cell per density point.
```

**`--dry-run` cells are SYNTHETIC modeled points, not measurements.** No agents, no LLM,
no containers: the numbers come from a model, and are persisted with
`data_source=synthetic` so the dashboard badges the sweep and suppresses its per-task
comparison. The point is to exercise the pipeline and light up the tab; never cite these
as results.

A real sweep drops `--dry-run` and needs Harbor, a container runtime, and a replay fixture
recorded with the same agent you replay. It runs for hours, so the command quotes the
trial count and asks for confirmation first:

```bash
agentsysperf sweep run --fixture /path/to/fixture.jsonl -d 0.5 -d 1.0 -d 2.0
```

**How many trials a cell runs.** A cell's concurrency, `round(density × basis)`, is
Harbor's `-n`, and it is a ceiling: Harbor runs the cell's attempts × tasks trials
through one semaphore of that size, so a cell never has more agents running than it has
trials. `sweep run` therefore sizes each cell's attempts (Harbor's `-k`, passes through
the task set) to its concurrency. With `--attempts` unset, a cell gets
`max(1, ceil(waves × concurrency / tasks))` attempts, where `--waves` (default 2) is the
rounds of trials each concurrency slot gets. Density 2 on a 192-core basis is 384
concurrent agents; over the 10 default tasks that cell gets `ceil(2 × 384 / 10)` = 77
attempts, 770 trials. An explicit `--attempts` is used for every cell, and a sweep in
which it leaves any cell fewer trials than its concurrency is refused (exit 2) before it
starts, naming the cells and the smallest `--attempts`, or number of tasks, that fills
them. The plan table shows each cell's concurrency, attempts and trials, and the line
before the confirmation prompt the sweep's total trials; every stored point records its
`attempts` and `trials_planned`. A cell's `harbor run` gets 2 h for each round of its
trials (`ceil(trials / concurrency)` rounds); one still running then is killed and the
sweep stops, naming the cell. The 2 h is not read from the tasks, and a round in which
a task runs to its own limits can take longer (CHANGELOG, *Known issues*).

Each point also records what its cell achieved, measured from the trials' Harbor
timestamps: `achieved_concurrency_peak` and `achieved_concurrency_mean` (trials open,
including trials still waiting for their environment), `agent_concurrency_peak` (most
agents running at once), the environment setup's `env_setup_s_mean` /
`env_setup_s_max`, and `trials_missing_timestamps`. Each cell logs
`requested N, trials open at most P (mean M), agents running at most A` (with `-v`); a
cell whose agents never reach its concurrency together is kept, as measured data, with
a warning and `concurrency_shortfall` in its point. The fields are in the point's metadata (`docs/STORAGE_LAYER.md` §3.9); the scaling
knee is still read against the requested concurrency.

**Task images.** A cell times its trials, so `sweep run` makes every task's image ready
after the confirmation and before the first cell: each task's declared prebuilt image
(`docker_image` in its `task.toml`) is required locally and pulled where it is missing. A
task with no prebuilt image, or one whose image cannot be pulled, refuses the sweep
(exit 2), naming every such task, before any cell runs or anything is stored. On a host
that cannot reach the images' registry, load them into Docker first. Prebuilt is the
default because a build inside a cell is measured with it: under Harbor's
`--force-build` every trial rebuilds its image from the task's Dockerfile, Harbor runs
the builds of one task's image one at a time so a task's attempts start one build apart,
and the environment depends on whatever the Dockerfile fetches at build time.
`--force-build` is opt-in: each task's environment is built once before the first cell,
from the same `environment/` context Harbor builds, so the cells' builds start from a warm
cache; a task that does not build refuses the sweep with the last lines of its build
output; the cells then pass `--force-build` to Harbor. `--dry-run` prepares no images. The
sweep records what it did in its metadata: `image_source` (`prebuilt` or `local_build`)
and `task_images`, per task the image reference it ran or that it was built locally.

**Behind an HTTP proxy, give the sweep a local dataset.** `sweep run` starts `harbor run`
with `NO_PROXY=*`, so that Terminus-2's model calls, which Harbor makes from its own
process, reach the local replay proxy instead of the corporate proxy (httpx honours only
the wildcard form). That also keeps Harbor from reaching the task registry through the
proxy: on a host whose only way out is an HTTP(S) proxy, the first cell stops with
"harbor run produced no trials" and the cell's `harbor_stderr.txt` shows a
`ConnectTimeout` while Harbor resolves its tasks. Pass `--dataset-path` with a local
dataset instead: a directory holding one real directory per task, named after the task.
Copies work, symlinks do not (Harbor names a task after the directory a link resolves
to). Harbor's own cache holds the tasks it has downloaded:

```bash
mkdir -p ~/tb2-local
for t in fix-git cancel-async-tasks; do
  cp -r "$(ls -d ~/.cache/harbor/tasks/packages/terminal-bench/$t/*/ | head -1)" ~/tb2-local/$t
done
agentsysperf sweep run --task terminal-bench/fix-git --task terminal-bench/cancel-async-tasks \
  --dataset-path ~/tb2-local --fixture /path/to/fixture.jsonl -d 0.5 -d 1.0
```

See `agentsysperf sweep run --help` for the full option set (basis, NUMA policy,
attempts and waves, local dataset path).

### 2c. Launch Dashboard

```bash
pip install -e ".[dashboard]"
streamlit run demo_app.py --server.port 7860 --server.address 0.0.0.0 --browser.gatherUsageStats false
# Browse: http://<host>:7860
```

**Tabs you should see populated:**
- Hardware Baselines (from synthetic_cpu: real measurements)
- Scaling/Concurrency Sweep (from the `--dry-run` sweep: **synthetic**, badged as such)
- System detection and the installed profiles
- Agent Performance: empty until Day 4 (needs real terminal-bench data)
- Recommendations: partial until agent runs exist

**You're done with Day 2.** You have a working benchmark suite running offline.

---

## Day 3: Understand Measurements & Analyzers

### 3a. Read the Docs

| Document | Purpose |
|----------|---------|
| `docs/ANALYZER_GUIDE.md` | the nine analyzers: use cases, verdicts, decision trees |
| `docs/measurement_layers.md` | what each measurement layer records, and its scope |
| `docs/CONFIGURATION.md` | measurement profiles, the store, every environment variable |
| `docs/methodology/DESIGN.md` | the design rationale: integrity principles, metric taxonomy |

### 3b. Understand Measurement Layers

```
l1 (l1_subspan):   per-span CPU%, RSS, threads, wall time — always available
l1_system:         the whole node's CPU, run queue, memory, iowait during the span
cgroup_cpu, net:   the task container's own CPU seconds / throttling, and its interfaces
l3 (l3_perf):      per-span IPC, cache and branch miss rates — needs perf access
l3 (l3_cgroup):    the task pod's own counters, read on its node (cluster profile)
perfspect, power:  Intel TMA (needs plugins/intel and PerfSpect) and host package power (needs turbostat)
vllm_serving:      a vLLM server's /metrics deltas per span (needs AGENTSYSPERF_VLLM_METRICS)
```

Check which layers a run collected on your system:

```bash
# Read a run (exact run id from `agentsysperf db ls`)
agentsysperf db show <run_id>

# The last line counts records per layer, e.g. for 9 synthetic_cpu tasks:
#   measurements by layer: {'l1': 9, 'l1_system': 9, 'l3': 9}
# A layer that is missing collected nothing on this host; the run's own
# "measurements N/M active (...)" line says why.
```

A **measurement profile** names the set a run collects and is recorded with it
(`agentsysperf measurements profiles`). Use `agentsysperf run --measurement-profile baseline`
for anything you intend to compare across machines: it collects only vendor-portable
layers and requires a replayed LLM.

### 3c. Understand Analyzers

**Quick decision tree:**

```
My goal: Optimize _________?

├─ Latency of one agent
│  └─ Measure l1+l3, read: cpu_bound (core-bound vs memory-bound vs I/O-bound?)
│     ├─ If io_bound and breakdown says inference_dominant → the agent waits on the model;
│     │     replay the LLM to measure the rest of the stack
│     ├─ If core_bound → look for hotspots; optimize hot loops
│     └─ If memory_bound → tune NUMA/cache/quantization (memory_bandwidth is NOT VALID
│           for sandbox tasks: docs/ANALYZER_GUIDE.md §4)
│
├─ Concurrency headroom
│  └─ Run a sweep or a run-streams ladder, read: scaling (knee = saturation point?)
│     ├─ If knee < 1.0 agent/vCPU → saturated; optimize the single agent or reduce concurrency
│     └─ If knee > 1.0 → headroom; read task_signature for which resource each rung drew on
│
├─ Per-phase resource breakdown (reason vs act vs retrieve?)
│  └─ Phase-tagged spans (the built-in loops tag them), read: phase_profiler + breakdown
│     ├─ If reason has low IPC on a local model → optimize inference (quantization, batching)
│     └─ If act dominates → the tools, not the model, are the cost
│
└─ Memory leaks?
   └─ Measure l1, read: memory_leak
      ├─ If leak_suspected → investigate object retention
      └─ If stable → memory is OK
```

**The 3 most useful analyzers for agentic workloads:**

1. **cpu_bound** — is my bottleneck core, memory, frontend or I/O? (use this first)
2. **scaling** — where do I saturate? (use this to find headroom)
3. **breakdown** — inference, execution or orchestration? (use this to prioritize)

---

## Day 4: Run Real Agent Benchmarks

### 4a. Get an API Key

To run Terminal-Bench (the real agentic workload), you need an LLM and Docker:

```bash
export OPENAI_API_KEY=sk-...            # or --llm-base-url / --llm-api-key for a gateway
export AWS_EC2_METADATA_DISABLED=true   # exactly `true`: see Troubleshooting
export LITELLM_LOCAL_MODEL_COST_MAP=True   # litellm's packaged cost map, no fetch at import
```

Or use a local OpenAI-compatible server (vLLM, llama.cpp) through `--llm-base-url`.

### 4b. Run Terminal-Bench

```bash
agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --model gpt-4o-mini
# Takes ~2–5 minutes (depends on LLM latency).
# Result: Agent Performance & Recommendations tabs now filled.
```

`-n 2` picks the first two tasks of the dataset instead; `--full` runs them all. Each
task's verdict comes from the benchmark's own verifier, never from the agent's report.

### 4c. Record & Replay

Record an LLM trajectory once, replay it free thereafter:

```bash
# Step 1: Record (costs tokens, time, API calls)
agentsysperf run -b terminal-bench --tasks task-a,task-b --record /tmp/fixture.jsonl

# Step 2: Replay (free, deterministic)
agentsysperf run -b terminal-bench --tasks task-a,task-b --replay /tmp/fixture.jsonl

# Step 3: Replay again (still free)
agentsysperf run -b terminal-bench --tasks task-a,task-b --replay /tmp/fixture.jsonl
```

`--replay` requires `--tasks`, naming the same tasks (and the same agent) the fixture was
recorded with. `-n`/`--full` pick tasks from the dataset, so they cannot select a replay;
use them only to record. A task the fixture does not hold fails its trial at once
(`fixture miss` in the log) rather than retrying. Each turn's command output is compared
with the recording: a difference aborts the task and the run is stored `invalid` (exit 2);
`--on-divergence flag` continues instead. A fixture recorded before 2.0.1 has nothing to
compare with and is refused unless `--allow-unverified-fixture`; record it again
(`docs/benchmark/methodology.md`, *Replay validity*). Replay serves each reply immediately;
`AGENTSYSPERF_REPLAY_INJECT_LATENCY=true` re-imposes the recorded model latency.

### 4d. Task-sized streams

`run-streams` runs N tasks concurrently, each in a worker sized from the task's own
metadata, with admission gates that refuse rather than oversubscribe, and stores each task
run as a run of its own (`<run-id>_n<N>_s<slot>_<task>` for rung N):

```bash
agentsysperf run-streams --slots 8 --replay /tmp/fixture.jsonl
agentsysperf run-streams --rungs 1,4,8 --replay /tmp/fixture.jsonl   # a ladder
```

`docs/STREAMS.md` explains the ladder and how to read one;
`examples/terminal_bench_task_sized_replay/README.md` is the worked example.

### 4e. Generate Report

```bash
agentsysperf report <run_id> --format md
agentsysperf report <run_id> --format pptx    # needs: pip install -e plugins/intel
```

Includes measurements, analyzer verdicts, and recommendations.

---

## Day 5: A cluster

The same two commands run with tasks in Kubernetes agent-sandbox pods instead of Docker
containers, by selecting the `k8s-sandbox` execution engine:

```bash
agentsysperf run -b terminal-bench --tasks fix-git --engine k8s-sandbox --sandbox-provision image
```

That needs a cluster with the agent-sandbox operator and its router, and the `sandbox`
extra (`pip install -e ".[sandbox]"`). On a cluster built with the Intel AI for
Enterprise Agent Toolkit, the driver runs as a Kubernetes Job from a Helm chart with no
cluster-specific values: `docs/TOOLKIT_ONBOARDING.md`. On any other cluster:
`docs/KUBERNETES.md`. The engine model and its selection rules: `docs/ENGINES.md`.

---

## Decision Tree: "What Should I Measure?"

### Goal: Understand why my agent is slow

**Step 1: Measure l1 + l3**
```bash
agentsysperf run -b terminal-bench --tasks <task> --replay /tmp/fixture.jsonl
```

**Step 2: Read verdicts**
```bash
agentsysperf report <run_id> --format md
# The "Analyzer verdicts" table: cpu_bound? cache? memory_leak? breakdown?
```

**Step 3: Decide next action**

| Verdict | Interpretation | Next Step |
|---------|-----------------|-----------|
| `io_bound` + `inference_dominant` | the agent waits on the model | replay the LLM; the hardware is barely in the picture |
| `core_bound` | the core pipeline is saturated | profile for hotspots |
| `memory_bound` | memory subsystem limiting throughput | NUMA, tiling, quantization (the `memory_bandwidth` pattern is NOT VALID for sandbox tasks: `docs/ANALYZER_GUIDE.md` §4) |
| `frontend_starved` | branch prediction exhausted | reduce conditional branches; PGO |
| `dram_bound` (`cache`) | the working set spills out of L3 | tune data layout; a larger L3 helps when scaling cores |
| `leak_suspected` | RSS growing | check object lifetime; profile allocations |

### Goal: Find where I can add more agents before saturation

**Step 1: Run a concurrency series**
```bash
agentsysperf sweep run --fixture /tmp/fixture.jsonl -d 0.5 -d 1.0 -d 2.0   # Harbor, by density
agentsysperf run-streams --rungs 1,4,8,16 --replay /tmp/fixture.jsonl      # task-sized slots
```

**Step 2: Read the `scaling` verdict** (knee and bottleneck) and the `task_signature`
spectrum (which resource each point drew on).

**Step 3: Decide**

| Knee | Interpretation | Action |
|------|-----------------|--------|
| `< 1.0` agents/vCPU | saturated early | optimize the single agent |
| `1.0–2.0` | moderate headroom | tune placement; NUMA pinning |
| `> 2.0` | lots of headroom | check I/O, network, provisioning, or the external service |

### Goal: Understand per-phase resource consumption

**Step 1: Tag spans with phases.** The built-in agent loops already do; in your own code:
```python
from agentsysperf.runner import track_span

# ctx is the run's RunContext; span ids are unique within a run.
with track_span(ctx, "task-1::reason", kind="llm_call", phase="reason"):
    response = agent.invoke(query)

with track_span(ctx, "task-1::act", kind="tool_call", phase="act"):
    result = tool.execute()
```

**Step 2: Run the benchmark**, then **read `breakdown` and `phase_profiler`** in the
report: per-phase wall-clock share, CPU, IPC and cache miss.

| Phase | High IPC (1.5+) | Low IPC (< 1.0) | Recommendation |
|-------|-----------------|-----------------|-----------------|
| reason (local model) | efficient inference | memory-bound; try quantization, batching | |
| reason (hosted model) | | | the IPC describes the harness; the time is network wait |
| act | tool execution is efficient | memory-bound tool execution; tune I/O, caching | |
| retrieve | | embedding/search bottleneck; optimize the index | |

---

## Quick Commands Reference

```bash
# Discovery
agentsysperf list
agentsysperf benchmarks list
agentsysperf measurements profiles

# Benchmarking
agentsysperf run --benchmark synthetic_cpu --num-tasks 9
agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --model gpt-4o-mini
agentsysperf sweep run --dry-run              # synthetic cells (pipeline check)
agentsysperf sweep run --fixture <f.jsonl>    # real, measured sweep (hours)
agentsysperf run-streams --rungs 1,4,8 --replay <f.jsonl>

# Analysis
agentsysperf db ls                            # List runs
agentsysperf db show <run_id>                 # Details and records per layer
agentsysperf analyze /path/to/run_dir/        # Re-analyze a run directory
agentsysperf report <run_id> --format md      # Generate report

# Dashboard
streamlit run demo_app.py --server.port 7860 --server.address 0.0.0.0 --browser.gatherUsageStats false

# Recording & Replay (--replay needs the --tasks you recorded)
agentsysperf run -b terminal-bench --tasks task-a,task-b --record /tmp/fixture.jsonl
agentsysperf run -b terminal-bench --tasks task-a,task-b --replay /tmp/fixture.jsonl
```

---

## Troubleshooting: Common Issues

### "measurements 3/9 active" — why is l3 missing?

**Cause:** `perf` access requires `kernel.perf_event_paranoid <= 1` or root, or another
process holds the PMU.

```bash
agentsysperf preflight                          # names the setting and the fix
sudo sysctl kernel.perf_event_paranoid=1        # the usual fix
cat /proc/sys/kernel/perf_event_paranoid        # 2 or higher: perf is blocked for non-root
```

Layers that need a container (`cgroup_cpu`, `net`) are silent on the synthetic benchmark
by design, and `perfspect` needs Intel's PerfSpect installed and a span over 30 s. The
coverage line names each silent layer and its reason; `-v` prints the detail.

### "Dashboard shows empty tabs"

**Cause:** no data in the store, or the dashboard reads a different store.

```bash
agentsysperf db ls                               # "No runs in the store." — yes, empty
agentsysperf run --benchmark synthetic_cpu --num-tasks 3
agentsysperf sweep run --dry-run
streamlit run demo_app.py --server.port 7860 --server.address 0.0.0.0 --browser.gatherUsageStats false
```

Both read `$AGENTSYSPERF_HOME/results.db` (or `AGENTSYSPERF_STORE_DSN`); if you exported
one of those for the run, export it for the dashboard too.

### `run_profile_verify.py`: "not advertised by any installed HardwareTelemetryPlugin"

**Cause:** expected today. `examples/run_profile_verify.py` checks the five Intel-plugin
profiles (`pip install -e plugins/intel`), which declare derived metric names
(`amx_active_cycle_ratio`, `hugepage_fault_ratio`, ...) that no shipped telemetry plugin
advertises, so engagement verification fails rather than credit an unmeasured claim. For
the same reason `agentsysperf run --profile` refuses these five before any task runs.
Runs without `--profile` are not affected. See *Known limitations* in `README.md`.

### The `act` phase is about 2 s slower per LLM call than it should be

**Cause:** `AWS_EC2_METADATA_DISABLED` is unset or not exactly `true`. Off EC2, the AWS
client litellm loads probes the instance-metadata address on every call and times out;
the wait lands in whichever span is open. `preflight` checks it.

### Terminal-Bench: "Docker compose build" fails with network timeout

**Cause:** Docker Compose v5+ requires the `buildx` plugin. Without it, compose falls back
to the legacy builder which does not reliably inherit proxy settings from
`~/.docker/config.json`. The symptom is "Could not connect to archive.ubuntu.com" during
`apt-get update` inside the container build.

**Verify:**
```bash
docker buildx version        # should print a version; "unknown command" = missing
docker compose version       # v5+ requires buildx
```

**Fix:**
```bash
sudo apt-get install docker-buildx-plugin        # Ubuntu/Debian
```
or install the plugin binary from the buildx releases into `~/.docker/cli-plugins/`.
After installing, `docker buildx version` prints a version, and
`agentsysperf run -b terminal-bench --tasks fix-git` can build the task image.

**Proxy note:** if your host uses a proxy, ensure `~/.docker/config.json` has it configured:
```json
{
  "proxies": {
    "default": {
      "httpProxy": "http://your-proxy:port",
      "httpsProxy": "http://your-proxy:port",
      "noProxy": "localhost,127.0.0.1"
    }
  }
}
```

### L3 perf warnings: "physically impossible" counter values, or `l3_perf` standing down

**Cause:** another process holds the PMU. The common culprit is a stale `perf stat`
sampler left by an earlier run that died abruptly; any exclusive-PMU collector does the
same. The probes reject impossible counts rather than averaging them in, and a run whose
PMU is already held records the reason instead of multiplexed garbage.

```bash
pgrep -a -x perf              # any sampler still counting?
kill <pid>                    # stop it, or stop the other exclusive-PMU collector
```

Within one run only one PMU layer is allowed to run (`l3_perf` before `perfspect`); the
other stands down with a stated reason, and `AGENTSYSPERF_L3_MAX_RUNTIME_S` caps the perf
child so a dead driver cannot leave one behind.

---

## Next Steps

1. **Read the Analyzer Guide** (`docs/ANALYZER_GUIDE.md`) to understand all the analyzers
2. **Explore examples** (`examples/`) for advanced workflows
3. **Write a plugin** (`docs/PLUGIN_DEVELOPMENT.md`) to extend the suite
4. **Check methodology** (`docs/methodology/DESIGN.md`) for deep design
5. **Run on a cluster** (`docs/TOOLKIT_ONBOARDING.md`, `docs/KUBERNETES.md`)

---

## Resources

| Resource | Purpose |
|----------|---------|
| `README.md` | Overview, quick starts, all commands |
| `docs/ANALYZER_GUIDE.md` | Deep dive into the nine analyzers |
| `docs/PLUGIN_DEVELOPMENT.md` | How to write plugins |
| `docs/CONFIGURATION.md` | Every setting |
| `docs/CLI.md` | Every command and flag |
| `docs/methodology/DESIGN.md` | Design rationale |
| `src/agentsysperf/protocols.py` | Protocol definitions (source of truth) |
| GitHub Issues | Report bugs, request features |

---

Happy benchmarking! Questions? See the README's *Integrity principles* section, and
`docs/methodology/DESIGN.md` for the design rationale.
