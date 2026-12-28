# AgentSysPerf

A pluggable benchmark suite for end-to-end agentic AI stacks: the agent loop, the tools
it runs, the sandboxes they run in, and the hardware under all of it. Stack-level, not
single-endpoint. It runs agent benchmarks (Terminal-Bench, SWE-bench Verified, a
synthetic CPU suite) on one host or across a Kubernetes cluster, measures them at
several layers at once (per-span process resources, per-container cgroup CPU, hardware
counters, network, power, serving metrics), stores every run with its provenance, and
derives verdicts from the measurements rather than from the agent's own report.

```
agentsysperf run | run-streams
      │  benchmark adapter ─► agent invoker ─► execution engine
      │                                         docker | k8s-sandbox (agent-sandbox pods) | host
      │  measurement layers: l1_subspan · l1_system · cgroup_cpu · l3_perf · l3_cgroup · net · power · vllm_serving · (plugins/intel: perfspect)
      ▼
result store (SQLite, or PostgreSQL shared across nodes) ─► analyzers ─► report · dashboards · Prometheus · Langfuse
```

**Status: 2.0.1.** The public home is
https://github.com/intel/agentsysperf. The 1.0 line is the single-host suite; 2.0 adds
the Kubernetes execution engine, task-sized concurrency ladders (`run-streams`), the
shared PostgreSQL store, the toolkit deployment, and GPU serving metrics. 2.0.1 brings
1.0.1's review changes to this line: checked replay, controlled tuning profiles, no silent
fallbacks and vendor plugins. See *Upgrading from 2.0.0* and
*Migrating from 1.0.0* at the end, and [`CHANGELOG.md`](CHANGELOG.md) for every change.

## Integrity principles

Four rules every plugin honours. They are the whole reason to trust a number this suite
prints, so they are stated here rather than left to a design appendix:

- **Measured, not assumed.** A reported quantity comes from a counter, a clock, or a
  probe. Nothing is inferred from a nameplate spec or a per-generation constant: if the
  value cannot be measured on this host, it is reported as unknown, not estimated into a
  plausible-looking number.
- **Verify, don't trust.** Requesting a configuration is not evidence it took effect, so
  `agentsysperf run --profile` reads the host state and the engagement counters back; a
  profile that cannot prove it engaged does not get credit. The same rule applies to
  replay: a replayed turn is valid only if this host produced the command output that was
  recorded.
- **Abort, don't degrade.** When a measurement cannot be taken, the run says so loudly
  instead of silently producing a partial result that looks complete. Every run prints a
  coverage line naming each silent layer and its reason. A quiet fallback is worse than an
  error, because it ships as data. So a task with no sandbox is refused rather than run on
  the host (opt in with `AGENTSYSPERF_ALLOW_HOST_EXEC=1`), a missing agent, harness or
  dataset raises, and a task whose verifier gave no verdict is **unscored**, never passed
  on the agent's word.
- **No fabricated PMU codes.** If a hardware counter is not documented for the SKU under
  test, the suite does not advertise it. A plausible-looking event encoding guessed from a
  sibling microarchitecture reads as a real number and is indistinguishable from one
  downstream.

`docs/methodology/platform_capability_policy.md` works through how these apply to
platform and capability detection; `docs/methodology/DESIGN.md` is the original design
rationale.

## Requirements

| Path | Needs |
|---|---|
| Single host | Linux x86_64; Python 3.12 or 3.13 (`harbor` and `numpy` publish no wheels below 3.12, so the floor is hard); optional Linux `perf` with `kernel.perf_event_paranoid <= 1` for hardware counters; Docker for Terminal-Bench and SWE-bench tasks (the synthetic suite needs none; a containerd-only host can use nerdctl through a shim, `docs/ENGINES.md` §2) |
| Kubernetes | a cluster running the agent-sandbox operator and its router (the Intel AI for Enterprise Agent Toolkit installs them), `kubectl` and `helm`; optionally a PostgreSQL server for a shared store |

Stock Ubuntu 22.04 ships Python 3.10, and its own archive has no `python3.12` package.
Either add the deadsnakes PPA (`sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt
install python3.12 python3.12-venv`), or, without root, let uv fetch one: run
`uv python install 3.12 && uv venv --seed --python 3.12 .venv` (`--seed` puts pip in it)
in place of the `python3.12 -m venv .venv` step below.

## Install

```bash
git clone https://github.com/intel/agentsysperf && cd agentsysperf
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip        # a venv's bundled pip can be too old for the extras
pip install -e .                 # core: the CLI, every built-in plugin, the SQLite store
agentsysperf list                # what is installed, by plugin group
agentsysperf preflight           # is this host configured for accurate measurement?
```

Install from a clone. The dashboards, `scripts/`, `examples/` and `experiments/` live at
the repository root and are not in the wheel; `pip install agentsysperf` from PyPI does
not install this project yet.

| Extra | Adds | For |
|---|---|---|
| `dashboard` | streamlit, plotly | `demo_app.py`, `live_dashboard.py`, `multinode_demo.py` |
| `sandbox` | kubernetes, aiohttp, k8s-agent-sandbox | the `k8s-sandbox` execution engine |
| `postgres` | psycopg (LGPL-3.0, which is why it is not core) | a `postgresql://` result store |
| `trace` | langfuse | step-trace export (`AGENTSYSPERF_LANGFUSE=1`) |
| `analytics` | duckdb | `agentsysperf analytics` and Parquet export over the SQLite store |
| `inference` | torch, transformers | local-model inference in the six-phase agent and GPU serving work. The default torch wheel is the CUDA build: about 5.2 GB (torch, the NVIDIA runtime and triton) in a 6.4 GB venv, so never core. On a CPU-only host install the CPU wheel first, `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then the extra |
| `dev` | pytest, ruff, plus streamlit and plotly | running the whole test suite |

`pip install -e ".[dev,dashboard,sandbox,postgres]"` is a reasonable developer install.
Installing extras needs pip 25.1 or newer: an older pip (the one a Python 3.12 venv
bundles) backtracks into a pandas source build that fails.

## Quickstart A: one host, no LLM

```bash
agentsysperf run --benchmark synthetic_cpu --num-tasks 3
agentsysperf db ls                          # runs in the store, newest first
agentsysperf db show <run_id>               # metadata, tasks, measurement layers
agentsysperf report <run_id> --format md    # --format pptx needs plugins/intel
streamlit run demo_app.py --server.port 7860 --server.address 0.0.0.0 --browser.gatherUsageStats false   # needs [dashboard]
```

Results land in the canonical store, `$AGENTSYSPERF_HOME/results.db` (default
`~/.agentsysperf`), and are immediately visible to the dashboards and `report`.

> **Reference implementation only.** The AgentSysPerf dashboard is a sample UI provided for
> demonstration and evaluation. It is not part of the supported AgentSysPerf product, which is
> the command-line tool. It has no authentication of its own and is not intended for
> production use. If you deploy it, you are responsible for securing it, for example behind
> ingress-nginx basic-auth or your platform's gateway, and for restricting network access.
>
> That holds for all three Streamlit apps (`demo_app.py`, `live_dashboard.py`,
> `multinode_demo.py`) and for the dashboard chart; each page says so at the top. Run one
> with `--server.address 0.0.0.0` only on a network you trust.

**Every run reports its own coverage.** Which measurements produced data and which
analyzers spoke depends on the host (`l3_perf` needs `perf` access, the Intel plugin's
`perfspect` needs Intel's PerfSpect and a span over 30 s, `net` and `cgroup_cpu` need a container), so a
run states what it got and why it missed the rest:

```
Run synthetic_cpu_1785382672: 3/3 passed, 7 records.
measurements 3/8 active (l3_perf: no records for any span; power: no records for any span; ...)
analyzers 3/9 emitted (cache: needs layer(s) l3; cpu_bound: needs layer(s) l3; ...)
```

Counts are derived from what reached the store, not from what was discovered, so a
probe that registered and collected nothing reads as silent. `-v` shows the reason
behind each skip; `agentsysperf preflight --fix` fixes the fixable host settings.

## Quickstart B: Terminal-Bench on one host

```bash
export OPENAI_API_KEY=sk-...                # or --llm-base-url / --llm-api-key for a gateway
export AWS_EC2_METADATA_DISABLED=true       # exactly `true`; see below
export LITELLM_LOCAL_MODEL_COST_MAP=True    # litellm's packaged cost map, no fetch at import
agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --model gpt-4o-mini
```

- **`AWS_EC2_METADATA_DISABLED=true` for every LLM-backed run.** Off EC2, the AWS client
  litellm loads probes the instance-metadata address on every call and times out, about
  2 s per call, charged to whichever span is open. It inverts phase verdicts; `preflight`
  checks it. The value must be exactly `true` (botocore ignores `1` and `yes`).
- **On a cluster, screen task images first:** `scripts/screen_task_images.sh <node>
  <task...>` creates one probe pod per task on that node and prints `OK`, `NOPY`, `NOPIP`
  or `FAIL`; only `OK` is runnable. Image-mode sandbox pods bootstrap with `exec python3`
  and then `pip install` the runtime, so an image without `python3` exits 127 and one
  whose `python3` has no `pip` fails one step later; either way the task blocks until
  `--timeout`, so raising the timeout makes it worse. Where `k8s-sandbox` boots tasks
  from their images, `run` and `run-streams` apply the screen shipped as
  `src/agentsysperf/data/tb2_screen.json`: a named task it failed is refused (exit 2), and
  a default set or `-n`/`--full` slice drops it and says so (`docs/ENGINES.md` §4). Docker
  runs use Harbor's own container path and need no screen.
- **Record once, replay free.** `--record` captures the LLM turns; `--replay` serves
  them, skipping the cost and the run-to-run variance while still measuring hardware on
  this machine. `--replay` requires `--tasks`, naming what was recorded, and a task the
  fixture does not hold fails its trial rather than retrying. The replay proxy discards
  the recorded model latency unless `AGENTSYSPERF_REPLAY_INJECT_LATENCY=true`. Under
  `--record` an upstream error reaches the agent with the upstream's own status and body
  and is not recorded, so the next rule judges a record run as it does a live one. The
  fixture then has no reply for a turn whose calls were all refused, and `--replay` stores
  that trial as an execution error even where the record run scored it (the model's own
  limit, after a command). The proxy logs each call to `replay_proxy.log` in the run's
  artifact directory (`--output`, by default `$TMPDIR/agentsysperf_scratch/<run_id>`).
- **A task the model endpoint failed is an error, not a 0.** Before the agent has run a
  command: three turns in a row with no usable reply, failed model calls and empty replies
  counted together (`AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS`), two empty replies in a row,
  or no usable reply on any turn. After it has: three failed calls whose cause is the
  endpoint (HTTP 5xx, 429 or 408, a timeout, a refused or reset connection, a failed DNS
  lookup, or a failure that names no cause) with no usable reply between them; an empty
  reply neither counts nor starts the count again. Any of these, or an environment that
  never came up, stores the task with status `error`: not scored, and out of the pass rate
  and the throughput. `run` then prints the count in red and exits 1; a task the agent ran and
  failed is scored and exits 0. After a command, a failed call that is the model's own
  limit (another HTTP 4xx: a bad request, the context window, content policy; a
  context-window or content-policy error is one whatever its status) leaves the task
  scored, and so do two empty replies in a row, which end the agent's loop with
  `runs.metadata.stopped_early_tasks` saying why. A model client that cannot import a
  module it needs, or an endpoint that answers 401, 403 or 404, stops the run at its first
  task.

```bash
agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --record /tmp/tb2.jsonl
agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --replay /tmp/tb2.jsonl
```

**`run-streams` (task-sized Terminal-Bench streams)** runs N tasks concurrently, each in
a worker sized from its task metadata, with fail-closed admission gates, and stores each
task run as a run of its own (rung N of a ladder as `<run-id>_n<N>_s<slot>_<task>`;
`docs/STREAMS.md` §3 reads a rung back). Replay a fixture you recorded against
the default 19-task selection with 48 unpinned worker slots:

```bash
agentsysperf run-streams --slots 48 --replay /path/to/your/fixture.jsonl
agentsysperf run-streams --rungs 1,8,16 --replay /path/to/your/fixture.jsonl   # a ladder
```

Each task run's replay proxy logs to `replay_proxy.log` in a directory named after the
task run's id: `<output>/<task-run-id>/` with `--output`, else
`$TMPDIR/agentsysperf_scratch/<task-run-id>/`.

[`examples/terminal_bench_task_sized_replay/README.md`](examples/terminal_bench_task_sized_replay/README.md)
is the worked example; `docs/STREAMS.md` explains the ladder, its gates and how to read
one. The repository ships only a format placeholder under `fixtures/` (every lookup
misses); `fixtures/README.md` says how to record your own.

## Quickstart C: a cluster, with the Agent Toolkit

On a cluster built with the [Intel Agent Toolkit](https://github.com/intel/agent-toolkit)
(installed by [Toolkit Manager](https://github.com/intel/toolkit-manager) v1.2.0 or later),
the classic agentic stack, or any cluster that runs the agent-sandbox operator (v0.5.0 or
later), publish the cluster's facts once as the `asp-cluster-env` contract: a ConfigMap, two
Secrets and the driver's RBAC, made by hand from this checkout
([`docs/TOOLKIT_ONBOARDING.md`](docs/TOOLKIT_ONBOARDING.md) §2). The driver
chart reads it, so a run then needs no cluster-specific value beyond where your recorded
fixture is:

```bash
helm install smoke deploy/chart -n agent-sandbox-system -f deploy/chart/presets/smoke.yaml
helm install rs1   deploy/chart -n agent-sandbox-system -f deploy/chart/presets/streams-replay.yaml \
  --set persistence.mode=hostPath --set nodeName=<node> --set persistence.hostPath.results=<store-dir> \
  --set persistence.hostPath.harborCache=<cache-dir> --set streams.replay=/work/results/fixture.jsonl
helm install tb1   deploy/chart -n agent-sandbox-system -f deploy/chart/presets/tb2-gateway.yaml
kubectl -n agent-sandbox-system logs -f job/smoke-agentsysperf-driver-1
```

In that order: `smoke` proves image, contract and store; `rs1` proves the sandbox path
with no model, replaying a fixture you copied into `<store-dir>` on `<node>` (the pod sees
it under `/work/results`); `tb1` adds the gateway and a scored verifier. Results appear
in the shared store, which `agentsysperf db` and `report` read, and on the dashboard if
you install its chart (`deploy/dashboard/`). The dashboard is a reference implementation
only, as the note under Quickstart A says: a sample UI with no authentication of its own,
not part of the supported product. Its chart refuses to render an Ingress without a
login, and runs the pod as a non-root user. The full guide is
[`docs/TOOLKIT_ONBOARDING.md`](docs/TOOLKIT_ONBOARDING.md); which toolkit releases this
release has been run on is [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md).

**Without a contract:** pass the same keys as `toolkit.clusterEnvValues`, or plain
values; `docs/KUBERNETES.md` covers the chart, placement, stores and the host-CLI path
against a cluster.

## Concepts

- **Run** — one `agentsysperf run`, or one task run of `run-streams`: a benchmark, an agent, an
  engine, a measurement profile, stored with its environment fingerprint and provenance.
- **Task** and **phase** — a benchmark task's spans are tagged `admit` (provisioning),
  `retrieve`, `reason` (LLM calls), `act` (tool calls) and `commit` (verification);
  Terminal-Bench agents have no `retrieve` span, so four phases sum to 100%.
- **Measurement layer** — a plugin that emits records for spans; each has a `layer` tag
  analyzers select on (`docs/measurement_layers.md`).
- **Measurement profile** — a named set of layers recorded with the run
  (`agentsysperf measurements profiles`): `baseline`, `minimal`, `density`, `cluster`,
  `intel-deep`, `power`, `serving`, plus your own in `agentsysperf.toml`.
- **Analyzer** — a pure function from records to verdicts with evidence and confidence
  (`docs/ANALYZER_GUIDE.md`).
- **Execution engine** — where a task's commands run: `docker`, `k8s-sandbox`, `host`, or
  a plugin (`docs/ENGINES.md`).
- **Agent invoker** — which agent drives a run (`litellm`, `terminus-2`, `noop`), recorded
  with where its loop executes.
- **Result store** — SQLite by default, PostgreSQL by DSN (`docs/STORAGE_LAYER.md`).
- **Sweep, ladder, rung** — a concurrency series: `sweep run` drives Harbor at rising
  density; `run-streams --rungs` drives task-sized slots, and rung N's task runs are stored
  as `<run-id>_n<N>_s<slot>_<task>[_r<k>]`.

## Command line

| Command | Purpose |
|---|---|
| `agentsysperf run` | run a benchmark (`terminal-bench`, `swe-bench`, `synthetic_cpu`, or any installed adapter by name, with `-A KEY=VALUE` for its arguments) and persist it |
| `agentsysperf run-streams` | task-sized Terminal-Bench streams, one rung or a `--rungs` ladder |
| `agentsysperf sweep run` / `sweep import` | a Harbor concurrency sweep for the scaling analyzer; import one taken by a shell runner |
| `agentsysperf db ls` / `db show` / `db rm` | inspect and manage the store |
| `agentsysperf report` | a Markdown report for a run; other formats, such as PowerPoint, come from report plugins |
| `agentsysperf analyze` | re-run the analyzers over a results directory |
| `agentsysperf analytics` / `export` | DuckDB cross-run summary; Parquet export |
| `agentsysperf preflight` | host readiness, with `--fix` |
| `agentsysperf list` and the `benchmarks`, `measurements`, `analyzers`, `profiles`, `telemetry`, `agents` groups | what is installed; `measurements profiles`; `agents preflight` |

`docs/CLI.md` is the generated reference for every command and flag.

## Configuration

Everything site-specific is an environment variable or a file, never a code edit:
`AGENTSYSPERF_HOME` (the store directory), `AGENTSYSPERF_STORE_DSN` (a `postgresql://` or
`sqlite://` store), `AGENTSYSPERF_ENGINE`, the measurement-profile file
(`./agentsysperf.toml` or `AGENTSYSPERF_PROFILES`), and `config/cluster.yaml` for where a
cluster's router, gateway and measured nodes are. `docs/CONFIGURATION.md` describes every
`AGENTSYSPERF_*` variable the code reads.

## Execution engines and plugins

An engine names where a task's commands run and, for `run-streams`, the admission and
cleanup gates for them: `docker` (default), `k8s-sandbox` (agent-sandbox pods through the
router), `host` (this machine, for benchmarks whose tasks declare no container). Select
one with `--engine`/`-e` or `AGENTSYSPERF_ENGINE`; `agentsysperf list` shows what is
installed. `docs/ENGINES.md` has the model, the selection rules and a worked plugin;
[its §3](docs/ENGINES.md#3-selecting-an-engine) tables the three ways to run: Docker on
one host, Kubernetes with the Helm chart, and Kubernetes on a toolkit cluster.

Plugins are plain Python classes registered on entry-point groups in their own
`pyproject.toml`; nine groups are defined (benchmarks, measurements, analyzers,
optimization profiles, hardware telemetry, agent invokers, result stores, report
generators, engines). A plugin that fails to import is logged and skipped, never raised.
`docs/PLUGIN_DEVELOPMENT.md` walks through each contract with snippets the test suite
executes.

`agentsysperf run -b NAME` finds `NAME` through the same entry points, so an installed
adapter runs through the same loop, store and analyzers as the built-in ones.

### Vendor plugins

What depends on one vendor's silicon or tools is outside the core, in `plugins/<vendor>`,
as a normal package that registers on the same entry points:

| Plugin | Registers |
|---|---|
| `pip install -e plugins/intel` | the `perfspect` layer; the `amx_only`, `amx_onednn`, `amx_numa_hugepages`, `full_xeon` and `openvino_xeon` profiles; the `xeon_pptx` report |
| `pip install -e plugins/amd`, `plugins/arm` | nothing yet: the vendor gate only, until a component is validated on that silicon |

On another vendor's CPU a vendor component reports itself unavailable instead of producing
numbers.

### Tuning profiles

`agentsysperf run --profile NAME` is how a run gets an `optimization_profile`. Before any
task it checks the profile's ISA and host settings (governor, THP, NUMA balancing,
hugepages, boost, SMT; read, never changed) and that its engagement counters can be read;
during the run it samples them. A failed check stops the run, or stores it `invalid` (exit
2). `base` and `tuned_host` are the vendor-neutral pair. Without `--profile`, the run is
stored as `tuning_control.mode=uncontrolled` with a snapshot of the host's settings. It is
separate from `--measurement-profile`, which chooses what is measured.

## Checked replay

Record mode stores a fingerprint of the command output the agent saw before each turn.
Replay compares this host's output with it (times, ids and progress bars are masked). A
command that failed, or had not finished, diverges: the task is aborted (`--on-divergence
abort`, the default) or the run continues (`flag`), and either way it is stored `invalid`.
For a Harbor sweep with Terminus-2, `sweep run --command-wait completion` waits for each
command to finish instead of for the recorded time.
[`docs/benchmark/methodology.md`](docs/benchmark/methodology.md) has the details.

## Comparability and the idle machine

This suite is meant to be run on other silicon, so it matters which numbers survive a
cross-vendor comparison. The distinction is about the metric, not the collection:

| Metric | Cross-vendor? | Why |
|---|---|---|
| Wall time, throughput, task pass rate | **Yes** | definition-independent |
| cgroup `usage_usec` (CPU-seconds), CFS throttling | **Yes** | Linux CFS accounting; identical semantics on any kernel |
| IPC | with care | compare only at matched SMT and governor |
| `cache_miss_pct`, `branch_miss_pct` | **No** | generic perf events map to different hardware events, even different cache levels, per vendor |
| TMA (frontend/backend/retiring) | **No** | an Intel pipeline model; another vendor's breakdown is a different model |
| Package power (`power`) | **No** as measured | RAPL/MSR, node-scoped; records carry `concurrent_spans` so it is never read as per-task |

Two rules follow, and both are enforced rather than documented only. **Use
`--measurement-profile baseline`** for anything you intend to compare: it selects only
vendor-portable layers and requires a replay LLM, because live-LLM run-to-run variance
(about ±15%) exceeds the hardware effect being measured; `--allow-profile-mismatch`
overrides it and stores the run as not comparable. **Run on an idle machine.** Every run
records governor, turbo, SMT, kernel, microcode, mitigations and cpuset, but co-tenancy
is not portably observable: two identically configured same-SKU nodes measured 5.95%
apart in CPU-seconds per unit of work (against a 0.29% run-to-run CV) because one also
hosted other services, and the counters that would show it are vendor-specific uncore
counters. It cannot be corrected for afterwards; it has to be absent.

## Known limitations

- **The five Intel profiles cannot be verified yet.** They declare derived counters
  (`amx_active_cycle_ratio`, `hugepage_fault_ratio`, ...) that no shipped telemetry plugin
  advertises, so `agentsysperf run --profile amx_only` is refused before any task runs.
  `base` and `tuned_host` do not need them.
- **`openclaw` is importable but unregistered.** It cannot score, so `agentsysperf list`
  does not offer it.
- **Arm is detected, not validated.** The portable layers run on aarch64, but the shipped
  Terminal-Bench task images are x86_64, and no agentic run has been validated end to end
  on Arm.
- **Node labels use the `agentsysperf.intel.com/` domain**, because the toolkit's deploy
  selects on it. Renaming it needs the toolkit side to move in the same release.
- **No toolkit release publishes the contract**, Toolkit Manager v2.0.0 included, so
  Quickstart C's is made by hand (`docs/TOOLKIT_ONBOARDING.md` §2).
- **On Kubernetes one gateway key and one mesh identity serve every agent, task-pod egress
  is whatever policy selects the pods, and there is no tool gateway** (`docs/KUBERNETES.md`
  §11).
- **Off the Agent Toolkit, nothing limits who may connect to a task pod's runtime**
  (TCP 8888, which runs commands in the pod): the driver chart ships no ingress
  NetworkPolicy for the task pods, so any pod on the cluster network can reach it.
  Still open in 2.0.1; add your own (`docs/KUBERNETES.md` §11).
- **Isolation runtimes** (Kata, Firecracker) are not engines yet; RuntimeClass options for
  `k8s-sandbox` are on the engine roadmap (`docs/ENGINES.md` §8).
- **Hardware counters inside a pod** need the role observers (`deploy/cluster/`) or an
  ssh-reachable node; a plain driver pod has no PMU access and says so. Socket-level
  uncore counters are not collected by any shipped layer.

## Repository layout

```
src/agentsysperf/        the package (import name `agentsysperf`); tests sit beside the code
  cli.py, run_driver.py, protocols.py, engines/, agent_loops/, replay/, streams/, storage/
  benchmarks/            synthetic_cpu, terminal_bench, swe_bench, tau_bench, vllm_inference, environments/
  measurements/          l1_subspan, l1_system, cgroup_cpu, l3_perf, l3_cgroup, net, power, vllm_serving
  analyzers/             cpu_bound, cache, memory_leak, memory_bandwidth, breakdown, phase_profiler, network_latency, scaling, task_signature
  dashboard/, reporting/, exporters/, trace/, launch/, pmu/, platform/
plugins/                 intel/ (PerfSpect, AMX profiles, PowerPoint deck), amd/ and arm/ (scaffolds)
demo_app.py, live_dashboard.py, multinode_demo.py   Streamlit dashboards (ports 7860 / 7861 / 7870)
deploy/                  chart/ (the driver as a Helm chart, with presets/), dashboard/, cluster/ (node
                         topology: profile, apply.sh, observers), driver/ (image, RBAC, PVCs), observability/
docs/                    guides, methodology, ADRs, diagrams
examples/, scripts/, experiments/, harness/, monitoring/, fixtures/, config/
```

## Security

Report vulnerabilities as described in [`SECURITY.md`](SECURITY.md), which also lists what
a deployment has to secure itself: the dashboards are a reference implementation with no
login of their own, and the services a run starts speak plain HTTP without
authentication. The dashboard chart refuses to render an Ingress without a login and
runs as a non-root user; its experiment launchers are off by default and are refused
without a login (`deploy/dashboard/README.md`); proxy credentials are never copied into task pods; a store
DSN's password is masked wherever it is printed; the sandbox router token is read by each
worker from its own environment and never pickled or stored. `bandit -c pyproject.toml -r
src plugins scripts examples deploy -ll` is a release gate.

## License and contributing

Apache-2.0 ([`LICENSE`](LICENSE)); the optional `postgres` extra pulls in psycopg
(LGPL-3.0). Contributions take the Developer Certificate of Origin sign-off
(`git commit -s`); see [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Tests sit beside the code they cover:

```bash
pip install -e ".[dev,dashboard,analytics,sandbox,postgres,trace]"
pip install -e plugins/intel -e plugins/amd -e plugins/arm   # else the plugin tests skip
python -m pytest -q -m "not load_sensitive"      # the suite; -rs shows each skip's reason
python -m pytest -q scripts/                     # the scripts' own tests
```

`.github/workflows/ci.yml` runs the suite on Python 3.12 and 3.13, plus the ruff,
bandit, pip-audit, helm, CLI-docs and public-safety gates, on pushes to `main`,
`pre-rc/**` and `maint/**`, on pull requests and on demand. Where it runs is set by
two repository Actions variables, not in the file: `CI_RUNS_ON` (runner labels as
JSON, e.g. `["ubuntu-latest"]`) and `CI_PYTHON_IMAGE` (the image each job runs in,
without its tag, e.g. `python`). A copy of the repository that sets no `CI_RUNS_ON`
skips every job.

## Upgrading from 2.0.0

| Before | 2.0.1 |
|---|---|
| replay served a turn whatever the host's commands had printed | each turn's command output is compared with the recording; a difference aborts the task (`--on-divergence flag` continues) and the run is stored `invalid` |
| any fixture replayed | a fixture recorded by 2.0.0 or earlier is refused: record it again, or pass `--allow-unverified-fixture` and get an `invalid` run (chart: `streams.extraArgs`; ladder scripts: `REPLAY_ARGS`) |
| `perfspect`, the `amx_*` and `*_xeon` profiles and `--format pptx` in core | in `plugins/intel`: `pip install -e plugins/intel`. The driver image has it installed |
| a Terminal-Bench or SWE-bench task with no sandbox ran the model's commands on the host | refused (`HostExecutionRefused`) unless `AGENTSYSPERF_ALLOW_HOST_EXEC=1` |
| a task with no verdict could pass on the agent's word | unscored |
| `tau_bench` unregistered | registered; it reads tau2's own reward |

## Migrating from 1.0.0

2.0.0 succeeds both the public 1.0.0 (the single-host line) and the pre-release
multinode builds some clusters ran. The *From* column says which line each row applies to.

| From | Before | 2.0 |
|---|---|---|
| 1.0.0 | `from src.protocols import ...` | `from agentsysperf.protocols import ...`; the package is `src/agentsysperf` and there is no `src` shim |
| 1.0.0 | `l3_perf` and `perfspect` could both run and time-slice the PMU | one PMU owner per run, chosen by the measurement profile (`--measurement-profile intel-deep` selects PerfSpect and is recorded on the run); `AGENTSYSPERF_PMU_OWNER` is accepted as an alias |
| 1.0.0 | Harbor usage telemetry on | every `harbor run` the suite launches sets `HARBOR_TELEMETRY=0` unless you exported it |
| 1.0.0 | 6 registered benchmarks | 5: `openclaw` is unregistered because it cannot score |
| 1.0.0 | streamlit and plotly in core | the `dashboard` extra (and `dev`); torch and transformers stay in `inference` |
| both | `agentsysperf sweep run` | `--dry-run` cells are stored as synthetic; `--emon` is a plugin hook that errors clearly when the plugin is absent |
| 1.0.0 | `sweep run --attempts 1` by default, so no cell ran more agents at once than it had tasks | each cell's attempts are sized to its concurrency (`--waves`, 2 rounds of trials per slot by default); an `--attempts` that leaves a cell fewer trials than its concurrency is refused |
| 1.0.0 | `sweep run` passed Harbor `--force-build`, so every trial built its task image inside the measured cell | each task's prebuilt image, pulled before the first cell; `--force-build` is opt-in and builds each task once first |
| pre-release | `agentsysperf run` defaults `--max-turns 30 --timeout 420` | `--max-turns 200 --timeout 3600` (1.0.0's values); the toolkit presets pin their own |
| pre-release | `--replay` with `-n` | `--replay` requires `--tasks` naming the recorded tasks, as in 1.0.0 |
| pre-release | a fixture miss answered 503 and the client retried until its cap | a miss answers 400 and the trial fails at once (`fixture miss` in the log), as in 1.0.0 |
| pre-release | `run --environment docker\|sandbox`, `AGENTSYSPERF_STREAM_BACKEND` | `--engine docker\|k8s-sandbox\|host` and `AGENTSYSPERF_ENGINE`; the old spellings are still accepted |
| pre-release | `agentsysperf density ...`, `agentsysperf fleet ...`, the `agentsysperf-density` script | removed; the task-sized `run-streams` ladder on the `k8s-sandbox` engine is the concurrency path |
| pre-release | EMON measurement, analyzer and profile in core; torch in core | EMON out of core (a separate plugin re-declares the `emon` entry points when installed); torch in the `inference` extra |
