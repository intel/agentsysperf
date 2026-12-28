# Command-line reference

Generated from the Typer app by `scripts/gen_cli_docs.py`; do not edit by hand
(`python scripts/gen_cli_docs.py --check` is a CI gate). `agentsysperf <command> --help`
prints the same text with the full option descriptions.

Every command exits 0 on success, 1 when a run failed, 2 on a refused configuration
(before any work starts), 75 when another experiment holds the cluster lease, and 143
after SIGTERM.

## Commands

| Command | Purpose |
|---|---|
| `agentsysperf agents` (group) | Agent invokers (which agent drives a run) |
| `agentsysperf agents list` | List discoverable AgentInvoker plugins and where each one's loop runs. |
| `agentsysperf agents preflight` | Check whether an environment can host an agent — before running anything. |
| `agentsysperf analytics` | Cross-run analytical summary via DuckDB (optional 'analytics' extra). |
| `agentsysperf analyze` | Analyze measurement records and produce insights. |
| `agentsysperf analyzers` (group) | Analyzer plugins |
| `agentsysperf analyzers list` | List discoverable Analyzer plugins. |
| `agentsysperf benchmarks` (group) | Benchmark adapter plugins |
| `agentsysperf benchmarks list` | List discoverable BenchmarkAdapter plugins. |
| `agentsysperf db` (group) | Inspect/manage the results store (runs, benchmarks) |
| `agentsysperf db ls` | List runs in the canonical store, newest first. |
| `agentsysperf db rm` | Delete a run and cascade its tasks/measurements/spans/verdicts. |
| `agentsysperf db show` | Show one run's metadata, tasks, and measurement-layer coverage. |
| `agentsysperf export` | Export a store table to Parquet (publishable / cold-tier bundle). |
| `agentsysperf list` | List every discoverable plugin (benchmarks, measurements, profiles, telemetry, analyzers, engines). |
| `agentsysperf measurements` (group) | Measurement plugins (L1, L3 perf, ...) |
| `agentsysperf measurements list` | List discoverable Measurement plugins. |
| `agentsysperf measurements profiles` | List named measurement profiles: which layers a run collects. |
| `agentsysperf preflight` | Check whether this host is configured for accurate measurement. |
| `agentsysperf profiles` (group) | Optimization-profile plugins |
| `agentsysperf profiles list` | List discoverable OptimizationProfile plugins. |
| `agentsysperf report` | Generate a report for a run from the canonical store. |
| `agentsysperf run` | Run a benchmark and persist it to the canonical store. |
| `agentsysperf run-streams` | Run Terminal-Bench on runc workers sized from each task's metadata. |
| `agentsysperf sweep` (group) | Concurrency-scaling sweeps |
| `agentsysperf sweep import` | Import a shell-runner sweep into the store so the dashboard can read it. |
| `agentsysperf sweep run` | Run a concurrency-scaling sweep and persist it for the dashboard. |
| `agentsysperf telemetry` (group) | Hardware-telemetry plugins |
| `agentsysperf telemetry list` | List discoverable HardwareTelemetry plugins and the events they advertise. |

## `agentsysperf agents`

Agent invokers (which agent drives a run)

Subcommands: `agentsysperf agents list`, `agentsysperf agents preflight`

## `agentsysperf agents list`

List discoverable AgentInvoker plugins and where each one's loop runs.

## `agentsysperf agents preflight`

Check whether an environment can host an agent — before running anything.

This is the acceptance test for an image or SandboxTemplate change. Without it
the first missing prerequisite surfaces from deep inside the agent's own code,
naming the symptom and revealing one gap per attempt; this names them all at
once.

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--agent` | str | terminus-2 | Agent invoker name |
| `--pool` | str |  | SandboxWarmPool to claim a pod from (sandbox backend) |
| `--model` | str | preflight-only | Model name; no LLM call is made |
| `--verbose`, `-v` | flag |  |  |

## `agentsysperf analytics`

Cross-run analytical summary via DuckDB (optional 'analytics' extra).

DuckDB reads the canonical store directly (zero copy) for wide aggregation.
Falls over to a clear install hint if the extra isn't installed.

Example:
    agentsysperf analytics

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--benchmark` | str |  | Filter to one benchmark_id |

## `agentsysperf analyze`

Analyze measurement records and produce insights.

Loads MeasurementRecords from the specified results directory,
runs all discovered Analyzer plugins, and displays the insights.

Example:
    agentsysperf analyze /tmp/agentsysperf_scratch/synthetic_l1_l3/

| Argument | Type | Purpose |
|---|---|---|
| `results_dir` | path | Directory containing measurement records (output_dir from a run) |

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--format` | str | tree | Output format: 'tree' or 'json' |

## `agentsysperf analyzers`

Analyzer plugins

Subcommands: `agentsysperf analyzers list`

## `agentsysperf analyzers list`

List discoverable Analyzer plugins.

## `agentsysperf benchmarks`

Benchmark adapter plugins

Subcommands: `agentsysperf benchmarks list`

## `agentsysperf benchmarks list`

List discoverable BenchmarkAdapter plugins.

## `agentsysperf db`

Inspect/manage the results store (runs, benchmarks)

Subcommands: `agentsysperf db ls`, `agentsysperf db rm`, `agentsysperf db show`

## `agentsysperf db ls`

List runs in the canonical store, newest first.

``passed`` is over the scored tasks; ``errors`` counts the tasks that ended in an
execution error (status error), which are not scored.

Example:
    agentsysperf db ls
    agentsysperf db ls --benchmark terminal-bench

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--benchmark` | str |  | Filter to one benchmark_id |
| `--limit` | int | 50 | Max runs to show (newest first) |

## `agentsysperf db rm`

Delete a run and cascade its tasks/measurements/spans/verdicts.

Destructive. Prompts unless --yes. Example:
    agentsysperf db rm bad_run --yes

| Argument | Type | Purpose |
|---|---|---|
| `run_id` | str | Run id to delete |

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--yes`, `-y` | flag |  | Skip confirmation |

## `agentsysperf db show`

Show one run's metadata, tasks, and measurement-layer coverage.

Example:
    agentsysperf db show dashboard_demo

| Argument | Type | Purpose |
|---|---|---|
| `run_id` | str | Run id to inspect |

## `agentsysperf export`

Export a store table to Parquet (publishable / cold-tier bundle).

Requires the optional 'analytics' extra (DuckDB). Example:
    agentsysperf export /tmp/measurements.parquet

| Argument | Type | Purpose |
|---|---|---|
| `out` | path | Output .parquet path |

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--table` | str | measurements | Store table to export |

## `agentsysperf list`

List every discoverable plugin (benchmarks, measurements, profiles, telemetry, analyzers, engines).

Shortcut for the five per-group subcommands. Useful for quick
"what's installed?" checks; drill into a single group with
``agentsysperf benchmarks list``, ``agentsysperf measurements list``,
etc.

## `agentsysperf measurements`

Measurement plugins (L1, L3 perf, ...)

Subcommands: `agentsysperf measurements list`, `agentsysperf measurements profiles`

## `agentsysperf measurements list`

List discoverable Measurement plugins.

## `agentsysperf measurements profiles`

List named measurement profiles: which layers a run collects.

A profile is recorded into every run it configures, because a cross-machine
comparison is only checkable if a reader can confirm the measurement
configuration held constant.

## `agentsysperf preflight`

Check whether this host is configured for accurate measurement.

Check-only by default: it reports what is misconfigured and prints the
command that would fix it, without changing anything. Settings like the
CPU governor and kernel.perf_event_paranoid materially change measured
numbers, so this is worth running before any benchmark you intend to cite.

Examples:
    agentsysperf preflight
    agentsysperf preflight --fix

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--fix` | flag |  | Apply the suggested fixes (prompts for confirmation; needs sudo). |
| `--yes`, `-y` | flag |  | With --fix, skip the confirmation prompt. |
| `--require-perfspect` | flag |  | Treat a missing PerfSpect as a failure. |
| `--json` | flag |  | Emit the report as JSON: stdout holds that one document, and hints go to stderr. Not with --fix. |

## `agentsysperf profiles`

Optimization-profile plugins

Subcommands: `agentsysperf profiles list`

## `agentsysperf profiles list`

List discoverable OptimizationProfile plugins.

The "Applicable" column reflects this host's ISA: a profile requiring AMX
cannot produce a meaningful measurement on a machine without it, so it is
reported as unsupported rather than silently measuring the fallback path.

## `agentsysperf report`

Generate a report for a run from the canonical store.

Examples:
    agentsysperf report dashboard_demo --format md
    agentsysperf report dashboard_demo --format pptx --out /tmp/report.pptx   # needs a pptx plugin

| Argument | Type | Purpose |
|---|---|---|
| `run_id` | str | Run id to report on |

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--format` | str | md | Report format: md (core) or any format an installed report-generator plugin provides (e.g. pptx via plugins/intel) |
| `--out` | path |  | Output path (default: <run_id>.<ext>) |
| `--generator` | str |  | Report-generator plugin to use when several provide --format (`agentsysperf list` shows them) |

## `agentsysperf run`

Run a benchmark and persist it to the canonical store.

The result is immediately visible to `agentsysperf db ls`, the dashboards
(via the data-access layer), and `agentsysperf report`.

Replay journal (the cache): --record once to capture LLM turns, then
--replay to re-run free — skips the costly/nondeterministic LLM calls while
still measuring hardware on THIS machine. --replay requires --tasks: the
fixture holds a fixed recorded set, and -n/--full would slice the dataset.

Examples:
    agentsysperf run --benchmark synthetic_cpu --num-tasks 3
    agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --record /tmp/tb2.jsonl   # live, needs OPENAI_API_KEY
    agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --replay /tmp/tb2.jsonl   # free
    agentsysperf run -b swe-bench -n 2        # Harbor swebench-verified, scored

Tasks that cannot be measured honestly (GPU, Windows, multi-step, separate
verifier, MCP-driven) are refused at load and counted in run provenance
rather than run and scored as zeros.

Exits 1 when any task ended in an execution error (stored with status
error: it never started, or its agent could not reach the model); such a
task is not scored and is left out of the throughput. A task the agent ran
and failed is a scored result and leaves the exit code 0.

On k8s-sandbox with --sandbox-provision auto (the default) or image, a task
boots from its own image, which needs python3 and pip, so the shipped image
screen (data/tb2_screen.json) applies: a --tasks entry it failed is refused
with exit 2 before any Sandbox, and a -n/--full slice drops the tasks it
failed and says which, so the run can hold fewer than -n.

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--benchmark`, `-b` | str | terminal-bench | Benchmark: terminal-bench \| swe-bench \| synthetic_cpu, or any installed adapter (`agentsysperf benchmarks list`) |
| `--allow-profile-mismatch` | flag |  | Run even if the measurement profile's requirements are unmet (e.g. a live LLM under a profile that requires replay). The run is stored as measurement_profile_satisfied=False and is NOT comparable. |
| `--measurement-profile` | str |  | Which measurement layers to collect (see `agentsysperf measurements profiles`). Omitted = every discovered layer. Use 'baseline' for cross-vendor comparisons. NOT --profile, which names the host tuning the run is taken under. |
| `--model` | str | gpt-4o-mini | LiteLLM model (terminal-bench) |
| `--num-tasks`, `-n` | int |  | Run the first N tasks |
| `--full` | flag |  | Run all tasks in the dataset |
| `--tasks` | str |  | Comma-separated explicit task names |
| `--dataset` | str |  | Harbor dataset: org/name (package registry) or a flat name (legacy registry). Default: the benchmark's own dataset |
| `--ref` | str |  | Dataset version, tag, or sha256: digest (default: the registry's latest) |
| `--max-turns` | int | 200 | Max agent turns per task |
| `--timeout` | int | 3600 | Per-task wall-clock cap (seconds) |
| `--run-id` | str |  | Run id (default: benchmark+timestamp) |
| `--output` | path |  | Artifact dir |
| `--record` | path |  | Record LLM turns to this fixture |
| `--replay` | path |  | Replay LLM turns from this fixture (no live LLM, no $) |
| `--upstream` | str |  | Real LLM base URL for --record (default: $OPENAI_BASE_URL, else $OPENAI_API_BASE) |
| `--llm-base-url` | str |  | LLM base URL for the live run — e.g. a genai-gateway endpoint. Overrides $OPENAI_BASE_URL/$OPENAI_API_BASE; unset uses those. |
| `--llm-api-key` | str |  | LLM API key for the live run. Overrides $OPENAI_API_KEY; unset uses it. Terminus-2 reads the key from the environment only. |
| `--engine`, `-e` | str |  | Where tasks run: docker (default) \| k8s-sandbox (Kubernetes agent-sandbox via the router; also accepted: sandbox) \| host (this machine, no container; container tasks are refused) \| an installed plugin. Env fallback: $AGENTSYSPERF_ENGINE. Installed engines: `agentsysperf list`. |
| `--environment` | str |  | Pre-2.0 name of --engine |
| `--sandbox-router` | str |  | Sandbox router URL (default: $SANDBOX_ROUTER_URL or auto-detect) |
| `--sandbox-provision` | str |  | Sandbox pod source: auto (default) \| image (task's own image, scorable) \| pool (generic warm pod) |
| `--sandbox-node` | str |  | Pin sandbox pods to this node (placement must be deterministic to compare runs) |
| `--agent` | str |  | Agent invoker (see `agentsysperf agents list`). Default: litellm, or noop for synthetic |
| `--adapter-arg`, `-A` | str |  | KEY=VALUE passed to the benchmark adapter's constructor (repeatable; VALUE parsed as JSON when it parses, else a string), e.g. -A subset=verified -A split=test |
| `--on-divergence` | str | abort | --replay: abort (fail a task whose command output differs from the recording) \| flag (keep going; the run is stored as invalid) |
| `--allow-unverified-fixture` | flag |  | --replay a legacy fixture with no observation fingerprints (the run is stored as invalid/unverified) |
| `--profile` | str |  | Optimization profile to run under (`agentsysperf profiles list`). Its host preconditions are checked before the run and its engagement counters verified; a profile that cannot be verified aborts the run. Omitted: the run is recorded as 'uncontrolled'. |
| `--verbose`, `-v` | flag |  | Show INFO logs, including why a probe or analyzer skipped |

## `agentsysperf run-streams`

Run Terminal-Bench on runc workers sized from each task's metadata.

The scheduler resolves all selected tasks before launch, pre-pulls their
images, and routes every task only to a matching-size slot. Scheduling is
unpinned by default; ``--pin-cores`` restores NUMA-local CPU sets.

On k8s-sandbox with --sandbox-provision image (without the flag,
AGENTSYSPERF_STREAM_PROVISION=image) the shipped image screen
(data/tb2_screen.json) applies: the default set drops the tasks it
failed and says which, and a --tasks entry it failed is refused with exit 2
before any rung.

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--tasks` | str |  | Comma-separated Terminal-Bench task names (default: clean_tasks_23.txt). Under image provisioning on k8s-sandbox, the default set drops the tasks the shipped image screen did not pass, and a named one is refused |
| `--slots` | int range |  | Exact number of unpinned task-sized worker slots |
| `--rungs` | str |  | Comma-separated slot counts run one after another as a ladder, e.g. 1,8,16. Instead of --slots. Rung N stores each task run as <run-id>_n<N>_s<slot>_<task>[_r<k>]; no row is named after the rung. |
| `--total-cores` | int range |  | Compatibility alias for --slots when unpinned; required CPU budget when --pin-cores is selected |
| `--pin-cores` | flag |  | Opt into NUMA-local CPU sets and the pinned total-core planner |
| `--max-slots` | int range | 4096 | Maximum allowed worker slots |
| `--stream-multiple` | float range | 2.0 | Target task waves per planned worker slot |
| `--model` | str | openai/agentsysperf-proxy | LiteLLM model |
| `--replay` | path |  | Replay fixture. Without it, calls use the live model without recording. |
| `--on-divergence` | str | abort | --replay: abort (fail a task whose command output differs from the recording) \| flag (keep going; its run is stored as invalid) |
| `--allow-unverified-fixture` | flag |  | --replay a legacy fixture with no observation fingerprints (every task run is stored as invalid/unverified) |
| `--timeout` | int range | 3600 | Per-task wall-clock cap in seconds |
| `--max-turns` | int range | 1000000 | Maximum agent turns per task |
| `--launch-stagger` | float range | 0.0 | Seconds to wait between worker starts |
| `--run-id` | str |  | Base run id (default: task-sized stream plus timestamp) |
| `--output` | path |  | Artifact directory |
| `--dataset` | str | terminal-bench/terminal-bench-2 | Harbor dataset identifier |
| `--ref` | str | 1 | Harbor dataset revision. Pinned, where run takes the registry's latest, so every rung and repeat of a ladder runs one dataset revision; stored on every task run as dataset_ref, and what it resolved to as dataset_resolved_ref |
| `--engine`, `-e` | str |  | Where tasks run: docker (default) \| k8s-sandbox (Kubernetes agent-sandbox via the router; also accepted: sandbox; also needs --sandbox-provision image\|pool) \| an installed plugin that supports run-streams. Env fallback: $AGENTSYSPERF_ENGINE. Installed engines: `agentsysperf list`. |
| `--sandbox-provision` | str |  | Sandbox pod source, required on k8s-sandbox: image (task's own image, scorable) \| pool (generic warm pod: admission and provisioning only, Terminal-Bench cannot execute there). Env fallback: $AGENTSYSPERF_STREAM_PROVISION |
| `--verbose`, `-v` | flag |  | Show INFO logs, including worker scheduling and cleanup details |

## `agentsysperf sweep`

Concurrency-scaling sweeps

Subcommands: `agentsysperf sweep import`, `agentsysperf sweep run`

## `agentsysperf sweep import`

Import a shell-runner sweep into the store so the dashboard can read it.

`harness/scripts/run_density_test_cwf.sh` writes one `point.json` per density
cell; the dashboard reads the `sweeps`/`sweep_points` tables. This bridges
them, preserving the agent name, the cpuset, and the density basis.

The density basis is the CPUSET size, not the machine's core count — a
16-core pinned run at 16 agents is density 1.0, not 0.056. `vcpu_basis_kind`
is recorded as `cpuset_cores` so the two definitions are never confused.

Example (the directory is the shell runner's *output*, produced by the run —
`harness/results/` ships no data and is not in the repository):
    OUTDIR=harness/results/density_cwf_16core harness/scripts/run_density_test_cwf.sh
    agentsysperf sweep import harness/results/density_cwf_16core

| Argument | Type | Purpose |
|---|---|---|
| `results_dir` | path | Dir holding n*_r*/point.json cells |

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--sweep-id` | str |  | Sweep id (default: derived from dir + timestamp) |
| `--benchmark` | str |  | Override the benchmark slug; default: read from provenance.txt |
| `--include-failed` | flag |  | Import cells whose cell_status != ok (their throughput denominator is wrong) |
| `--group-id` | str |  | Join this sweep to a multi-node experiment (sweep_groups). The node's hardware/config provenance is probed from the node itself; a sweep spanning two nodes, or an unreachable node, is refused. |
| `--group-label` | str |  | Human name for the group |
| `--scenario` | str |  | s1_density \| s2_oversubscription \| s3_pipeline |
| `--verbose`, `-v` | flag |  | Show INFO logs |

## `agentsysperf sweep run`

Run a concurrency-scaling sweep and persist it for the dashboard.

Finds the saturation knee — how many agents per vCPU the box sustains before
throughput floors — and classifies the bottleneck. Density normalizes the
x-axis, so a knee found here is comparable to one found on a smaller box.

A real sweep drives Harbor over containerized tasks at rising concurrency
and takes hours; `--dry-run` exercises the same pipeline in seconds with
modeled points that are explicitly labelled synthetic. Every `harbor run` it
launches has HARBOR_TELEMETRY=0 unless you exported the variable yourself.

A cell's concurrency is Harbor's -n, a ceiling: Harbor never runs more
agents at once than the cell has trials (attempts x tasks). With --attempts
unset, each cell gets enough attempts for --waves rounds of trials per
concurrency slot; the plan shows each cell's attempts and trials, and every
stored point records them.

Tasks run their prebuilt images, made local (pulled if missing) after the
confirmation and before the first cell, so no cell times an image build;
a task without one refuses the sweep. --force-build builds each trial's
image from its Dockerfile inside the cell instead, after building every
task once first. --dry-run prepares no images.

Replay is deterministic but strict: the fixture must be recorded with the
SAME agent you replay, and only tasks present in it will hit.

Examples:
    agentsysperf sweep run --dry-run
    agentsysperf sweep run --fixture path/to/fixture.jsonl -d 0.5 -d 1.0 -d 2.0

| Option | Type | Default | Purpose |
|---|---|---|---|
| `--density`, `-d` | float | 0.25, 0.5, 1.0, 1.5, 2.0, 3.0 | Density operating point(s); concurrency = round(density x basis). Repeatable. |
| `--replicates` | int | 1 | Repeats per density point |
| `--attempts` | int range | sized per cell | Harbor -k: passes through the task set in every cell. Unset, each cell gets max(1, ceil(waves x concurrency / tasks)); a number is used for every cell and is refused if a cell's concurrency exceeds tasks x attempts. |
| `--waves` | float | 2.0 | With --attempts unset: rounds of trials per concurrency slot in a cell (a finite number > 0). A cell never runs more agents at once than it has trials. |
| `--task` | str |  | Task id(s). Repeatable. Default: the 10 curated TB2 tasks (see DEFAULT_TB2_TASKS in src/agentsysperf/sweep/spec.py). |
| `--fixture` | path |  | Recorded replay fixture (required for --llm-mode replay) |
| `--dataset-path` | path |  | Load tasks from this local dir (one real directory per task) instead of the Harbor registry. Required on hosts without egress to raw.githubusercontent.com, and on hosts that reach it only through an HTTP proxy: harbor runs with NO_PROXY=* so its model calls reach the replay proxy |
| `--llm-mode` | str | replay | replay \| off \| record |
| `--command-wait` | str | fixed | Terminus-2 command wait: fixed (stock: sleep the model's duration) \| completion (wait for each shell command to finish; use for cross-CPU comparisons). Record and replay must match. |
| `--on-divergence` | str | abort | Replay: abort (fail a trial whose command output differs from the recording) \| flag (keep going, mark the cell invalid) |
| `--allow-unverified-fixture` | flag |  | Replay a legacy fixture with no observation fingerprints (cells are marked unverified/invalid) |
| `--basis` | str | physical_cores | Density basis: physical_cores \| logical_cpus |
| `--numa` | str | unpinned | NUMA policy: unpinned \| socket_pinned \| interleaved |
| `--agent-timeout-multiplier` | float | 2.0 | Scale each task's agent timeout |
| `--output-dir` | path | $TMPDIR/agentsysperf_sweep | Per-cell artifact dir (/tmp when TMPDIR is unset) |
| `--force-build` | flag |  | Build every trial's image from the task's Dockerfile inside the cell (Harbor --force-build) instead of running the task's prebuilt image. Each task is built once before the first cell, and a task that does not build refuses the sweep. Default: prebuilt images, pulled before the first cell when missing. |
| `--emon` | flag |  | Collect EMON EDP per cell. A plugin hook: it needs the separate, Intel-only agentsysperf-emon plugin and is refused when that is not installed. |
| `--dry-run` | flag |  | Produce SYNTHETIC modeled cells instead of running Harbor. Exercises the pipeline offline; the points are NOT measurements and are stored with data_source=synthetic so the dashboard badges them. |
| `--sweep-id` | str |  | Sweep id (default: sweep_<epoch>_<8 hex>) |
| `--yes`, `-y` | flag |  | Skip the confirmation prompt |
| `--verbose`, `-v` | flag |  | Show INFO logs |

## `agentsysperf telemetry`

Hardware-telemetry plugins

Subcommands: `agentsysperf telemetry list`

## `agentsysperf telemetry list`

List discoverable HardwareTelemetry plugins and the events they advertise.

A telemetry plugin is the counter source behind
``OptimizationProfilePlugin.verify_engaged()`` — point-in-time reads
checked against thresholds. Per-span counter *rows* come from a
Measurement instead (``agentsysperf measurements list``).

The "Advertised events" column is the load-bearing one: a profile can only
be engagement-verified for counters some installed plugin advertises. The
footer names the declared profile counters nothing advertises, so a failed
``verify_engaged`` is predictable from this command rather than a surprise
mid-run.
