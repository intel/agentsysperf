# scripts/

Operational scripts. They are **not** part of the installed package: run them from a
checkout with the virtualenv active (`.venv/bin/python scripts/<name>.py` or
`python scripts/<name>.py`). Every Python script prints its usage with `--help`; every
shell script documents its variables in its header comment.

## Host and store

| Script | Purpose |
|--------|---------|
| `migrate_to_unified_store.py` | Consolidate scattered per-directory result databases and `measurement_records.json` files into the canonical store. Dry-run unless `--apply`; never modifies the originals |
| `verify_backfill_parity.py` | The parity gate after a migration: the store holds at least what the legacy sources held, counted per run |
| `test_migrate.py` | The migration script's own tests (`python -m pytest scripts/`) |
| `push_to_prometheus.py` | Push a run's measurements to a Prometheus Pushgateway and emit the Grafana dashboard JSON (`monitoring/README.md`) |
| `persist_sweep_verdict.py` | Run `ScalingAnalyzer` over an imported sweep and persist its verdict, which `agentsysperf sweep import` does not do |
| `list_tb2_tasks.py` | List the Terminal-Bench 2 tasks from the Harbor registry with their metadata |
| `run_tb2_dashboard_demo.py` | A named-task Terminal-Bench run under a per-task wall-clock cap, with L1 + L3, stored and pushed for the Grafana dashboard |
| `check_dashboard_pages.py` | Render every dashboard page headless and fail on any exception or any chart that draws a flat zero where data is absent |
| `gen_cli_docs.py` | Regenerate `docs/CLI.md` from the Typer app; `--check` is a CI gate |

## Kubernetes

| Script | Purpose |
|--------|---------|
| `screen_task_images.sh <node> <task...>` | Screen Terminal-Bench task images for `python3` **and** `pip` by running one probe pod per task on that node (in `$SCREEN_NAMESPACE`, default `default`; pod names are unique per invocation, so concurrent screens do not collide). Prints `OK`, `NOPY`, `NOPIP` or `FAIL(<phase>)`; only `OK` is runnable in image mode |
| `smoke_sandbox_exec.py` | Claim a warm-pool pod, exec through the sandbox router, report per-call latency, release. Proves the sandbox path before a benchmark |
| `run_swe_bench_oracle_control.py` | The SWE-bench control run on the Kubernetes sandbox engine: each instance's own solution through the real adapter, pod and verifier must score 1.0, or the harness is at fault |
| `capture_node_tma.py` | Capture PerfSpect TMA metrics on several nodes at once, labelled so the dashboard's Hardware Health panel can read them |
| `asp_launch.sh` | The dashboard launcher's wrapper: runs one preset, holds the launch lock, writes the run's terminal state whether or not the dashboard survives |
| `nerdctl_shim/docker` | A `docker` command implemented over `nerdctl`, so `run-streams` and Harbor's compose backend work on a containerd-only node |

## Multi-node sweeps (host-driven)

| Script | Purpose |
|--------|---------|
| `multinode_node_sweep.py` | The node half: register this node in a sweep group with full provenance, run its density ladder, write per-cell rollups (`--dry-run` is safe anywhere) |
| `multinode_aggregate.py` | The coordinator half: read the group's per-node sweeps, run `ScalingAnalyzer` per node with its own CPU count, print the comparison |

## `run-streams/`

The concurrency-ladder scripts: `ladder.sh` (the gated ladder), `build_task_set.sh`,
`oracle_control.sh`, `backend_ladder.sh` (Docker versus Kubernetes on one node),
`multinode_lockstep.sh` and `multinode_interleaved.sh`, `bootstrap_node.sh`, and the
readers `summarize.py`, `compare_backends.py`, `time_split.py`, `aggregate_multinode.py`,
`merge_stores.py` and `push_ladder_aggregates.py`. [`run-streams/README.md`](run-streams/README.md)
lists them with their variables; `docs/STREAMS.md` explains the ladder they drive.

## Release

| Script | Purpose |
|--------|---------|
| `release/leak_check.py` | Public-safety scan over the tracked tree and a commit range: private addresses, home paths, internal hostnames and organisations, confidentiality markers, secret-shaped strings, attribution trailers. A CI gate |
| `release/doc_refcheck.py` | Every repository path a shipped Markdown document names (links, inline code, fenced blocks) exists. A CI gate; `src/agentsysperf/test_cli_docs.py` checks the documented commands and flags |
| `release/add_spdx_headers.py` | Adds the copyright and SPDX header to every tracked code and config file that lacks it; `--check` lists them instead. A CI gate; `src/agentsysperf/test_spdx_headers.py` holds the tree to it |
