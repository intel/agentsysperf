# examples/

End-to-end driver scripts demonstrating AgentSysPerf workflows. Each is standalone, runs
from a checkout (`pip install -e .`), and prints its usage with `--help`.

## Benchmarking

| Script | Purpose |
|--------|---------|
| `run_synthetic_l1_l3.py` | Synthetic CPU tasks with L1 + L3 perf-stat measurement |
| `run_synthetic_with_l3.py` | Synthetic CPU with per-PID L3 attribution |
| `run_tb2_simple.py` | Minimal Terminal-Bench run (requires Docker + an API key) |
| `run_tb2_with_storage.py` | Terminal-Bench with full store persistence and a report at the end |
| `run_terminal_bench_phase_a.py`, `_b.py`, `_c.py` | Phased Terminal-Bench smoke tests: A, synthetic tasks with the no-op agent (no Harbor, no LLM); B, a real LLM through the LiteLLM loop with oracle scoring and L1; C, real Harbor tasks in Docker with test oracles and L1 + L3 |
| `run_terminal_bench_tb2.py` | Full Terminal-Bench 2 driver with a curated task selection |

## Scaling & Sweeps

| Script | Purpose |
|--------|---------|
| `run_scaling_sweep_tb2.py` | Concurrency density sweep driven from Python (`--dry-run` for synthetic cells, `--fixture` for real); the CLI equivalent is `agentsysperf sweep run` |
| `run_six_phase_sweep.py` | Six-phase agent sweep with a local model (needs the `inference` extra) |
| `run_six_phase_smoke.py` | Quick smoke test for the six-phase agent |
| `plot_six_phase_sweep.py` | Plot results from a six-phase sweep |
| `terminal_bench_task_sized_replay/` | The `run-streams` worked example: README plus `sweep_total_cores.py`, which runs a ladder across slot counts (bring your own recorded fixture) |

## Phase Profiling

| Script | Purpose |
|--------|---------|
| `run_phase_profiler_tb2.py` | PhaseProfiler analysis of a Terminal-Bench run (`--dry-run` available) |
| `validate_phase_profiler.py` | Validate phase profiler output |

## Reporting & Storage

| Script | Purpose |
|--------|---------|
| `demo_sqlite_store.py` | Demonstrate the store API |
| `demo_pptx_report.py` | Generate a PowerPoint report (needs `plugins/intel`) |
| `demo_full_reporting_workflow.py` | Full end-to-end: run → analyze → report |
| `generate_report.py` | Report generation from an existing run |
| `generate_full_report.py` | Comprehensive report with all sections |

## Validation

| Script | Purpose |
|--------|---------|
| `run_profile_verify.py` | Optimization-profile engagement verification against the installed telemetry (expected to fail engagement today; see *Known limitations* in the README) |
| `validate_calibration.py` | Validate the analyzer threshold calibration (`src/agentsysperf/calibration/README.md`) |

## Data Files

| File | Purpose |
|------|---------|
| `tb2_workload_selection.txt` | Curated Terminal-Bench 2 task list and the rationale |
| `execution_heavy_tb2_tasks.txt` | Tasks that stress execution (the `act` phase) |

Deeper vendor-specific telemetry (EMON) is not part of the core and has no example here;
a separately installed plugin brings its own drivers.
