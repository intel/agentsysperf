# experiments/

Standalone scaling and contention experiments. These go beyond the CLI's
`agentsysperf sweep run` and `agentsysperf run-streams` by varying NUMA placement and
synthetic phase mixes, with no containers and no LLM: they measure how the host degrades
as more agent-shaped workers are packed onto it.

## experiments/scaling/

Synthetic phase-mix agent workers with NUMA pinning, measured with the suite's own
measurement layers.

```bash
# Quick smoke test (2 densities, ~20s)
python -m experiments.scaling.run_experiment --quick

# Medium study (8 densities, ~3 min)
python -m experiments.scaling.run_experiment --medium

# Full matrix (all densities x placements x mixes, ~30 min)
python -m experiments.scaling.run_experiment --full
```

### What it measures

Each "agent" is a synthetic worker that executes a configurable phase mix (compile,
io_heavy, balanced, mixed; the workloads reproduce the CPU signatures of real
Terminal-Bench tasks, derived from `harness/scripts/synthetic_tasks.py`) pinned to a CPU
set. The experiment:

1. Spawns N agents at each density level (1, 2, 4, 8, 12, 16, 24, 32)
2. Pins each agent to a cpuset (intra_node, cross_node, or spread placement)
3. Measures per-agent throughput (turns/s) and mean turn latency
4. Measures the node with the suite's layers (per-PID L3 for each agent); a
   separately installed vendor telemetry plugin can add system-wide TMA per density

`AGENTSYSPERF_TOPOLOGY=auto` reads the NUMA layout from `/sys` instead of the configured
one; `AGENTSYSPERF_ORCH_CORES` reserves cores for the orchestrator.

### Results

Output goes to `/tmp/agentsysperf_scaling/all_results.json` and renders in the dashboard
under **Scaling → Synth Density Study** and **Scaling → HW Resources**.

### Key files

| File | Purpose |
|------|---------|
| `config.py` | Topology, density levels, NUMA placements |
| `pinning.py` | CPU affinity assignment |
| `workloads.py` | The phase-mix workloads |
| `agent_worker.py` | Per-agent workload (phase mix execution) |
| `orchestrator.py` | Spawn N agents, barriers, result collection |
| `analysis.py` | Scaling curves, inflection detection |
| `plotting.py` | Charts: throughput, IPC, LLC MPKI |
| `run_experiment.py` | CLI entry point (`--quick` / `--medium` / `--full`) |
| `density_emon_runner.py`, `run_all_mixes_density.sh` | The same sweep for one or every mix with the optional vendor telemetry plugin collecting per density; without the plugin, use `run_experiment.py` |
| `vllm_cpu_config.py`, `launch_vllm_taubench.py` | A CPU vLLM server configuration and a density run of tau-bench agents against it (needs the `inference` extra and `tau2`) |
| `run_full_aws.sh` | Runs the full matrix unattended under tmux on a cloud host |
| `density_micro/` | The original micro-benchmark workloads, kept as a snapshot (its own README) |
| `EXPERIMENT_PLAN.md` | The experiment's design notes |
