# Changelog

## 1.0.1

A release of 1.0.0's single-host line: bug fixes, refreshed dependency pins,
documentation corrections, and the changes from a partner review (replay
validity, platform coverage, uncontrolled fallbacks, vendor-specific content,
integration depth). Several of the review changes make previously "passing"
results fail or become unscored; that is intended. **Read *Upgrade notes*
before upgrading:** existing replay fixtures must be re-recorded, and the Intel
components are now a separate plugin.

### Changed — replay validity

- **Replay checks every turn's observation.** Record mode stores a canonical
  fingerprint of the command output the agent saw before each turn; replay
  compares this host's output against it (timing figures, IDs and progress
  bars masked). A failed or unfinished command diverges: `--on-divergence
  abort` (default) fails the trial with a permanent `422 replay divergence`;
  `flag` continues. Any divergence stamps the run `status=invalid` (sweep
  cells `replay_valid=false`). Per-trial results: `GET /replay/stats`.
  `run`, `run-streams` and `sweep run` take the option; `run-streams` names
  each invalid task run and exits 1.
- **Legacy fixtures are refused** for replay (no fingerprints, so validity
  cannot be checked) unless `--allow-unverified-fixture`; such runs are
  stored invalid/unverified. **Re-record existing fixtures.**
- **Terminus-2 command waits:** `sweep run --command-wait completion` runs a
  Terminus-2 subclass that waits for each shell command to finish instead of
  sleeping the recorded `duration`. Fixtures record the mode and replay
  refuses a mismatch. Scripted fixed-wait seconds are recorded per turn and
  totalled in the replay report.

### Changed — no uncontrolled fall-back

- **Terminal-Bench:** a task with no sandbox is refused
  (`HostExecutionRefused`) instead of running LLM-generated commands on the
  host. Opt in with `allow_host_exec=True` or `AGENTSYSPERF_ALLOW_HOST_EXEC=1`.
  A setup step that cannot execute is fatal, not skipped. A task whose oracle
  produced no verdict is **unscored** (`extra.scored=false`) and no longer
  passes on the agent's self-report.
- **SWE-bench:** passes only when the SWE-bench harness resolves the patch
  (FAIL_TO_PASS / PASS_TO_PASS run in the evaluation image); "a patch exists"
  is no longer a pass or half credit. Missing mini-swe-agent or dataset
  raises; sample instances need `use_sample_instances=True` and are never
  scored. Image names follow the host architecture.
- **tau-bench:** passes only on tau2's reward 1.0 on every trial; a clean
  exit with reward 0 fails. Missing tau2 raises (the fallback passed any
  reply that did not crash). Results files are unique per run, so
  `--auto-resume` cannot re-score a previous run's simulations.
- Runs report `unscored` tasks separately from passes and failures.

### Changed — vendor-neutral core and controlled tuning

- **`agentsysperf run --profile NAME`:** checks ISA and declared host state
  (governor, THP, NUMA balancing, hugepages, boost, SMT; read-only) and that
  engagement counters are advertised, before any task; samples engagement
  during the run; aborts or stamps the run invalid (exit 2). Runs without
  `--profile` are recorded as `tuning_control.mode=uncontrolled` with a host
  state snapshot.
- New vendor-neutral `tuned_host` peak profile; `base` now targets the
  platform's default ISA (was AVX-512). The five AMX profiles are tagged
  `vendor="intel"`; `profiles list` shows vendor and host-state columns.
- Analyzer recommendations no longer advise Xeon SKUs or name AMX as the
  generic compute remedy; cache partitioning names resctrl (Intel RDT, AMD
  PQoS, Arm MPAM).
- `examples/tb2_workload_selection.txt` drops "Xeon EMR advantages to
  highlight in report"; the reference host is described as context, not a
  selection criterion.

### Fixed — platform detection

- **Arm hosts are identified** from `CPU implementer` / `CPU part` (Neoverse
  N1/N2/N3/V1/V2/V3, AmpereOne, TaiShan v110); SVE/SVE2/SME detected. Arm
  `lscpu` cluster topology handled. No bandwidth peak is invented for Arm.
- **AMD L3** counts every L3 instance (one per CCX) instead of `cpu0 x
  sockets`, which under-reported EPYC L3 by 8-16x.
- AMD microarchitecture from CPUID family/model (Milan, Genoa, Bergamo/Siena,
  Turin, Turin dense); **9B14 is Genoa** (was labelled Zen 5); Turin peak
  estimate uses DDR5-6000 (was DDR5-4800); no estimate where CPUID cannot
  tell 12-channel Bergamo from 6-channel Siena.
- The dashboard no longer claims "Works on Intel Xeon, AMD EPYC and ARM
  Neoverse"; it shows the detected platform and which layers are portable.
  The README states that end-to-end agentic runs are validated on x86_64
  only.

### Changed — vendor plugins

- Intel-only code moved out of the core into **`plugins/intel`**
  (`agentsysperf-intel`): the `perfspect` measurement, the five AMX /
  oneDNN / OpenVINO / QAT profiles (`amx_only`, `amx_onednn`,
  `amx_numa_hugepages`, `full_xeon`, `openvino_xeon`) and the Intel-branded
  `xeon_pptx` PowerPoint deck. It registers the same entry-point names, so
  `pip install -e plugins/intel` restores the previous behaviour on Intel
  hosts. **Without it, the core lists no Intel components and
  `report --format pptx` asks you to install the plugin.** Imports move from
  `src.measurements.perfspect`, `src.reporting.xeon_pptx` and
  `src.optimization_profiles.{AMX*,FullXeon*,OpenVINOXeon*}` to
  `agentsysperf_intel.*`.
- New **`plugins/amd`** and **`plugins/arm`** scaffolds (`agentsysperf-amd`,
  `agentsysperf-arm`): installable, vendor-gated, registering no components
  until one is validated on that vendor's silicon.
- PerfSpect now reports itself unavailable on non-Intel hosts.
- `agentsysperf report --format F` picks any installed report-generator
  plugin that produces `F` (`--generator NAME` when several do).
- Core helpers `PlatformInfo.vendor_family` and `src.platform.vendor_gate()`.

### Added — integration

- `agentsysperf run -b NAME` runs **any installed benchmark adapter** via the
  `agentsysperf.benchmarks` entry points (previously only `synthetic_cpu` and
  `terminal-bench`); constructor arguments via `-A KEY=VALUE`.

### Fixed

- **Concurrent runs** (`run-streams --slots N`): the node-wide layers
  (`l1_system`, `l3_perf`, `perfspect`) are kept out of concurrent slots. Each
  slot used to store the whole node's activity, every slot's work, as its own
  task's row, and the L3 analyzers published per-task verdicts from it.
- **One PMU owner per run:** `l3_perf` and `perfspect` no longer program the
  hardware counters at the same time. With both on, the counters multiplexed
  (each event enabled 41-89% of the time), and the scaled IPC and miss rows
  looked valid but moved from run to run.
- **PMU contention warning:** the check matched the other workers' own
  `pgrep` command lines, so every `run-streams` worker warned of contention
  with no `perf` running. It now matches the `perf` executable, and runs only
  when the run registered a node-wide layer.
- **`run-streams` proxy ports:** the port check binds with `SO_REUSEADDR`, as
  the replay proxy does, so a port the previous run left in `TIME_WAIT` is no
  longer refused. A live listener still is.
- **Live dashboard** (`live_dashboard.py`): no longer stops with
  `NameError: name '_TMP' is not defined` as soon as a benchmark run has
  produced results.
- **Demo dashboard** (`demo_app.py`): the Synth Density Study diagram names the
  detected platform instead of always reading "Detected Platform".
- **Replay proxy**: `python -m src.replay.proxy --mode record` without
  `--fixture` exits with a usage error (status 2). It used to start, pass its
  health check and fail every call it was asked to record.
- **Harness scripts**: container cleanup removes only the harbor trial
  containers of the tasks the script runs. It used to force-remove every Docker
  Compose container on the host, other users' included (and, in
  `numa_tb2_comparison.sh`, any container with "harbor" in its name).
- **Harness scripts**: `run_density_test.sh`, and `run_density_test_cwf.sh`
  with `REPLAY=1`, require `FIXTURE` instead of defaulting to a path that does
  not exist; `harness/config/local.yml` points at the shipped placeholder
  fixture.

### Changed

- **Harbor telemetry is off by default.** Every `harbor run` that AgentSysPerf
  launches (`agentsysperf sweep run` and the harness scripts) sets
  `HARBOR_TELEMETRY=0`, unless `HARBOR_TELEMETRY` is already set in your
  environment. `export HARBOR_TELEMETRY=1` opts back in.
- **Langfuse compose** (`monitoring/langfuse/docker-compose.yml`):
  `LANGFUSE_NEXTAUTH_SECRET` and `LANGFUSE_SALT` are required and have no
  built-in defaults, and Postgres is pinned to `postgres:17-alpine`. The file
  now states that a complete Langfuse v3 deployment also needs ClickHouse,
  Redis, S3-compatible storage and the Langfuse worker, which it does not run.

### Security

- Refreshed dependency pins in `requirements.txt`: aiohttp 3.14.5, certifi
  2026.10.23, filelock 4.3.3, litellm 1.103.10, multidict 7.1.0, pillow 13.0.0,
  pyjwt 2.15.1, streamlit 1.66.1, urllib3 2.8.0 and yarl 1.25.1. This clears
  the 81 advisories known on 2026-11-04 against the 1.0.0 pins, and the later
  CVE-2026-89032 in litellm and 30 advisories in filelock. litellm's
  CVE-2026-114612 (its proxy server) and CVE-2026-89032 (its semantic cache) are
  in parts AgentSysPerf does not use; litellm moves to a fixed version anyway.
- One known advisory remains: CVE-2026-137940 in pillow 13.0.0, which has no
  fixed release yet.
- `pyproject.toml` requires `litellm>=1.103.10,<1.104`, so an install without
  `requirements.txt` gets a fixed version too.
- If you installed 1.0.0 from `requirements.txt`, reinstall from the 1.0.1 file
  (`pip install -r requirements.txt`): updating the source does not update the
  packages already in your environment.

### Documentation

- `docs/GETTING_STARTED.md`: clone from https://github.com/intel/agentsysperf;
  `agentsysperf db show` takes an exact run id; record/replay examples pass
  `--tasks`, which `--replay` requires; troubleshooting entries that described
  messages and options that do not exist are corrected or removed; the
  phase-tagging `track_span` example passes its `RunContext`.
- `docs/PLUGIN_DEVELOPMENT.md`: every example now matches the plugin protocols
  in `src/protocols.py` (the Measurement lifecycle, `MeasurementRecord` fields,
  benchmark adapter and optimization profile signatures), and the test suite
  runs them.
- `README.md`, `docs/README.md` and the task-sized replay example: the fixtures
  description is corrected, links to missing documents are removed, commands
  use the plain virtualenv instead of `poetry run`, the harbor telemetry
  default is documented, and the slot sweep takes `--slots-values 12,24,48,96`.

### Upgrade notes

- **Re-record replay fixtures.** A fixture recorded before 1.0.1 has no
  observation fingerprints and is refused; `--allow-unverified-fixture` replays
  it and stores the run as invalid.
- **On Intel hosts, install the Intel plugin** (`pip install -e plugins/intel`)
  for PerfSpect, the AMX profiles and the PowerPoint report, and import them
  from `agentsysperf_intel`.
- **Terminal-Bench tasks without a sandbox are refused.** Set
  `AGENTSYSPERF_ALLOW_HOST_EXEC=1` only where running LLM-generated commands on
  the host is acceptable.
- **SWE-bench and tau-bench pass rates are not comparable with 1.0.0's**, which
  could count unscored fallback results as passes.
- Langfuse compose: export `LANGFUSE_NEXTAUTH_SECRET` and `LANGFUSE_SALT`
  before `docker compose up` (`openssl rand -base64 32` for each), and keep
  them stable: SALT hashes the stored API keys. If you kept the old public
  defaults, the new values invalidate existing sessions and API keys. An
  existing `langfuse_pg_data` volume initialised by a PostgreSQL major other
  than 17 must be migrated (dump and restore) or recreated.
- Scripts that started the replay proxy in record mode without `--fixture`
  now stop at startup; pass the fixture path to record into.
