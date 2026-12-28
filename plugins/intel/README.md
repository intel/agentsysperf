# agentsysperf-intel

Intel-only extensions for AgentSysPerf, moved out of the vendor-neutral core.
Install alongside the core:

```bash
pip install -e .                 # core (vendor-neutral)
pip install -e plugins/intel
agentsysperf list                # perfspect, amx_* / *_xeon profiles, xeon_pptx now listed
```

It registers under the core's entry-point groups with the **same names the
core used before the move**, so existing commands keep working once it is
installed: `AGENTSYSPERF_PMU_OWNER=perfspect`, `agentsysperf run --profile
amx_only`, `agentsysperf report <run> --format pptx`.

| Entry point | Group | What it is |
|---|---|---|
| `perfspect` | `agentsysperf.measurements` | Intel PerfSpect `metrics`: TMA (top-down), cache, memory bandwidth, power |
| `amx_only`, `amx_onednn`, `amx_numa_hugepages`, `full_xeon`, `openvino_xeon` | `agentsysperf.optimization_profiles` | AMX / oneDNN / IPEX / OpenVINO / QAT reference arms (`vendor="intel"`, `requires=("amx",)`) |
| `xeon_pptx` | `agentsysperf.report_generators` | Intel-branded executive PowerPoint deck |

EMON (SEP-based EDP telemetry) remains in the separate `agentsysperf-emon`
plugin.

## Vendor gating

- `perfspect` reports itself unavailable unless `agentsysperf.platform.vendor_gate("intel")`
  passes: Intel TMA formulas on another vendor's PMU would be wrong numbers.
- The AMX profiles refuse to apply on a host without AMX
  (`UnsupportedProfileError`), and `agentsysperf run --profile` refuses them
  before any task while no installed telemetry advertises their engagement
  counters.

## Report generators

### `xeon_pptx` — XeonPowerPointGenerator

Generates an 8-12 slide PowerPoint presentation highlighting Xeon EMR performance on Terminal-Bench workloads.

**Features:**
- Executive summary with pass/fail rates and workload distribution
- Time breakdown by workload type (inference/execution/orchestration)
- CPU bottleneck classification (io_bound, core_bound, memory_bound, frontend_starved)
- Cache behavior analysis (L3 residency, miss rates)
- Task-level detail tables (5 tasks per slide)
- Aggregated recommendations from all analyzers

**Usage:**

```python
from pathlib import Path
from agentsysperf_intel.reporting import XeonPowerPointGenerator
from agentsysperf.storage import SQLiteResultStore

# Initialize store and generator
store = SQLiteResultStore(output_dir=Path("/tmp/results"))
generator = XeonPowerPointGenerator()

# Generate report
output_path = generator.generate_report(
    run_id="run_20260528",
    store=store,
    output_path=Path("/tmp/report.pptx")
)

print(f"Report saved to: {output_path}")
```

**CLI Example:**

```bash
# Run demo with test data
python examples/demo_sqlite_store.py
python examples/demo_pptx_report.py \
    --run-id demo_run_1748445123 \
    --store-path /tmp/agentsysperf_scratch/sqlite_demo \
    --output-dir /tmp/agentsysperf_reports
```

**Report Structure:**

1. **Title Slide** — Run metadata, total tasks, pass rate, workload distribution
2. **Breakdown Chart** — Grouped bar chart of inference/execution/orchestration time by workload type
3. **CPU Classification** — Stacked bar chart showing CPU bottleneck distribution
4. **Cache Behavior** — Dual-axis chart with cache miss % and LLC miss/s
5. **Task Tables** — Paginated tables (5 tasks per slide) with task_id, workload, status, duration, verdicts, IPC
6. **Recommendations** — Aggregated recommendations by theme (model selection, memory optimization, SKU selection, etc.)

**Data Requirements:**

The generator queries data from a `ResultStore` (typically `SQLiteResultStore`):
- `query_tasks(run_id)` — Fetch all tasks for the run
- `query_verdicts(run_id, analyzer_name)` — Fetch analyzer verdicts (breakdown, cpu_bound, cache)

Ensure the following analyzers have been run:
- `breakdown` — Time allocation by inference/execution/orchestration
- `cpu_bound` — CPU bottleneck classification
- `cache` — Cache behavior analysis

**Styling:**

The generator uses Intel brand colors:
- Primary Blue: `#0071C5`
- Cyan: `#00C7FD`
- Orange: `#F0AB00`
- Gray: `#5B6770`

Charts are generated at 150 DPI for publication quality.


## Tests

`pytest plugins/intel` (also collected by the core's `pytest`; every test
skips when this plugin is not installed).
