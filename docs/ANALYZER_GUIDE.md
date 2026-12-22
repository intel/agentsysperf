# Analyzer Guide — AgentSysPerf 2.0

Analyzers are pure functions that derive insights from measurement records. This guide
covers the nine analyzers `agentsysperf analyzers list` registers, with their input layers,
use cases, and verdict interpretation. Verdict names and thresholds below are read from the
analyzer sources; when a doc and the code disagree, the code wins.

## Quick Reference: Analyzer Selection

| Analyzer | Use Case | Input Layers | Scope | Output |
|----------|----------|--------------|-------|--------|
| **cpu_bound** | Core vs memory vs frontend vs I/O bottleneck | `l1`, `l3` | Per-span | `memory_bound`, `core_bound`, `frontend_starved`, `io_bound` |
| **cache** | How much of the working set stays in L3 | `l3` | Per-span | `l3_resident`, `l3_pressure`, `dram_bound` |
| **memory_leak** | RSS growth over a task's iterations | `l1` | Per-span | `leak_suspected`, `growing`, `gc_pressure`, `stable` |
| **memory_bandwidth** | Memory-subsystem bottleneck patterns (NOT VALID for agentic sandbox tasks, §4) | `l1`, `l3`, `perfspect` | Per-span | `no_memory_bottleneck`, `memory_bottleneck_{mild,moderate,severe}` with matched patterns |
| **breakdown** | Time per phase: inference, execution, orchestration | `l1`, `l3` | Per-task | `inference_dominant`, `inference_heavy`, `execution_dominant`, `execution_heavy`, `orchestration_heavy` |
| **phase_profiler** | Per-pipeline-phase hardware characterization and inflection | `l1`, `l3` (phase-tagged) | Per-run | `phase_profile_<dominant phase>` with per-phase trends and an inflection point |
| **network_latency** | Which phases moved bytes, and whether the wire or the gaps between packets limited them | `net` | Per-task | per-phase `limiter`: `bandwidth`, `latency`, `harness`, `negligible`; loss |
| **scaling** | Concurrency saturation knee and the bottleneck at saturation | `l1_system` (across sweep points) | Per-sweep | knee + `scheduler_oversubscription`, `cpu_bound`, `memory_bound`, `io_bound`, `headroom_remaining`, `insufficient_data` |
| **task_signature** | Which resource each sweep point actually drew on | `l1_system` (across sweep points) | Per-sweep | a spectrum per point (CPU quota fill, serialization, memory bandwidth, disk, network), each component tagged with its provenance |

---

## Per-Span Analyzers

These fire automatically on every `agentsysperf run` and on `agentsysperf analyze`.

### 1. CPUBoundAnalyzer (`cpu_bound`)

**Purpose:** classify the dominant CPU bottleneck of a span.

**Input layers:** `l1`, `l3`

**Required fields in the L3 payload:** `ipc`, `cache_miss_pct`, `branch_miss_pct`,
`llc_miss_per_s`; CPU utilization comes from the L1 record of the same span.

**Verdicts** (the rules were calibrated on labelled archetype workloads; see
`src/agentsysperf/calibration/README.md`):

| Verdict | Condition | Interpretation | Next Step |
|---------|-----------|-----------------|-----------|
| `memory_bound` | LLC misses > 10M/s **and** cache miss > 20% | the memory subsystem is the bottleneck | MemoryBandwidthAnalyzer's pattern is NOT VALID for a sandbox task (§4); NUMA pinning, data tiling, quantization |
| `core_bound` | CPU utilization ≥ 0.94 cores (and not memory-bound) | the core pipeline is saturated | profile for hotspots; look for a wider ISA path (AMX, AVX-512) |
| `frontend_starved` | branch miss > 11% (utilization below 0.94) | branch prediction or instruction fetch is the limiter | reduce conditional branches; profile-guided optimization |
| `io_bound` | none of the above | blocked on I/O or an external service | check `iowait_pct` in `l1_system`; a hosted-LLM agent lands here because its CPU idles while the model answers |

**Note on CPU utilization:** measured in *cores* of CPU time per wall-clock second, not
0–1 normalized. A 4-thread workload on a 288-core host has utilization ~4.0, not 0.014.

---

### 2. CacheAnalyzer (`cache`)

**Purpose:** how much of the working set stays in the last-level cache.

**Input layers:** `l3`

**Required fields:** `cache_miss_pct`; `llc_miss_per_s` and a working-set estimate
enrich the evidence when present.

| Verdict | Condition | Interpretation |
|---------|-----------|-----------------|
| `l3_resident` | cache miss < 2% | the working set fits in L3; more cores scale without a cache-capacity bottleneck |
| `l3_pressure` | cache miss 2–15% | the working set partially spills to DRAM; a larger L3 would help when scaling core count |
| `dram_bound` | cache miss ≥ 15% | main memory is the bottleneck |

With a baseline run in the `AnalysisContext`, the evidence also carries the delta against
the baseline's miss rate.

---

### 3. MemoryLeakAnalyzer (`memory_leak`)

**Purpose:** detect RSS growth over a span's iterations.

**Input layers:** `l1` (needs several RSS samples over the span's lifetime)

| Verdict | Condition | Interpretation |
|---------|-----------|-----------------|
| `leak_suspected` | RSS slope > 1 MB/min with a good linear fit (r² > 0.7) | likely a leak: object retention, unbounded caches, unclosed handles |
| `growing` | slope above 0.5 MB/min but not a clean linear fit | gradual growth; may be legitimate (buffer warming) or a slow leak |
| `gc_pressure` | a sawtooth with a poor linear fit | allocation churn reclaimed by a collector, not a leak |
| `stable` | |slope| < 0.5 MB/min | no leak detected |

When neither growth nor stability is distinguishable from noise, the analyzer says so in
its evidence rather than picking one. This is a heuristic: always correlate with task count
and iteration depth.

---

### 4. MemoryBandwidthAnalyzer (`memory_bandwidth`)

**NOT VALID for agentic sandbox workloads**, and removed for that reason from all three
dashboards. Its patterns target LLM inference on the CPU, its scores are hand-tuned
rather than calibrated, and its inputs (the driver process's RSS, the generic cache-miss
ratio) do not describe a sandbox task. The module docstring
(`src/agentsysperf/analyzers/memory_bandwidth.py`) gives the reasons. It stays registered
as a plugin, and what follows describes what it computes.

**Purpose:** match the span against named memory-subsystem patterns and map each to its
solutions.

**Input layers:** `l1`, `l3`, and `perfspect` when present (TMA backend/memory-bound shares
sharpen the match).

Patterns (each with a confidence and a solution list in `PATTERNS` /
`SOLUTIONS` in `src/agentsysperf/analyzers/memory_bandwidth.py`):

| Pattern | Signal | Example Workload |
|---------|--------|------------------|
| `weight_streaming` | IPC < 1.5, cache miss > 70%, large RSS, sequential access | an LLM forward pass whose batch exceeds L3 |
| `working_set_overflow` | cache miss 40–70%, RSS above the L3 budget, moderate IPC | multi-agent orchestration with per-agent state |
| `cross_numa_traffic` | remote DRAM access > 20% | agent threads scattered across NUMA nodes |
| `bandwidth_saturation` | DRAM bandwidth near the socket's peak, queuing delays rising | high-concurrency inference |
| `kv_cache_pressure` | RSS grows with context length, cache misses spike mid-inference | long-context RAG |
| `capacity_thrashing` | oscillating miss rate, unstable IPC, very high LLC MPKI | co-tenants with similar stride patterns |

**Verdict:** `no_memory_bottleneck` when nothing matches; otherwise
`memory_bottleneck_severe` (best match ≥ 0.7), `_moderate` (≥ 0.4) or `_mild`, with every
matched pattern and its solutions in the evidence.

---

## Per-Task and Per-Run Analyzers

### 5. BreakdownAnalyzer (`breakdown`)

**Purpose:** attribute a task's wall clock to **inference** (LLM calls), **execution** (tool
calls) and **orchestration** (the residual: parsing, context management, provisioning).

**Input layers:** `l1` (per sub-span durations), `l3` for the per-phase hardware columns.

| Verdict | Condition |
|---|---|
| `inference_dominant` / `inference_heavy` | inference > 60% / 40–60% of the task |
| `execution_dominant` / `execution_heavy` | execution > 60% / 40–60% |
| `orchestration_heavy` | orchestration > 30% |

`docs/BREAKDOWN_ANALYSIS.md` is the full guide: how the agent loop emits the sub-spans,
how the residual is computed, and how to read each shape.

---

### 6. PhaseProfiler (`phase_profiler`)

**Purpose:** per-pipeline-phase hardware characterization and trend detection across a
task's turns.

**Input layers:** `l1`, `l3` on **phase-tagged** spans. The built-in agent loops tag their
spans; your own code does it with the `phase=` keyword:

```python
from agentsysperf.runner import track_span

# ctx is the run's RunContext; span ids are unique within a run.
with track_span(ctx, "task-1::reason", kind="llm_call", phase="reason"):
    response = agent.invoke(query)
```

**Output:** one verdict per run, `phase_profile_<dominant phase>`, with per-phase
wall-clock share, CPU, IPC and cache miss, the per-iteration series, and an `inflection`
record when a phase's latency jumps between iterations (context accumulation, a task
complexity spike, cache eviction). Terminal-Bench agents report four phases (`admit`,
`reason`, `act`, `commit`): they have no `retrieve` span because filesystem inspection is
shell `act`ion, so the four shown sum to 100%.

---

### 7. NetworkLatencyAnalyzer (`network_latency`)

**Purpose:** say, per phase, whether the wire or the gaps between packets limited the
phase, from the environment's interface counters.

**Input layers:** `net` (the task container's or pod's interfaces: what the *task* did,
not the agent's LLM traffic, which never enters the container).

There is no round-trip time in interface counters, so the verdict is inferred from three
measured relationships: the **wire-busy fraction** (this phase's bytes at the best rate
any phase in the run achieved), the **average packet size** (bulk transfer versus
request/response chatter) and the **harness CPU** in the same span. Each phase gets a
`limiter`: `bandwidth` (the wire was busy most of the phase), `latency` (real volume at a
small fraction of the demonstrated rate: an idle wire), `harness` (the AgentSysPerf
process itself was busy while the wire idled) or `negligible` (under 64 KiB). Errors and
drops are reported as loss when they clear a minimum packet count.

What it cannot conclude is stated in its evidence: no DNS/TLS/time-to-first-byte and no
per-request latency, which would need a request-scoped network protocol that is not
built. When a phase is latency-limited, the honest next step it recommends is that
measurement, not a number it made up.

---

## Sweep-Scoped Analyzers

These read `sweep_points` rows, not a single run's records, so they do **not** fire from
`agentsysperf analyze`. `agentsysperf sweep run` runs them and persists the verdict;
`agentsysperf sweep import` + `scripts/persist_sweep_verdict.py` does the same for a sweep
taken by a shell runner.

### 8. ScalingAnalyzer (`scaling`)

**Purpose:** find the concurrency saturation knee and classify the bottleneck at
saturation.

**Input layers:** `l1_system`, aggregated across the densities of a sweep.

```bash
agentsysperf sweep run --dry-run   # synthetic cells; writes sweep_points and the verdict
```

`--dry-run` cells are synthetic modelled points, so the knee it reports is a property of
the model, not of the box. Drop `--dry-run` and pass `--fixture` for a measured sweep.

| Bottleneck | Signal | Mitigation |
|------------|--------|-----------|
| `scheduler_oversubscription` | `runqueue_max` > 1.5 × logical CPUs | reduce agent count; pin |
| `cpu_bound` | `cpu_peak` ≥ 95% and `cpu_avg` ≥ 80% | optimize compute |
| `memory_bound` | `mem_avail_mb_min` < 2048 MB | add DRAM; NUMA pinning; less per-agent state |
| `io_bound` | `iowait_pct_avg` > 15% | batch I/O; async dispatch |
| `headroom_remaining` | none of the above; the knee is not sharp | more headroom exists |
| `insufficient_data` | fewer than 3 densities | run more points |

The thresholds are module constants in `src/agentsysperf/analyzers/scaling.py`
(`RUNQUEUE_OVERSUB_RATIO`, `CPU_SATURATION_PEAK`, `CPU_SATURATION_AVG`, `MEM_LOW_MB`,
`IOWAIT_HIGH_PCT`, `KNEE_MIN_POINTS`); they were set on one Xeon host and are worth
revisiting on yours. The knee is found with the Kneedle (maximum distance from chord)
method.

The knee is read against each point's **requested** density and concurrency. A `sweep run`
point also records what its cell achieved, from Harbor's trial timestamps
(`sweep_points.metadata.achieved_concurrency_peak`, `achieved_concurrency_mean`,
`agent_concurrency_peak`, `concurrency_shortfall`; `docs/STORAGE_LAYER.md` §3.9), which
`scaling` does not read yet: before citing a knee, check that the cells around it reached
their concurrency.

### 9. TaskSignatureAnalyzer (`task_signature`)

**Purpose:** name *which* resource each operating point of a sweep drew on, as a spectrum
rather than one verdict string.

**Input layers:** `l1_system` plus the `sweep_points` metadata.

Each point carries `quota_demand` (declared: concurrency × task CPUs over the cpuset),
`quota_fill` (measured: the share of granted CPU actually used), `serialization` (the
share of wall time not on CPU), `mem_bw_gb_s` (socket-scoped), `disk_write_mb_s` and
`net_mb_s` (host-scoped), each tagged with its provenance. **Components are omitted,
never zero-filled**: an unmeasured component is `None`, so an all-unmeasured sweep cannot
read as "headroom everywhere". The scope tags travel with the numbers because a
socket- or host-scoped figure includes other tenants on a shared box. `analyze()` is a
documented no-op; `analyze_sweep()` returns the points and a plain-language reading.

---

## Running Analyzers

### Automatic (on every run)

```bash
agentsysperf run --benchmark synthetic_cpu --num-tasks 3
# the run ends with "analyzers N/M emitted (...)" naming every analyzer that stayed silent and why
```

### Manual (offline analysis)

Re-analyze existing records without re-running:

```bash
agentsysperf analyze /path/to/run_dir/            # tree output
agentsysperf analyze /path/to/run_dir/ --format json
```

The directory is one `agentsysperf run --output` (or `/tmp/agentsysperf_scratch/<run_id>`)
holding `measurement_records.json`. Omitted from `agentsysperf analyze`: `scaling` and
`task_signature`, which are sweep-scoped.

### Reading verdicts

`agentsysperf db show <run_id>` prints the run's metadata, tasks and record counts per
layer; the verdicts themselves are in `agentsysperf report <run_id> --format md` (the
"Analyzer verdicts" table) and on the dashboards' Recommendations pages.

---

## Verdict Structure

Every analyzer emits `AnalysisResult` objects:

```python
@dataclass(frozen=True)
class AnalysisResult:
    span_id: Optional[str]      # None for run- or sweep-level verdicts
    verdict: str                # e.g. "core_bound", "leak_suspected"
    confidence: float           # 0.0–1.0; a fixed value per rule (see below)
    evidence: Dict[str, Any]    # the measured inputs, thresholds and reasoning
    recommendations: List[str]  # actionable next steps
    analyzer_name: str          # which analyzer said so
```

Evidence carries the measured inputs the verdict rests on, so a reader can check the rule
against the number instead of trusting the label:

```json
{
  "span_id": "span_1234",
  "verdict": "memory_bound",
  "confidence": 0.87,
  "evidence": {"llc_miss_per_s": 15000000, "cache_miss_pct": 58, "ipc": 0.72},
  "recommendations": ["Reduce the working set or batch size", "Pin to the local NUMA node"],
  "analyzer_name": "cpu_bound"
}
```

**What a verdict's confidence is.** In the built-in analyzers it is a value written into
the rule branch that fired: how much the rule's author trusts that rule. It is not
computed from the measurements, it is not a probability, and nothing calibrated it. Every
span that lands in the same branch carries the same number, however far past the
threshold its data is, so two tasks with very different counters can show the same
confidence. Read the `evidence` to see how strongly the data supports a verdict.

A few analyzers adjust it: `memory_leak`'s `leak_suspected` uses the linear fit's r²
(capped at 0.95), `phase_profiler` gives 0.9 with two or more phases and 0.6 with one,
`scaling` and `network` lower it when an input is missing, and `memory_bandwidth` adds
hand-tuned points for each band a pattern's inputs fall in, caps each pattern at 1.0 and
reports the highest, so its 100% means one pattern's bands all matched, not certainty. A refusal (`not_attributable:*`) carries 0.0. The
`cpu_bound` thresholds came from a calibration on labelled archetypes
(`src/agentsysperf/calibration/README.md`); its confidence values did not.

---

## Decision Trees: "What Should I Measure?"

### Goal: understand why one agent is slow

1. **Measure L1 + L3:** `agentsysperf run -b terminal-bench --tasks <task>` (on a host
   with `perf` access; `preflight` says).
2. **Read the per-span verdicts** in the report: `cpu_bound`, `cache`, `memory_leak`,
   `memory_bandwidth`, `breakdown`.
3. If `io_bound` and `inference_dominant`: the agent waits on the model; the hardware
   under test is barely in the picture. Replay the LLM (`--replay`) to measure the rest.
   If `core_bound`: profile the hot loop. If `memory_bound`: the pattern
   `memory_bandwidth` matched is NOT VALID for a sandbox task (§4).

### Goal: find where concurrency saturates

1. **Run a sweep:** `agentsysperf sweep run --fixture <f.jsonl>` (Harbor at rising
   density) or a `run-streams --rungs` ladder (task-sized slots; `docs/STREAMS.md`).
2. **Read `scaling`** for the knee and the bottleneck, and **`task_signature`** for which
   resource each rung drew on.
3. Knee below 1 agent per vCPU: optimize within the agent. Above: the limiter is
   elsewhere (I/O, the network, an external service, provisioning).

### Goal: understand per-phase resource consumption

1. **Tag spans with phases** (the built-in loops already do).
2. **Run the benchmark** and read `phase_profiler` and `breakdown` together: one gives
   per-phase hardware figures, the other the time attribution.
3. If `reason` has low IPC on a local model, the inference stack is the target; if
   `act` dominates, the tools are; if orchestration is heavy, the framework is.

---

## Configuring Analyzers

**Skipping an analyzer.** Analyzers fire when their input layers are present. To stop one,
do not collect its layer: choose a measurement profile without it
(`agentsysperf measurements profiles`, `docs/CONFIGURATION.md`), or uninstall the package
that provides it.

**Thresholds** are module-level constants (see `src/agentsysperf/analyzers/<name>.py`).
Edit locally for your platform and re-run `agentsysperf analyze`; thresholds take effect
immediately. The `cpu_bound` rules come from a calibration on labelled archetypes that you
can re-run on your own hardware (`src/agentsysperf/calibration/README.md`).

**Your own analyzer:** `docs/PLUGIN_DEVELOPMENT.md`, "Writing an Analyzer".

---

## FAQ

**Q: Why did an analyzer emit no verdict?**

The run's coverage line names it and the layer it needed. Check which layers reached the
store with `agentsysperf db show <run_id>`. If `l3` is missing, you need
`kernel.perf_event_paranoid <= 1`, or another process held the PMU (`pgrep -a -x perf`).

**Q: Why do all my tasks show the same confidence?**

Because it belongs to the rule, not to the data: every task that falls in the same rule
branch gets that branch's value ("What a verdict's confidence is", above). It does not
mean the tasks measured alike, and a value near a threshold is not lower than one far
past it. Compare the tasks' `evidence` instead: `agentsysperf analyze <output_dir>`
prints it per verdict (`--format json` for all of it), and the store keeps it in
`analyzer_verdicts.evidence`.

**Q: Can I run all analyzers at once?**

Yes. `agentsysperf run` and `agentsysperf analyze` auto-discover every registered analyzer
and fire the ones whose layers are present.

**Q: What if I have no `perf` access?**

The L1 analyzers (`memory_leak`, the time columns of `breakdown`) still work; you lose the
L3 verdicts (`cpu_bound`, `cache`). That is intentional: fewer verdicts, never invented
ones.

**Q: How do I export verdicts?**

`agentsysperf report <run_id> --format md` (or `pptx`) bakes them in with evidence and
recommendations; `agentsysperf export <out> --table analyzer_verdicts` writes the table
as Parquet.

---

## References

- Top-Down Microarchitecture Analysis (TMA):
  https://www.intel.com/content/www/us/en/developer/articles/technical/top-down-microarchitecture-analysis.html
- Kneedle knee detection: arXiv:1411.2312v1
- `docs/methodology/DESIGN.md`, and README *Integrity principles*
