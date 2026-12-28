# Measurement layers

A **measurement layer** is a plugin that watches a run and emits records for its spans.
Every layer implements the same `Measurement` protocol (`src/agentsysperf/protocols.py`)
and tags its records with a `layer` name that analyzers select on. Layers compose: a run
collects several at once, each independent, and the set it collects is a named
**measurement profile** recorded with the run (`agentsysperf measurements profiles`;
`CONFIGURATION.md`). This page says what each shipped layer records, what the number
means, and what it needs.

Design principles, enforced in code rather than by convention:

- **Composability.** Layers run simultaneously on the same span without wiring between
  them; analyzers join their records downstream.
- **Absence is recorded as absence.** A layer that cannot work on this host (no `perf`
  access, no container, no PerfSpect) emits no record and names its reason, which the
  run's coverage line prints; it never emits a zero.
- **One PMU owner per run.** `l3_perf`, `l3_cgroup` and `perfspect` program the same
  hardware counters; `RunContext` lets exactly one run and stands the others down with a
  stated reason, so no stored counter was time-sliced. `AGENTSYSPERF_PMU_OWNER` is an
  alias for choosing one; the profile is the recorded form.
- **Scope travels with the number.** A node-scoped layer (`l1_system`, `power`,
  `vllm_serving`, `l3_perf` without a target) describes the whole machine or server, so
  at N concurrent spans the same figure is visible to every open span. Those records
  carry `concurrent_spans` and `measured_host`, so a reader cannot divide one node's
  figure among N tasks and call it attribution.
- **No fabricated counters.** Only documented, generic events; a counter the hardware does
  not document is not advertised.

## The shipped layers

`agentsysperf measurements list` prints them with their layer tags.

| Plugin | `layer` | Scope | Needs | Records |
|---|---|---|---|---|
| `l1_subspan` | `l1` | the AgentSysPerf process, per span | nothing | CPU time and CPU% (mean, peak), peak RSS, peak thread count, duration, sample count; psutil sampling at 20 ms |
| `l1_system` | `l1_system` | the whole node, during the span | `/proc` | CPU% (avg, p50, p95, peak), run queue (avg, max), context switches/s, iowait%, memory used and available, logical CPUs |
| `cgroup_cpu` | `cgroup_cpu` | the task's container or pod, per span | a container engine (`docker`, `k8s-sandbox`) | `usage_usec` (user, system), `cpu_seconds`, `cpu_cores_used`, CFS `nr_periods`, `nr_throttled`, `throttled_usec`, `throttled_period_pct`, `quota_cores`, `quota_fill_pct`, `cpus_effective` |
| `net` | `net` | the task's container or pod interfaces, per phase span | a container engine | per-interface bytes, packets, errors and drops, with the baseline the delta was taken against |
| `l3_perf` | `l3` | the node (`perf stat -a`), this process, a pid, or a cgroup | Linux `perf`, `kernel.perf_event_paranoid <= 1` | raw counts of `cycles`, `instructions`, `cache-references`, `cache-misses`, `branch-instructions`, `branch-misses`, plus `ipc`, `cache_miss_pct`, `branch_miss_pct`, `llc_miss_per_s`, per-event sample counts |
| `l3_cgroup` | `l3` | the task pod's own cgroup, counted on its node | the role observer on that node (`deploy/cluster/`), `perf_event_paranoid <= 0` there | the same nine events as deltas over the span, `ipc`, miss rates, `llc_miss_per_s`, the cgroup's own CPU seconds and from them the effective frequency, `counter_enabled_pct_min` and `counters_multiplexed`, observer round-trip time |
| `perfspect` | `perfspect` | the node (local or over ssh) | `plugins/intel`, Intel PerfSpect, a span longer than its 30 s sampling floor | Top-down (TMA) level-1 shares (`frontend_bound`, `backend_bound`, `bad_speculation`, `retiring`) and PerfSpect's wide metric set: core and uncore frequency, per-instruction TLB and cache MPIs, LLC and NUMA bandwidth |
| `power` | `power` | the host package (socket), during the span | `turbostat`, passwordless `sudo -n`, RAPL/MSR access | `avg_power_w`, `min_power_w`, `max_power_w`, sample count, `concurrent_spans`; not PMU-exclusive, so it composes with any PMU layer |
| `vllm_serving` | `vllm_serving` | a vLLM server (and optionally its GPUs), during the span | `AGENTSYSPERF_VLLM_METRICS=name=url[,...]`; optional `AGENTSYSPERF_DCGM_METRICS` | per-endpoint deltas of prompt and generation tokens, cached prompt tokens and the prefix-cache hit share, request counts and preemptions, latency histograms (TTFT, queue, prefill, e2e: counts, sums, buckets), KV-cache usage gauges; DCGM power, SM/tensor/DRAM activity and memory per GPU; `concurrent_spans` |

Two layers that look alike are not interchangeable. `l1_subspan` measures the **harness**
(the AgentSysPerf process: the agent loop, the LLM client, staging); `cgroup_cpu` measures
the **task** (its container). On a hosted-LLM agent the first is mostly idle waiting while
the second is the work; on a concurrency ladder the first is the marginal cost of the
driver and the second the cost of the workload. The run-streams summary keeps them in
separate columns for that reason (`STREAMS.md` §3).

### What each scope can honestly claim

| Scope | Attributable to one task? | At N concurrent spans |
|---|---|---|
| per span, this process (`l1`) | the harness's share, yes | each span its own figures |
| the task's cgroup (`cgroup_cpu`, `net`, `l3_cgroup`) | **yes**: the scope is the unit of work | each span its own figures |
| a pid or a cgroup through `l3_perf` | yes, for that pid or cgroup | one target per run |
| the node (`l1_system`, `l3_perf -a`, `perfspect`, `power`) | no | the same figure for every open span; `concurrent_spans` says how many |
| the server (`vllm_serving`) | no | the same deltas for every open span; the exporter decides whether a window was exclusive |

This is why the `density` profile (concurrency curves) carries **no** node-wide PMU layer:
at N>1 such a counter cannot be attributed to one task, and `cgroup_cpu` is the number the
curve is about. The `cluster` profile adds `l3_cgroup`, which is attributable at any N
because its scope is the pod.

### Where the counters are read

`perf` only ever sees the host it runs on. When the driver is on one machine and the task
on another (a driver pod and a sandbox pod on different nodes), a local `perf stat -a`
describes the harness, not the workload. Three ways to reach the right node:

- `l3_cgroup`: the pod's node observer counts the pod's cgroup (`cluster` profile);
- `AGENTSYSPERF_L3_HOST=<ip>`: `l3_perf` runs `perf stat` over ssh on that node, with
  `AGENTSYSPERF_L3_TARGET=cgroup:<path>` to narrow it;
- `AGENTSYSPERF_PERFSPECT_HOST=<host>`: PerfSpect over ssh.

Every record carries `measured_host`, and the analyzers' attribution guard refuses to join
an `l1` row from one host with an `l3` row from another. `MEASUREMENT_POSTURE_IN_POD.md`
records which layers run when the driver itself is a pod, and which deliberately do not.

## The lifecycle

All layers follow the same protocol, called by `RunContext`:

1. `start(*, run_id, output_dir)` once, when the run begins (`l1_subspan` starts the
   sampler thread; `l3_perf` spawns `perf stat -I 100`; `power` starts turbostat;
   `vllm_serving` takes its first snapshot).
2. `observe_span(*, span_id, kind, node_id)` when a span opens (take a baseline, note the
   timestamp).
3. `finalize_span(span_id) -> Iterable[MeasurementRecord]` when it closes (slice the
   samples that fell inside the window, compute deltas, emit the span's records).
4. `stop() -> Iterable[MeasurementRecord]` at the end of the run (stop the collector,
   emit any run-wide records).

A plugin exception is caught and logged by `RunContext`; a broken layer never crashes
another layer or the benchmark. `l3_perf`'s perf child is additionally capped by
`timeout` (`AGENTSYSPERF_L3_MAX_RUNTIME_S`) so a driver that dies abruptly cannot leave a
sampler holding the PMU.

### Sub-span instrumentation

Adapters and agent loops open nested spans inside a task:

```python
# Outer span: the task (opened by the runner)
with track_span(ctx, task.id, kind="task", node_id=task.id):
    # Inner spans: one LLM call, one command, tagged with their phase
    with track_span(ctx, f"{task.id}::turn_1_llm", kind="llm_call", node_id="planner", phase="reason"):
        response = llm.invoke(prompt)
    with track_span(ctx, f"{task.id}::turn_1_cmd", kind="bash", node_id="executor", phase="act"):
        run_command(response.action)
```

Every layer observes every span, so the per-phase breakdown (`breakdown`,
`phase_profiler`) and the per-phase network reading (`net`, which by default covers the
phase spans only, because each reading is one exec into the environment) need no
adapter-specific wiring.

## Records and storage

A record is `MeasurementRecord(span_id, layer, payload)`: three fields, with everything
layer-specific inside `payload` as JSON. `RunContext.stop()` writes them to
`<output_dir>/measurement_records.json`, and `agentsysperf run` persists them into the
result store's `measurements` table, which promotes a few hot metrics to columns and keeps
the payload as the source of truth (`STORAGE_LAYER.md` §3.3). Analyzers consume the
records (`ANALYZER_GUIDE.md`).

```python
from agentsysperf.measurements.l1_subspan import L1SubSpanMeasurement
from agentsysperf.measurements.l3_perf import L3PerfMeasurement
from agentsysperf.runner import RunContext, track_span

with RunContext(measurements=[L1SubSpanMeasurement(), L3PerfMeasurement(target="self")]) as ctx:
    for task in adapter.list_tasks():
        with track_span(ctx, task.id, kind="synthetic_cpu", node_id=task.id):
            adapter.run_task(task, agent_invoker=invoker)

l1 = [r for r in ctx.records if r.layer == "l1"]
l3 = [r for r in ctx.records if r.layer == "l3"]
```

`examples/run_synthetic_l1_l3.py` is this example, complete.

## Adding a layer

Implement the four methods and the `name` and `layer` attributes, register the class on
the `agentsysperf.measurements` entry-point group, and `agentsysperf list` discovers it;
a profile that names it collects it. `PLUGIN_DEVELOPMENT.md` has the template and the
rules (no-argument construction, `pmu_exclusive` and `node_scoped` for layers that need
them, a stated `skip_reason` instead of a zero). `src/agentsysperf/measurements/l1_subspan/probe.py`
is the simplest complete implementation to read first; `power/probe.py` is the pattern
for a node-scoped sampler that is inert without its tool.

## Not shipped

- **Call-stack profiles** (py-spy or `perf record` flame graphs per span) and
  **scheduler/SMT diagnostics** (`perf sched`, migrations, GIL hold time) are not layers
  here; both would be opt-in because of their cost.
- **Socket uncore counters** (memory bandwidth per channel, interconnect traffic) are not
  collected by any shipped layer; `perfspect` reports PerfSpect's derived bandwidth
  figures where PerfSpect supports the host, and that is the only bandwidth number here.
- **Request-scoped network telemetry** (DNS, TLS, time-to-first-byte of the agent's LLM
  calls) is not built; `net` is span-scoped and counts the task container's traffic, not
  the agent's. The `network_latency` analyzer says so when a phase is latency-limited
  rather than inventing a number.
- **Deeper vendor telemetry** (EMON-based) is out of the core; a separately installed
  plugin can register itself on the same entry-point group and participates in the PMU
  election like any other layer (`AGENTSYSPERF_DISABLE_EMON` stands it down).
