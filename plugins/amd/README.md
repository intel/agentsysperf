# agentsysperf-amd

AMD-specific extensions for AgentSysPerf. Install alongside the core:

```bash
pip install -e .              # core (vendor-neutral)
pip install -e plugins/amd
```

## Status: scaffold

This package installs, imports and provides the vendor gate
(`agentsysperf_amd.unavailable_reason()`), but **registers no plugins yet**.
The core already runs on AMD hosts without it: CPUID/MIDR platform
detection, the portable `l1_subspan`, `l1_system` and `l3_perf` layers,
and the vendor-neutral `base` / `tuned_host` profiles.

Nothing is registered until it has been built and validated on AMD
silicon. A measurement with guessed event encodings, or a profile whose
engagement cannot be verified, would produce plausible-looking numbers that
are wrong, which the suite's integrity rules forbid.

## Intended scope

| Entry-point group | Candidate |
|---|---|
| `agentsysperf.measurements` / `agentsysperf.hardware_telemetry` | AMD uProf (`AMDuProfPcm`) for pipeline-utilization / top-down metrics, and AMD PQoS (resctrl) cache/memory-bandwidth monitoring |
| `agentsysperf.optimization_profiles` | AMD-specific arms (e.g. AVX-512 / Zen-tuned math libraries such as AOCL, NPS mode, `amd_pstate` policy), each with `host_state` and engagement counters a telemetry plugin actually advertises |
| `agentsysperf.report_generators` | vendor-branded decks, if wanted (the core ships Markdown only) |

## Rules for anything added here

1. Gate on `unavailable_reason()`; on another vendor's CPU, report
   unavailable, never emit numbers.
2. Use the core entry-point groups and names; follow `plugins/intel` as the
   worked example.
3. PMU-programming probes set `pmu_exclusive = True` and node-wide probes
   `node_scoped = True`, so the core's PMU election and concurrent-run
   exclusion apply.
4. Tests go in `tests/` and start with
   `pytest.importorskip("agentsysperf_amd")`.
