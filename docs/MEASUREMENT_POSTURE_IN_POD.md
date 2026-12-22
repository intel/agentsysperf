# Measurement posture in the containerized (in-cluster) path

This is a recorded decision, not a limitation to fix quietly. It states which
measurement layers run when the driver runs **in-cluster as a Job**, and — more
importantly — which do **not**, so that a future change adds a PMU layer to a pod
profile *on purpose*, with a delta, rather than by accident.

## The decision

**The driver pod never opens a PMU itself.** A `run-streams` ladder's task runs use
`--measurement-profile density`, which is `("l1_subspan", "cgroup_cpu", "net")` (the
`density` entry of `_BUILTIN` in `src/agentsysperf/profiles.py`), whatever the caller
gave. A single characterized task (`presets/tb2-gateway.yaml`, the dashboard's
*Characterize a task*) runs `cluster`, which adds `l3_cgroup`: its counters are opened by
the role observer on the task pod's node (`deploy/cluster/README.md`), scoped to that
pod's cgroup, and only where the node allows CPU-scoped counting
(`perf_event_paranoid <= 0`); elsewhere the layer records its absence. Any other
hardware-counter attribution (`l3_perf`, PerfSpect) stays a bare-metal / remote concern,
reached over SSH — it is deliberately *out of* the driver pod.

This is a choice about what the numbers mean, not an oversight. `l3_perf` in a
pod needs `CAP_PERFMON` + `hostPID` + an unconfined seccomp profile, which is
effectively privileged; granting that to a sandbox workload is a security-posture
decision for the cluster owner (tracked as a toolkit-side item), not something to
enable silently in a profile.

## What runs where

| Layer | In the driver pod | Notes |
|---|---|---|
| `l1_subspan` | yes | driver-process resource sampling |
| `cgroup_cpu` | yes | reads the *task* container's cgroup through the exec channel — best-in-class for the sandbox path |
| `net` | yes | reads `/proc/net/dev` inside the task env |
| `l1_system` | **pod-scoped, not node-scoped** | reads `/proc/*` from inside the pod, so label any published figure "driver-pod-scoped", never "node" |
| `l3_cgroup` | not in the driver pod | the `cluster` profile: the task pod's node observer counts the pod's cgroup and the driver reads the deltas over HTTP |
| `l3_perf` (local) | no | needs CAP_PERFMON + hostPID + unconfined seccomp ⇒ effectively privileged |
| `l3_perf` (remote) | yes, unchanged | SSH keyed on `AGENTSYSPERF_L3_HOST`; the only channel for the remote host, because plugins are instantiated with no args |
| `perfspect` | remote only | `AGENTSYSPERF_PERFSPECT_HOST`; the local path is not used in-pod |
| `power` (turbostat) | no | needs a turbostat binary + passwordless `sudo -n` + RAPL/MSR; opt-in `power` profile only, no Job selects it |

## Consequences to respect

- **Do not add a PMU layer to a Job's profile without publishing a before/after
  delta.** Changing the measured layers changes what the number means; two runs
  whose profiles differ are not comparable (the module docstring of
  `src/agentsysperf/profiles.py`).
- **`l1_system` in a pod is pod-scoped.** The attribution guard already raises
  `l1_l3_measured_host_mismatch` on a mislabelled join — do not label pod-scoped
  system stats as node-scoped to silence it.
- **L3 stands down if another `perf` already holds the target's PMU** — a stray
  orphan yields zero L3 records with a logged reason, not multiplexed garbage.
  Check for orphans before a run rather than reaping someone else's capture.
- **`perf_event_paranoid` is a global, non-namespaced sysctl, reading `0` on the
  measured cluster**, and a task pod with an empty capability set was observed opening a
  *system-wide* `perf_event_open`. So "never `--scope system` from a pod" is a
  convention, not an enforced boundary — the exposure exists un-granted. Any grant
  or restriction belongs in the SandboxTemplate (the toolkit's Ansible), not here.
- **Unit trap:** the streams `pool` path reports **logical CPUs** while `density`
  reports **physical cores** (a factor of 2 with SMT on). Never compare a streams
  capacity number against a density basis without that factor.

The cross-vendor reference profile (`baseline`, which *does* include `l3_perf`) is a
**bare-metal / remote-host** profile (`BASELINE` in `src/agentsysperf/profiles.py`), not something
a Job selects. Keep it that way unless the CAP_PERFMON posture above is deliberately
changed.
