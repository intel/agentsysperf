# A measurement-grade cluster for AgentSysPerf

**Audience:** someone standing up AgentSysPerf on an Enterprise Agent Toolkit cluster who
needs numbers other people can trust. **Outcome:** driver, router and sandboxes on separate
nodes, each in a fixed CPU cpuset, so a measurement can be attributed to a role instead of
to whatever the scheduler did that afternoon.

`docs/TOOLKIT_ONBOARDING.md` gets AgentSysPerf *running*. This page makes what it measures
*comparable*. The figures below come from one 3-node cluster (384 logical CPUs and about
1.5 TiB per node, SMT on, turbo on). They illustrate the method and are not performance
results: your cluster's will differ, the reasoning carries over. Everything the topology
needs is declared in one profile file per cluster (`profiles/example.yaml` is the
template) and applied by `apply.sh`.

> **How placement reaches a run.** Placement is a cluster fact, published in the contract
> (`AGENTSYSPERF_SANDBOX_NODES`, `AGENTSYSPERF_SANDBOX_POOL`, and the driver pin in
> `AGENTSYSPERF_NODE_SELECTOR`), so a run needs no placement value. Role labels are
> `agentsysperf.intel.com/<role>=true`, in the same label domain as the images label
> `agentsysperf.intel.com/images` (`docs/TOOLKIT_ONBOARDING.md` §2). The retired first-cut
> `asp.intel.com/*` labels are removed by `apply.sh`.

---

## 1. The topology

| Node | Roles | Balloons (fixed, disjoint cpusets) | Labels |
|---|---|---|---|
| platform node | platform (control plane, **result store**, gateway, ingress, dashboard, model serving) + **driver** + **router** | `driver-balloon` 192, `router-balloon` 32, `vllm` ≤64, `reserved` 96 | `agentsysperf.intel.com/{platform,driver,router}=true` |
| sandbox node A | sandboxes (task containers, `runtime`) | `sandbox-balloon` 288, `reserved` 96 | `agentsysperf.intel.com/sandbox=true` |
| sandbox node B | sandboxes | `sandbox-balloon` 288, `reserved` 96 | `agentsysperf.intel.com/sandbox=true` |

**Measured, not argued.** What limits a ladder on such a cluster is sandbox start-up, and
that is each node's containerd (§5, mistake 9). No role is short of CPU. So the subject,
the task pods, gets both sandbox nodes, and the roles that serve it share the platform
node. Measured per role at N=128, read from each pod's own cgroups:

| Role | Cores (mean) | Memory peak | Throttled |
|---|---|---|---|
| driver | 4.4 | 35.5 GB (~280 MB per slot) | — (no quota) |
| router, all 28 replicas | 0.11–0.21 | 1.6 GB | 0% |
| store | 0.03 | 0.5 GB | — |
| sandboxes | 9.6–21.5 | 19 GB | 0% |

One sandbox node against two, the same ladder (replay, 10 tasks, 3.0 per slot):

| N | Sandbox start, p50: one node | two nodes (A / B) | Throughput: two nodes over one |
|---|---|---|---|
| 64 | 29.2 s | 5.0 / 3.0 s | 1.4× |
| 128 | 67.2 s | 21.0 / 13.0 s | 2.0× |
| 192 | — | 51.0 / 41.0 s | — (two nodes only) |

**N=192 needed one sandbox node's `maxPods` raised from 120 to 160** (the other's value).
At 120, 5 of 580 task pods were refused (`OutOfpods`) during churn and each then waited
out its 300 s readiness timeout, which cost the rung about a third of its throughput. At
160 the same rung ran 580/580 with no refusal. The profile declares `max_pods` per
sandbox node and `--verify` checks it; a refused pod now fails its provision in seconds
(`SandboxPodRejected`), not 300 s. The curve flattens past 128 (on two nodes, N=192 ran
about 3% more tasks per hour than N=128) because sandbox start-up on each node is still
~40–50 s p50 at N=192 (§5, mistake 9); that is the next limit, and it is per node.

**The driver balloon is the ladder's ceiling.** run-streams admits at most as many slots
as the driver has CPUs, so 192 means N ≤ 192. etcd is a systemd service and runs on
every CPU of the platform node whatever the balloons say. That is acceptable for the
driver, whose own load is recorded, and is why the subject is not on the platform node.

`apply.sh --verify` checks every one of these widths from inside a container in its role
(it reads the CPU mask, not the policy). Balloon types match on **container name**, so
those names are load-bearing: a container whose name matches nothing lands silently in
`reserved`.

## 2. Apply it

```bash
cp deploy/cluster/profiles/example.yaml deploy/cluster/profiles/<your-cluster>.yaml   # then edit
deploy/cluster/apply.sh deploy/cluster/profiles/<your-cluster>.yaml            # apply, then verify
deploy/cluster/apply.sh --verify deploy/cluster/profiles/<your-cluster>.yaml   # verify only; exit 1 on drift
```

The profile argument is required. `TOOLKIT=<path to the toolkit checkout>` is needed only
when applying the store step (it re-runs the checkout's pgvector chart with the profile's
sizing: `core/helm-charts/pgvector` in the classic toolkit, `charts/pgvector` in the public
agent-toolkit; §4 says which takes what); a `--verify` run never needs it.

`--verify` ends `MATCHES profile <sha>` or `DRIFT from profile <sha>`, and exits 0 or 1. Its
last step runs one probe pod per node and role, named like the real container so NRI puts it
in the same balloon, and reads the CPU count and the node's governor from inside it. That is
the check that matters: every other step can pass while a container lands in the wrong cpuset.

| File | What |
|---|---|
| `profiles/<cluster>.yaml` | **the one file to edit.** Node roles, balloon widths, router replicas, the gate's warm pool, store sizing, dashboard path. `profiles/example.yaml` is the template |
| `profile.py` | loads a profile, refuses an inconsistent one (a role with no balloon on its node; a pool off the sandbox nodes), finds the router the cluster runs, renders the balloons, warm pool and contract selector |
| `profile.py` | loads a profile, refuses an inconsistent one (a role with no balloon on its node; a pool off the sandbox nodes), renders the balloons, warm pool and contract selector, and says whether the balloons are its to write (§3, *Whose `node.<name>` CRs they are*) |
| `apply.sh` | applies the profile in eight steps, then verifies each against the live cluster |
| `asp-cpu-performance.service` | pins the governor across reboots (host state, so install it by hand; `apply.sh` checks it) |

**Per-role load.** Step 8 runs one role observer per node (`profile.py observer`, code in
`src/agentsysperf/streams/role_load.py`). It reads every pod's `cpu.stat` and `memory.current`
from the host's `/sys/fs/cgroup` (read-only) once a second, and names each pod's role from its
container names: `driver`, `router` (`sandbox-router` under agent-sandbox v1.x), `runtime`
(sandboxes), and the `pgvector` namespace (the store). At the end of each rung the driver asks every observer for that window, and the reading
is stored on the rung's `__nodewindow` row as `role_load`. The Streams page draws it under
**Measured per role**, with a self-check: the observer's sandbox CPU against the per-task
container readings for the same rung. That should be at or a little above 1, since the observer
sees each pod's whole life. Well below 1 means the observer missed pods, and its router number
is not to be trusted for that rung. The observer runs as `nobody`, can only list pods, and its
container matches no balloon, so it never runs inside a role it measures. It listens on
`OBSERVER_BIND` (all interfaces by default: other pods read it).

The observer also answers the **Pre-flight probe for its node** (`GET /facts`): the node's
`/proc`, `/sys` and `/usr` are mounted read-only under `/host`, and `profile.observer.perfspect`
names the PerfSpect binary, whose directory is mounted the same way (it is installed per user,
outside PATH). A dashboard running in a pod has no ssh to the nodes and the Kubernetes Node
objects say nothing about installed tools or sysctls, so before this the Pre-flight page scored
every unstated fact MISSING on nodes that had `perf` and `numactl`. Now a fact nobody read
renders as *not probed*, and the observer reads the rest.

**Hardware counters per cgroup** (`src/agentsysperf/pmu`, endpoints `/pmu/start|mark|stop` on
the observer). The observer opens `perf_event_open` counters in counting mode, scoped to a
pod's cgroup or to the node's `kubepods.slice`, nine events on every CPU with `cycles` leading
each CPU's group. No perf binary, no sampling, no capability: on the sandbox nodes
`perf_event_paranoid` is 0, which is all CPU-scoped counting needs, and the observer stays
`nobody`. Measured on one sandbox node: 3,456 descriptors open in 0.8 s, enable 50 ms, one
reading 1.2 ms, every event running 100% of its enabled time (two fixed and four general
counters fit the core PMU, nothing is multiplexed). Marks return cumulative counts and the
cgroup's own `cpu.stat` usage at the same instant, so the asker computes deltas and, from
cycles over CPU-seconds, the frequency the work actually ran at. `observer.pmu_max_sets` caps
open sets per node (default 4): each set is nine events per CPU of work at every context
switch, and sixteen would show in the numbers they explain. A set with no mark for 30 min is
closed, so a dead driver leaks nothing. The platform node stays at paranoid 4 and the driver
is not counted, by design: its IPC would describe the harness, not the workload.

Two consumers. **Characterize** runs under the `cluster` measurement profile (the density set
plus `l3_cgroup`): the layer asks the pod's node observer to open counters on the task pod the
moment `admit` closes, marks every phase boundary, and stores layer-`l3` rows scoped to the pod
(IPC, miss rates, LLC misses/s, the pod's own CPU seconds and from them the effective GHz).
The attribution guard accepts these rows without the driver's l1 figures; Hardware Analysis
shows them per phase with the CPUBound and Cache verdicts. **Ladders** open one node-scope set
per sandbox node (`kubepods.slice`) for each rung and store it next to `role_load`; Streams →
Where the CPU goes draws IPC per node and the effective clock per rung. A ladder's task runs
use the `density` profile (no PMU layer) whatever the caller gave: per-pod sets on top of the
node set shared the core PMU and every running fraction fell to 0.4-0.8 when it was tried.
On the first readings, fix-git `commit` (the verifier) on a sandbox node, every counter ran
100% of its enabled time.

**Provenance.** Every run taken as a toolkit Job records, in `runs.metadata.provenance`,
what produced it: the source ref the driver image was built from and the image the Job ran
(with the contract's beside them where it names another), the chart and Helm release that
rendered the Job, this cluster profile (`AGENTSYSPERF_PROFILE`, published by
`apply.sh`: name, content sha, git commit), the contract's placement keys, and the driver's
node. The Streams page shows it as the **Provenance** section of a ladder's configuration.
With the governor, masks and per-rung role load the run already records, a stored number
names the build and the cluster shape it was taken under.

Then run:

```bash
helm install v1 deploy/chart -n agent-sandbox-system \
  -f deploy/chart/presets/streams-replay.yaml \
  --set persistence.mode=hostPath --set nodeName=<driver-node> \
  --set persistence.hostPath.results=<store-dir> --set persistence.hostPath.harborCache=<cache-dir> \
  --set streams.replay=/work/results/fixture.jsonl \
  --set 'streams.rungs={1,8,16}'
```

## 3. Hazard: the toolkit reverts much of this

**This is the part that bites.** The toolkit's `nri_cpu_balloons` role renders per-node CRs
under the **same `node.<nodename>` name** this directory uses, and every stack deploy with
the NRI balloon policy on (`deploy_nri_balloon_policy`) runs it again. So "re-run the
toolkit" silently implies "overwrite my balloon policies".

| Toolkit action | Effect on this topology | Mitigation |
|---|---|---|
| `nri_cpu_balloons` install | **Overwrites** `node.*` CRs — `balloonTypes` and `reservedResources` are replaced wholesale by NUMA/TP-shaped balloons | re-run `apply.sh` after, with `AGENTSYSPERF_NRI_OWNER=agentsysperf` in the contract (below) |
| same, for a node its probe can't reach | **Deletes** that `node.*` CR (prunes on regex `^node\.`). The probe DaemonSet carries no control-plane toleration, so on a *tainted* control plane that node's CR is classed stale and removed | re-run `apply.sh` after |
| `nri_cpu_balloons` teardown | Deletes **every** `node.*` CR whatever created it, and strips `nri.intel.com/*` node labels | — |
| `helm upgrade nri-resource-policy-balloons` | Drops `router-balloon`/`sandbox-balloon` from the **`default`** CR: they were hand-patched and are absent from the release's values | per-node CRs take precedence, so this topology is insulated — but any node without one falls back to a `default` that lost them |
| the agent-sandbox playbook | Reverts router nodeAffinity to the inference-eligibility label, and re-applies the upstream router manifest, **resetting the replica count** | re-run `apply.sh`: it re-asserts both (neither is a toolkit variable, §6) |
| same | Resets the unpinned `python-pool` to 5 replicas, which land on any node — including the one you are measuring | set `agent_sandbox_python_warm_pool_size: 0` (§4) |
| kubespray (`cluster.yml` / `scale.yml`) | Rewrites `/etc/kubernetes/kubelet-config.yaml`, **resetting `maxPods` to its default of 110** on every node. Both sandbox nodes above are hand-set to 160; at 120, one refused 5 of 580 task pods at N=192 | `apply.sh --verify` reports the node; set `maxPods` in that file and `systemctl restart kubelet` (running pods survive) |
| toolkit pgvector deploy | `helm upgrade --install` with only `--set auth.*`: **resets the store to the chart defaults** — `max_connections` 100, 1 CPU, 1 Gi. Fails a ladder near N=90, mid-rung. The public agent-toolkit's role resets it to its `pgvector_parameters` and `pgvector_resources` instead | re-apply the sizing; on the public agent-toolkit, set both before the install (§4) |

**Rule of thumb: run `deploy/cluster/apply.sh` after every toolkit playbook, then verify the
cpusets.** A reverted topology does not fail loudly — it just quietly produces numbers from a
different machine shape.

### Whose `node.<name>` CRs they are

On an Agent Toolkit cluster the toolkit's CRs are the ones to keep: with its default
`kubernetes_cpu_policy: nri-balloons` it sizes them for its model pods, and replacing them
takes those balloons away until its next run puts its own back over these. The contract key
`AGENTSYSPERF_NRI_OWNER` (ConfigMap `asp-cluster-env` in `agent-sandbox-system`) says whose
they are. A CR the toolkit wrote is one with its role's label
`app.kubernetes.io/managed-by: nri_cpu_balloons-role` and no balloon matching a container by
name (every profile balloon does; the label alone can survive a profile's CR applied over
the toolkit's).

| `AGENTSYSPERF_NRI_OWNER` | `apply.sh` step 4 | the CPU basis a run records |
|---|---|---|
| unset, no profile node has a CR the toolkit wrote | writes the profile's CRs, as before | as before |
| unset, a profile node has one | writes nothing, and reports **DRIFT** naming the CRs and this key | `toolkit_reserved_pool` where there is no sandbox balloon and every node of the warm pool has the toolkit's CR; otherwise as before |
| `agentsysperf` | writes the profile's CRs over whatever is there (this section's re-assert) | as before |
| `toolkit` | writes nothing; step 9 checks no profile width | `toolkit_reserved_pool`: the CPU gate skips, and each node's reserved CPUs are recorded |

Without the key, a cluster this profile shaped looks, just after a toolkit re-run, the same
as a toolkit cluster, so `apply.sh` guesses neither: set `agentsysperf` once on a cluster the
profile owns, `toolkit` on one the toolkit owns. Under `toolkit` every pod without a balloon
annotation (driver, router, sandboxes and the platform's own) shares the toolkit's reserved
pool (`reservedPoolNamespaces: ["*", kube-system]`), so the roles have no cpusets of their
own. For a measurement cluster, set `kubernetes_cpu_policy: best-effort` in the toolkit and
let the profile own NRI.

## 4. Toolkit-side variables worth setting

One of these changes *is* expressible upstream, and belongs there rather than in a patch.
In the toolkit repository, `core/inventory/metadata/vars/inference_agent_sandbox.yml`:

```yaml
# Stop the unpinned pool drifting onto measured nodes. Pinned pools are declared
# in the profile (sandbox_pool) instead.
agent_sandbox_python_warm_pool_size: 0
```

The result store's sizing is expressible upstream too, but only in the public
agent-toolkit 2.x. `apply.sh` upgrades the checkout's own pgvector chart with the
profile's `store` block: the server settings as `postgresql.parameters`, and the CPU and
memory. What then holds it depends on the toolkit:

| Toolkit | Chart `apply.sh` upgrades | A toolkit deploy of pgvector |
|---|---|---|
| classic | `core/helm-charts/pgvector` | its controller passes only `auth.*`, so the sizing resets to the chart defaults: re-run `apply.sh` |
| public agent-toolkit 2.x | `charts/pgvector` | its role passes `pgvector_parameters` and `pgvector_resources`, so the sizing resets to those: set them as below |
| public 1.x | `core/helm-charts/pgvector`, which takes no server settings: `apply.sh` applies the CPU and memory and `--verify` reports the store as drifted | raise `max_connections` in the server instead (`docs/TOOLKIT_ONBOARDING.md` §9; the setting lives in the data directory, so a stack deploy keeps it) |

On the public agent-toolkit, set both role variables in the toolkit's own config (the
environment's `config.agent-toolkit.yaml`) **before the install**, to the profile's `store`
block:

```yaml
pgvector_parameters:   # whole: it replaces the role's default {}, it is not merged into it
  max_connections: 600
  shared_buffers: 1GB
pgvector_resources:    # whole too: a value with only limits drops the requests
  requests: {cpu: "1", memory: 2Gi}
  limits: {cpu: "8", memory: 8Gi}
```

Each replaces its default whole, so name every setting you want. Set after the install,
they take effect only when the toolkit's pgvector role runs again, which restarts the store
and aborts a run in flight; until then `apply.sh` is what holds the sizing.

## 5. Mistakes kept as warnings

1. **"The pod will see the node's CPUs."** It will not. A container matching no balloon type
   lands in the catch-all `reserved` pool and is sized **from its CPU request**: at the driver
   chart's default `2200m` that measured **4 CPUs**, which capped `run-streams` at N=4 with
   `the maximum that would pass every slot-count gate here is 4 (set by affinity_cpus)`.
   Widening the request is not the fix either — `reserved` was only 12 CPUs wide in total,
   shared with every other unmatched pod on the node.
2. **Sizing `reserved` on the platform node by what AgentSysPerf needs.** It is where the
   apiserver, etcd, ingress, gateway *and the pgvector result store* live, because none of
   them matches a balloon type. Before this change they shared **13 CPUs** while 352 sat idle
   in `router`/`sandbox` balloons for roles that node does not run — `minBalloons: 1`
   pre-creates a balloon on every node whether or not anything matches it. A starved store is
   a run that aborts rather than half-persisting.
3. **`AGENTSYSPERF_NODE_SELECTOR` is parsed as JSON, not YAML.** A YAML block mapping renders
   as `nodeSelector: Error: invalid character 'a' looking for beginning of value`. Verify any
   contract edit with `helm install ... --dry-run=server` — `helm template` cannot read the
   cluster.
4. **Naming a pool with no ready pods.** A pool name that was right on one cluster has **0**
   ready pods on a cluster with per-node pools; the run fails with `warm pool '...' has no
   ready pod`. And a pool with no ready pods *anywhere* makes the CPU admission gate fail open
   and record that it skipped. Keep a small pinned pool as its basis, and let the chart take
   the pool from the contract rather than from a literal.
5. **Assuming CPU is what limits concurrency.** A 16-wide spread rung was refused by
   `maxPods`, not CPU: `<node>: 112 pods running + 8 for this rung > maxPods 120 - 4 margin`.
   Two 104-pod warm pools had eaten the slots. Check `kubectl get node -o
   jsonpath='{.status.allocatable.pods}'` against running pods, not just CPU.
6. **Leaving the governor alone because "it's the same hardware".** One node on `powersave`
   while its peers run `performance` is a confound large enough to invert a host-versus-pod
   comparison (`TOOLKIT_ONBOARDING.md` §7 says what to hold constant). It is also *runtime*
   state that silently reverts on reboot, which is why `asp-cpu-performance.service` exists.
7. **Trusting a wide sandbox balloon to be harmless.** A task container has a 1-CPU CFS quota
   (`limits.cpu: 1`) but the 288-CPU balloon as its cpuset, so `nproc` reads 288 and torch
   starts **192** intra-op threads. Measured on `pytorch-model-recovery`'s oracle solve, in its
   own image on a sandbox node, order rotated per rep:

   | `OMP_NUM_THREADS` etc. | wall, median of 5 | throttled periods |
   |---|---|---|
   | unset (torch: 192) | **> 900 s — did not finish** (n=1) | 99.7% |
   | 1 | **4.11 s** | 13.5% |
   | 2 | 4.29 s | 25.2% |
   | 4 | 4.57 s | 29.7% |

   That is a task scored 0/1 by a thread default, not by the agent. The sandbox sets the
   four BLAS/OpenMP variables to `ceil(cpus)`, which is the fastest setting measured. It does
   **not** reach `nproc`/`make -j$(nproc)`, `os.cpu_count()`, pytest-xdist's `-n auto`, or
   Go's `GOMAXPROCS`. None of the ten preset tasks uses xdist or Go (checked in the cached
   task files); widen the task set and that changes.

8. **Assuming the nodes agree on the time.** On the measured cluster one sandbox node ran
   **506 s ahead** of the other two: its `systemd-timesyncd` had no `NTP=` line and fell back
   to a public pool over IPv6, which that network could not reach, so it had never
   synchronised. Anything that joins timestamps across nodes reads the wrong window on a
   skewed node. The role observers are asked for "the last D seconds, ending E seconds ago",
   so each answers on its own clock and is immune. Each rung records every node's
   `clock_skew_s`, and `apply.sh --verify` fails a node whose clock falls outside the deploy
   host's. Check `timedatectl show -p NTPSynchronized` on every node, and give every node
   the same reachable `NTP=` server in `/etc/systemd/timesyncd.conf`.

9. **Blaming the CPU for slow sandbox starts.** At N=128 on one sandbox node, a task pod took
   65 s to get its container running. No role was short of CPU and nothing was throttled. The
   time was inside containerd: CreateContainer p50 19 s and StartContainer p50 17 s, with 126
   calls in flight. That is about 8 CRI calls a second per node, whatever its CPU budget. The
   NRI balloons plugin was busy 4% of the burst, systemd and the NVMe were idle, and the
   kubelet was not queuing. Capping containerd's Go runtime (`GOMAXPROCS=32`, against the 384 it
   picks by default) halved its GC contention but gained only 12% in one run, so it is not
   adopted. The limit is per node, which is why sandboxes go on two nodes (§1).
10. **Setting Go runtime variables on containerd.** containerd's shims and runc inherit its
   environment. `GODEBUG=gctrace=1` made every new shim print a GC line where containerd reads
   the shim's socket address, and **every new container on the node failed to start**. After
   any containerd restart, wait for the NRI plugin to be ready before starting containers.
   Until it reconnects, new containers get no balloon: `apply.sh --verify` saw 384 CPUs where
   the balloon gives 288.
11. **Reading readiness timeouts at high N as slow starts.** The 30 timeouts at N=128 were 30
   `OutOfpods` rejections. With three tasks per slot, a finished task's pod is still
   terminating when the next one is created, so the node passes `maxPods` for a moment. The
   pod-slot gate counts only running pods, and the driver then waits its full 300 s for a pod
   the kubelet already refused. Both are fixable; until they are, keep each sandbox node's
   share of N well under its `maxPods`.

## 6. Not expressible yet — upstream asks

Four gaps mean this topology cannot currently be declared, only re-applied:

- **`nri_cpu_balloons` has no override hook.** Its `balloonTypes` are the stdout of
  `files/gen-balloon-types.py`, which models only NUMA/thread-pool shapes selected by *pod
  annotation*; it has no concept of a container-name match, of `minCPUs == maxCPUs`, or of a
  node *role*. Its per-node template also hardwires the `cpuset:` form of
  `reservedResources`, so a count is not expressible. **Ask:** an
  `nri_extra_balloon_types` / per-node override merged into both templates.
- **No list-shaped warm-pool variable.** The playbook creates exactly one pool from two
  scalars, with no `nodeSelector`. **Ask:** `agent_sandbox_warm_pools` as a list of
  `{name, node, replicas}`.
- **No router placement variable.** The agent-sandbox playbook pins the router to the
  inference-eligibility label on every run. **Ask:** a variable for the router's node
  affinity, so the role label can be declared rather than re-applied.
- **No router replica variable.** 28 lives only in prose; a re-run takes it back to the
  upstream manifest's default. **Ask:** `sandbox_router_replicas`.

On the AgentSysPerf side:

- Placement is published in the contract (`docs/TOOLKIT_ONBOARDING.md` §2). `apply.sh`
  writes the profile's driver pin, sandbox nodes and pool into it, and re-asserts them after
  anything rewrites the ConfigMap. It states the contract version
  (`AGENTSYSPERF_CONTRACT_VERSION=1`) where none is, and refuses, before changing anything,
  a contract of another major.
- **The dashboard's experiments follow the contract** — the launcher passes the whole
  ConfigMap to the chart as `toolkit.clusterEnvValues` (`src/agentsysperf/launch/k8s_jobs.py`), so
  an experiment started from the page lands where a CLI run does. It renders the chart baked
  into the dashboard image, so after a chart change rebuild the images before trusting it.
  The page shows where the Job will run before Start, and the driver holds the cluster-wide
  experiment Lease, so a shell's `helm install` and the page refuse each other
  (`docs/TOOLKIT_ONBOARDING.md` §5).
