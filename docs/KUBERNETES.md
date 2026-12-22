# AgentSysPerf on Kubernetes

How the driver runs as a Kubernetes Job, where task sandboxes come from, where results
go, and how the dashboard is served. This page is the generic one; the guide for a
cluster built with the Intel AI for Enterprise Agent Toolkit is
[`TOOLKIT_ONBOARDING.md`](TOOLKIT_ONBOARDING.md), and the execution-engine model behind
`--engine k8s-sandbox` is [`ENGINES.md`](ENGINES.md).

There is **one** driver chart, [`deploy/chart/`](../deploy/chart/README.md)
(`agentsysperf-driver`). It does not come in variants: what changes between runs is
*values*, not charts. The dashboard has a chart of its own,
[`deploy/dashboard/chart/`](../deploy/dashboard/README.md), which runs nothing.

The chart runs the **driver** as a Job. Task sandboxes are not its business: those are
created at run time by the driver itself, as `Sandbox`/`SandboxClaim` custom resources
through the agent-sandbox router (the `k8s-sandbox` engine).

---

## 1. What the cluster must already have

AgentSysPerf creates no new Kubernetes object kinds. For the `k8s-sandbox` engine it
expects to find:

- the **agent-sandbox operator**, v0.5.0 or later (its CRs are read at `v1beta1`), with a
  router Deployment (`sandbox-router-deployment` on v0.5.x, `sandbox-router` on v1.x;
  service `sandbox-router-svc` by default) and a `SandboxWarmPool` -> `SandboxTemplate` chain
  (the warm pool is what the CPU admission gate reads, and what `--sandbox-provision pool`
  claims from);
- the router's bearer-token Secret (`sandbox-router-auth` by default; on agent-sandbox v1.x a
  ServiceAccount-token Secret named in the contract, `docs/TOOLKIT_ONBOARDING.md` §2a step 5);
- a router that waits for an answer to start longer than `AGENTSYSPERF_EXEC_POLL_ABOVE_S`
  (default 20 s) plus 5 s, and longer than 25 s, the most one request of the in-pod wait waits in the
  pod, since a task pod answers a command only when it ends; agent-sandbox v1.x's Go router
  waits 30 s as shipped, so the held readiness probe's hold stops at 25 s too
  (`docs/TOOLKIT_ONBOARDING.md` §3, *The router requirement*);
- the package indexes for the task pods: public resolvers (`AGENTSYSPERF_SANDBOX_NAMESERVERS`)
  with direct internet, or a proxy the chart's `sandboxEgress` allows by address, never the
  cluster's resolver (`docs/TOOLKIT_ONBOARDING.md` §2a). Off the Agent Toolkit,
  `sandboxEgress.publicInternet` gives the task pods the toolkit's containment;
- optionally a **PostgreSQL** server for a store shared across nodes (§4), an
  OpenAI-compatible **LLM gateway** for live-model runs, and a Prometheus Pushgateway for
  `AGENTSYSPERF_PUSHGATEWAY`.

Three things a human does once, which no chart does for you:

- make sure `kubectl` works as the user who will invoke the host CLI (the driver reads
  your `KUBECONFIG`; `kubectl get nodes` printing the node list is the whole test);
- set the **`performance`** CPU governor on the nodes that run task pods, and keep it
  there across reboots (`deploy/cluster/asp-cpu-performance.service`);
- decide which nodes run task pods, and publish it (§6) rather than typing a node name
  into every run. Placement must be deterministic for two runs to be comparable.

`deploy/cluster/README.md` goes further: a role-separated topology (driver, router and
sandboxes on different nodes, each in a fixed cpuset) for numbers that have to be
attributable to a role.

## 2. Two ways to run the same thing

**What differs is where the driver process lives and who supervises it, not the
command.** Both run the same `agentsysperf run ...` or `agentsysperf run-streams ...`
invocation, and in both the *task sandboxes* are Kubernetes pods created at run time.

| | Invoked by | Driver runs as | Supervised by | Needs the image? |
| --- | --- | --- | --- | --- |
| **Host CLI** | `agentsysperf run ...` in a shell on a node | a host process | your shell (dies with it) | no |
| **Helm chart** | `helm install ...` | a pod | the Job controller | yes |

**Host CLI.** The simplest thing that works: no image build and no Job, and results land
in `~/.agentsysperf` where the dashboard already reads them.

```bash
source .venv/bin/activate
export AWS_EC2_METADATA_DISABLED=true          # not optional; see Troubleshooting
export LITELLM_LOCAL_MODEL_COST_MAP=True       # litellm's packaged cost map, no fetch at import
agentsysperf run -b terminal-bench --engine k8s-sandbox --sandbox-provision image \
  --sandbox-node <node> --agent terminus-2 --model <provider/model> \
  --tasks fix-git,log-summary-date-ranges --timeout 300
agentsysperf run-streams --engine k8s-sandbox --sandbox-provision image \
  --rungs 1,8 --replay /path/to/your/fixture.jsonl        # a ladder (STREAMS.md)
```

**The chart.** The same run with the hardcoding replaced by values. Use it when the run
must outlive your shell, be reproducible from a values file, run N copies concurrently,
or run where no checkout exists. It buys lifecycle and reproducibility, not better
numbers.

The chart calls the CLI directly rather than through `sh -c`, so `kubectl describe`
shows which subcommand ran. A chart run's log therefore carries no end-of-run summary
script; read the result with `agentsysperf db show <run-id>`, or set
`run.command: [sh, -c]` with your own script as a single argument if you want log parity.

## 3. The one decision that matters: `persistence.mode`

This determines whether anyone ever sees your results.

| mode | Results go to | Dashboard sees it? | Survives the node? | Use for |
| --- | --- | --- | --- | --- |
| `pvc` *(default)* | a cluster PVC | **no** | yes | durable history, fan-out |
| `hostPath` | the node's own store directory | **yes** | no | anything you want to look at |
| `ephemeral` | `emptyDir` | no | no | smoke tests, or a PostgreSQL store |

`pvc` is the default because it is the safe one, but **`hostPath` is what you want when
the point of the run is to see it in the dashboard.** It writes straight into the store
the dashboard and `agentsysperf analyze` already read, so there is no import step. With
`hostPath` both `persistence.hostPath.results` and `persistence.hostPath.harborCache`
are **required** (they are the operator's own directories, which the chart does not
create), and so is `nodeName`: a hostPath follows the pod, and without the pin a run can
write to a different node's home than the one serving your dashboard.

All of that is about the SQLite `results.db`. Name a PostgreSQL store (next section) and
the rows go to the server instead, so every dashboard reading that server sees them
whatever the mode; `persistence` then only holds the harbor cache and artifacts. Every
toolkit preset uses `ephemeral` for exactly that reason.

## 4. The result store: SQLite unless you name a PostgreSQL

With no `postgresql` values the driver writes the SQLite `results.db` under
`$AGENTSYSPERF_HOME`. That needs nothing and is what every recipe below uses. To write to
PostgreSQL instead, set exactly one of:

| value | for |
| --- | --- |
| `postgresql.urlSecret.secretName=<secret>` | a server whose DSN lives in a Secret (key `dsn` by default). The password stays out of the values and the pod spec. On a toolkit cluster the Secret is `asp-pg-dsn`. |
| `postgresql.url=postgresql://...` | any other server. The password is then in the values and the Job spec; prefer a Secret. |
| `postgresql.deploy=true` | a single-pod server the chart brings up itself, for a standalone run. Not HA. Its password is minted per release unless `postgresql.auth.password` is set, kept in the chart's own Secret and handed to the Job as `PGPASSWORD`. |

**Under `toolkit.enabled`** (every preset sets it) the store is the toolkit's Secret,
`toolkit.storeSecret` (`asp-pg-dsn`, key `dsn`), and the chart refuses all three values
above: that Secret would win over them, so the rows would not go where they say, and
`postgresql.deploy=true` would bring up a server nothing writes to. To keep a run's rows
out of the shared store, put another database's URL in a Secret under key `dsn` and pass
`--set toolkit.storeSecret=<that Secret>`. The chart's own server is for a standalone
install, with `toolkit.enabled=false`.

`AGENTSYSPERF_STORE_DSN` in `extraEnv` also works and wins over all three. Once a DSN is
set, **an unreachable server aborts the run**; it never falls back to the file, because a
run that silently wrote somewhere else would look like a run whose rows vanished. Both
images include psycopg (the `postgres` extra); from a checkout, `pip install -e
'.[postgres]'`. psycopg is LGPL-3.0, which is why it is an extra and not core.

Two drivers that share a store must not share a `--run-id`: the second is refused rather
than allowed to overwrite the first, and the refusal comes when it writes. A driver's
host identity is its hostname, which in a pod is the pod name, so re-running one
`--run-id` from a new pod is refused too; if it really is the same driver, set
`AGENTSYSPERF_HOST_ID` to the recorded host.

## 5. Prerequisites for the chart

1. **The image**, built on the node from the **repo root**, into containerd's `k8s.io`
   namespace, which is the one the kubelet reads. That namespace belongs to the rootful
   containerd, hence `sudo`; without it nerdctl looks for a rootless containerd and fails:
   ```bash
   sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
     -f deploy/driver/Dockerfile -t agentsysperf-driver:2.0.0 .
   ```
   The tag is the release's, which `image.tag` defaults to (the chart's `appVersion`); a
   build of other source wants a tag of its own and `--set image.tag=<it>`, so an image
   already on the node is not silently replaced. The build argument becomes the image's
   revision label, and every run the image drives records it in
   `runs.metadata.provenance` as `source_ref`, with the image the Job ran as
   `driver_image`; where the cluster contract names another build or image, the
   contract's is kept beside them as `contract_source_ref` / `contract_driver_image`
   (`db show` and the Markdown report print all four; a chart before 0.2.4 passed only the
   contract's image, so a run it started names that one, as `contract_driver_image`, and
   no `driver_image`). It names the nearest release tag
   (`v<version>`), the commits since it and the commit (`v2.0.0rc1-5-g4567cdef`), or the
   commit alone where no release tag is reachable, with `-dirty` for uncommitted
   changes; `--match 'v[0-9]*'` keeps any other tag in the clone (an archive's) from
   naming the build. A plain `nerdctl build` (namespace `default`) or `docker build`
   stores the image where the kubelet cannot see it. `image.pullPolicy` is `Never` by
   default to match. Skip this only if you use
   `devRepoMount` (recipe 4). No replay fixture is baked in: `fixtures/` holds a format
   placeholder whose every lookup misses, so a replay ladder mounts a fixture you recorded
   (§7).
2. **The operator and router** from §1.
3. **Secrets**, for the runs that need them:
   ```bash
   kubectl -n agent-sandbox-system get secret sandbox-router-auth      # the router token

   # LLM credentials for a live-agent run; the names are yours to choose
   kubectl -n agent-sandbox-system create secret generic agentsysperf-llm-creds \
     --from-literal=OPENAI_API_KEY=... --from-literal=OPENAI_API_BASE=https://<gateway>/v1
   ```

Always read what you are about to apply. It costs nothing:

```bash
helm template asp deploy/chart -n agent-sandbox-system | less
helm install  asp deploy/chart -n agent-sandbox-system --dry-run=server
```

## 6. Placement and the cluster contract

The chart reads a ConfigMap, `asp-cluster-env` by default, when `toolkit.enabled=true`:
the driver image and ServiceAccount, where task pods go (`AGENTSYSPERF_SANDBOX_NODES`,
`AGENTSYSPERF_SANDBOX_POOL`), the driver's node selector, and the router, gateway, store
and Pushgateway addresses the driver reads at run time. You create it once per cluster
(`TOOLKIT_ONBOARDING.md` §2). Without it, every preset's values can be given
with `--set`, and `--sandbox-node` / `streams.nodes` pin the task pods.

`helm template` cannot read the cluster, so a `toolkit.enabled` render needs
`--dry-run=server`, or the same keys passed as `toolkit.clusterEnvValues`.

## 7. Recipes

### Recipe 1: smoke test (no LLM, no router, no network)

Proves the chart's plumbing: RBAC, volumes, env, Job lifecycle. Proves nothing about
benchmarking.

```bash
helm install asp deploy/chart -n agent-sandbox-system
kubectl -n agent-sandbox-system logs -f job/asp-agentsysperf-driver-1
```

### Recipe 2: a real agent run, visible in the dashboard

The reason `hostPath` mode exists.

```bash
helm upgrade --install asp deploy/chart -n agent-sandbox-system \
  --set persistence.mode=hostPath \
  --set nodeName=<dashboard-node> \
  --set persistence.hostPath.results=<home>/.agentsysperf \
  --set persistence.hostPath.harborCache=<home>/.cache/harbor \
  --set-json 'extraEnv=[
    {"name":"OPENAI_API_KEY","valueFrom":{"secretKeyRef":
      {"name":"agentsysperf-llm-creds","key":"OPENAI_API_KEY"}}},
    {"name":"OPENAI_API_BASE","valueFrom":{"secretKeyRef":
      {"name":"agentsysperf-llm-creds","key":"OPENAI_API_BASE"}}}]' \
  --set-json 'run.args=["run","-b","terminal-bench","--engine","k8s-sandbox",
    "--sandbox-provision","image","--sandbox-node","<sandbox-node>",
    "--agent","terminus-2","--model","<provider/model>",
    "--tasks","fix-git,log-summary-date-ranges","--timeout","300"]'
```

Then watch it, and read the result:

```bash
kubectl -n agent-sandbox-system logs -f job/asp-agentsysperf-driver-1
agentsysperf db ls | head                # on the node named above; newest run first
agentsysperf db show <run-id>            # tasks + measurement-layer coverage
streamlit run multinode_demo.py --server.port 7870 --server.address 0.0.0.0 --browser.gatherUsageStats false
```

**Node-level hardware counters from a pod.** `perf` only ever sees the host it runs on,
and the Kubernetes API cannot start a process on a node, so a driver pod reaches a
node's PMU one of two ways:

- `--measurement-profile cluster`: the task pod's own cgroup is counted on its node by
  the role observer (`deploy/cluster/README.md`). Attributable at any concurrency.
- From a host run only (the driver image has no ssh client),
  `AGENTSYSPERF_L3_HOST=<agent-node-ip>`: `l3_perf` runs `perf stat` over
  ssh on that node. It must be an IP: node hostnames do not resolve through cluster DNS
  from inside a pod. Leave it out and the run still completes, reporting empty L3
  records. `AGENTSYSPERF_L3_TARGET` narrows what is counted (`cgroup:<path>` for one
  cgroup; unset means node-wide); `self` would count the harness, so with a remote host
  set the layer stands down instead.

A local `perf stat -a` on the driver node describes the *harness*, not the workload:
on one measured cluster it read IPC 1.53 and 62.9% cache misses against the workload's
own 5.51 and 9.1%, enough to flip every `CPUBoundAnalyzer` verdict. Sampling the wrong
node does not blur the answer, it inverts it.

`AGENTSYSPERF_SANDBOX_PROXY_ENV=true` copies the driver's `*_proxy` variables into
image-mode task pods. It is off by default because it changes the *task's* environment:
a verifier that could not reach the network now can, so pass rates move between runs
that differ in nothing a reader can see. It is recorded on the provision row. A proxy
URL carrying credentials is refused rather than copied.

### Recipe 3: fan-out, N concurrent driver pods

`completionMode: Indexed`, and each pod gets its own
`$AGENTSYSPERF_HOME=/work/results/shard-$SHARD`, so N pods share one volume without two
SQLite writers. With a PostgreSQL store all N write to one database. Each pod's minted
run id ends in `_shard<N>` from `JOB_COMPLETION_INDEX`, because pods that start in the
same second would otherwise mint the same one. **Do not pass `--run-id` in `run.args`
here:** every pod would get the same id, and all but the first would be refused at the
end of their run.

```bash
helm upgrade --install asp deploy/chart -n agent-sandbox-system \
  --set run.parallelism=4 \
  --set-json 'run.args=["run","-b","terminal-bench","--engine","k8s-sandbox",
    "--sandbox-provision","image","--tasks","fix-git","--agent","noop",
    "--measurement-profile","density","--timeout","600"]'
```

This is a **capacity** result, not a concurrency-ladder result: driver pods are
scheduler-placed, task pods are not CPU-pinned, and the `density` profile carries no
PMU layer at N>1 by design. Do not plot it on the same axis as a `run-streams` ladder.
`hostPath` with `parallelism>1` is refused by the chart rather than silently writing
rows the dashboard cannot see; use `pvc`.

**The shards are one experiment.** A `k8s-sandbox` run holds the cluster-wide Lease
`asp-experiment` while it runs (one experiment at a time, `TOOLKIT_ONBOARDING.md` §5).
The fan-out Job sets `AGENTSYSPERF_EXPERIMENT_HOLDER` to its own name in every shard, so
the shards hold the Lease together under that name, whenever each one starts: each
records itself on the Lease (annotation `agentsysperf.intel.com/members`), a shard that
ends removes only its own entry, and the last one out deletes the Lease. Another
experiment is refused (exit 75) while any shard still runs. A killed shard cannot leave;
its entry stops counting once it has gone unrenewed for the Lease's 120 s, and a Lease
nobody renews expires after 120 s. A one-pod Job does not get the variable: its run id
holds the Lease, as on a host.

**A failed shard does not stop the others.** A shard whose task ended in an execution
error exits 1, as `agentsysperf run` does anywhere. The fan-out Job sets no Job-wide
`backoffLimit`, which would fail the Job at the first failed pod and terminate every other
shard mid-task. It sets `backoffLimitPerIndex` instead, from `run.backoffLimit` (`0`: a
failed shard is not retried, which would write its run twice), and `maxFailedIndexes`
equal to `run.parallelism`, so the other shards run to their end. The Job then ends
`Failed` with reason `FailedIndexes`, and its `status.failedIndexes` names the failed
shards:

```bash
kubectl get job <name> -n agent-sandbox-system -o jsonpath='{.status.failedIndexes}'
```

This needs Kubernetes 1.29 or later, and the chart refuses `parallelism>1` on an older
cluster: its API server drops `backoffLimitPerIndex`, and the Job would retry failed
shards instead.

### Recipe 4: dev mode, iterate without rebuilding the image

```bash
helm upgrade --install asp deploy/chart -n agent-sandbox-system \
  --set devRepoMount.enabled=true \
  --set devRepoMount.hostPath=<checkout> \
  --set devRepoMount.harborCacheHostPath=<home>/.cache/harbor \
  --set nodeName=<node-holding-the-checkout>
```

Mounts the checkout read-only, reaches it over `PYTHONPATH` (`<checkout>/src`), and runs
`python -m agentsysperf.cli`: a stock `python:3.12-slim` has no `agentsysperf` console
script.

### A `run-streams` ladder

`streams.enabled=true` turns the Job into a concurrency ladder: `streams.rungs`,
`streams.tasks`, `streams.replay` (a recorded fixture, by its path inside the pod),
`streams.placement` (`pinned` or `spread`) and `streams.nodes`. The presets under
`deploy/chart/presets/` are the worked examples; `STREAMS.md` explains the ladder, its
gates and how to read one. The Job runs `run-streams` on the `k8s-sandbox` engine with
image provisioning, set in its env (`AGENTSYSPERF_ENGINE`,
`AGENTSYSPERF_STREAM_PROVISION`) rather than as
`--engine k8s-sandbox --sandbox-provision image`. A replay ladder scores nothing
(recorded turns do not solve tasks); it measures throughput, provisioning and placement.

## 8. Re-running and uninstalling

A Job spec is immutable, so the Job name carries the release revision:
`<release>-agentsysperf-driver-<revision>`, with the part before the revision shortened
when a long release name would take it past the 63 characters of the pods' `job-name`
label. Each upgrade
starts a new Job, and Helm deletes the previous revision's Job, with its pod and logs,
because it is no longer part of the release. `kubectl get jobs` therefore shows the latest
run only; the run history is the result store (`agentsysperf db ls`). An upgrade while a
run is in progress deletes that run's Job and so stops the run: wait for it to finish,
and save its log first (`kubectl logs job/<name>`) if you want it.

```bash
helm upgrade asp deploy/chart -n agent-sandbox-system --reuse-values
helm uninstall asp -n agent-sandbox-system
```

Upgrading a release installed from an older chart, use `--reset-then-reuse-values`
(helm 3.14 and later) instead: `--reuse-values` keeps the old chart's values, which lack
the 2.0.0rc4 security context. From 2.0.0rc4 the driver and dashboard run as
`10001:10001`, so a `pvc` store an earlier release wrote, as root, needs its claims handed
over once (the claim names are in `kubectl get pvc`):

```bash
for c in <results claim> <harbor-cache claim>; do
  kubectl -n agent-sandbox-system run asp-chown --rm -i --restart=Never \
    --image=agentsysperf-driver:2.0 --image-pull-policy=IfNotPresent --overrides "$(printf '{
      "spec": {"securityContext": {"runAsUser": 0},
               "volumes": [{"name": "d", "persistentVolumeClaim": {"claimName": "%s"}}],
               "containers": [{"name": "asp-chown", "image": "agentsysperf-driver:2.0",
                               "command": ["chown", "-R", "10001:10001", "/d"],
                               "volumeMounts": [{"name": "d", "mountPath": "/d"}]}]}}' "$c")"
done
```

`helm uninstall` mid-run is safe: the driver turns SIGTERM into a sweep of its Sandboxes
(exit 143), and every Sandbox is owned by the driver pod, so the garbage collector
removes any the sweep missed. The PVCs are annotated `helm.sh/resource-policy: keep` and
**stay**. That is deliberate: on a `reclaimPolicy: Delete` class such as `local-path`,
deleting the claim destroys measurement history and there is no snapshot. Remove them
by hand only when you mean it.

## 9. The dashboard chart

> **Reference implementation only.** The AgentSysPerf dashboard is a sample UI provided for
> demonstration and evaluation. It is not part of the supported AgentSysPerf product, which is
> the command-line tool. It has no authentication of its own and is not intended for
> production use. If you deploy it, you are responsible for securing it, for example behind
> ingress-nginx basic-auth or your platform's gateway, and for restricting network access.

`deploy/dashboard/chart/` serves `multinode_demo.py` behind an ingress at
`<host>/agent-sysperf`. The chart refuses to render that Ingress without a login
(`ingress.basicAuth.secretName`, ingress-nginx's basic-auth), and the pod runs as a
non-root user. It reads the store the same way the driver writes it:
`postgresql.urlSecret` / `url` (the same keys as the driver chart), else the SQLite
`results.db` on its `persistence` volume. **The in-pod experiment launcher is off by
default** and is refused without a login. Values, RBAC and the reverse-proxy rule:
[`deploy/dashboard/README.md`](../deploy/dashboard/README.md).

## 10. Troubleshooting

| Symptom | Cause |
| --- | --- |
| `ErrImageNeverPull` | image not built on that node. `pullPolicy: Never` is intentional; build it, or use `devRepoMount`. |
| Job runs, dashboard shows nothing | `persistence.mode` is `pvc`/`ephemeral` and no PostgreSQL store is named. Only `hostPath` (or a shared server) writes where the dashboard reads. |
| Rows on the wrong host | `hostPath` with `nodeName` unset. |
| Render refuses with `persistence.hostPath.results` required | `hostPath` mode (or `devRepoMount`) without the operator's paths. There is no default: they are your directories. |
| Run blocks until `--timeout`, then fails | an unscreened Terminal-Bench task image with no `python3` (the container exits 127, the Sandbox never goes ready) or with a `python3` that has no `pip` (the bootstrap fails one step later, same timeout). Raising the timeout makes it *worse*. Screen first: `scripts/screen_task_images.sh <node> <task...>`; only `OK` is runnable. The shipped screen, `src/agentsysperf/data/tb2_screen.json`, is applied for you: a named task it failed is refused (exit 2) and a default set drops it, so this symptom means a task it does not list, or one let through by `AGENTSYSPERF_SANDBOX_SCREEN_OK` |
| `run_id '...' is already recorded by host '...'` | two drivers wrote the same run id into one shared store. Refused, not overwritten. Give each a distinct `--run-id`, or let the driver mint one; same driver in a new pod: `AGENTSYSPERF_HOST_ID`. |
| Job fails at once with a PostgreSQL connection error | a DSN is set and the server is unreachable. By design there is no fallback to SQLite. |
| `L3 perf: standing down ... target 'self'` | `AGENTSYSPERF_L3_TARGET=self` together with `AGENTSYSPERF_L3_HOST`. Use `cgroup:<path>`, or leave the target unset. |
| `... carries credentials, so it will not be copied into a task pod` | `AGENTSYSPERF_SANDBOX_PROXY_ENV` is on and the driver's proxy is authenticated. Use an unauthenticated proxy for the task pods, or leave it off. |
| `0/1 passed`, `reward=None` on a pool run | often a denied `SandboxClaim`, not a benchmark result. Check the Role (`rbac.imageMode`, `rbac.balloonPolicy`) before believing the zero. |
| `act` phase about 2 s slower per LLM call | `AWS_EC2_METADATA_DISABLED` not exactly `true`. The chart sets it; the host CLI needs it exported. |
| `--sandbox-node <node>` fails | that node does not exist on this cluster. `kubectl get nodes`, and pass one that does. |
| `toolkit.enabled: ConfigMap ... not found` | no contract on this cluster: create it (`TOOLKIT_ONBOARDING.md` §2), or install with `toolkit.enabled=false` and set the values directly (§6). `helm template` cannot read the cluster; use `--dry-run=server`. `toolkit.clusterEnvValues` does not fix an install: it stands in for the ConfigMap in a render only, and the Job still loads the ConfigMap into its environment, so without it the pod fails with `CreateContainerConfigError`. |

## 11. Known gaps

What a run on Kubernetes does not provide, so that a result is not read as covering it:

- **One model-gateway key and one mesh identity for every agent.** Every agent of a run
  calls the gateway from the driver's pod with the driver's one key; on a toolkit cluster
  every driver Job takes it from the same Secret (`toolkit.llmKeySecret`, `asp-litellm-key`
  by default). In a mesh those calls all carry the driver's ServiceAccount identity. There
  is no per-agent identity, so neither the gateway nor a mesh policy can meter, limit or
  authorize one agent apart from another.
- **Task-pod egress is whatever policy selects the task pods.** With none, the default off
  the Agent Toolkit (`sandboxEgress.enabled=false`), they have whatever egress the cluster
  gives: the cluster's DNS, unless `AGENTSYSPERF_SANDBOX_NAMESERVERS` names other
  resolvers, and private addresses, Services included. Under the toolkit's own sandbox
  policy, or with `sandboxEgress` on, they reach only what those policies list: public
  addresses, or a proxy by address and whatever that proxy reaches, and any named
  resolvers. Either way an image-mode task pod reaches a package index as it boots, because
  the runtime pip-installs its server's dependencies there, and many tasks install packages
  too.
- **Nothing limits who may connect to a task pod's runtime, off the Agent Toolkit.** An
  image-mode task pod runs the sandbox runtime on TCP 8888, on every interface and
  without authentication, and that server runs commands in the pod. The driver reaches
  it through the sandbox router, which checks the run's bearer token, but the driver
  chart ships no ingress NetworkPolicy for the task pods, so on a cluster with none of
  its own any pod on the cluster network can call the runtime directly, past the
  router. On the Agent Toolkit its own sandbox policies apply. A policy that admits
  only the router is planned for 2.0.1. Until then add one yourself: select the task
  pods as the chart's egress policy does (`app.kubernetes.io/managed-by: agentsysperf`
  and the `agents.x-k8s.io/sandbox-name-hash` label), allow ingress on TCP 8888 from
  your sandbox router's pods alone, and in an Istio ambient mesh open the mesh's port
  (TCP 15008) to the same pods.
- **No tool gateway.** On the `k8s-sandbox` engine every command an agent runs, and the
  verifier, goes from the driver through the sandbox router to the task pod, under one
  bearer token for the whole run. Nothing between them applies a per-tool policy or keeps
  a per-tool record.
