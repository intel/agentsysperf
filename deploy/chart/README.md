# `agentsysperf-driver` — the containerized driver as a Helm chart

Runs `agentsysperf` as a Kubernetes Job, with the ServiceAccount, RBAC and volumes it
needs. This is the **in-cluster** path; the host path (the CLI in a shell on a node)
needs none of this. How to deploy and run either is
[`docs/KUBERNETES.md`](../../docs/KUBERNETES.md).

> **On an Enterprise Agent Toolkit cluster** this chart runs both `agentsysperf run` and
> `agentsysperf run-streams` as Jobs with no cluster-specific values: `toolkit.enabled`
> (set by every preset in [`presets/`](presets/)) reads the cluster contract, made once
> per cluster — ConfigMap `asp-cluster-env` plus Secrets `asp-pg-dsn` / `asp-litellm-key`.
> How to make it, and the presets, are in
> [`../../docs/TOOLKIT_ONBOARDING.md`](../../docs/TOOLKIT_ONBOARDING.md).
> Without the toolkit the chart's defaults are standalone (a synthetic smoke run).

## What it covers, and what it deliberately does not

| Covered | |
| --- | --- |
| ServiceAccount + the full RBAC set | the same grants as [`../driver/rbac.yaml`](../driver/rbac.yaml), parameterized — not new ones |
| Results + harbor-cache PVCs | from [`../driver/pvc.yaml`](../driver/pvc.yaml), annotated `helm.sh/resource-policy: keep` |
| One driver run as a Job | `run.args`, `run.command`, `run.defaultModel` (a preset's fallback model, the contract's `AGENTSYSPERF_LLM_MODEL` in its place), the image, env and volumes |
| A `run-streams` ladder as a Job | `streams:` — rungs, tasks, replay fixture (one you recorded, mounted into the pod; the image ships none), placement `pinned` / `spread`; per-slot requests, no CPU limit |
| The agent-toolkit contract | `toolkit:` — image, ServiceAccount, placement and env from `asp-cluster-env`; store and LLM key from Secrets |
| N concurrent driver pods | `run.parallelism`, one `$AGENTSYSPERF_HOME` shard per pod |
| Three storage modes | `persistence.mode` = `pvc` (durable) · `hostPath` (writes the node's own store, so the dashboard sees it) · `ephemeral` |
| An optional PostgreSQL store | `postgresql.urlSecret` / `url` / `deploy`; with none set, the SQLite `results.db` under `persistence`. Under the toolkit, `toolkit.storeSecret` instead |

**Not covered, on purpose:**

- **The sandbox warm pool.** `SandboxTemplate`/`SandboxWarmPool` belong to the
  agent-sandbox operator (on a toolkit cluster, to its playbooks), not to the driver.
- **Node topology.** Role labels, cpuset balloons and the role observers are
  [`../cluster/`](../cluster/README.md), applied once per cluster, not per run.
- **The dashboard.** It has a chart of its own, [`../dashboard/chart/`](../dashboard/chart/);
  see [`../dashboard/README.md`](../dashboard/README.md).

## Deploying and running

Prerequisites, the run recipes (smoke test, real-agent run visible in the dashboard,
fan-out, dev mode, a `run-streams` ladder), re-running, uninstall and troubleshooting
all live in one place: **[`../../docs/KUBERNETES.md`](../../docs/KUBERNETES.md)**. They
are not repeated here, so the two cannot drift.

This file covers what the chart *is*. That one covers how to use it.

## The values worth reading before you change them

**`persistence.mode`** decides whether anyone ever sees your results. `pvc` is durable but
**invisible to the dashboard**, which reads `$AGENTSYSPERF_HOME` on the driver node;
`hostPath` writes straight into it. `hostPath` with `run.parallelism>1` is refused rather
than silently sharding rows into subdirectories no reader looks in. With `hostPath` the
two `persistence.hostPath.*` paths are required: they are the operator's own
directories, so there is no default.

**`podSecurityContext`, `securityContext`, `persistence.hostPathRunAs`** — the driver runs
as the image's non-root user (`10001:10001`) with no privilege escalation, no capabilities
and the runtime's default seccomp profile. Under `hostPath` it runs as
`persistence.hostPathRunAs` instead, the `uid:gid` that owns those directories on the node,
so it can write them; the default `0:0` runs it as root with root's default capabilities,
as before 2.0.0rc4. Set the owner's ids to run it unprivileged there too.

**`persistence.*` claims** — `helm uninstall` leaves the PVCs behind, deliberately. On a
`reclaimPolicy: Delete` class (`local-path` is one) deleting the claim **destroys the
results**, and there is no snapshot and no volume expansion. `WaitForFirstConsumer` also
means the first pod's scheduling silently pins every later pod to that node, which is
what makes persistence work and why it pulls against "schedulable anywhere". Record the
node with the run rather than assuming it is stable.

**`rbac.*`** — `rbac.imageMode` and `rbac.balloonPolicy` are separate toggles so a
pool-only deployment is not handed writes it never uses. If a pool-mode run reports
`0/1 passed` with `reward=None`, check the Role before believing the zero: a denied
SandboxClaim arrives dressed as a benchmark result.

**`sandboxEgress`** — off by default. The task pods' egress: a NetworkPolicy that lets
AgentSysPerf's task pods (`app.kubernetes.io/managed-by=agentsysperf` with
`agents.x-k8s.io/sandbox-name-hash`; never the driver) reach what it lists and nothing
else, set once on the RBAC release (`asp-runner` in `agent-sandbox-system`). Never the
cluster's resolver, which answers every internal Service name. It lists:
- `proxyCidrs` on `proxyPorts` (both or neither): the proxy, which the driver hands the
  task pods as an IP. They need no DNS behind it. Keep the ranges as narrow as its
  addresses, a /32 where it has one; whatever the proxy reaches, they reach too.
- `nameserverCidrs`: resolvers on port 53, those named in the contract's
  `AGENTSYSPERF_SANDBOX_NAMESERVERS`.
- `publicInternet`: public addresses only (no private, link-local or carrier-grade-NAT
  range), the Agent Toolkit's own containment for a cluster without it.

Enabled with nothing to list is refused (the runtime would never answer), as is the retired
`dnsCidrs`. On the Agent Toolkit, whose `eat-sandbox-pool-egress` already allows public
addresses, direct internet needs only public resolvers in the contract; behind a proxy this
policy adds the proxy. Off the toolkit nothing else selects the task pods, so their egress
is whatever the cluster gives until this is on with `publicInternet`.
The task pods also carry
`istio.io/dataplane-mode: none`, as the toolkit's own sandboxes do, so they stay out of
its ambient mesh and no ztunnel sits on their DNS or their connections.

**`streams.requireReplay`** — set by `presets/streams-replay.yaml`: a replay ladder
refuses to render until `streams.replay` names a fixture, because the shipped
`fixtures/` placeholder misses on every lookup and a miss ends the trial.

**`toolkit.storeSecret`** — the store of every `toolkit.enabled` run, and the only store
setting there: `postgresql.deploy`, `postgresql.url` and `postgresql.urlSecret` are
refused with `toolkit.enabled`, because this Secret would win over them (a bundled server
once came up beside a Job writing to the shared store). A separate store under the
toolkit is another Secret with a `dsn` key, named here.

**`postgresql.auth.password`** — only read with `postgresql.deploy=true`. Empty, the
chart mints a password per release and keeps it stable across `helm upgrade` (through
`lookup`, which `helm template` cannot exercise, so a plain template run mints a fresh
one each time).

## Upgrading

The Job is named `<release>-agentsysperf-driver-<revision>`, shortened before the revision
when a long release name would take it past 63 characters (the Job controller copies the
name into a pod label). `helm upgrade` starts a new Job and deletes the previous
revision's, with its pod and logs ([`docs/KUBERNETES.md`](../../docs/KUBERNETES.md) §8
says what that means for a run in progress).

**From a pre-release multinode build, an upgrade replaces the RBAC objects outside the
release's namespace under their new names.** They were named from the release alone, so
one release name installed in two namespaces collided on them; they are now named from
the namespace and the release:

| Object | Before | Now |
| --- | --- | --- |
| node-reader ClusterRole and ClusterRoleBinding | `<release>-agentsysperf-driver-node-reader` | `<namespace>-<release>-driver-node-reader` |
| balloon-reader Role and RoleBinding in `rbac.balloonPolicy.namespace` | `<release>-agentsysperf-driver-balloon-reader` | `<namespace>-<release>-driver-balloon-reader` |

A name longer than 63 characters keeps its suffix and as much of the rest as fits, with
8 characters of a hash of the full name, and is the same on every render of that release.
Helm creates the objects under the new names and deletes the old ones, which the release no
longer contains, so nothing is deleted by hand. The objects inside the release's namespace
(the ServiceAccount, the Role and RoleBinding, the image-mode Role) keep their names. A
`toolkit.enabled` release renders none of these, and `../driver/rbac.yaml` keeps its fixed
names.

**From a pre-release multinode build, the presets and a `streams` Job name the engine
the 2.0 way:** `--engine k8s-sandbox` in `run.args` and `AGENTSYSPERF_ENGINE=k8s-sandbox`
in a ladder's env, where they carried `--environment sandbox` and
`AGENTSYSPERF_STREAM_BACKEND=sandbox`. A driver image from before 2.0 reads neither, so
the image must be a 2.0 build: under `toolkit.enabled` the contract's
`AGENTSYSPERF_DRIVER_IMAGE` (or `toolkit.image`), otherwise `image.tag`, whose default is
the chart's `appVersion`. A values file of your own with the old spellings still selects
the same engine ([`docs/ENGINES.md`](../../docs/ENGINES.md) §3).

## Uninstall

```bash
helm uninstall asp -n agent-sandbox-system
```

Leaves both PVCs (see above). To remove them and the measurement history with them:

```bash
kubectl -n agent-sandbox-system delete pvc asp-agentsysperf-driver-results \
                                          asp-agentsysperf-driver-harbor-cache
```
