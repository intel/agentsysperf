# The dashboard: image and Helm chart

> **Reference implementation only.** The AgentSysPerf dashboard is a sample UI provided for
> demonstration and evaluation. It is not part of the supported AgentSysPerf product, which is
> the command-line tool. It has no authentication of its own and is not intended for
> production use. If you deploy it, you are responsible for securing it, for example behind
> ingress-nginx basic-auth or your platform's gateway, and for restricting network access.

`deploy/dashboard/` packages the Streamlit dashboard (`multinode_demo.py`) as an image
([`Dockerfile`](Dockerfile), built from the repository root) and serves it from a
Kubernetes Deployment ([`chart/`](chart/)). The dashboard **runs nothing by itself**: it
reads the result store the driver writes and, only when switched on, starts reviewed
experiment presets as Jobs through the driver chart.

```bash
sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
  -f deploy/dashboard/Dockerfile -t agentsysperf-dashboard:2.0.0 .
kubectl create namespace agent-sysperf
htpasswd -nb demo '<password>' > /tmp/auth     # or: printf 'demo:%s\n' "$(openssl passwd -apr1 '<password>')"
kubectl -n agent-sysperf create secret generic asp-demo-auth --from-file=auth=/tmp/auth && rm /tmp/auth
sudo install -d -o 10001 -g 10001 /var/lib/agentsysperf     # on the node that runs the pod
helm install agent-sysperf deploy/dashboard/chart -n agent-sysperf \
  --set ingress.host=<host> --set ingress.basicAuth.secretName=asp-demo-auth
```

**The chart refuses to render an Ingress without a login.** The app has none, so the
Ingress's basic-auth (ingress-nginx's) is the only one the chart can give it. Without
`ingress.basicAuth.secretName` the choices are `ingress.enabled=false` (reach it through a
port-forward, or through a gateway that signs people in) or, on a closed lab
network only, `ingress.allowAnonymous=true`, which serves every stored result to anyone
who can reach the host and is refused with a launcher. The chart adds no certificate:
TLS for the host is yours, and over plain HTTP the basic-auth password travels in the
clear.

**The pod runs as a non-root user.** Under the default `hostPath` that is the image's own
user, `10001:10001`, so the directory has to be that user's before the pod starts (the
`install -d` line above; the kubelet would create it as root, and the pod then stops
with a message saying so). For a store someone else owns, set
`persistence.hostPathRunAs` to its owner. Root is `persistence.hostPathRunAs=0:0`, by
name only.

Build on the node that runs the pod, as root, into containerd's `k8s.io` namespace: that
is the one the kubelet reads, it belongs to the rootful containerd (without `sudo`,
nerdctl looks for a rootless one and fails), and a plain `nerdctl build` or `docker
build` stores the image where the kubelet cannot see it. The tag is the release's, which
`image.tag` defaults to; the build argument is the image's revision label. The dashboard
is then served at `https://<host>/agent-sysperf/` (`baseUrlPath`; empty serves at the
host root). `docs/TOOLKIT_ONBOARDING.md` §2 installs it against the cluster contract.

## Values

| Value | Default | Meaning |
| --- | --- | --- |
| `image.repository`, `image.tag`, `image.pullPolicy` | `agentsysperf-dashboard`, `""` (the chart's `appVersion`), `IfNotPresent` | the image built above |
| `baseUrlPath` | `agent-sysperf` | Streamlit path prefix (no ingress rewrite) |
| `theme` | `dark` | the colour theme a viewer sees first |
| `service.port` | `7870` | the Streamlit port |
| `networkPolicy.enabled`, `networkPolicy.from` | `true`, ingress-nginx's controller pods in namespace `ingress-nginx` | who may connect to that port. The login is the controller's basic-auth on the Ingress, and the app has none, so only the controller may reach the pod. Serving through another proxy (an Envoy Gateway route, say)? Name its pods in `from`. The launchers refuse to render with this off |
| `ingress.enabled`, `ingress.className`, `ingress.host` | `true`, `nginx`, `api.example.com` | set `host` to the cluster's name; the annotations give Streamlit's WebSocket the long timeouts it needs |
| `ingress.basicAuth.secretName` | `""` | an nginx basic-auth Secret (an htpasswd line under key `auth`). **Required** while the Ingress is on, unless `ingress.allowAnonymous`; always required with `launch.jobs.enabled` (or `launch.jobs.gatewayLogin`) |
| `ingress.allowAnonymous` | `false` | `true` serves the dashboard through the Ingress with **no login**: anyone who can reach the host reads every stored result. For a closed lab network only; refused with either launcher |
| `postgresql.url` / `postgresql.urlSecret.{secretName,secretKey}` | `""` / `""`, `dsn` | the store to read; the Secret form keeps the password out of the values. Injected as `AGENTSYSPERF_STORE_URL`. Unset, the dashboard reads the SQLite `results.db` on its volume |
| `persistence.mode` | `hostPath` | `hostPath` (a node directory, created if absent), `pvc` (a chart-owned claim of `persistence.size` `5Gi` on `persistence.storageClass` `local-path`, or your own `persistence.existingClaim`), or `ephemeral` (`emptyDir`, for a PostgreSQL-backed UI) |
| `persistence.hostPath` | `/var/lib/agentsysperf` | with `hostPath`: point it at the operator's own store (for example `/home/<user>/.agentsysperf`) to show runs written there, and pin `nodeName` to that node |
| `persistence.hostPathRunAs` | `10001:10001` | with `hostPath`: the `uid:gid` the pod runs as, the directory's owner on the node, so the dashboard can read and write it. The default is the image's own non-root user, so give it the directory first (`sudo install -d -o 10001 -g 10001 <dir>`); a directory it cannot write stops the pod with a message saying so. `0:0` is root with root's default capabilities and has to be asked for (it was the default before 2.0.0rc8) |
| `podSecurityContext`, `securityContext` | non-root `10001:10001`, no privilege escalation, no capabilities, `RuntimeDefault` seccomp | how the pod runs under `pvc` and `ephemeral` |
| `launchEnabled` | `false` | the in-pod "Run an experiment" launcher for **host** runs; see below |
| `launch.jobs.enabled` | `false` | the cluster experiments (Jobs through the driver chart); needs `ingress.basicAuth.secretName` and an ingress-nginx IngressClass named `ingress.className` on the cluster, or `launch.jobs.gatewayLogin` (below) |
| `launch.jobs.gatewayLogin` | `false` | `true` where a gateway in front of the dashboard signs people in; the Ingress and basic-auth checks are skipped, and the chart's Ingress must be off (below) |
| `launch.jobs.namespace` | `agent-sandbox-system` | where the Jobs are created |
| `launch.jobs.liveModel` | `""` | a gateway model the live-agent choice may call; empty hides that choice |
| `launch.jobs.replayFixture` | `""` | path, inside the driver pod, of a replay fixture you recorded; empty hides the ladder |
| `rbac.nodeReader` | `true` | read-only `get/list` on nodes, so the Cluster pages can list nodes from inside the cluster |
| `fullnameOverride` | `""` | the name of the Deployment, Service, Ingress, ServiceAccount and claim; empty, `<release>-agentsysperf-dashboard`. What a release creates outside its namespace (the node-reader ClusterRole and binding, the launch Role) is `<namespace>-<release>-dashboard-…` whatever this says, so two dashboards can share a cluster |
| `envFrom`, `extraEnv` | `[]` | e.g. the toolkit's `asp-cluster-env` ConfigMap (Grafana and Langfuse URLs), or `AGENTSYSPERF_DASH_EXCLUDE_RUNS` |
| `nodeName`, `nodeSelector`, `tolerations`, `resources`, `podAnnotations` | | the usual placement knobs |

## The two launchers, and why both are off

**`launchEnabled` (host launcher).** The dashboard's "Run an experiment" page can start a
benchmark *in its own pod* through `scripts/asp_launch.sh`. It is unauthenticated and sits
on a shared ingress host, so `false` pins it off in the pod (`AGENTSYSPERF_LAUNCH=off`).
The launcher's own switch is a sentinel file, `launch_enabled`, under `$AGENTSYSPERF_HOME`,
which under the default `hostPath` is the *node's* file: a `touch` for a local demo would
otherwise also arm the ingress-exposed pod. `true` touches that file on start.

**`launch.jobs.enabled` (cluster experiments).** The page offers a closed table of
experiments (`src/agentsysperf/launch/packages.py`): characterize a task, a concurrency
ladder, a smoke test, each with a few choices from closed lists. The browser never sends a
command, task name or node; the dashboard renders the driver chart baked into its image
(`AGENTSYSPERF_CHART_DIR`) with `helm template` and creates the Job, so it lands exactly
where `helm install` from a shell would. The chart **refuses to render this unless the
login is enforced**: a button that starts cluster work is not served without one. That
takes `ingress.basicAuth.secretName`, the Ingress on (`ingress.enabled`), and on the
cluster an IngressClass named `ingress.className` whose controller is ingress-nginx's
(`k8s.io/ingress-nginx`), because only ingress-nginx reads the basic-auth annotations.
Helm looks the class up at install, so `helm template` and a client-side `--dry-run`
refuse it too (`--dry-run=server` looks it up). On a cluster served only through a
Gateway, nothing in this chart enforces that login, and the chart refuses unless the
gateway does: where it signs people in on the dashboard's route (the Intel Agent
Toolkit's Keycloak sign-on), set `launch.jobs.gatewayLogin=true`, turn the chart's Ingress off
(`ingress.enabled=false`), and name the gateway's proxy pods in `networkPolicy.from`. The Ingress checks are then skipped; the chart cannot
see the gateway, so whoever sets it vouches for its login. The pod admits only the ingress controller
(`networkPolicy`), so the login cannot be skipped by reaching the Service from inside the
cluster; both launchers refuse to render with that policy off. Its ServiceAccount gets a Role in `launch.jobs.namespace`
with: Jobs create and delete; pods, logs and Sandboxes read; the contract ConfigMap and
the experiment Lease read; Secrets none. Both launchers also refuse an empty
`networkPolicy.from`, which Kubernetes reads as every pod.

**With `launch.jobs.gatewayLogin`, the login is the platform's, and this chart checks none
of it.** Whoever turns it on provides all of this:

- **A route to the dashboard through the gateway, installed together with its sign-in
  policy.** The policy admits only the people who may start cluster work. On Toolkit
  Manager v2.0.0, a route with no policy of its own falls back to the gateway's policy,
  which checks an inference token and not a sign-in.
- **In an Istio ambient mesh, the mesh's port opened to the gateway alone.** There the
  gateway's connections arrive on TCP 15008, not on the dashboard's port, and this
  chart's policy opens only the dashboard's port. So `networkPolicy.from` alone admits no
  one, the gateway included. A second NetworkPolicy on the dashboard's pod has to open
  TCP 15008 to the same proxy pods, as the toolkit's `headlamp-gateway-only` does for
  Headlamp. Opened to everyone, every pod in the mesh reaches the Start button without a
  login.
- **The gateway's own proxy pods named, not every Envoy pod.** In `envoy-gateway-system`,
  `app.kubernetes.io/name: envoy` also matches the inference gateway's proxy; add
  `gateway.envoyproxy.io/owning-gateway-name`.

The chart does not look for the route, its policy or the second NetworkPolicy, at install
or before a start: if one is missing or wrong, the Start button stays on. A run started
from the page records the client's address, not who signed in.

```bash
htpasswd -nb demo '<password>' > /tmp/auth     # or: printf 'demo:%s\n' "$(openssl passwd -apr1 '<password>')"
kubectl -n agent-sysperf create secret generic asp-demo-auth --from-file=auth=/tmp/auth && rm /tmp/auth
helm upgrade agent-sysperf deploy/dashboard/chart -n agent-sysperf --reuse-values \
  --set launch.jobs.enabled=true --set ingress.basicAuth.secretName=asp-demo-auth
```

One experiment runs at a time, cluster-wide: the driver holds Lease `asp-experiment` in
the launch namespace while it runs, so a second start, from the page or from a shell, is
refused with the holder's run id, or a fan-out Job's name (`docs/TOOLKIT_ONBOARDING.md` §5).

## Behind a reverse proxy

Streamlit needs its WebSocket. A WebSocket-aware proxy or a direct ingress needs
nothing. Behind an Apache reverse proxy, enable `proxy_wstunnel` and add the WebSocket
rule for `/agent-sysperf/_stcore/stream` **before** the general `/agent-sysperf/` rule:

```apache
ProxyPass        /agent-sysperf/_stcore/stream ws://<cluster-ingress>/agent-sysperf/_stcore/stream
ProxyPassReverse /agent-sysperf/_stcore/stream ws://<cluster-ingress>/agent-sysperf/_stcore/stream
ProxyPass        /agent-sysperf/ http://<cluster-ingress>/agent-sysperf/
ProxyPassReverse /agent-sysperf/ http://<cluster-ingress>/agent-sysperf/
```

## What the pages read

Every page reads the store (`AGENTSYSPERF_STORE_URL`, else `$AGENTSYSPERF_HOME/results.db`,
mounted at `/data`). The Cluster pages additionally read Node objects through
`rbac.nodeReader`, and the per-node facts a host probe needs (sockets, cores, NUMA,
microcode, installed tools) from the role observers when `deploy/cluster/` is applied;
without them those facts render as *not probed*, never as zero. Links to Grafana and
Langfuse come from `AGENTSYSPERF_GRAFANA_URL` and `AGENTSYSPERF_LANGFUSE_UI_URL`
(`envFrom` the contract, or `extraEnv`).
