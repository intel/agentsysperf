# AgentSysPerf on an Intel Agent Toolkit cluster

**Audience:** anyone who knows basic Kubernetes (`kubectl`, `helm`). **Outcome:** both
main commands, `agentsysperf run` and `agentsysperf run-streams`, running as Jobs, with
their results on the AgentSysPerf dashboard, Grafana and Langfuse.

Two toolkit generations are covered:
- **The Intel Agent Toolkit**, the open-source one: [Toolkit Manager](https://github.com/intel/toolkit-manager) v1.2.0 and later installs the [agent-toolkit](https://github.com/intel/agent-toolkit) layer. This is §2a, for v1.2.0 and v2.0.0.
- **The classic agentic stack** (`agentic-config.cfg`, the GenAI gateway). This is §2b.

No toolkit release deploys AgentSysPerf itself, Toolkit Manager v2.0.0 included, so §2 publishes the cluster's facts by hand, once, and everything from §3 on reads only what §2 creates. `docs/COMPATIBILITY.md` lists which toolkit releases each AgentSysPerf release has been run on.

---

## 1. Prerequisites

- **A toolkit cluster with agent-sandbox v0.5.0 or later and pgvector.**
  - The sandbox router is Service `sandbox-router-svc`, and its Deployment is `sandbox-router-deployment` (v0.5.x) or `sandbox-router` (v1.x).
  - The warm pool is `python-pool`.
  - LLM-backed runs need the gateway: LiteLLM on the Intel Agent Toolkit, the GenAI gateway on the classic stack.
  - The observability stack (Grafana) and Langfuse are used when present. All of them are on by default in both generations.
- **`kubectl` and `helm` against that cluster, and a checkout of this repository on the machine you deploy from** (`git clone https://github.com/intel/agentsysperf`).
  - On a Toolkit Manager host, set `KUBECONFIG=<toolkit-manager checkout>/env/<env>/kubeconfig.yaml`.
  - Toolkit Manager puts the node's container binaries (`runc`, `ctr`, `crictl`, `nerdctl`) in `<checkout>/.kubespray/bin`, not on `PATH`.
- **Image builds on each node that will run AgentSysPerf pods** (§2): `nerdctl` with BuildKit.
  - The Intel Agent Toolkit's nodes have no BuildKit; §2a installs it.
- **CPU free on a labelled node for the task pods.** A sandbox pod requests its task's
  declared size, and a CPU-inference model can hold nearly every allocatable CPU: on one
  measured single-node cluster the model requested 271 of 287 CPUs, so every sandbox pod
  stayed `Pending` until the run hit its readiness timeout (§8). Read
  `kubectl describe node <node>` → *Allocated resources* before the sandbox checks; the
  replay ladder and `--agent noop` need no model, so they can have the node to themselves.

## 2. Install: publish the contract

Everything from §3 on reads the `asp-cluster-env` ConfigMap and two Secrets in
`agent-sandbox-system`. Make them once, from this checkout, with the steps for your
toolkit's generation.

### 2a. On the Intel Agent Toolkit (Toolkit Manager v1.2.0 and v2.0.0)

**Before the toolkit is installed**, size its pgvector for AgentSysPerf's store.
- `run-streams` needs one connection per slot plus 10. The default, 100, refuses any rung above N≈86.
- In `env/<env>/config.agent-toolkit.yaml`, set the whole dict, since a dict there replaces the default rather than merging with it:

  ```yaml
  pgvector_parameters:
    max_connections: "600"
    shared_buffers: "1GB"
  ```
- Set after the install, it applies only when the pgvector role runs again, and that restarts the store.

Then, from this checkout, against the toolkit's cluster:

```bash
export KUBECONFIG=<toolkit-manager checkout>/env/<env>/kubeconfig.yaml
NS=agent-sandbox-system

# 1. The images, built on every node that will run them (§2b says why). The toolkit's
#    nodes run containerd without BuildKit, and keep their container binaries in
#    <toolkit-manager checkout>/.kubespray/bin. Once per node: install buildkitd and buildctl
#    from a moby/buildkit release (verify its checksum) into /usr/local/bin, link that
#    nerdctl there too, and run buildkitd on its default socket with this
#    /etc/buildkit/buildkitd.toml, so builds land where the kubelet reads images:
#      [worker.oci]
#        enabled = false
#      [worker.containerd]
#        enabled = true
#        namespace = "k8s.io"
#        [worker.containerd.runtime]
#          name = "io.containerd.runc.v2"
#          options = { BinaryName = "<toolkit-manager checkout>/.kubespray/bin/runc" }
REF="$(git describe --always --dirty --match 'v[0-9]*')"
sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
  -f deploy/driver/Dockerfile    -t agentsysperf-driver:2.0 .
sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
  -f deploy/dashboard/Dockerfile -t agentsysperf-dashboard:2.0 .

# 2. The store: a database of its own on the toolkit's pgvector, owned by its app user.
#    The superuser is the Secret's POSTGRES_USER, not "postgres".
PGSU=$(kubectl -n pgvector get secret pgvector-credentials -o jsonpath='{.data.POSTGRES_USER}' | base64 -d)
APP=$(kubectl -n pgvector get secret pgvector-credentials -o jsonpath='{.data.username}' | base64 -d)
kubectl -n pgvector exec pgvector-0 -- psql -U "$PGSU" -d postgres -c "CREATE DATABASE aspdb OWNER \"$APP\""
#    The DSN goes to kubectl on stdin, never on its command line, where other users of the
#    host could read it; the password is URL-encoded on the way.
{ printf 'postgresql://%s:' "$APP"
  kubectl -n pgvector get secret pgvector-credentials -o jsonpath='{.data.password}' | base64 -d \
    | python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.stdin.read(), safe=""), end="")'
  printf '@pgvector.pgvector.svc.cluster.local:5432/aspdb'; } \
  | kubectl -n $NS create secret generic asp-pg-dsn --from-file=dsn=/dev/stdin

# 3. A non-admin LiteLLM virtual key, minted inside the LiteLLM pod (never over the edge
#    route). The master key is the pod's PROXY_MASTER_KEY. Delete by alias first: aliases
#    outlive Secrets, and newer LiteLLM refuses a duplicate. The key's metadata makes the
#    proxy skip its response cache on every call, whatever the request says. The key goes
#    straight into the Secret on stdin, with no newline after it.
kubectl -n litellm exec -i deployment/litellm -c litellm -- python3 - <<'PY' \
  | kubectl -n $NS create secret generic asp-litellm-key --from-file=OPENAI_API_KEY=/dev/stdin
import json, os, sys, urllib.request
mk = os.environ["PROXY_MASTER_KEY"]
def call(path, body):
    req = urllib.request.Request("http://127.0.0.1:4000" + path, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + mk, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))
try:
    call("/key/delete", {"key_aliases": ["agent-sysperf-driver"]})
except Exception:
    pass
sys.stdout.write(call("/key/generate", {"key_alias": "agent-sysperf-driver",
                                        "metadata": {"cache": {"no-cache": True}}})["key"])
PY

# 4. The driver's ServiceAccount and RBAC, once. The task pods need the package indexes
#    (their runtime pip-installs its server at start), and the toolkit's
#    eat-sandbox-pool-egress lets them reach public addresses only, never the cluster's
#    resolver. So, one of:
#    - direct internet: no egress policy here; name public resolvers the site lets DNS
#      out to in the contract (AGENTSYSPERF_SANDBOX_NAMESERVERS, step 5);
#    - behind a proxy: add the proxy, by address, to the install below:
#        --set sandboxEgress.enabled=true \
#        --set-json 'sandboxEgress.proxyCidrs=["<proxy IP>/32"]' --set-json 'sandboxEgress.proxyPorts=[<port>]'
#      and its http_proxy/https_proxy/no_proxy keys to the contract (step 5). The driver
#      hands the task pods the proxy as an IP, so they need no DNS. Whatever the proxy
#      can reach, they can too: use one that goes to the internet only.
helm install asp-runner deploy/chart -n $NS --set run.enabled=false \
  --set serviceAccount.name=agentsysperf-driver --set persistence.mode=ephemeral

# 5. The contract, with the toolkit's names. First the router's token, on agent-sandbox
#    v1.x (Toolkit Manager v2.0.0, router Deployment sandbox-router): the token of a
#    ServiceAccount with no rights of its own, in a Secret the contract names. The router
#    only authenticates the token (TokenReview), so it needs no rights; never use the
#    driver's own token, which carries the driver's RBAC, cluster-wide pod reads included,
#    to everything that can read this Secret. Mint it without --audience:
#    agent-toolkit v2.0.1's router lists no --authz-tokenreview-audiences, so it accepts
#    the API server's audience only. The driver reads it when its pod starts, so run this
#    again before a run that would outlast the token. On agent-sandbox v0.5.x (Toolkit
#    Manager v1.2.0, sandbox-router-deployment), skip it and the two
#    AGENTSYSPERF_ROUTER_TOKEN_SECRET* lines: the driver reads sandbox-router-auth.
kubectl -n $NS create serviceaccount agentsysperf-router-client   # no RoleBinding, ever
kubectl -n $NS create token agentsysperf-router-client --duration=<run length> \
  | kubectl -n $NS create secret generic asp-runner-token --from-file=token=/dev/stdin \
      --dry-run=client -o yaml \
  | kubectl apply -f -
kubectl -n $NS create configmap asp-cluster-env \
  --from-literal=AGENTSYSPERF_CONTRACT_VERSION=1 \
  --from-literal=AGENTSYSPERF_DRIVER_IMAGE=agentsysperf-driver:2.0 \
  --from-literal=AGENTSYSPERF_IMAGE_PULL_POLICY=IfNotPresent \
  --from-literal=AGENTSYSPERF_DRIVER_SA=agentsysperf-driver \
  --from-literal=AGENTSYSPERF_NODE_SELECTOR='{"kubernetes.io/hostname":"<node>"}' \
  --from-literal=AGENTSYSPERF_TOLERATIONS='[]' \
  --from-literal=AGENTSYSPERF_SANDBOX_NODES='["<node>"]' \
  --from-literal=AGENTSYSPERF_SANDBOX_POOL=python-pool \
  --from-literal=SANDBOX_ROUTER_URL=http://sandbox-router-svc.$NS.svc.cluster.local:8080 \
  --from-literal=AGENTSYSPERF_ROUTER_TOKEN_SECRET=asp-runner-token \
  --from-literal=AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY=token \
  --from-literal=OPENAI_API_BASE=http://litellm.litellm.svc.cluster.local:4000 \
  --from-literal=AGENTSYSPERF_LLM_PATH=litellm \
  --from-literal=AGENTSYSPERF_LLM_MODEL=openai/qwen2-5-coder-14b \
  --from-literal=AGENTSYSPERF_GATEWAY_GUARDRAILS=true \
  --from-literal=AGENTSYSPERF_GATEWAY_CACHE=true \
  --from-literal=AGENTSYSPERF_GATEWAY_HYBRID_ROUTER=true \
  --from-literal=AGENTSYSPERF_NRI_OWNER=toolkit \
  --from-literal=AGENTSYSPERF_SANDBOX_NAMESERVERS=<a public resolver the site lets DNS out to> \
  --from-literal=AGENTSYSPERF_SOURCE_REF="$REF"
# Behind a proxy, instead of AGENTSYSPERF_SANDBOX_NAMESERVERS:
#   --from-literal=http_proxy=http://<proxy IP>:<port> --from-literal=https_proxy=http://<proxy IP>:<port>
#   --from-literal=no_proxy=localhost,127.0.0.1,.svc,.svc.cluster.local,.cluster.local
```

What differs from the classic stack, and why:

- **The node name.** A single-node Toolkit Manager install names its node `localhost`, after its inventory.
- **The router token.**
  - On agent-sandbox v0.5.x it is in `sandbox-router-auth` / `ROUTER_AUTH_TOKEN`, as before.
  - A v1.x router takes a ServiceAccount token instead, checked with TokenReview. Step 5 mints one for `agentsysperf-router-client`, a ServiceAccount with no rights, into `asp-runner-token` and names it in the contract: `AGENTSYSPERF_ROUTER_TOKEN_SECRET=asp-runner-token` and `AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY=token`. Without those two keys the driver Job waits for `sandbox-router-auth`, which agent-toolkit v2.0.1 does not create, and never starts.
  - Mint the token with `--audience` only where the router lists that audience in its `--authz-tokenreview-audiences`. agent-toolkit v2.0.1's router lists none, so it accepts only the API server's own audience and answers a token minted for any other with 401.
  - A short-lived token (`--duration`), stored in that Secret before a run, is preferred over a legacy `kubernetes.io/service-account-token` Secret, which never expires. Either way the token belongs to `agentsysperf-router-client`, not to `agentsysperf-driver`: the router strips it before it forwards a request, so task pods never see it, but anything that can read the Secret can use it, and the driver's ServiceAccount can read pod specs in every namespace.
- **The router's wait.** agent-sandbox v1.x's Go router, which Toolkit Manager v2.0.0 installs, answers HTTP 502 to a request whose answer has not started within its `--response-header-timeout`, 30 s by default, which agent-toolkit v2.0.1 does not change. `AGENTSYSPERF_EXEC_POLL_ABOVE_S` left unset (20 s) fits it; where the toolkit raises that timeout, set the key about 10 s under it (§3, *The router requirement*).
- **CPU pinning.**
  - The toolkit's NRI balloons role owns the `node.<name>` BalloonsPolicies, so `AGENTSYSPERF_NRI_OWNER=toolkit` keeps `deploy/cluster/apply.sh` off them.
  - Runs then record CPU basis `toolkit_reserved_pool`, because every task pod shares the toolkit's reserved CPUs.
  - On a cluster kept for measurement, `kubernetes_cpu_policy: best-effort` in `global_config.yaml` leaves NRI to a cluster profile instead (`deploy/cluster/README.md`).
- **The LLM path** has two pre-registered configurations, recorded with every run as `runs.metadata.llm_path`:
  - **The toolkit's default:** LiteLLM (above). The agent and the key both bypass its response cache. A call the cache still answered is marked `timing_invalid`, and its task is left out of the analysis. The content-safety guardrail runs before every call, so its time sits inside `reason`.
  - **Direct to the model through the AI gateway**, as the comparison that shows what the gateway adds: `OPENAI_API_BASE=http://ai-gateway.envoy-gateway-system.svc.cluster.local/<model namespace>/<model>/v1` with no key. This path skips LiteLLM, the guardrail and the cache. It answers without a key, so it is not the authenticated path a deployment's agents would use: report a claim on the LiteLLM path, and this one beside it, labelled.
- **The mesh.** The toolkit's namespaces are in the Istio ambient mesh with strict mTLS.
  - The driver stays in the mesh, so ztunnel sits on its LLM and sandbox calls. Each run records `mesh_ambient`.
  - Its calls reach the router on TCP 15008, so a v1.x router's NetworkPolicy has to admit that port. agent-toolkit v2.0.1 adds one that does, `sandbox-router-mesh` (`docs/COMPATIBILITY.md`).
  - Task pods are labelled out of it (`istio.io/dataplane-mode: none`).
- **The dashboard.** There is no ingress-nginx, so install it with `--set ingress.enabled=false` and reach it with `kubectl port-forward`.
  - Put its namespace in the mesh first: `kubectl create namespace agent-sysperf`, then `kubectl label namespace agent-sysperf istio.io/dataplane-mode=ambient`. The toolkit's mTLS is strict mesh-wide, so a pod outside the mesh cannot reach pgvector.
  - Experiments from the dashboard (§5) are refused there, unless the dashboard is published through the toolkit's gateway and `launch.jobs.gatewayLogin` is set.

### 2b. On the classic agentic stack

```bash
NS=agent-sandbox-system

# 1. The driver's ServiceAccount and RBAC, once: the driver chart without a run. A run
#    then needs only Job rights.
helm install asp-runner deploy/chart -n $NS --set run.enabled=false \
  --set serviceAccount.name=agentsysperf-driver --set persistence.mode=ephemeral

# 2. The images, built from this checkout on every node that will run them, as root in
#    containerd's k8s.io namespace (the one the kubelet reads, owned by the rootful
#    containerd); then label those nodes, so pods are scheduled only where the image is.
#    The build argument is the source each image records; the contract (4) names the same.
sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
  -f deploy/driver/Dockerfile    -t agentsysperf-driver:2.0 .
sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
  -f deploy/dashboard/Dockerfile -t agentsysperf-dashboard:2.0 .
kubectl label node <node> agentsysperf.intel.com/images=2.0

# 3. The store and the gateway key.
kubectl -n $NS create secret generic asp-pg-dsn \
  --from-literal=dsn='postgresql://<user>:<password>@<host>:5432/<db>'
kubectl -n $NS create secret generic asp-litellm-key --from-literal=OPENAI_API_KEY='<key>'   # omit for replay-only

# 4. The contract. Every URL is a name, never an IP; the JSON values are JSON.
kubectl -n $NS create configmap asp-cluster-env \
  --from-literal=AGENTSYSPERF_DRIVER_IMAGE=agentsysperf-driver:2.0 \
  --from-literal=AGENTSYSPERF_IMAGE_PULL_POLICY=IfNotPresent \
  --from-literal=AGENTSYSPERF_DRIVER_SA=agentsysperf-driver \
  --from-literal=AGENTSYSPERF_NODE_SELECTOR='{"agentsysperf.intel.com/images":"2.0"}' \
  --from-literal=AGENTSYSPERF_TOLERATIONS='[]' \
  --from-literal=AGENTSYSPERF_SANDBOX_NODES='["<sandbox-node>"]' \
  --from-literal=AGENTSYSPERF_SANDBOX_POOL=python-pool \
  --from-literal=SANDBOX_ROUTER_URL=http://sandbox-router-svc.$NS.svc.cluster.local:8080 \
  --from-literal=OPENAI_API_BASE=https://<gateway>/v1 \
  --from-literal=AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')"
```

The router's bearer token comes from its own Secret (`router.token.secretName`,
`sandbox-router-auth` by default), which the operator installs. The other §3 keys
(Langfuse, Pushgateway, proxies, the dashboard links) are optional; add them the same way.

The dashboard is the dashboard chart (`deploy/dashboard/README.md`), reading the same
store and contract from its own namespace. It is a reference implementation only: a
sample UI with no authentication of its own, not part of the supported product, which is
the command-line tool. Copy the ConfigMap and the `asp-pg-dsn` Secret into
`agent-sysperf` first, and make the login the chart's Ingress asks for (the chart refuses
to render an Ingress without one), then:

```bash
htpasswd -nb demo '<password>' > /tmp/auth     # or: printf 'demo:%s\n' "$(openssl passwd -apr1 '<password>')"
kubectl -n agent-sysperf create secret generic asp-demo-auth --from-file=auth=/tmp/auth && rm /tmp/auth
helm install agent-sysperf deploy/dashboard/chart -n agent-sysperf \
  --set ingress.host=<host> --set ingress.basicAuth.secretName=asp-demo-auth \
  --set image.tag=2.0 --set persistence.mode=ephemeral \
  --set-json 'nodeSelector={"agentsysperf.intel.com/images":"2.0"}' \
  --set postgresql.urlSecret.secretName=asp-pg-dsn \
  --set-json 'envFrom=[{"configMapRef":{"name":"asp-cluster-env"}}]'
```

Behind an **Apache reverse proxy**, add the WebSocket rule for
`/agent-sysperf/_stcore/stream` *before* the general `/agent-sysperf/` rule (the dashboard
is Streamlit) and enable `proxy_wstunnel`; direct ingress and WebSocket-aware proxies need
nothing. The rule is in `deploy/dashboard/README.md`.

What that creates:

| Object | Purpose |
|---|---|
| ConfigMap `asp-cluster-env` (in `agent-sandbox-system` and `agent-sysperf`) | **the contract** — §3 |
| Secrets `asp-pg-dsn`, `asp-litellm-key` | the result store (a database on pgvector) and a non-admin gateway key |
| Helm release `asp-runner` (`agent-sandbox-system`) | the driver's ServiceAccount and RBAC, once — a run then needs only Job rights |
| Helm release `agent-sysperf` (`agent-sysperf`) | the dashboard at `https://<host>/agent-sysperf/` |

The Pushgateway and the Grafana dashboards that show `run` metrics in the toolkit's
Grafana are `deploy/observability/`; they are optional.

To render a preset without a cluster (`helm template`), pass the same keys as values:

```bash
helm template smoke deploy/chart -n agent-sandbox-system -f deploy/chart/presets/smoke.yaml \
  --set-json 'toolkit.clusterEnvValues={"AGENTSYSPERF_DRIVER_IMAGE":"agentsysperf-driver:2.0","AGENTSYSPERF_DRIVER_SA":"agentsysperf-driver"}'
```

Without any contract, the chart's defaults are standalone: `toolkit.enabled=false`, its
own ServiceAccount and RBAC, the image from `image.repository`, placement from
`nodeName`/`streams.nodes`, the store from `postgresql.*` or the SQLite file on its volume
(`docs/KUBERNETES.md`).

## 3. The contract

The cluster's facts are published once (§2); the charts here read them, so **no run needs
a cluster-specific value**. Ownership: the contract owns image, placement, secrets and
RBAC; the presets own what runs; your `--set` owns the rest.

`asp-cluster-env` keys. The driver chart refuses to install without a **required** one, a
condition in that column says when a run needs the key, and the rest are optional. Within a
major version keys are only added (`docs/COMPATIBILITY.md`, *The contract*):

| Key | Required | Read by |
|---|---|---|
| `AGENTSYSPERF_DRIVER_IMAGE`, `AGENTSYSPERF_DRIVER_SA` | **yes** (`toolkit.image` can stand in for the image) | the driver chart, at install (Helm `lookup`); the driver pod reads the image again at start, as the run's `contract_driver_image` where the Job runs another |
| `AGENTSYSPERF_IMAGE_PULL_POLICY`, `AGENTSYSPERF_NODE_SELECTOR`, `AGENTSYSPERF_TOLERATIONS` | `AGENTSYSPERF_NODE_SELECTOR` where the driver image is not on every node, and `AGENTSYSPERF_TOLERATIONS` where the nodes it is on are tainted, unless the install's own `nodeSelector` and `tolerations` do it; the pull policy no | the driver chart, at install (Helm `lookup`). Absent: `IfNotPresent`, and only the chart's own `nodeSelector` and `tolerations` |
| `AGENTSYSPERF_SANDBOX_NODES` (JSON array of node names), `AGENTSYSPERF_SANDBOX_POOL` | no | the driver chart, at install: where a run's task pods go (one node pinned, several spread) and the pool the CPU admission gate reads. Absent, a ladder's task pods go to the driver's node. `deploy/cluster/apply.sh` writes both from a cluster profile |
| `SANDBOX_ROUTER_URL`, `OPENAI_API_BASE`, `LANGFUSE_HOST`, `AGENTSYSPERF_PUSHGATEWAY`, `http(s)_proxy` / `no_proxy` (both cases) | `OPENAI_API_BASE` for the presets that call the gateway; `http(s)_proxy` / `no_proxy` behind a site proxy, or image-mode task pods cannot pip-install their runtime and never answer; the rest no | the driver, at runtime (`envFrom`) |
| `AGENTSYSPERF_GRAFANA_URL`, `AGENTSYSPERF_LANGFUSE_UI_URL`, `AGENTSYSPERF_DASHBOARD_URL` | no | the dashboard's links; the chart's NOTES |
| `AGENTSYSPERF_SOURCE_REF` | no | provenance: the commit the images were built from, as `git describe --always --dirty --match 'v[0-9]*'` names it (the nearest release tag `v<version>`, the commits since and the commit, `v2.0.0rc1-5-g4567cdef`; the commit alone where no release tag is reachable), the same value as their build argument. A run records the running image's own as its `source_ref` (this one where the image names none and is the contract's), and this one beside it as `contract_source_ref` when the two differ |
| `AGENTSYSPERF_PROFILE` | no | provenance: the cluster profile `deploy/cluster/apply.sh` applied, when it ran |
| `AGENTSYSPERF_LLM_MODEL` | for `tb2-gateway` on a gateway that does not serve the classic id (the Intel Agent Toolkit's LiteLLM), unless the install names the model itself (`--set run.defaultModel=`, or `--model` in `run.args`) | the model the gateway serves, for the presets that call one (`tb2-gateway`); the Intel Agent Toolkit's LiteLLM serves catalog ids (`openai/qwen2-5-coder-14b`). Absent, `tb2-gateway` calls the classic GenAI gateway's `openai/Qwen/Qwen2.5-Coder-14B-Instruct` |
| `AGENTSYSPERF_LLM_PATH`, `AGENTSYSPERF_GATEWAY_GUARDRAILS`, `AGENTSYSPERF_GATEWAY_CACHE`, `AGENTSYSPERF_GATEWAY_HYBRID_ROUTER` | `AGENTSYSPERF_LLM_PATH` for a LiteLLM gateway whose `OPENAI_API_BASE` names none of the toolkit's services, or the agent does not bypass its cache; the flags no | the LLM path's class (`litellm`, `ai-gateway`, `edge`, `direct`) and the gateway's guardrail, cache and hybrid-router settings (`true`/`false`), recorded with each run; on a LiteLLM path the agent bypasses the response cache (`docs/CONFIGURATION.md`, *The LLM path*) |
| `AGENTSYSPERF_CONTRACT_VERSION` | no | the contract's version, `N` or `N.M`; absent means 1. The driver chart, the dashboard's experiments, `config/cluster.yaml` and `deploy/cluster/apply.sh` refuse another major, naming both versions; `apply.sh` writes `1` where it is absent |
| `AGENTSYSPERF_ROUTER_TOKEN_SECRET`, `AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY` | for an agent-sandbox v1.x router | the driver chart at install and the host scripts: the Secret and key holding the router's bearer token. Absent: `sandbox-router-auth` / `ROUTER_AUTH_TOKEN` (agent-sandbox v0.5.x). An agent-sandbox v1.x router takes a ServiceAccount token instead (§2a step 5) |
| `AGENTSYSPERF_NRI_OWNER` | no | `toolkit` or `agentsysperf`, who owns the `node.<name>` NRI BalloonsPolicies. `deploy/cluster/apply.sh` writes them only for `agentsysperf`, and runs under the toolkit's record CPU basis `toolkit_reserved_pool`. Unset, a policy the toolkit wrote is left alone and reported as drift |
| `AGENTSYSPERF_SANDBOX_NAMESERVERS` | with direct internet, where the toolkit's sandbox policy or `sandboxEgress` closes the cluster's resolver | up to three resolver IPs for image-mode task pods (`dnsPolicy: None`); unset, they use the cluster's DNS. The toolkit's sandbox policy and `sandboxEgress` close the cluster's resolver, which answers every internal Service name, so with direct internet name public resolvers here; behind a proxy, leave it unset and give the proxy instead (§2a step 4) |
| `AGENTSYSPERF_EXEC_POLL_ABOVE_S` | no; the installer or the operator sets it to match the router (below) | the driver, at runtime (`envFrom`): a command whose timeout is above this many seconds (default 20), the agent's or the verifier's, is started in the task pod and waited on there, in requests that each wait at most 25 s in the pod; any other command is one blocking request. About 170 where every hop allows a 180 s wait, as the Go router does with its response-header timeout raised to its `--proxy-timeout` of 180 s. Commands whose timeout is at most 170 s then go back to one blocking request each; longer ones, every Terminal-Bench 2 verifier command among them, keep the in-pod wait, because the router still ends any request at 180 s (`docs/CONFIGURATION.md`) |

Service URLs are names, never IPs (`urllib`/`httpx` ignore CIDRs in `no_proxy`).

**The router requirement.** The task pod's runtime answers a command only when the command ends, so the sandbox router, and any proxy or mesh hop in front of it, has to wait for an answer to start longer than two things: `AGENTSYSPERF_EXEC_POLL_ABOVE_S` plus 5 s, the longest a command on one blocking request can take (its timeout, then `timeout`'s 5 s before the kill), and 25 s, the most one request of the in-pod wait waits in the pod. A router that stops waiting sooner answers with an error (HTTP 502 from the Go router), and the command fails. agent-sandbox v1.x's Go router waits 30 s (its `--response-header-timeout`, set by that flag or by the same key in the router's YAML config file, named by `--config` or `SANDBOX_ROUTER_CONFIG`; agent-toolkit v2.0.1 sets neither, and re-running its installer re-applies the router's Deployment); the Python router waits up to its `PROXY_TIMEOUT_SECONDS`, 180 s on Toolkit Manager v1.2.0.
- **The default leaves 5 s for a command that ignores its timeout.** A blocking command has a timeout of at most 20 s and, if it stops at its timeout, has answered by then. One that ignores the SIGTERM `timeout` sends it is killed 5 s later, by 25 s, still inside the Go router's 30 s: the agent gets the kill's exit status 137, or a timeout (124) when the driver's own wait for the request, which also ends 5 s after the timeout, gives up first, as in rc4. Above 25, a command like that can meet the router's 502 instead.
- **The held readiness probe is cut before that limit.** By default (`AGENTSYSPERF_RUNTIME_HELD_PROBE`) one probe per booting pod waits until the runtime serves, for up to `AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S` (25 s), so the driver cuts it before the Go router's 30 s and sends it again at once. The runtime is still seen as soon as it serves, after the cut probes it runs first (tens of milliseconds each). But on a boot longer than 25 s the provision row's `attempts` reads about 1 + the boot time / 25 s, and, from the router's source (not yet observed live), the router logs each cut as one `upstream connect failure` and counts it in `sandbox_router_upstream_errors_total`, presumably under a client cancel's reason rather than `timeout`.

## 4. Run

From this checkout (the one the images were built from — its `AGENTSYSPERF_SOURCE_REF`):

```bash
# smoke: synthetic CPU work, no LLM, no sandbox; proves image + contract + store (~15 s)
helm install smoke deploy/chart -n agent-sandbox-system -f deploy/chart/presets/smoke.yaml

# a run-streams ladder, replaying recorded LLM turns (no endpoint, no model) — ~10 min
helm install rs1 deploy/chart -n agent-sandbox-system -f deploy/chart/presets/streams-replay.yaml \
  --set persistence.mode=hostPath --set nodeName=<node> \
  --set persistence.hostPath.results=<store-dir> --set persistence.hostPath.harborCache=<cache-dir> \
  --set streams.replay=/work/results/fixture.jsonl

# one scored Terminal-Bench task through the gateway (litellm agent) — needs the gateway
# AND a node with the task's CPU free (§1)
helm install tb1 deploy/chart -n agent-sandbox-system -f deploy/chart/presets/tb2-gateway.yaml
```

In that order: `smoke` proves the install, `rs1` proves the sandbox path without needing a
model, and `tb1` adds the gateway and the scored verifier last. The replay ladder needs a
fixture **you recorded** (`agentsysperf run -b terminal-bench --tasks <tasks> --record
fixture.jsonl`), by its path inside the driver pod; the repository and the image ship only
a format placeholder, so the preset refuses to render without `streams.replay`. Above, the
fixture is copied into `<store-dir>` on `<node>`, which `hostPath` mode mounts at
`/work/results`; both `persistence.hostPath.*` directories are yours, so the chart has no
default for them and refuses to render without them.

Every preset writes its rows to the store in `asp-pg-dsn`. To keep a trial's rows out of
it, put another database's URL in a Secret under key `dsn` and add `--set
toolkit.storeSecret=<that Secret>`. `postgresql.*` is refused here, because the toolkit's
Secret would win over it (`docs/KUBERNETES.md` §4).

`run-streams` knobs (`values.yaml` → `streams:`):

| You want | `--set` |
|---|---|
| other rungs | `'streams.rungs={1,8,16,32}'` |
| task pods on a given node (default: the contract's, else the driver's) | `'streams.nodes={<node>}'` |
| spread round-robin over nodes, one driver | `streams.placement=spread` `'streams.nodes={<node-a>,<node-b>}'` |
| a live model instead of replay | `-f deploy/chart/presets/streams-live.yaml --set streams.model=openai/<id>` |
| the driver on a given node | `nodeName=<node>` (must carry the images label) |

Rung N's task runs are stored as `<prefix>_n<N>_s<slot>_<task>[_r<k>]`, with a
`<prefix>_n<N>__nodewindow` row beside them; `<prefix>` is the release name with `-` as `_`
(`streams.runIdPrefix` overrides it). No row is named after the rung itself: the
dashboard's Streams pages show the rows as one ladder, and `docs/STREAMS.md` §3 reads one
from a shell. A rung a placement node cannot hold (`maxPods`) is refused
before it starts, and the reading is stored in the run.

Reading what those three produce:

- **`tb2-gateway`'s model** is the contract's `AGENTSYSPERF_LLM_MODEL`, else
  `run.defaultModel` (the classic GenAI gateway's `openai/Qwen/Qwen2.5-Coder-14B-Instruct`),
  which `--set run.defaultModel=openai/<id>` replaces; a `--model` in `run.args` wins over
  both. `GET /v1/models` on the gateway with the `asp-litellm-key` key lists the models
  it serves (the recipe is in the preset).
- **A replay ladder scores nothing.** Every task reports `0/1 oracle checks passed` and the
  ladder still exits 0: recorded turns do not solve tasks, and the outcome is recorded rather
  than treated as a failure. A replay ladder measures throughput, provisioning and placement.
  For a scored task use `tb2-gateway`.
- **The sandbox path with no model at all** — the real verifier in a real task pod, which is
  what the dashboard's smoke-level demo runs:

  ```bash
  helm install tbn deploy/chart -n agent-sandbox-system -f deploy/chart/presets/tb2-gateway.yaml \
    --set-json 'run.args=["run","-b","terminal-bench","--tasks","fix-git","--engine","k8s-sandbox",
                "--sandbox-provision","image","--measurement-profile","cluster","--agent","noop","--timeout","600"]'
  ```

  It scores `0/1` because the noop agent changes nothing; the point is that provisioning,
  the in-pod verifier and the store all worked.
- **Any Terminal-Bench task beyond the presets' must be screened first:**
  `scripts/screen_task_images.sh <node> <task...>` — only `OK` is runnable.
  `src/agentsysperf/data/tb2_screen.json` holds one screen of all 89 tasks (54 `OK`,
  26 without `python3`, 8 without `pip`, 1 image not pulled); the dashboard's
  *Characterize a task* offers the 54. `run` and `run-streams` apply it in image-mode
  Sandboxes: a named task it failed is refused (exit 2), and a default set drops it
  (`docs/ENGINES.md` §4). A task whose image you rebuilt and screened `OK` runs when
  `AGENTSYSPERF_SANDBOX_SCREEN_OK` names it.

Watch, and clean up:

```bash
kubectl -n agent-sandbox-system logs -f job/rs1-agentsysperf-driver-1
helm uninstall rs1 -n agent-sandbox-system   # stops a running ladder and deletes its Sandboxes
```

`helm uninstall` mid-run is safe: the driver turns SIGTERM into a sweep of its Sandboxes
(exit 143), and every Sandbox is owned by the driver Pod, so the garbage collector removes
any the sweep missed. Results already written stay in the store.

## 5. Dashboards

| | URL | Shows |
|---|---|---|
| AgentSysPerf | `https://<host>/agent-sysperf/` | every run; Streams → Concurrency Ladder / Where the CPU goes |
| Grafana | `https://<host>/observability` → `agentsysperf-main` | metrics each `run` pushes (`AGENTSYSPERF_PUSHGATEWAY`) |
| Langfuse | `https://trace-<host>` | the gateway's traces of every LLM call |

`run-streams` ladders are not pushed to Grafana (a row per task would leave hundreds of
Pushgateway groups); read them on the Streams pages.

**Cluster → Node Inventory** lists every node through the Kubernetes API (the dashboard's
read-only node-reader role). Its facts come from each node object and the Node Feature
Discovery labels: CPU family/model, governor, turbo, SMT, kernel, OS, capacity. Facts that
need a host probe (sockets, cores, NUMA, microcode) come from the role observers when
`deploy/cluster/` is applied, and show "—" otherwise. The page also shows what runs
measured per node: the CPUs a task container could use, which differ by node (a containerd
affinity drop-in, an NRI balloons reserved pool, or the whole node).

### Experiments from the dashboard (optional)

The dashboard's **Run an experiment** page is written for the person who will press Start
in a meeting. It leads with the project's question — *at what agent density does this
cluster stop scaling, which role binds first, and is the work still correct?* — and offers
the two experiments that answer it from a cluster, each with a few **choices from closed
lists** (`src/agentsysperf/launch/packages.py`; the browser never sends a command, task name
or node):

| Experiment | Answers | Choices |
|---|---|---|
| **Characterize a task** (`run`) | where one agent's time goes, by phase, and whether the task passes | task (screened list); agent: none (noop) or live via the gateway |
| **Concurrency ladder** (`run-streams`) | how many agents the sandbox nodes carry before throughput stops rising, which role binds first, whether tasks still pass | rungs: Quick 4→16 (~6 min) · Standard 16→64→128 (~10 min) · Full 64→128→192 (~15 min); the page shows a ballpark time left while it runs |
| Smoke test | does the cluster run a benchmark end to end right now | — |

Before Start, the page shows **where it will run** — driver node, task-pod nodes, gate pool,
cluster profile — read from the contract the Job itself will read, and whether the cluster
is free. Each experiment is a chart-preset run: the dashboard renders `deploy/chart` with
`helm template` and creates the Job, so it lands exactly where `helm install` from a shell
would. The run id names the experiment and its choices (`ladder_full_<stamp>`), and the
stored rows carry who started it and with which choices (`runs.metadata.provenance.experiment`).

While it runs: measured progress (stored task runs per rung), the driver's, router's,
sandboxes' and store's load right now from the role observers, the driver log, and
**Cancel**. When it ends: throughput beside pass count per rung (on purpose — past the knee,
throughput can be a count of failures), and a button to the Streams pages.

**One experiment at a time, cluster-wide**, whoever starts it: the driver holds Lease
`asp-experiment` in `agent-sandbox-system` while it runs (`src/agentsysperf/launch/lease.py`),
so a second start — from the page or from `helm install` in a shell — is refused with the
holder's run id (CLI exit 75); the shards of a fan-out Job hold it together under the Job's
name (`KUBERNETES.md` recipe 3). A driver that dies without releasing it is forgotten after
120 s. Only the `k8s-sandbox` engine takes the Lease; `AGENTSYSPERF_EXPERIMENT_LEASE=off`
disables it deliberately, `on` forces it for a host run that must not overlap a ladder.

The **Dashboard** tab opens with the same question, both experiments with their last stored
result, and the cluster's profile and last `apply.sh --verify` verdict (the annotation
`apply.sh` leaves on `asp-cluster-env`). Its **Run ▸** buttons open the page with that
experiment chosen.

Turn it on per dashboard release. It is **refused without a login that is enforced**: a
basic-auth Secret, an Ingress, and an IngressClass of that name served by ingress-nginx
(`k8s.io/ingress-nginx`), which the chart looks up at install. The Intel Agent Toolkit
has no ingress-nginx: it signs people in at its gateway instead (Keycloak on the
dashboard's route), which `launch.jobs.gatewayLogin=true` accepts. Otherwise `helm template` and a client-side `--dry-run` are refused too (use
`--dry-run=server`).

With ingress-nginx:

```bash
htpasswd -nb demo '<password>' > /tmp/auth          # or: printf 'demo:%s\n' "$(openssl passwd -apr1 '<password>')"
kubectl -n agent-sysperf create secret generic asp-demo-auth --from-file=auth=/tmp/auth && rm /tmp/auth
helm upgrade agent-sysperf deploy/dashboard/chart -n agent-sysperf --reuse-values \
  --set launch.jobs.enabled=true --set ingress.basicAuth.secretName=asp-demo-auth \
  --set launch.jobs.liveModel=<a model your gateway serves>
```

On the Intel Agent Toolkit, behind its gateway:

```bash
helm upgrade agent-sysperf deploy/dashboard/chart -n agent-sysperf --reuse-values \
  --set ingress.enabled=false --set launch.jobs.enabled=true --set launch.jobs.gatewayLogin=true \
  --set launch.jobs.liveModel=<a model your gateway serves> \
  --set-json 'networkPolicy.from=[{"namespaceSelector":{"matchLabels":{"kubernetes.io/metadata.name":"envoy-gateway-system"}},"podSelector":{"matchLabels":{"app.kubernetes.io/name":"envoy","gateway.envoyproxy.io/owning-gateway-name":"eg-gateway"}}}]'
```

In this mode the chart checks nothing about the gateway, so the platform provides the
login and keeps it whole (`deploy/dashboard/README.md`):
- a route to the dashboard, installed together with a sign-in policy that admits only the
  people who may start cluster work;
- a NetworkPolicy on the dashboard's pod that opens the mesh's port, TCP 15008, to the
  gateway's proxy pods and to no one else. The toolkit's namespaces are in the ambient
  mesh, so the gateway's connections arrive on that port, and `networkPolicy.from` alone
  admits no one.

If either is missing or wrong, the Start button stays on: the chart and the dashboard do
not look.

These are the dashboard chart's `launch.jobs.*` and `ingress.basicAuth.secretName`
(`deploy/dashboard/README.md`); placement comes from the contract, not from a value. The
dashboard's ServiceAccount gets a Role in `agent-sandbox-system` with these rights:
- Jobs: create and delete;
- pods, logs and Sandboxes: read;
- the contract ConfigMap and the experiment Lease: read;
- Secrets: none.

The live-agent choice is hidden without a gateway model.

## 6. Multinode configurations

| Configuration | As a Job | On a host |
|---|---|---|
| pinned (one node) | `streams.placement=pinned` | `scripts/run-streams/backend_ladder.sh` |
| spread (round-robin, one driver) | `streams.placement=spread` | `NODES=a,b backend_ladder.sh` |
| lockstep (one driver per node, rungs stepped together) | not yet — the chart refuses it with this pointer | `scripts/run-streams/multinode_lockstep.sh` |

Lockstep as a Job is planned as one Indexed Job per rung (one pod per node). Separate pods
also remove the host script's 20 s stagger, which exists only because its drivers share one
host's replay-proxy ports.

Those place the *task pods*. To separate the **roles** — driver, router and sandboxes on
different nodes, each in a fixed cpuset, so a measurement is attributable to one of them —
see `deploy/cluster/README.md`. It also lists what a toolkit re-run reverts, which is most of
it.

## 7. What changes when the driver is a Job

Measured results from the clusters this was developed on are not published with this
release. The method is, so you can take your own: an **A-B-A at fixed N** on the same
replay ladder — host driver, Job driver, host driver — comparing tasks/h, wall time,
driver CPU-seconds per task, driver RSS per worker, container CPU-seconds per task, and
the provisioning stages (`image_ready` p50, `runtime_ready` mean and p90), all of which the
store holds per rung. Three things to hold constant, learned the hard way:

- **The governor of the node the Job lands on.** Driver CPU per task tracked the node's
  governor (`powersave` against `performance`), not the pod; a strict host-versus-pod
  comparison needs the Job driver on a node whose governor matches the host's. Every run
  stores it as `runs.metadata.environment.cpu_governor`.
- **The task pods' node.** Pin them (`streams.nodes`) so both legs provision on the same
  node; `environment_provisions.node` records where each pod ran.
- **Container CPU affinity.** Each provision records the task container's
  `cpus_allowed_list` / `cpus_allowed` (read by the runtime-ready probe in the round trip it
  already makes), because it differs by node: a containerd `CPUAffinity` drop-in, an NRI
  balloons reserved pool, or the whole node. `run-streams` refuses more slots than the
  *driver's* own affinity, so a driver Job on a confined node caps N accordingly.
  `mems_allowed_list` shows the cpuset's memory nodes, not a NUMA memory policy.

A first install should show, in order: both images built and loaded, the node labelled,
the contract and both Secrets in place, and the dashboard up; the dashboard answers 200
through the ingress; `smoke` completes in seconds, written to the store and pushed to
Grafana; `streams-replay` completes its rungs as one ladder on the Streams pages; a
Terminal-Bench task with `--agent noop` runs the verifier in its pod and scores 0/1;
`helm uninstall` mid-run removes the run's Sandboxes within seconds and leaves the warm
pool alone; the dashboard's experiments answer 401 without the login and refuse a second
start while one runs.

## 8. Troubleshooting

| Symptom | Meaning |
|---|---|
| dashboard: `could not connect to PostgreSQL store … server closed the connection unexpectedly` | on the Agent Toolkit, its namespace is outside the Istio mesh, whose mTLS is strict: label it `istio.io/dataplane-mode=ambient` and restart the pod (§2a) |
| `toolkit.enabled: ConfigMap … asp-cluster-env not found` | create the contract (§2); `helm template` cannot read the cluster (use `--dry-run=server`) |
| `PostgreSQL store … has agentsysperf tables but no schema_migrations` / `is at schema vX` | the database predates or postdates this build's schema; it is refused instead of stamped. Bring it to `schema_pg.sql`'s baseline, or point the DSN at a new database |
| `the store refused its measurements … not writing its task results alone` | a persist failed; the run aborts rather than store half a run. The JSON under `/tmp/agentsysperf_scratch/<run_id>` is intact |
| `not enough pod slots for this rung` | a placement node is at `maxPods`; spread, lower N, or raise the kubelet's `maxPods` |
| `the result store cannot hold this rung — N slots need N+10 connections … it has F free` | pgvector's `max_connections` is too low for N; at the chart default (100) a rung above N≈86 is refused before it starts. Raise it (§9) or lower N |
| `another experiment is running: <run id> … one at a time` (exit 75) | the cluster-wide Lease `asp-experiment` is held; wait, or `helm uninstall` that run. A dead holder is forgotten after 120 s |
| `experiment lease: not taken (ApiException …); this run is not serialised` | the driver's RBAC predates the Lease rights; the run goes ahead unserialised. Upgrade `asp-runner` from this checkout (§9) |
| driver pod `Pending` | no labelled node fits: `kubectl get nodes -L agentsysperf.intel.com/images` |
| task pods `Pending` with `FailedScheduling … Insufficient cpu`, then `TimeoutError: Sandbox … did not become ready` | no node has the task's declared CPU free — usually a CPU-inference model holding the node (§1). The run is not at fault; free CPU or use another node |
| every replay task `0/1 oracle checks passed` | expected — recorded turns do not solve tasks (§4) |
| Streams page: `Efficiency is REFUSED … the rungs do not share one task set` | expected for `streams-replay`: repeats scale with N, so the rungs run different task counts. Read the per-rung columns instead of a speedup |
| the dashboard's Langfuse page is empty | the gateway's own Langfuse export is failing (look for HTTP 500 from Langfuse in the gateway log); AgentSysPerf only links to it |
| `htpasswd: command not found` creating the demo login | `apache2-utils` is not installed; use the `openssl passwd -apr1` form in §5 |
| `fixture miss` in a replay log | a task not in the fixture; discard that rung |
| `SandboxRuntimeExited: … container exited before its runtime answered … exited with code 1`, quoting pip's error, or `_RuntimeNeverAnswered: … reported ready but its runtime never answered within 180s` when pip is still retrying, on every image-mode task, on the Intel Agent Toolkit | the task pods cannot reach the package index under the toolkit's `eat-sandbox-pool-egress`. With direct internet, name a public resolver the site lets DNS out to in `AGENTSYSPERF_SANDBOX_NAMESERVERS`; behind a proxy, add it to `asp-runner` with `sandboxEgress.proxyCidrs`/`proxyPorts` and to the contract's `http(s)_proxy` (§2a step 4) |
| `the cluster contract declares version N … reads contract version 1` | the contract was written for another AgentSysPerf major; use a matching release, or rewrite the contract |
| `cannot use agent-sandbox …: the cluster does not serve …/v1beta1` | agent-sandbox older than v0.5.0; upgrade it |
| a command fails with `Sandbox router error: 502 {"detail":"Could not connect to the backend sandbox: …"}` after the Go router's `--response-header-timeout` (30 s by default) | the router stopped waiting for the command's answer: `AGENTSYSPERF_EXEC_POLL_ABOVE_S` is above what that timeout allows. Unset it, or lower it to match the router (§3, *The router requirement*). The same 502 within a few seconds is a pod the router cannot reach |
| `Sandbox router error: 401 …`, on its own or as the `last:` of `_RuntimeNeverAnswered`, on agent-sandbox v1.x | the router's TokenReview refused the driver's token: it has expired, or it was minted for an audience the router does not list. Mint it again as in §2a step 5, without `--audience` on agent-toolkit v2.0.1, and start the run again |
| driver pod stuck in `CreateContainerConfigError`, `secret "sandbox-router-auth" not found`, on agent-sandbox v1.x | the contract has no `AGENTSYSPERF_ROUTER_TOKEN_SECRET*` keys, so the Job reads the v0.5.x Secret; add them and the token's Secret (§2a step 5) |
| `apply.sh`: `two sandbox routers` / `no sandbox router` | after an agent-sandbox v0.5 → v1.x upgrade both Deployments exist, or neither; delete the stale `sandbox-router-deployment` |
| `apply.sh` step 4: `DRIFT not written: node.<n> is the toolkit's` | set `AGENTSYSPERF_NRI_OWNER` in the contract: `toolkit` to keep the toolkit's CPU policies, `agentsysperf` to replace them with the profile's |
| a run stops with HTTP 403 `… as a cache control` | the LiteLLM key's `allowed_cache_controls` excludes `no-cache`; mint it as in §2a |
| a trial errors with `blocked by the gateway's content-safety guardrail` (`failure_kind=guardrail_block`) | the toolkit's guardrail refused a prompt; the block never enters the conversation, and the run lists the task in `guardrail_blocked_tasks` |
| `kubectl get sandboxes -n agent-sandbox-system` not empty after a run | should not happen (sweep + owner references); report it |

## 9. Upgrading either side

Build the images from the new source under a new tag, move the images label to it, update
the contract's `AGENTSYSPERF_DRIVER_IMAGE`, `AGENTSYSPERF_NODE_SELECTOR` and
`AGENTSYSPERF_SOURCE_REF`, and `helm upgrade asp-runner` and the dashboard from the same
checkout. The next `helm install` uses them — no values change. Use the chart from the same
checkout. Within a contract major, keys are only ever added. A store schema change is
refused loudly, never applied silently (§8).

### To 2.0.0

The contract, the presets and the store schema are unchanged. What a toolkit deployment
sees:

| What | 2.0.0 |
|---|---|
| Engine selection | `--engine k8s-sandbox` and `AGENTSYSPERF_ENGINE`, which the chart, its presets and the dashboard's experiments now carry, so they need a 2.0 driver image; `--environment sandbox` and `AGENTSYSPERF_STREAM_BACKEND=sandbox` in your own values files still select the same engine (`docs/ENGINES.md` §3) |
| Refusals | an unknown engine, conflicting engine spellings, a `--sandbox-*` flag with another engine, or a `run-streams` with neither `--sandbox-provision` nor `AGENTSYSPERF_STREAM_PROVISION` exit 2 before any work starts; a `--rungs` ladder stops at its first rung instead of failing every rung |
| The Lease | taken by the `k8s-sandbox` engine only; a host or Docker run no longer opens the Kubernetes API |
| Provenance | every run records `runs.metadata.engine` (`engine/v1`: name and what selected it) beside the chart, release and profile it already recorded |
| Images | rebuild both from the 2.0.0 tag of `https://github.com/intel/agentsysperf.git` and update the contract, as above |
| A preset's store | `postgresql.*` is refused with `toolkit.enabled`, where the toolkit's Secret always won over it; a separate store is `--set toolkit.storeSecret=<Secret>` (§4) |
| Dashboard names | `fullnameOverride` defaults to `""`, so the dashboard's objects are `<release>-agentsysperf-dashboard`, and its ClusterRole, ClusterRoleBinding and launch Role are `<namespace>-<release>-dashboard-…`, so a second dashboard can be installed. A release installed without `fullnameOverride` (§2's command) is renamed on upgrade; pass `--set fullnameOverride=agent-sysperf-dashboard` to keep its names. The toolkit's own deploy passes the value |

### To 2.0.1

The contract, the presets and the store schema are unchanged. Rebuild both images from the
new source and update the contract, as above. A fixture recorded by 2.0.0 or earlier is
refused: record it again, or add `--set 'streams.extraArgs={--allow-unverified-fixture}'`,
which stores the task runs as `invalid`. The driver image has `plugins/intel` installed, so
`intel-deep` still selects PerfSpect.

### On the Intel Agent Toolkit

- **pgvector:** `pgvector_parameters` and `pgvector_resources` in `config.agent-toolkit.yaml` apply
  when the pgvector role runs. A toolkit re-run resets anything set by hand, including what
  `deploy/cluster/apply.sh` sized. The `core/helm-charts/pgvector` and `ALTER SYSTEM` recipe below
  is for the classic stack.
- **agent-sandbox v0.5 → v1.x:** add the ServiceAccount-token Secret and the two
  `AGENTSYSPERF_ROUTER_TOKEN_SECRET*` keys (§2a step 5), re-run `apply.sh` where a cluster
  profile is applied, and delete a stale `sandbox-router-deployment`. A v1.x Go router waits
  30 s for an answer to start, so leave `AGENTSYSPERF_EXEC_POLL_ABOVE_S` at its default, 20 s,
  or lower (§3).
- **NRI:** a cluster profile applied before the toolkit's NRI role last ran reports DRIFT at
  `apply.sh` step 4 until `AGENTSYSPERF_NRI_OWNER` is set (§8).

### From the pre-release multinode builds

Three things need doing when coming from a 0.2.x deployment:

| Do | Why |
|---|---|
| **Raise pgvector's `max_connections`** before a ladder above N≈86 | `run-streams` checks the store's connection budget before each rung (one connection per slot + 10) and refuses a rung that does not fit, where 0.2.x failed it mid-rung. The toolkit's pgvector chart takes no server settings, so set it in the server, and raise the memory limit with it (commands below) |
| **Upgrade `asp-runner` and the dashboard release** from this checkout | `asp-runner` gets the Lease rights for one-experiment-at-a-time, and the dashboard's Role gets read on the Lease. A newer driver under the old RBAC warns and runs unserialised (§8) |
| **Publish placement** in the contract: the driver pin in `AGENTSYSPERF_NODE_SELECTOR`, `AGENTSYSPERF_SANDBOX_NODES`, `AGENTSYSPERF_SANDBOX_POOL` | the dashboard's experiments and every chart run take task-pod placement from the contract. Without these, the driver lands on any node with the images label and a ladder's task pods go to the driver's own node, where the driver's CPU affinity caps N (§7) |

```bash
# Sizes from deploy/cluster/profiles/example.yaml: 600 connections is N=256 with 2x headroom.
# The memory first, from the toolkit checkout (the chart's default limit is 1 Gi):
helm upgrade pgvector core/helm-charts/pgvector -n pgvector --reset-then-reuse-values \
  --set resources.requests.memory=2Gi --set resources.limits.memory=8Gi \
  --set resources.requests.cpu=1 --set resources.limits.cpu=8
# Then the server. ALTER SYSTEM writes the data directory, so the setting outlives the pod;
# it takes effect on the restart, when readers of the store blink once.
kubectl -n pgvector exec pgvector-0 -- psql -U postgres -c 'ALTER SYSTEM SET max_connections = 600'
kubectl -n pgvector rollout restart statefulset pgvector
```

A stack re-deploy of pgvector resets the resources to the chart defaults (the
`max_connections` setting stays in the data directory); `deploy/cluster/README.md` §3 lists
that and the other things a toolkit re-run reverts.

These change behaviour with no action needed:
- **`streams.pool` and `streams.placement` default to `""`.** The pool is the contract's
  `AGENTSYSPERF_SANDBOX_POOL`, else discovered, and the run refuses if two pools are ready.
  Placement is derived from the node count: one node is pinned, several are spread.
- **`streams.nodeWindow: true`.** Each rung also writes a `<ladder>_n<N>__nodewindow` row.
  Its per-role load and node counters come from the role observers (`deploy/cluster/`).
  Without them the gaps are logged and recorded, and the rung is not failed.
- **`tb2-gateway` runs `--measurement-profile cluster`**: the density set plus `l3_cgroup`,
  the task pod's own hardware counters. Those need the observers and `perf_event_paranoid
  <= 0` on the sandbox nodes; otherwise the layer records its absence. A ladder's tasks run
  `density` whatever the caller gave.
- **One experiment at a time, cluster-wide** (§5). Applies to `helm install` from a shell
  too. `AGENTSYSPERF_EXPERIMENT_LEASE=off` turns it off.
- **Provenance.** Every Job run records the chart, the Helm release and, where `apply.sh`
  ran, the cluster profile.
- **Host-side venvs** need `pip install -e . --no-deps` after a pull to register new entry
  points (`l3_cgroup`, `vllm_serving`, the engines).

Deployments older than the contract (hand-written values files per run, images tagged by
hand, per-release ServiceAccounts) are a first install (§2): publish the contract and the
Secrets, then replace the hand-written values with the presets plus `--set` (§4). A database whose schema
drifted under an old build is refused (§8), never re-stamped.
