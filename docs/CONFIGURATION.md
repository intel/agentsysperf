# Configuration

Everything site-specific in AgentSysPerf is an environment variable, a command-line flag
or a file; nothing is a code edit. The rule that decides where a value lives: **a setting
that changes what is measured belongs on the command line of the run that measured it**
(and is recorded in that run's provenance); **a setting that says where to collect from or
where to store belongs in the environment or a file.** Two runs that differ in an
unrecorded setting are indistinguishable from two machines that differ, which is the
failure every rule below exists to prevent.

Precedence, wherever more than one source applies: explicit flag > exported environment
variable > configuration file > unset. "Unset" is a supported outcome: a layer that has
no target reports itself unavailable instead of guessing one.

Contents: [the store](#the-result-store) · [measurement profiles](#measurement-profiles) ·
[the cluster file](#the-cluster-file-configclusteryaml) · [every `AGENTSYSPERF_*`
variable](#environment-variables) · [other variables the suite reads](#other-variables-the-suite-reads).

## The result store

| Variable | Default | Meaning |
|---|---|---|
| `AGENTSYSPERF_HOME` | `~/.agentsysperf` | the directory holding `results.db` (the SQLite store), `artifacts/` and the dashboard launcher's state |
| `AGENTSYSPERF_STORE_DSN` | unset | an explicit store: `postgresql://user:pass@host:5432/db` (needs the `postgres` extra), `sqlite:///relative.db`, `sqlite:////absolute.db`, or a bare path. Unset means `$AGENTSYSPERF_HOME/results.db` |
| `AGENTSYSPERF_STORE_URL` | unset | the same thing under the name the Helm charts inject; `_DSN` wins when both are set |
| `AGENTSYSPERF_SQLITE_BUSY_TIMEOUT_MS` | `30000` | how long a SQLite writer waits for the lock before failing |
| `AGENTSYSPERF_HOST_ID` | the hostname | the driver's identity in `runs.host_id`. Two drivers writing the same run id into one store are refused; inside a pod the hostname is the pod name, so a re-run of the same id from a new pod needs this set to the recorded host |

A PostgreSQL DSN that is set but unusable (no psycopg, server unreachable) **aborts the
run**; it never falls back to SQLite, because rows written somewhere unexpected look like
rows that vanished. The DSN's password is masked wherever a store names itself.
`docs/STORAGE_LAYER.md` is the schema reference.

## Measurement profiles

A profile is a named set of measurement layers plus an LLM requirement
(`replay`, `live` or `any`), selected with `agentsysperf run --measurement-profile <name>`
and recorded in `runs.metadata`. `agentsysperf measurements profiles` lists them:

| Profile | Layers | LLM | Use |
|---|---|---|---|
| `baseline` | `l1_subspan`, `l1_system`, `cgroup_cpu`, `net`, `l3_perf` | replay | cross-vendor comparison: perf-based counters only, replayed LLM so run-to-run variance stays below the hardware effect |
| `minimal` | `l1_subspan` | any | smoke tests and CI: no privileges, no PMU |
| `density` | `l1_subspan`, `cgroup_cpu`, `net` | any | concurrency curves: no node-wide PMU layer, because at N>1 it cannot be attributed to one task |
| `cluster` | `density` + `l3_cgroup` | any | the task pod's own hardware counters, read on its node by the role observer (`deploy/cluster/`) |
| `intel-deep` | `l1_subspan`, `cgroup_cpu`, `net`, `perfspect` | any | PerfSpect TMA instead of raw counters; Intel-only (needs `pip install -e plugins/intel`), not a comparison baseline |
| `power` | `density` + `power` | any | host package power from turbostat beside the task counters |
| `serving` | `density` + `vllm_serving` | live | vLLM `/metrics` windows (prompt and cached tokens, prefix-cache hits, latency histograms; optional DCGM) |

Omitting `--measurement-profile` collects every discovered layer. A profile's LLM
requirement is enforced: `baseline` refuses a live LLM unless `--allow-profile-mismatch`
is given, and then stores `measurement_profile_satisfied = false`. At most one PMU layer
runs per run whatever the profile says; `RunContext` elects the owner (`l3_perf` before
`perfspect`), and `AGENTSYSPERF_PMU_OWNER=perfspect` is an accepted alias for choosing
PerfSpect, but the profile is the recorded form.

**Your own profiles** go in a TOML file: `./agentsysperf.toml` in the working directory,
`$AGENTSYSPERF_HOME/profiles.toml`, or the file `AGENTSYSPERF_PROFILES` names. Each
`[profile.<name>]` table has `measurements` (a list of plugin names; omit it for "every
discovered layer"), `llm` (`replay` | `live` | `any`, default `any`) and `description`;
any other key is carried into the run metadata verbatim. A profile naming two PMU layers
is rejected when the file loads.

```toml
[profile.portable-power]
measurements = ["l1_subspan", "cgroup_cpu", "net", "l3_perf", "power"]
llm = "replay"
description = "the baseline set plus package power"
```

## The cluster file: `config/cluster.yaml`

Where a cluster's router, gateway and measured nodes are, as one gitignored file instead
of a hunt through defaults: copy `config/cluster.example.yaml`, edit it, and the loader
(`agentsysperf.cluster_config`) exports the environment variables below only where they
are not already set. `AGENTSYSPERF_CLUSTER_CONFIG` names the file; otherwise
`./config/cluster.yaml` is read when it exists. Router URL and token may be `auto`
(discovered with `kubectl` from the current kubeconfig). The file carries no measurement
knob by design.

| Key | Exports |
|---|---|
| `sandbox.router_url`, `sandbox.router_token`, `sandbox.pod_node` | `SANDBOX_ROUTER_URL`, `SANDBOX_ROUTER_TOKEN`, `AGENTSYSPERF_SANDBOX_NODE` |
| `measurement.l3_host`, `measurement.perfspect_host` | `AGENTSYSPERF_L3_HOST`, `AGENTSYSPERF_PERFSPECT_HOST` (both default to `nodes.workload`) |
| `measurement.disable_emon`, `measurement.disable_perfspect` | `AGENTSYSPERF_DISABLE_EMON`, `AGENTSYSPERF_DISABLE_PERFSPECT` |
| `llm.base_url`, `llm.api_key` | `OPENAI_BASE_URL` and `OPENAI_API_BASE`; `OPENAI_API_KEY` (do not put a literal key in the file) |

`sandbox.router_secret` and `sandbox.router_secret_key` (`sandbox-router-auth`,
`ROUTER_AUTH_TOKEN`) name the Secret and key an `auto` router token is read from. A
top-level `AGENTSYSPERF_CONTRACT_VERSION` (absent: 1) is the file's contract version; the
loader refuses another major.

## Environment variables

Every `AGENTSYSPERF_*` variable the shipped code reads, grouped by what it configures.
Boolean variables accept `1`, `true` or `yes` unless a row says otherwise. Variables
marked *chart* are normally set by the Helm charts or the toolkit contract rather than by
hand.

### Engine selection and the Kubernetes sandbox engine

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_ENGINE` | the execution engine for `run` and `run-streams` when no `--engine` flag is given: `docker` (default), `k8s-sandbox` (also `sandbox`, `pods`, `k8s`), `host`, or an installed plugin (`docs/ENGINES.md`) |
| `AGENTSYSPERF_STREAM_BACKEND` | the pre-2.0 spelling for `run-streams` only (`docker` \| `sandbox`); still accepted, must agree with `AGENTSYSPERF_ENGINE` when both are set |
| `AGENTSYSPERF_STREAM_PROVISION` | **required by `run-streams` on `k8s-sandbox`** unless `run-streams --sandbox-provision` is given, which wins: `image` (the task's own image, scorable) or `pool` (a generic warm pod; measures admission and provisioning only). `image` applies the shipped image screen (next row) |
| `AGENTSYSPERF_SANDBOX_SCREEN_OK` | comma-separated tasks whose images you rebuilt and screened `OK` (`scripts/screen_task_images.sh`), which then run although the shipped screen (`src/agentsysperf/data/tb2_screen.json`) failed them. Without it, wherever `k8s-sandbox` boots a task from its own image (`run-streams` with `image`; `run` with `--sandbox-provision image` or `auto`, the default), a named task that screen failed is refused (exit 2) and a default set or `-n`/`--full` slice drops it. Recorded on the run (`task_selection.image_screen.operator_ok`) when it lets a task through |
| `AGENTSYSPERF_STREAM_POOL` | the warm pool the CPU admission gate reads; unset, the one pool with ready pods (two ready pools are refused) |
| `AGENTSYSPERF_STREAM_NODE` | pin every task pod to one node (`run --sandbox-node` wins when given) |
| `AGENTSYSPERF_STREAM_NODES` | comma-separated nodes; task pods are spread round-robin by slot. A serial `run` uses the first |
| `AGENTSYSPERF_SANDBOX_NODE` | the cluster file's export for the pod node (`sandbox.pod_node`) |
| `AGENTSYSPERF_SANDBOX_TRANSPORT` | the exec client, `httpx` (default) or `aiohttp` |
| `AGENTSYSPERF_SANDBOX_PROXY_ENV` | copy the driver's `*_proxy` variables into task pods and Docker containers. Off by default: it changes the task's environment and so its pass rate; a proxy URL carrying credentials is refused. Recorded on the provision row |
| `AGENTSYSPERF_EXEC_POLL_ABOVE_S` | k8s-sandbox engine: a command whose timeout is above this many seconds (default 20) runs detached in the pod, and the driver waits on it in requests that wait at most 25 s in the pod. Agent commands take it as the verifier's do: Terminus-2's, the LiteLLM agent's, the oracle's, Harbor setup commands and a staging plan's commands. A command at or below it, or with no timeout of its own (Terminus-2's tmux keys and reads), stays one blocking request, and so do the runtime probes and the file transfers. The default is 5 s under the 25 s window because a blocking command that ignores the SIGTERM `timeout` sends is killed 5 s after its timeout: at 20 s it has answered by 25 s, inside the Go router's 30 s. The pod sends nothing until the command ends or the window does, so the window must stay below every hop's limit on the wait for a response's headers, or on idle time: the Go sandbox router (`sandbox-router-go`, which Toolkit Manager v2.0.0 deploys through agent-toolkit v2.0.1) fails a request with 502 after its response-header timeout, 30 s by default. That limit belongs to the router's deployment, and the driver cannot change it: it is the router's `--response-header-timeout` flag, or the same key (`response-header-timeout`) in the YAML config file the router reads from `--config` or the `SANDBOX_ROUTER_CONFIG` environment variable. agent-toolkit v2.0.1 sets neither, and re-running its installer re-applies the router's Deployment from the upstream manifest, so a hand edit may not last. 25 s leaves 5 s for the answer itself and for a short request the runtime is still serving when the wait arrives. A request queued behind another window still open in the pod (a cancelled command's) can still be cut; the request after any failed one waits 1 s in the pod, so it answers in time. The Python router's `PROXY_TIMEOUT_SECONDS` (180 s) and nginx-ingress's default 60 s are longer. The request that starts the command returns its result as soon as the command ends, so a command shorter than 25 s costs one request, as without it, with no sleep in the driver. Measured on a loopback runtime, it takes about 0.6 ms more than the blocking path for a command with no output, 3.5 ms more for one with output on one stream and 5.7 ms more for one with output on both, which the pod reads back with one `cat` each; a longer command costs a request per 25 s. The caller gets what the blocking path returns: stdout, stderr, exit status (124 on a timeout), cwd and env. A router's 4xx is returned at once, as on the blocking path; a 5xx, a reset or a timeout is retried, for up to 5 s before the pod has first answered for the command and up to 60 s after that. The last such command's state, its output included, stays in the pod's `/tmp` (`.asp-polled-*`), where the agent and the verifier can read it, until the next such command starts or the verifier's download removes it. Where every hop allows a longer wait (the Go router's response-header timeout raised, say to its `--proxy-timeout` of 180 s, or the Python router), set this about 10 s under that limit (170 for 180): commands whose timeout is at most that go back to one blocking request each, and longer ones, every Terminal-Bench 2 verifier command among them, keep the in-pod wait, because that limit still ends any one request; the driver chart loads every `asp-cluster-env` key into the driver's environment, so the toolkit installer can set it there. `0` sends every such command this way; a value above a hop's limit lets a command longer than that limit fail there |
| `AGENTSYSPERF_RUNTIME_DEPS` | k8s-sandbox engine, image mode: the pip requirements (space-separated, so without markers) installed into each task container to serve the injected runtime. They replace the default, which is an exact set (fastapi 0.166.0 and everything it needs, 15 packages) on Python 3.11 to 3.15 and `fastapi uvicorn python-multipart opentelemetry-api<1.46` on any other Python; pip's markers pick one in a single install. Either way the installed versions are recorded on the provision row (`runtime_deps`) |
| `AGENTSYSPERF_PROXY_AS_IP` | with the above, pass the proxy by IP so the pod needs no DNS to reach it |
| `AGENTSYSPERF_SANDBOX_NAMESERVERS` | comma-separated resolver addresses (at most 3) an image-mode task pod uses instead of the cluster's (`dnsPolicy: None`): for a cluster whose sandbox egress policy blocks the cluster resolver but allows public addresses, where the driver chart's `sandboxEgress` allow is not wanted. A contract key, or `extraEnv`. Unset, the cluster's DNS. Recorded on the provision row when set |
| `AGENTSYSPERF_RUNTIME_HELD_PROBE` | k8s-sandbox engine, image mode: how `runtime_ready` waits for the pod's runtime. On by default (the held probe): the pod binds the runtime port before its pip install, in the process that later serves it, and the driver sends one readiness probe, which waits in the pod's accept queue and is answered as soon as the runtime serves. One router request per pod (two if the first arrives before the bind; a boot longer than `AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S`, 25 s by default, about one more per 25 s, because the driver cuts the hold there, before agent-sandbox v1.x's Go router would at 30 s, `docs/TOOLKIT_ONBOARDING.md` §3, *The router requirement*), and `runtime_ready` ends about 0.1 s after the runtime starts serving. `0`, `false`, `no` or `off` restores 2.0.0rc4's poll schedule (0.5 s growing x1.5 to 5 s, one request per poll, up to several seconds late), with the pod spec and probe this release builds without the held probe, for an A/B. Each booting pod keeps one router-to-pod connection open until its runtime serves, so whether the held probe is safe at high N depends on the router's code, not on the toolkit release: the Python sandbox-router of agent-sandbox v1.0.0 and later sets no cap on those connections, but v0.5.0's caps them at 100 per replica, and there more than 100 pods booting at once on one replica queue every other request through it, the agents' execs included. Toolkit Manager v1.2.0 and the classic 1.3.x stack are listed with agent-sandbox v0.5.0 (`docs/COMPATIBILITY.md`), and a Toolkit Manager v1.2.0 cluster runs its router from the moving `latest-main` image tag, so check the router itself: v1.0.0 and later print `Sandbox router configured with max_keepalive_connections` when they start and v0.5.0 does not (`kubectl -n agent-sandbox-system logs <router pod> | grep max_keepalive`, on each replica). Without that line, set `0` when more than 100 pods per replica can boot at once. During the install the pod's PID 1 is python3 rather than sh, about 12 MB more memory, which matters only under a tight memory limit. Recorded on the provision row as `runtime_probe` (`held` or `poll`; rows without it polled), next to `attempts`; held, the `runtime_ready` stage's `resolution_us` is the in-pod time from the runtime's serve stamp to the probe |
| `AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S` | the longest one held probe waits before it is sent again (default 25). Keep it under every timeout on the way: the Go sandbox router of agent-sandbox v1.x (Toolkit Manager v2.0.0) ends any request not answered in 30 s (`--response-header-timeout`), the Python router at `PROXY_TIMEOUT_SECONDS` (180 s by default and on Toolkit Manager v1.2.0), and any ingress timeout in front of either. Behind the Go router each hold the driver cuts is still, from the router's source, logged and counted as an upstream error (not yet observed live). Where every hop allows longer, a value just under the tightest (170 behind the Python router) saves the probes a long boot re-sends. A hold cut there, or at this cap, is sent again at once when it lasted 5 s or more, so it costs one more probe, not lateness; a cut sooner than that waits out the rest of the poll's interval (up to 5 s minus the cut), so values under 5 are late by up to that much. The runtime still answers each cut probe's request before the live one (about 20 ms each), and the Python router keeps that request open in the pod until its own timeout |
| `AGENTSYSPERF_RUNTIME_POLL_S` | poll the pod's runtime at a fixed interval (seconds) for the first 20 s instead of the default backoff, when sub-second `runtime_ready` resolution matters; costly at high N. With the held probe it only spaces probes that failed (one refused before the bind) |
| `AGENTSYSPERF_RUNTIME_BOOT_TRACE` | stamp the sandbox bootstrap's steps into the pod log (`kubectl logs --timestamps`) |
| `AGENTSYSPERF_OWNER_POD_NAME`, `AGENTSYSPERF_OWNER_POD_UID` | *chart*: the driver pod as owner of its Sandboxes, so the garbage collector removes them if the pod dies |
| `AGENTSYSPERF_DOCKER_CPU_LIMIT` | Docker engine: apply the task's declared `cpus` as a hard CFS limit, as image-mode pods get; use it for a Docker-versus-Kubernetes comparison |
| `AGENTSYSPERF_DOCKER_SHARED_NETWORK` | Docker engine: join the runtime's `bridge` network instead of creating one network per task (avoids a nerdctl race under churn) |

### `run-streams`

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_STREAM_PREFETCH` | provision the next task's environment while the current one runs. Off by default so stored rows stay comparable |
| `AGENTSYSPERF_STREAM_NODE_WINDOW` | also write a `<run-id>_n<N>__nodewindow` row per rung (`<run-id>__nodewindow` for a `--slots` run, which has no `_n<N>`) with node-scoped layers and the role observers' per-role load (the chart sets it) |
| `AGENTSYSPERF_STREAM_SERIALIZE_CLEANUP` | take one lock around every worker's cleanup instead of cleaning up in parallel (the original behaviour) |
| `AGENTSYSPERF_STREAM_PLAN` | a capacity planner's `plan.json`, stored as admission provenance after its self-hash verifies; data only |
| `AGENTSYSPERF_NODE_LEASE_PATH` | the node-local lock (`/tmp/agentsysperf-node-layers.lock`) that gives the node-scoped layers to one process per node; override for tests or an unusual tmp policy |
| `AGENTSYSPERF_EXPERIMENT_LEASE` | the cluster-wide one-experiment-at-a-time Lease is taken by the `k8s-sandbox` engine only; `on` forces it for any engine, `off` skips it |
| `AGENTSYSPERF_EXPERIMENT_HOLDER` | *chart*: in every shard of a fan-out Job (`run.parallelism>1`), the Job's name, which holds that Lease for all the shards until the last one ends. Unset, the run's id holds it |

### Measurement layers

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_PMU_OWNER` | name the PMU owner (`perfspect`) ahead of the default order; an alias for `--measurement-profile intel-deep`, which is recorded and preferred |
| `AGENTSYSPERF_L3_HOST` | run `l3_perf`'s `perf stat` over ssh on this host (an IP from inside a pod); unset means this machine |
| `AGENTSYSPERF_L3_TARGET` | what `l3_perf` counts: unset (node-wide `perf stat -a`), `self`, `pid:<N>` or `cgroup:<path>`. `self` with a remote host stands the layer down |
| `AGENTSYSPERF_L3_MAX_RUNTIME_S` | hard ceiling on the perf child (`timeout`), so a driver that dies abruptly cannot leave a sampler holding the PMU |
| `AGENTSYSPERF_PERFSPECT_HOST` | run PerfSpect over ssh on this host; empty means local |
| `AGENTSYSPERF_DISABLE_PERFSPECT` | stand the `perfspect` layer down without uninstalling it |
| `AGENTSYSPERF_DISABLE_EMON` | the off-switch of the separately installed EMON plugin; no effect without it |
| `AGENTSYSPERF_TURBOSTAT` | the turbostat binary the `power` layer runs (default: found on `PATH`) |
| `AGENTSYSPERF_VLLM_METRICS` | `name=url[,name=url...]` of vLLM `/metrics` endpoints; **required to enable** `vllm_serving`, which is otherwise inert with a stated reason |
| `AGENTSYSPERF_DCGM_METRICS` | a DCGM exporter URL (optional), with `AGENTSYSPERF_DCGM_POD` (a regex over `namespace/pod`) or `AGENTSYSPERF_DCGM_GPU` (`0,1`) to select the GPUs; one of the two is required when DCGM is set |
| `AGENTSYSPERF_VLLM_SAMPLE_S`, `AGENTSYSPERF_VLLM_TIMEOUT_S` | gauge sampling interval (default 1.0 s) and per-GET timeout (default 10 s) |
| `AGENTSYSPERF_VLLM_SCRAPE_PROXY` | how the vLLM and DCGM scrapes reach their endpoints: `direct` (default) ignores `http_proxy`/`https_proxy`, since metrics endpoints are in the cluster or on the local network; `env` honours them, for an endpoint only reachable through a proxy. Each window records it as `endpoint.scrape_route`; another value refuses the scrape |

### Replay and agents

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_REPLAY_INJECT_LATENCY` | `true` (exactly) re-imposes each recorded response's model latency on replay; unset or `false` serves replies at once, which is how every stored replay run was taken. Recorded in the run metadata |
| `AGENTSYSPERF_ALLOW_HOST_EXEC` | `1` lets a task that has no sandbox run the model's commands on this host; unset, such a task is refused |
| `AGENTSYSPERF_COMPLETION_TIMEOUT_SEC` | `sweep run --command-wait completion`: the longest wait for one command (default 180, or the recorded duration when that is longer) |
| `AGENTSYSPERF_UPSTREAM_KEY` | the key the record-mode proxy presents to the upstream LLM (default `OPENAI_API_KEY`) |
| `AGENTSYSPERF_LLM_MAX_TOKENS` | the `litellm` agent's output budget per model turn when the caller passes none (default `4096`); a value that is not a positive whole number aborts the run. Raise it (`16384`) for a thinking model that spends the budget on reasoning: two empty replies in a row end the trial, with an error that names this variable when the agent has run no command yet, and otherwise scored as it stands, with the same text in `runs.metadata.stopped_early_tasks`. Recorded as `agent_max_tokens` in the run metadata |
| `AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS` | the limit on failed model calls that end a `litellm`-agent trial as an error (default `3`). Before the agent has run a command it counts turns in a row with no usable reply: a failed model call of any kind and an empty reply count alike, in any mix, and a trial with no usable reply on any turn is an error too. After that it counts failed calls whose cause is the endpoint (HTTP 5xx, 429 or 408, a timeout, a refused or reset connection, a failed DNS lookup, or a failure that names no cause) or the gateway's content-safety guardrail (a block, whether LiteLLM answers it with HTTP 500 or with HTTP 200 and the block as the reply; the turn's `failure_kind` is `guardrail_block`, the trial's error says `blocked by the gateway's content-safety guardrail`, and the task is listed in `runs.metadata.guardrail_blocked_tasks`) with no usable reply between them: an empty reply neither counts nor starts the count again, and a failed call that is the model's own limit (another HTTP 4xx: a bad request, the context window, content policy; a context-window or content-policy error is one whatever its status) starts it again and leaves the trial scored. A trial either limit ends is stored with status `error`, not scored, so it counts in neither the pass rate nor the throughput, and `agentsysperf run` exits 1. A value that is not a positive whole number aborts the run. A model client that cannot import a module it needs, or an endpoint that answers 401, 403 or 404, stops the whole run at the first call instead. Recorded as `agent_max_failed_generations` in the run metadata |
| `AGENTSYSPERF_LANGFUSE` | `1` registers the Langfuse step-trace export on both agent loops (needs the `trace` extra and the standard `LANGFUSE_*` variables) |
| `AGENTSYSPERF_SWE_BENCH_DIR`, `AGENTSYSPERF_MINI_SWE_AGENT_SRC` | the mini-swe-agent SWE-bench adapter's checkouts (`SWEBenchAdapter`, a library class) (`~/swe-bench-verified`, `~/mini-swe-agent/src`) |
| `AGENTSYSPERF_SWE_BENCH_REVISION` | the Hub revision of the SWE-bench dataset (`main`); pin a commit for a byte-reproducible campaign |
| `AGENTSYSPERF_LLAMA_THREADS`, `AGENTSYSPERF_LLAMA_POOL`, `AGENTSYSPERF_LLAMA_GGUF_GLOB` | the six-phase agent's local-model pool: threads per replica, pool size, and where the GGUF model file is |

### The LLM path

Optional `asp-cluster-env` keys, which reach the driver as env; a host run may export them
too. Unset, a run behaves as before. Recorded as `runs.metadata.llm_path`: the class and
the flags, never the base URL or the key, with the `x-litellm-version` the responses named.

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_LLM_PATH` | the path class of the run's model calls: `litellm` (a LiteLLM proxy in the cluster, the Intel Agent Toolkit's `litellm.litellm.svc:4000`), `ai-gateway` (the toolkit's Envoy AI gateway, called directly: no LiteLLM, guardrail or cache), `edge` (LiteLLM through the toolkit's edge gateway, as a host calls it) or `direct` (a model server with no gateway). Unset, the base URL decides when it names one of those toolkit services, else the class is unknown; another value aborts the run. On `litellm` and `edge` the `litellm` agent sends `cache: {"no-cache": true}` in every request body, so LiteLLM's response cache does not answer, and a key whose `allowed_cache_controls` leaves out `no-cache` stops the run at the first call (HTTP 403). On any path, a reply LiteLLM says its cache served (`x-litellm-cache-key`) is used, but its turn's time is marked `timing_invalid` and its task is listed in `runs.metadata.gateway_cache_hit_tasks` and left out of the analyzers. Name the class for a port-forward: its URL names none |
| `AGENTSYSPERF_GATEWAY_GUARDRAILS`, `AGENTSYSPERF_GATEWAY_CACHE`, `AGENTSYSPERF_GATEWAY_HYBRID_ROUTER` | `true` or `false`: the gateway's content-safety guardrail, response cache and hybrid router as the toolkit installed them (`guardrails_enabled`, `litellm_cache_enabled`, `hybrid_router_enabled`). Recorded only; nothing the agent does depends on them. Another value aborts the run |

### Provenance written by a Job (the cluster contract)

Set by the driver chart from the `asp-cluster-env` ConfigMap, and recorded into
`runs.metadata.provenance`; a host run leaves them unset.

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_SOURCE_REF`, `AGENTSYSPERF_CHART`, `AGENTSYSPERF_RELEASE` | the commit the images were built from, the chart `<name>-<version>` and the Helm release/revision that rendered the Job. The source ref is the run's `source_ref` only where the running image names none and is known to be the contract's (under the toolkit, the chart passing both images and the two equal); otherwise it is kept as `contract_source_ref` when it differs |
| `AGENTSYSPERF_DRIVER_IMAGE`, `AGENTSYSPERF_CONTRACT_DRIVER_IMAGE` | the first is set by the chart to the image the driver container runs (`toolkit.image`, `image.*` or `devRepoMount.image` where set), over the contract's `AGENTSYSPERF_DRIVER_IMAGE` that `envFrom` brings; under the toolkit the second is the contract's, read from the ConfigMap when the pod starts. Recorded as `driver_image`, and `contract_driver_image` when the two differ. The driver takes the first as the running image only from chart 0.2.4 on (`AGENTSYSPERF_CHART`); under an older chart, or a Job no chart rendered, it is the contract's whatever ran, so it is recorded as `contract_driver_image`, with no `driver_image` |
| `AGENTSYSPERF_PROFILE` | the cluster profile `deploy/cluster/apply.sh` published (name, content sha, commit) |
| `AGENTSYSPERF_IMAGE_SOURCE_REF` | not the contract's: set by the driver and dashboard images from their `AGENTSYSPERF_SOURCE_REF` build argument (`unknown` when built without it, which is recorded as no ref). The run's `source_ref`; records written before 2.0.0rc5 kept it as `image_source_ref` beside the contract's, and every reader still reads them so |
| `AGENTSYSPERF_DRIVER_SA`, `AGENTSYSPERF_IMAGE_PULL_POLICY` | contract keys the driver chart itself reads at install: the ServiceAccount the Job runs as and the image pull policy. Not passed to the driver |
| `AGENTSYSPERF_CONTRACT_VERSION` | the contract's version, `N` or `N.M` (absent: 1). The driver chart, the dashboard's experiments and `deploy/cluster/apply.sh` refuse a major other than 1, naming both versions; `apply.sh` writes `1` where it is absent. An added optional key does not change it |
| `AGENTSYSPERF_ROUTER_TOKEN_SECRET`, `AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY` | optional contract keys the driver chart reads at install: the Secret, and its key, that `SANDBOX_ROUTER_TOKEN` is injected from. Absent, `router.token.secretName` / `secretKey` (`sandbox-router-auth` / `ROUTER_AUTH_TOKEN`) |
| `AGENTSYSPERF_LLM_MODEL` | optional contract key the driver chart reads at install: the model the cluster's gateway serves (`openai/qwen2-5-coder-14b` on the Intel Agent Toolkit), appended as `--model` in place of `run.defaultModel` when a preset sets one and `run.args` names no `--model` (`tb2-gateway` does). Not read by the driver |
| `AGENTSYSPERF_NODE_SELECTOR`, `AGENTSYSPERF_SANDBOX_NODES`, `AGENTSYSPERF_SANDBOX_POOL`, `AGENTSYSPERF_TOLERATIONS` | placement, as JSON; the chart derives `AGENTSYSPERF_STREAM_NODE(S)` and `_STREAM_POOL` from them |
| `AGENTSYSPERF_NRI_OWNER` | optional: whose `node.<name>` NRI CPU policies the cluster runs, `agentsysperf` (a cluster profile's, written by `deploy/cluster/apply.sh`) or `toolkit` (the toolkit's `nri_cpu_balloons` role's: `apply.sh` writes none, and the sandbox CPU basis is recorded as `toolkit_reserved_pool`). Unset, as before, except that a toolkit policy on a profile node is not overwritten (`deploy/cluster/README.md` §3) |
| `AGENTSYSPERF_EXPERIMENT` | the dashboard-started experiment and its choices, as JSON |
| `AGENTSYSPERF_PUSHGATEWAY` | a Prometheus Pushgateway URL; a finished `run` pushes its metrics there when set |
| `AGENTSYSPERF_DASHBOARD_URL`, `AGENTSYSPERF_GRAFANA_URL`, `AGENTSYSPERF_LANGFUSE_UI_URL` | the links the dashboard shows |

A Job's provenance also records `mesh_ambient`: whether the driver pod's traffic goes
through an Istio ambient mesh, read from its own network namespace (ztunnel's listeners on
15001, 15006 and 15008), since the mesh is on both the `reason` and the `act` hop. A run
on the `k8s-sandbox` engine records `runs.metadata.sandbox_stack`: the installed
`k8s-agent-sandbox` and the runtime image image-mode task pods serve.

### Dashboards and the launcher

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_HOST` | the hostname the single-host dashboards advertise in service URLs (default: this host's FQDN) |
| `AGENTSYSPERF_NODES` | comma-separated node names for `multinode_demo.py` when there is no `kubectl` |
| `AGENTSYSPERF_DASH_EXCLUDE_RUNS`, `AGENTSYSPERF_DASH_EXCLUDE_LADDERS`, `AGENTSYSPERF_DASH_MULTINODE_DEFAULT` | hide run ids or ladder-name prefixes from the selectors; preselect ladders on the multinode page |
| `AGENTSYSPERF_LAUNCH` | `off` pins the dashboard's host launcher off whatever its `launch_enabled` sentinel says (the dashboard chart sets it unless `launchEnabled`) |
| `AGENTSYSPERF_LAUNCH_JOBS`, `AGENTSYSPERF_LAUNCH_NAMESPACE`, `AGENTSYSPERF_LAUNCH_LIVE_MODEL`, `AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE`, `AGENTSYSPERF_CHART_DIR`, `AGENTSYSPERF_CLUSTER_ENV` | *chart*: the cluster experiments page (`deploy/dashboard/README.md`): on/off, the Jobs' namespace, the gateway model the live choice may call, the recorded fixture the ladder serves, where the baked-in chart is, the contract ConfigMap's name |
| `AGENTSYSPERF_LAUNCHED_BY` | set to `dashboard` on runs the launcher starts |

### Other

| Variable | Meaning |
|---|---|
| `AGENTSYSPERF_CLUSTER_CONFIG` | the cluster file (above) |
| `AGENTSYSPERF_PROFILES` | the measurement-profile TOML file (above) |
| `AGENTSYSPERF_TOPOLOGY`, `AGENTSYSPERF_ORCH_CORES`, `AGENTSYSPERF_INNER_THREADS` | `experiments/scaling/` and `examples/run_six_phase_sweep.py`: read the NUMA layout from `/sys` (`auto`), cores reserved for the orchestrator, inner threads per agent |
| `AGENTSYSPERF_REPO` | `experiments/scaling/run_full_aws.sh`: the checkout to run from (default: the script's own) |
| `AGENTSYSPERF_TEST_DSN` | the test suite only: a PostgreSQL server (`postgresql:///agentsysperf_test`) to run the store tests against, one schema per test; unset, they run on SQLite |
| `AGENTSYSPERF_MON_VENDOR` | `monitoring/run-native.sh`: where the Prometheus, Pushgateway and Grafana binaries were unpacked |

## Other variables the suite reads

| Variable | Meaning |
|---|---|
| `AWS_EC2_METADATA_DISABLED` | **`true` (exactly) for every LLM-backed run.** Off EC2 the AWS client probes the instance-metadata address on every call and times out, about 2 s per call charged to the open span. `agentsysperf preflight` checks it |
| `LITELLM_LOCAL_MODEL_COST_MAP` | **`True` for every LLM-backed run.** Unset, litellm fetches its model-cost map from GitHub each time a process imports it: a network call inside whatever window that process starts in, a retry thread beside the measured tasks when the fetch fails offline, and prices and context windows that can change between two runs. litellm compares the value with `true` ignoring case; `1` and `yes` leave the fetch on. Both images, the driver chart's Job, the dashboard's launcher and the `scripts/run-streams/` ladders set it; `agentsysperf preflight` warns when it is not set and an LLM endpoint or key is in the environment |
| `OPENAI_API_KEY`, `OPENAI_API_BASE` / `OPENAI_BASE_URL` | the LLM credentials and endpoint both agent loops use; `run --llm-api-key` / `--llm-base-url` override them |
| `SANDBOX_ROUTER_URL`, `SANDBOX_ROUTER_TOKEN` | the agent-sandbox router and its bearer token. The token is read by each worker from its own environment and is never stored on the pickled environment factory |
| `HARBOR_TELEMETRY` | every `harbor run` the suite launches sets it to `0` unless you exported it |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | the Langfuse SDK's own variables, read when `AGENTSYSPERF_LANGFUSE=1` |
| `OBSERVER_BIND` | the role observer's listen address (`deploy/cluster/`), all interfaces by default because other pods read it |
| `KUBECONFIG`, `http_proxy`/`https_proxy`/`no_proxy` | the usual: the `k8s-sandbox` engine uses your kubeconfig; `no_proxy` entries must be names, not CIDRs, because `urllib` and `httpx` ignore CIDRs |
