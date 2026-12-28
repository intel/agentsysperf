# Changelog

## 2.0.1

2.0.0 plus the review changes that 1.0.1 made to the single-host line: replay is checked,
runs can be tied to a verified tuning profile, nothing falls back silently, and
vendor-specific code is in plugins. Several of these make a run that used to pass fail,
stop or be stored `invalid`. That is intended. **Read *Upgrade notes* first: a fixture
recorded by 2.0.0 or earlier is refused until it is recorded again.**

The cluster contract stays at version 1 with no key added, and the store schema and the
chart templates are unchanged. The driver chart is 0.2.9 and the dashboard chart 0.4.2, each
for its `appVersion` alone. 2.0.1 has been tested on one host, not on a cluster
(`docs/COMPATIBILITY.md`).

### Replay

- **Every turn's command output is checked.** Record mode stores a fingerprint of what the
  agent saw before each turn, and replay compares this host's output with it. Times, ids,
  progress bars and shell prompts (a pod's name is in its prompt) are masked. On a
  difference `--on-divergence abort` (the default) refuses the turn with HTTP 422 and the
  trial ends; `flag` serves it. The run is stored `invalid` either way, with its reasons in
  `runs.metadata`. `run`, `run-streams` and `sweep run` take the option; `GET
  /replay/stats` on the proxy has the figures per trial.
- **A fixture with no fingerprints is refused** unless `--allow-unverified-fixture`, and
  such a run is stored `invalid`.
- **`sweep run --command-wait completion`** has Terminus-2 wait for each command to finish
  instead of sleeping for the recorded time. The fixture records the mode, and replay
  refuses another one.
- `agentsysperf run` exits 2 when the run is `invalid`, and 1 when a task ended in an
  execution error. `run-streams` exits 1 for both.

### Tuning profiles

- **`agentsysperf run --profile NAME`** checks the profile's ISA, the host settings it
  declares (governor, THP, NUMA balancing, hugepages, boost, SMT; read, never changed) and
  that its engagement counters can be read, before any task. It samples the counters during
  the run. A failure stops the run or stores it `invalid`. It is separate from
  `--measurement-profile`.
- A run without `--profile` is stored as `tuning_control.mode=uncontrolled`, with a
  snapshot of the host's settings.
- New vendor-neutral profile `tuned_host`. `base` targets the platform's default ISA; it
  named AVX-512.

### No silent fallback

- **A Terminal-Bench or SWE-bench task with no sandbox is refused** (`HostExecutionRefused`)
  instead of running the model's commands on the host. Set
  `AGENTSYSPERF_ALLOW_HOST_EXEC=1` to allow it; `--engine host` is a request for it. A
  setup step that cannot run is an error, not skipped.
- **A task whose verifier gave no verdict does not pass** on the agent's own report.
- **`tau_bench` is registered again.** It passes a task only on tau2's reward of 1.0 in
  every trial, and raises when tau2 is not installed.
- **`SWEBenchAdapter`** (the mini-swe-agent library class) is scored by the SWE-bench
  harness. A missing agent or dataset raises, and sample instances are never scored. The
  `swe_bench` benchmark is still the Harbor one.

### Plugins

- **Intel-only code moved to `plugins/intel`** (`agentsysperf-intel`): the `perfspect`
  layer, the `amx_only`, `amx_onednn`, `amx_numa_hugepages`, `full_xeon` and
  `openvino_xeon` profiles, and the `xeon_pptx` deck, under the same names. Imports move
  from `agentsysperf.measurements.perfspect`, `agentsysperf.reporting.xeon_pptx` and
  `agentsysperf.optimization_profiles` to `agentsysperf_intel`. The driver image installs
  the plugin.
- **`plugins/amd` and `plugins/arm`** are scaffolds that register nothing until a component
  is validated on that silicon.
- **`agentsysperf run -b NAME`** runs any installed benchmark adapter, with constructor
  arguments as `-A KEY=VALUE`.
- **`agentsysperf report --format F`** uses any installed generator that produces `F`;
  `--generator NAME` chooses between several.
- Analyzer recommendations no longer name one vendor's products as the remedy.

### Platform detection

- **Arm hosts are identified** by implementer and part, with SVE, SVE2 and SME. No memory
  bandwidth peak is estimated for them. No agentic run has been validated on Arm.
- **AMD L3 counts every instance.** It was `cpu0` times the sockets, which under-reported
  EPYC L3 by 8 to 16 times.
- AMD generations come from the CPUID family and model: 9B14 is Genoa (it was labelled
  Zen 5), and Turin's peak estimate uses DDR5-6000.

### Upgrade notes

- **Record replay fixtures again.** To replay an old one anyway, pass
  `--allow-unverified-fixture`: in the driver chart
  `--set 'streams.extraArgs={--allow-unverified-fixture}'`, in the ladder scripts
  `REPLAY_ARGS=--allow-unverified-fixture`. Those runs are stored `invalid`.
- **On Intel hosts, `pip install -e plugins/intel`** for PerfSpect, the AMX profiles and
  the PowerPoint report.
- **Pass rates are not comparable with 2.0.0's** where a task had no verdict: it could pass
  on the agent's report and now does not.
- Rebuild both images; the contract's `AGENTSYSPERF_DRIVER_IMAGE` and
  `AGENTSYSPERF_SOURCE_REF` follow (`docs/TOOLKIT_ONBOARDING.md` section 9).

### Known issues

- **The three known issues of 2.0.0 are still open**, although its entry planned them for
  2.0.1: the task-pod runtime port off the Intel Agent Toolkit, the helm binary in the
  dashboard image, and pillow 13.0.0 (CVE-2026-137940).
- **The five Intel profiles cannot be verified yet**: no shipped telemetry plugin
  advertises their counters, so `--profile` refuses them before any task runs.

## 2.0.0

The 2.0.0 release. It is 2.0.0rc8 with the version changed: the package version, both
charts' `appVersion`, and the image tags in the build commands. The driver chart is 0.2.8
and the dashboard chart 0.4.1, each for its `appVersion` alone. No code, template, default
or document otherwise differs from rc8, so what rc8 was validated on holds for 2.0.0
(`docs/COMPATIBILITY.md`).

What 2.0.0 adds to 1.0.1 is in the release-candidate entries below, 2.0.0rc1 to 2.0.0rc8.
Each entry's upgrade notes and known issues apply to 2.0.0 unless a later entry says they
were fixed.

### Known issues

Three items found in the release's security review are planned for 2.0.1:

- **The task-pod runtime port off the Intel Agent Toolkit.** An image-mode task pod serves
  the sandbox runtime on TCP 8888 without authentication, and off the toolkit the driver
  chart ships no policy that admits only the router. `docs/KUBERNETES.md` section 11 has a
  policy to apply until the chart carries one.
- **The helm binary in the dashboard image.** helm 3.22.1 is built with a Go release that
  has known vulnerabilities in its network and HTTP code. The dashboard runs only
  `helm template` on the chart inside the image, which opens no network connection. The
  image takes a helm release built with a fixed Go when there is one.
- **pillow 13.0.0, CVE-2026-137940.** A new advisory with no fixed release yet. The
  affected code is not reached by AgentSysPerf. `requirements.txt` moves to the fixed
  release when Pillow publishes it.

## 2.0.0rc8

The eighth release candidate: 2.0.0rc7 plus what the product security review asked for
before release. The dashboards are now described everywhere as what they are, a reference
implementation, and the dashboard chart's defaults no longer serve results without a login
or run as root. The package's measurement, run and store code is rc7's; the only package
change is the notice the dashboards draw. The driver chart's templates and the cluster
contract are unchanged. The driver chart is 0.2.7, for its `appVersion` alone, and the
dashboard chart 0.4.0, because two of its defaults change.

> **Reference implementation only.** The AgentSysPerf dashboard is a sample UI provided for
> demonstration and evaluation. It is not part of the supported AgentSysPerf product, which is
> the command-line tool. It has no authentication of its own and is not intended for
> production use. If you deploy it, you are responsible for securing it, for example behind
> ingress-nginx basic-auth or your platform's gateway, and for restricting network access.

### Added

- **The reference-implementation notice**, in the same words wherever a user meets a
  dashboard: at the top of every page of the three Streamlit apps (`multinode_demo.py`,
  `demo_app.py`, `live_dashboard.py`), in `README.md`, `deploy/dashboard/README.md`,
  `docs/KUBERNETES.md` §9 and `SECURITY.md`, in the dashboard chart's `values.yaml` and
  `Chart.yaml`, and in what `helm install` prints (a new `templates/NOTES.txt`, which
  also warns about each protection a release has turned off).
- **`SECURITY.md`: what a deployment has to secure itself.** The dashboards have no
  login, roles or session identity; a run started from the page records the
  `X-Forwarded-For` address, not a person; and the services a run starts (the node
  observer, the task-pod runtime, the Prometheus exporter, the replay proxy) speak plain
  HTTP without authentication and by default listen on every interface.
- **`ingress.allowAnonymous`** (dashboard chart, default `false`): the one way to serve
  the dashboard through its Ingress with no login. Refused with either launcher.

### Changed

- **The dashboard chart refuses to render an Ingress without a login.** With the Ingress
  on (the default) and no `ingress.basicAuth.secretName`, `helm install` stops and names
  the three ways on: a basic-auth Secret, `ingress.enabled=false`, or
  `ingress.allowAnonymous=true`. Before, the default values served every stored result
  to anyone who could reach the host.
- **The dashboard runs as a non-root user under `hostPath` too.**
  `persistence.hostPathRunAs` now defaults to the image's own user, `10001:10001`, where
  it was `0:0`. Root is still available, by name. A directory that user cannot write
  stops the pod at start with a message that says so and how to fix it, instead of
  failing later inside the app.
- **Both images upgrade setuptools to 78.1.1 or later**, beside pip: earlier releases
  have published advisories, and whichever copy the base image or a dependency brings
  stays in the image.

### Validated

- **Toolkit Manager v2.0.0, single node, 2026-12-21.** The live checks 2.0.0rc5 was
  validated with there were run again with the rc8 images and both rc8 charts, and each
  ended as it did on rc5: Terminal-Bench tasks in image mode with no agent and through
  LiteLLM, every measurement profile, the PVC and hostPath stores, the driver chart
  without the toolkit contract, a rejected and a missing router token, task containers
  that fail during boot, commands of up to 150 s through the Go router, a record and
  replay ladder, the experiment Lease, pool mode, and the dashboard's pages. The
  dashboard installed there (no Ingress, an ephemeral volume) upgraded in place to chart
  0.4.0 with its values unchanged. `docs/COMPATIBILITY.md` now names 2.0.0rc8 there.
- **Standalone, 2026-12-21.** On a cluster with ingress-nginx: the default values are
  refused; with a basic-auth Secret the dashboard answers 401 without credentials and 200
  with them; under `hostPath` the pod runs as 10001 with no capabilities, and a
  root-owned directory stops it with the reason.

### Upgrade notes

- **Rebuild both images as `2.0.0rc8`**, the tag the charts now default to.
- **A dashboard release with the Ingress on and no basic-auth Secret** is refused on
  upgrade. Name a Secret, turn the Ingress off, or set `ingress.allowAnonymous=true`.
  A release that sets `ingress.enabled=false` (behind a gateway, or reached through a
  port-forward) is unaffected.
- **A dashboard release on the default `hostPath`** now runs as `10001:10001`: give it
  the directory (`sudo chown -R 10001:10001 /var/lib/agentsysperf` on the node), name the
  directory's owner in `persistence.hostPathRunAs`, or set it to `0:0` to keep running as
  root. `ephemeral` and `pvc` releases already ran as that user.

### Known issues

2.0.0rc7's known issues still apply. Planned for 2.0.1:

- **Off the Agent Toolkit, nothing limits who may connect to a task pod's runtime.** An
  image-mode task pod serves the sandbox runtime on TCP 8888 without authentication, and
  the driver chart ships no ingress NetworkPolicy for the task pods, so any pod on the
  cluster network can reach it past the sandbox router. `docs/KUBERNETES.md` §11 says
  what policy to add until the chart has one.
- **The driver chart still runs as root under `hostPath`** (`persistence.hostPathRunAs`
  defaults to `0:0` there), because that mode writes into directories the operator
  names. `ephemeral` and `pvc` run as the non-root user.
- **The chart adds no certificate and does not force HTTPS.** TLS for the Ingress host
  is the operator's, and over plain HTTP the basic-auth password travels in the clear.
- **The services a run starts have no authentication** (`SECURITY.md`); narrowing their
  listen addresses by default is not in this release.

## 2.0.0rc7

The seventh release candidate: 2.0.0rc6 plus one dashboard-chart setting, with which the
dashboard's **Run an experiment** page can be turned on behind a gateway that signs
people in, as the Intel Agent Toolkit's does with Keycloak. Only the dashboard chart's
templates and the documents change. The package, the driver chart's templates, the cluster
contract and what the images contain are rc6's. The driver chart is 0.2.6, for its
`appVersion` alone, and the dashboard chart 0.3.6.

### Added

- **`launch.jobs.gatewayLogin`** (dashboard chart, default `false`), from Pramodh
  Vishwanath. Where a gateway in front of the dashboard signs people in, the cluster
  launcher (`launch.jobs.enabled`) renders without ingress-nginx:
  - the basic-auth Secret, Ingress and IngressClass checks are skipped;
  - the chart's own Ingress has to be off (`ingress.enabled=false`), because it would
    serve the page without a login;
  - the NetworkPolicy is still required, with the gateway's proxy pods in
    `networkPolicy.from`.

  With the default, the chart renders byte for byte as rc6's does. Checked on a
  single-node Toolkit Manager v2.0.0 cluster with the 2.0.0rc5 images, as a release with
  no route: the page renders, Start ran the smoke experiment as a Job and its run was
  stored. The dashboard's ServiceAccount can create and delete Jobs in the launch
  namespace; it cannot read Secrets, create Sandboxes or pods, or act in another
  namespace. Read *Known issues* before turning it on.

### Changed

- **Both launchers refuse an empty `networkPolicy.from`.** Kubernetes reads an empty or
  null `from` as no restriction, so the policy the chart rendered admitted every pod in
  the cluster to a page that starts work. A dashboard with no launcher renders as before.

### Upgrade notes

- **Rebuild both images as `2.0.0rc7`**, the tag the charts now default to.
- **A dashboard release with a launcher on and `networkPolicy.from` empty** is now
  refused: name who may connect.

### Known issues

2.0.0rc6's known issues still apply. Apart from the launcher check above, this candidate
was not run again on Toolkit Manager v2.0.0, and `docs/COMPATIBILITY.md` still names
2.0.0rc5 there.

- **With `launch.jobs.gatewayLogin`, the chart checks nothing about the gateway.** The
  login is the platform's: a route to the dashboard with a sign-in policy that admits
  only the people who may start cluster work. The chart does not look for the route or
  its policy, at install or before a start, so if either is missing or wrong the Start
  button stays on. On Toolkit Manager v2.0.0, a route with no policy of its own falls
  back to the gateway's policy, which checks an inference token and not a sign-in.
- **In an Istio ambient mesh, `networkPolicy.from` alone admits no one.** There a
  connection to the dashboard arrives on the mesh's port, TCP 15008, and the chart's
  policy opens only the dashboard's port. *Live* on Toolkit Manager v2.0.0:
  - with the chart's policy alone, a pod it names timed out, and ztunnel logged that a
    NetworkPolicy may be blocking port 15008;
  - with a second NetworkPolicy opening 15008 to that pod, it connected and no other pod
    did;
  - with 15008 open to everyone, every pod in the mesh connected, whatever
    `networkPolicy.from` said.

  So the platform adds that second policy, for the gateway's own proxy pods and no one
  else, as the toolkit's `headlamp-gateway-only` does for Headlamp. The chart does not
  check it (`deploy/dashboard/README.md`).
- **A run started from the page records the client's address**, not who signed in.

## 2.0.0rc6

The sixth release candidate: 2.0.0rc5 plus three fixes to what `sweep run` records for
each cell, found in a 192-trial SWE-bench replay sweep on one node. All three are in
`sweep/harbor_sweep.py`, on the Docker path `sweep run` takes; nothing a pod, the
cluster contract or a chart template does changes, and no dependency is added. The
driver chart is 0.2.5 and the dashboard chart 0.3.5, for their `appVersion` alone. This
candidate was not run again on Toolkit Manager v2.0.0 (`docs/COMPATIBILITY.md` still
names 2.0.0rc5 there).

### Measurement changes

Figures marked *live* come from one cell without these fixes and one with them at each
concurrency (two each at 48) on a 288-core Xeon host, replaying a recorded session
of a SWE-bench django task in Docker.

- **`p95_trial_latency_s` is now measured.** It read an `agent_execution.duration_s`
  that Harbor 0.21's trial result does not have (its `agent_execution` holds only
  `started_at` and `finished_at`), so every `sweep run` cell through 2.0.0rc5 stored 0.0,
  `cells_p95_latency_zero` counted all of them, and `ScalingAnalyzer` never had a p95 to
  corroborate a knee with (confidence 0.6, not 0.8). It is now the 95th percentile of the
  cell's agent windows, finish minus start, and NULL when no trial in the cell has one;
  each task row takes its trial's agent window. *Live*: 14.1 s at 8 trials, 14.6 s and
  14.7 s at 48, 35.1 s at 192. In one rc6 sweep over 8, 48, 96 and 192 trials on the
  same host, p95 went 14.3, 14.7, 19.9 and 39.7 s, and `ScalingAnalyzer` put the knee at
  96 with the p95 corroborating it, at confidence 0.8.
- **`concurrency_shortfall` comes from the agents that ran at once.**
  `achieved_concurrency_peak` counts a trial as open while it still waits for its
  environment, so at 192 trials it reached 192 while no more than 115-131 agents ever ran
  together, and the shortfall, taken from it alone, read 0. It is now the request less
  the lower of `achieved_concurrency_peak` and `agent_concurrency_peak` (77 in the *live*
  192-trial cell), and the cell's log line and warning name both peaks. A point stored
  before rc6 keeps both peaks in its metadata, so its shortfall can be taken again the
  same way.
- **`elapsed_s` loses the time litellm spent fetching its model cost map.** `harbor
  run` now gets `LITELLM_LOCAL_MODEL_COST_MAP=True` unless the caller set it, so litellm
  reads the map it ships with. Where the internet is reached only through a proxy, the
  sweep's `NO_PROXY=*` left that fetch waiting out its timeout, 16-20 s of every cell.
  *Live*: 63.3 s to 42.9 s at 8 trials, 82.3 s and 80.7 s to 64.0 s and 64.1 s at 48,
  160.8 s to 145.4 s at 192; at 48 trials, 35 trials a minute became 45. The cost was
  about the same in every cell, so it lowered small cells' throughput most: an rc5
  sweep's throughput rises faster with concurrency than the workload's does. litellm's
  reported costs now come from the installed litellm's map, which can lag the online one
  for a new model; set `LITELLM_LOCAL_MODEL_COST_MAP=False` to fetch it.

### Known issues

- At 192 trials on that host no cell ran more than 131 agents at once. rc6 reports the
  shortfall; it does not remove it.

## 2.0.0rc5

The fifth release candidate: 2.0.0rc4 plus fixes for scored task runs on pods (a site
proxy, commands that outlive what one request through the sandbox router may wait, the Go
router of Toolkit Manager v2.0.0 included, the runtime's packages, a task container that
exits during its boot), NO_PROXY handling for record/replay runs and task pods, provenance
that names the image a run's driver ran, less harness time inside the measured spans and on
a task's path, and setup on Toolkit Manager v2.0.0. The cluster contract stays at version
1, with one optional key added (`AGENTSYSPERF_EXEC_POLL_ABOVE_S`). The driver chart is
0.2.4 and the dashboard chart 0.3.4. Several recorded numbers move against rc4: read
*Measurement changes* before comparing an rc5 run with an rc4 run.

### Measurement changes

Most of these come from the harness spending less of its own time inside the spans it
measures, not from the workload. Figures marked *live* were measured on a single-node
Toolkit Manager v1.2.0 cluster (its Python sandbox router, `PROXY_TIMEOUT_SECONDS` 180),
with an rc5 build from before the last merges (the held probe an opt-in patch without its
fixes below, agent commands still one request each), paired with rc4 on the same cluster
(medians, interquartile range in brackets). The others are local (loopback servers, no
cluster). None was measured on Toolkit Manager v2.0.0; the release check there measures
them again.

- **Lower:**
  - k8s-sandbox `act` command spans of the LiteLLM agent, by about 4-5 ms per command
    *live* (-4.5 ms [-6.1, -3.6] against rc4 on httpx, n=63 paired tool calls; -4.9 ms
    against an rc4 run in the same session), and their l1 `cpu_time_s` with them (about
    5.4 ms less driver CPU per call, a mean of 10 ms ticks). The median tool call went from
    19.5 ms to 15.0 ms; against rc4 on aiohttp it does not move (-0.3 ms [-1.3, 0.5]). The
    local figure, 38 ms, does not hold on a cluster. This was measured with every agent
    command on one blocking request; those whose timeout is above 20 s, every LiteLLM
    agent command among them, now take the in-pod wait, which gives some or all of it back
    (*Higher*).
  - `admit/stage`, `commit/stage` and `admit/provision`, by at least one HTTP client build
    each (37-40 ms). The first task of each process (each run-streams slot) loses more
    there: its first request took 113-408 ms on rc4 and takes about 4 ms.
  - The agent span and `commit`, by their two opening probe reads (`net`, `cgroup_cpu`),
    which are now taken before the span starts (*Changed*). This mostly moves time rather
    than saving it. *Live*, the agent span is 36 ms shorter than rc4's [-38, -36] (n=6),
    and the time between a task's phases (task minus `admit`, agent span and `commit`)
    13 ms longer [12, 14]. About 26 ms of each span's 36 ms is the two reads, now timed
    between phases, and about 10 ms is a real saving, from the faster exec client;
    `commit` carries the same shift inside its ±0.5 s noise. Under the cluster profile,
    whose reads cost more, the agent span is 0.37 s shorter than rc4's and the time
    between phases 0.38 s longer (0.52 s against 0.14 s under the density profile): none
    of it went away. The agent window also loses `l3_cgroup`'s counter wait (up to 1.5 s),
    and task spans perfspect's collector start and `vllm_serving`'s opening scrape.
  - Image-mode `runtime_ready`, by about the readiness poll's lateness: it now ends at one
    held probe that the pod answers as soon as its runtime serves. *Live*, against the
    poll arm (`AGENTSYSPERF_RUNTIME_HELD_PROBE=0`, rc4's schedule): -1.11 s [-1.16, -0.22]
    (n=18), with 2 probes per boot instead of 5; a 0.1 s poll takes 22-33 for about the
    same `runtime_ready` (0.06 s later [-0.02, 0.13]). On a live rc4 cluster the poll was
    a median 1.17 s and up to 3.7 s late; locally the held probe is answered a median
    29 ms after the runtime serves, against 1.52 s for rc4's poll (10 boots each). The held
    arm's `admit` was 0.91 s lower too, but that build had the held probe's TCP_NODELAY
    defect (*Changed*), which cost about 33 ms on every small response from a held pod
    (`admit/stage` +81 ms, `commit/stage` +41 ms, +326 ms between phases per task). The
    `admit` and task-wall figures will come from the release check.
  - Image-mode `runtime_ready` of a pod whose container exits before its runtime answers
    (a failed pip install, a runtime that crashes): from the whole 180 s budget (*live*, a
    pip failure errored at 187-190 s after 39-40 probes, on rc4 and rc5's first build
    alike) to the container's exit plus about 3-8 s. Locally, with the kubelet showing the
    exit 1 s late: pip failing at 2 s, 5.5 s with the held probe and 6.8 s with the poll; a
    runtime crashing at 1.2 s, 7.4 s and 6.9 s; pip failing at 63 s, 71.0 s and 65.9 s.
    Its provision row reads differently (below).
  - Cluster profile (`l3_cgroup`): `admit`, by about 0.2 s on every task but the first,
    now that closing the previous pod's counter set is off the task's thread (`admit`
    minus `admit/provision` was 214-242 ms on a live rc4 cluster; locally 231 ms to 27 ms,
    the density profile's figure). In image mode the counter-set open (about 0.85 s) now
    overlaps `runtime_ready`, so the wait for it also leaves the gap between `admit` and
    the agent span (841 ms to 95 ms; density 83 ms) and task wall time falls by both
    (9.23 s to 8.28 s; density 8.23 s). In pool mode the open still starts when the claim
    returns: that gap grows by the 0.2 s `admit` loses, and task wall time is unchanged.
  - `reason` spans' `cpu_pct_mean` (httpx: 19-27% to 13-16%), which rc4's sampler
    charged with the preceding command's client build.
  - k8s-sandbox run-streams figures: rung `wall_s` and `granted_core_s_per_task`, by the
    shorter spans above; `driver_cpu_s_per_task` and
    `measured_core_s_per_task`, because the driver's CPU falls with the `act` spans.
  - The spans of tasks cancelled during a k8s-sandbox exec. One cancelled during a long
    (polled) command now ends, in image mode, when the Sandbox delete returns (locally
    0.51 s after the cancel, where it waited 3.6 s for the deleted pod's answers to fail
    with a 3 s termination grace, and 43 s with a hung pod; *live*, 2.2-4.0 s after the
    per-task cap). In a pool pod it ends when the 25 s wait open in the pod ends on the
    v0.5.0 runtime, at once on a runtime that serves requests concurrently, and at most
    30 s after the cancel with a hung pod or router (up to 85 s before).
- **Higher:**
  - k8s-sandbox commands whose timeout is above 20 s (`AGENTSYSPERF_EXEC_POLL_ABOVE_S`):
    every LiteLLM agent command (120 s), Terminus-2's tool install (120 s), the oracle's
    solution, Harbor setup commands and a staging plan's setup commands, so `act`, the
    oracle and setup phases, and `admit/stage` and `commit/stage` where the plan has setup
    commands. Each now starts in the pod and is waited on there, which costs over rc4's
    single request what the polled request costs over a blocking one. Locally (upstream
    v0.5.0 handler, paired medians of 200-300 reps) that is about +0.6 ms for a command
    with no output, +3.5 ms with output on one stream and +5.7 ms with output on both (one
    `cat` per stream). Each is still one request while it runs under 25 s, and a longer
    one costs one more request per 25 s, with no sleep in the driver. Not yet measured
    live; the release check measures it. Terminus-2's tmux keys and reads (no timeout)
    stay one request.
  - Verifier commands, every Terminal-Bench 2 verifier among them, pay the same over rc4's
    single request, plus about 2.4 µs of cancel bookkeeping each. A Terminal-Bench 2
    verify takes 3 requests when its command ends within 25 s. Offline its `commit` was
    within about 1.4 ms of rc4's (median of 8 interleaved rounds, on the longer request
    text before this release's last changes). *Live*, with 50 s requests: `commit` polled
    minus blocking -0.26 s [-0.40, 0.10] (n=18) and rc5 minus rc4 -0.04 s [-0.54, 0.18]
    (n=6), both inside the +0.27 s drift between sessions, with the same 24-25 router
    requests per task.
  - run-streams `tasks_per_hour`, `tasks_per_core_hour` and multinode
    `executed_tasks_per_hour`, for the same reasons as the shorter spans; l1
    `num_threads_peak`, by one on every sampled span while a task's environment is live
    (its event-loop thread).
  - The number of scored runs of tasks whose verifier outlives the Python router's 180 s
    cap, which rc4 stored unscored, and, behind the Go router of Toolkit Manager v2.0.0, of
    tasks with any command longer than 30 s, the agent's or the verifier's, which failed
    there with a 502. Their pass rates can move too, and such a command's `act` time now
    includes its whole run (not measured).
- **Either way:** `allocation_efficiency_pct` (spent over granted core-seconds), because
  the driver's CPU and the rung's wall clock both fall.
- **Read differently:**
  - Most `act` spans are now shorter than the l1 sampler's 20 ms interval and carry
    `sample_count` 0, so their `cpu_pct_*`, `rss_kb_peak` and `num_threads_peak` read 0
    for "not sampled" (13-37 of 200 sampled, against 200 of 200). PhaseProfiler can now
    call `act` `io_dominant`, and CPUBound's `act` `cpu_utilization` falls where its CPU
    figure is the driver's: both come from the harness, not the workload.
  - The `cgroup_cpu`, `net` and `l3_cgroup` records of agent and `commit` spans no longer
    bracket the same interval as their l1 record, because their opening reading now comes
    before the span's start. *Live*, under the cluster profile the agent span's
    `cgroup_cpu` and `net` durations read about 383-385 ms over l1's and `commit`'s about
    51 and 46 ms; under the density profile 36-40 ms (rc4: 18-23 ms). An analyzer that
    compares a layer's duration with l1's misreads this.
  - Image-mode provision rows record `runtime_probe` (`held` or `poll`; rows without it
    were polled). For a held probe the `runtime_ready` stage's `resolution_us` is the
    in-pod time from the runtime's serve stamp to the probe (0.04-0.07 s) instead of the
    last poll interval, so `runtime_ready_lo_s` sits within about 0.1 s of
    `runtime_ready`. Held, `attempts` is 1 (2 if the first probe arrives before the pod
    binds its port), plus one per 25 s of a boot longer than 25 s, where the driver cuts
    the hold (`AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S`), against about 5 for rc4's poll at
    usual boot times. The runtime answers each cut probe's request before the live one,
    about 20 ms each (locally, a 55 s boot: 3 requests and 60 ms from serve to answer,
    against 20-30 ms with one).
  - A pod whose container exits before its runtime answers gets a provision row with
    outcome `failed`, error_kind `SandboxRuntimeExited` (its exit code and the end of its
    log) and no `timeout_kind`, and its `runtime_ready` stage moves from `deadline` to
    `failed`. rc4 recorded outcome `deadline`, timeout_kind `runtime_ready`, timeout_s 180
    and error_kind `_RuntimeNeverAnswered`.
  - Cluster profile: an agent or `commit` span that opens before the node observer has
    listed its pod (it lists every 5 s) is recorded unmeasured at once, counted in
    `skip_reason`'s "counters were not ready for N span(s)", instead of waiting up to
    `start_wait_s`. Image-mode runs at usual boot times keep every l3 record (48 of 48
    with the observer's listing cadence); very fast provisioning (`image_ready` about
    1 s) leaves spans unmeasured instead of adding a harness wait (8-14 of 36 records).
  - `runs.metadata.provenance` (strings only; no latency or count moves): toolkit Jobs on
    an image other than the contract's record that image as `driver_image` and its own
    ref as `source_ref`, the contract's moving to `contract_*`; Job runs without the
    toolkit record a `driver_image` they never had; and `source_ref` is absent where the
    image names no ref and is not known to be the contract's (devRepoMount's stock
    python). Runs started by a driver chart before 0.2.4, every existing baseline
    included, are now shown with their stored `driver_image` as the contract driver image
    and no driver image.
- **Expected, not measured:**
  - With `AGENTSYSPERF_SANDBOX_PROXY_ENV` and a `*` in `no_proxy`, shorter
    `runtime_ready` and verifier times; in record/replay runs whose NO_PROXY was wrong,
    fewer failed or proxied loopback and in-cluster calls.
  - Pool mode: a cancelled verifier command's CPU no longer runs on after its task's claim
    is released. If the controller hands the released pod to a later claim, that task's
    `cgroup_cpu` and `l3_cgroup` readings drop by it; if it deletes the pod, as upstream
    agent-sandbox suggests, only node-level CPU (`l1_system`, `l3_perf`) during the pod's
    termination changes. *Live*, a Toolkit Manager v1.2.0 cluster deleted the released
    pod and made a new one: the second case.
- **Unchanged:** span definitions (`runtime_ready` still runs from `sdk_connect` until
  the runtime answers an exec); the `net` and `cgroup_cpu` values and their `duration_s`;
  image-mode boot install time and `image_ready` (*live* too); `admit/provision` under the
  cluster profile (the pod-up hook costs about 0.02 ms there); a healthy held boot under
  25 s (the runtime wait reads the pod only after a failed or cut probe).

### Security

- **The sandbox router's token no longer goes to a site proxy.** The agent-sandbox SDK's
  `requests` session read `*_proxy` from the driver's environment, so behind a site proxy
  the verifier's `tests/` upload and its log download went to the proxy, router token
  included, and came back 403: every scored task run on the k8s-sandbox engine was stored
  `unscored`, while agent commands (the harness's own exec client, `trust_env=False`)
  worked. Both SDK handles, the image-mode Sandbox and the pool claim, now set
  `trust_env=False` and go straight to the router. Thomas Willhalm found this and fixed
  image mode; with his fixes a six-task smoke on a single-node cluster behind a site proxy
  went from 0 of 6 scored to 6 of 6. rc5 extends the fix to pool mode.
- **The Pushgateway manifest runs under the Pod Security `restricted` profile**
  (`deploy/observability/pushgateway.yaml`): non-root as 65534:65534, the user the
  `prom/pushgateway` v1.9.0 image declares, the runtime's default seccomp profile, no
  privilege escalation and no capabilities. A namespace that enforces `restricted`
  refused the pod before. The push runs after the run summary, outside every span.
  Contributed by Ahmed Seemal.
- **filelock moves to 4.3.3** in `requirements.txt`: pip-audit reported 30 advisories
  against 4.2.9, all fixed in 4.3.0.
- **The router token in `docs/TOOLKIT_ONBOARDING.md` §2a belongs to a ServiceAccount with
  no rights.** agent-sandbox v1.x's Go router only authenticates its bearer token
  (TokenReview) and strips it before it forwards a request, so task pods never see it,
  but anything that can read its Secret can use it. The driver's own ServiceAccount, which
  rc4's guide named for the token, can read pod specs in every namespace; on
  Toolkit Manager v2.0.0 those include Langfuse's literal database password and S3 keys.
  Steps 2, 3 and 5 also hand the DSN, the LiteLLM key and the token to `kubectl` on stdin,
  not on its command line, where other users of the host could read them.

### Changed

- **k8s-sandbox execs reuse one HTTP connection.** Every sync exec ran in a fresh
  `asyncio.run`, so it built a new client, SSL context included, and opened a new
  connection. Each environment now runs its sync calls on one long-lived event loop, so
  every call through the sync wrapper (the agent's commands, the probe reads, setup and
  staging execs) shares one client and its keep-alive connection: about 40 ms to
  1.9-4.6 ms per exec on httpx locally, and about 3.5 ms to 1.2-1.9 ms on aiohttp, with
  one TCP connection per task instead of one per exec and no unclosed-session errors.
  *Live*, a LiteLLM agent's tool call went from 19.5 ms to 15.0 ms (median), about 4-5 ms
  per call paired (*Measurement changes*).
  - Idle connections are retired after 4 s on both transports, under uvicorn's 5 s
    keep-alive: a request sent as the server closed the socket failed with rc 1 (24 of 120
    httpx and 13 of 120 aiohttp execs at the libraries' defaults). A command that follows a
    reasoning step longer than 4 s reconnects, about 2-3 ms locally and about 1 ms *live*,
    where 0 of 120 execs failed at 4 s.
  - The k8s-sandbox factory pays the httpx path's one-time costs (the shared SSL context,
    the httpcore import, anyio's asyncio backend; about 110 ms) when it is built or
    unpickled, before any task. The first request of a process's first task takes
    3.9-4.0 ms and later tasks' 2.5-2.8 ms, against 113-408 ms and about 40 ms on rc4.
  - The sync wrapper costs less on the other engines too: 2.4 ms to 1.2-2.0 ms per exec for
    a backend that execs through asyncio subprocesses, as Harbor's Docker environment does
    (measured with `/bin/true`, not a container), and 7.2 ms to 5.3 ms on the host engine.
- **Probe readings are taken outside the span they measure.** `track_span` now takes every
  measurement plugin's opening reading before it stamps a span's start, as it already took
  the closing readings after its end, so the readings still bracket the work without being
  timed with it. The probes' own `duration_s` is unchanged; `docs/PLUGIN_DEVELOPMENT.md`
  states the order. Their time moves to between the task's phases, so this alone saves no
  task wall time (*Measurement changes*).
- **Image mode waits for the runtime with one held probe instead of a poll ladder.** The
  pod binds its runtime port before the pip install, in the process that later serves it,
  so the first readiness probe waits in the pod and is answered as soon as the runtime
  serves. Router requests during image provisioning fall from about 5-6 per pod to 1 (2 if
  the first probe arrives before the pod binds its port), plus one per 25 s of a boot
  longer than 25 s, but each booting pod now holds one router-to-pod connection until its
  runtime serves (see *Known issues* for the v0.5.0 router). The driver cuts a hold at
  25 s (`AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S`), before the Go router's 30 s, and sends
  it again at once; a boot that dies releases it at once, and a container that has exited
  ends the wait (*Fixed*). During the install the pod's PID 1 is python3 rather than sh,
  about 12 MB more memory. Both readiness probes stay one blocking request each, outside
  the in-pod wait that long commands take.
  - The pod's pre-bound socket is created with `IPPROTO_TCP`, so the connections uvicorn
    accepts from it get TCP_NODELAY, as with uvicorn's own listener (checked by running
    CPython 3.9 to 3.13, and from the 3.14 and main sources). The rc5 build behind the
    *live* held-probe figures lacked it: the body write of every small response from a
    held pod waited for the client's delayed ACK, +33 ms per `/execute` *live* and,
    locally through the router, +39 to +46 ms per small `/execute` and +40 to +43 ms per
    `/upload`. Large answers (256 KiB `/execute`, 1 MiB download) showed no difference.
- **The image-mode runtime container sets
  `terminationMessagePolicy: FallbackToLogsOnError`**, so the kubelet puts the end of a
  failed boot's log (pip's error, a traceback) in the pod's status, and the runtime wait
  quotes it before the pod is deleted. A runtime wait that is still failing after 5 s
  reads the task pod at most once per 5 s, with the existing get-pods permission. With the
  poll arm a healthy boot longer than about 5 s costs one read per 5 s (locally, a 12 s
  install made 1 read with unchanged probe gaps). Held boots cost no read unless a hold is
  cut (at the 25 s cap, or by a router or proxy timeout); then there is one read per cut,
  made while the re-sent probe is held, so the probe is not delayed.
- **Terminus-2's Harbor facade sets `polled_exec`**, and the LiteLLM agent, the oracle,
  Harbor setup and staging setup commands ask for the in-pod wait.
  `SyncEnvironmentWrapper.exec` takes a keyword-only `polled`, passed only to a backend
  whose exec accepts it. Commands with no timeout of their own, the runtime probes and the
  file transfers stay one blocking request.
- **Provenance keeps the contract's values only where they differ from what ran**, as
  `contract_driver_image` / `contract_source_ref`, and no longer writes
  `image_source_ref`. Under a driver chart before 0.2.4, or in a Job no chart rendered, the
  image in the env is the contract's whatever ran, so it is kept as
  `contract_driver_image` and no `driver_image` is recorded; the contract's ref stands in
  for `source_ref` only where the pod is known to run the contract's image. `db show`, the
  Markdown report and the dashboard read older records in the same terms: an
  `image_source_ref` is the source ref, the stored `source_ref` is the contract's, and a
  `driver_image` stored under a chart before 0.2.4 is shown as the contract driver image.
- **`cancel_task` no longer waits on a pool pod with a verifier command in flight**, nor on
  the claim's deletion: `stop()` cuts the request in flight and leaves the kill and the
  release to that command's exec, on the task's own thread.
- **`docs/COMPATIBILITY.md` lists the released Toolkit Manager v2.0.0**, tagged 2026-12-10,
  with agent-toolkit v2.0.1 and inference-toolkit v1.2.0: Kubernetes 1.35.4, agent-sandbox
  v1.0.12 with the Go sandbox router, LiteLLM v1.105.7, Istio 1.27.9 ambient, Envoy Gateway
  1.10.0 and Keycloak 26.8.2. The row is *Validated* on a single node for this release
  (2026-12-11), with AgentSysPerf installed by this repository's Helm chart
  (`docs/TOOLKIT_ONBOARDING.md` §2a); 2.0.0rc4 fails there on any command longer than 30 s.
  It replaces rc4's Toolkit Manager 2.0 *Expected* row and
  agent-toolkit `main` known-risk row. No toolkit release ships the `agent-sysperf`
  installer layer that the 2.0 pre-release had, so README.md, `docs/TOOLKIT_ONBOARDING.md`
  and `docs/COMPATIBILITY.md` no longer describe it or its teardown; a toolkit release that
  installs AgentSysPerf gets its own row once it ships and passes the joint checks.
  Documentation only: no recorded number moves.
- **The `asp-cluster-env` contract has one change rule**, in `docs/COMPATIBILITY.md`:
  within a major version keys are only added; renaming, removing or redefining one takes a
  new major, announced one minor release ahead in this file and in
  `docs/COMPATIBILITY.md`. `docs/TOOLKIT_ONBOARDING.md` §3 marks the keys the driver chart
  requires and when a run needs each of the others (the proxy keys behind a site proxy, for
  example), and chart tests pin the two keys the chart refuses to install without. The
  contract stays at version 1, with one optional key added (*Added*).

### Added

- **`docs/ENGINES.md` §3 tables the three ways to run**: Docker on one host, Kubernetes with
  the Helm chart, and Kubernetes on a toolkit cluster. The README links to it.
- **`AGENTSYSPERF_RUNTIME_HELD_PROBE` and `AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S`.** The
  first, set to `0`, restores rc4's poll schedule (with the pod spec and probe this release
  builds without the hold) for an A/B; the second (default 25) caps one hold below the Go
  sandbox router's 30 s response-header timeout and the Python router's 180 s
  `PROXY_TIMEOUT_SECONDS`; where every hop allows longer, set it just under the tightest
  (170 behind the Python router). Provision rows record which probe ran (`runtime_probe`).
- **The sandbox router's wait is a stated requirement, and `AGENTSYSPERF_EXEC_POLL_ABOVE_S`
  is an optional contract key** (`docs/TOOLKIT_ONBOARDING.md` §3). A task pod answers a
  command only when the command ends, so the router, and any proxy or mesh hop in front of
  it, must wait for a response to start longer than `AGENTSYSPERF_EXEC_POLL_ABOVE_S` plus
  5 s (a blocking command's timeout, then the 5 s `timeout` gives it before the kill) and
  longer than 25 s, the most one request of the in-pod wait waits in the pod. The Go router
  of agent-sandbox v1.x, which Toolkit Manager v2.0.0 installs, waits 30 s and then answers
  HTTP 502. That limit belongs to the router's deployment, and the driver cannot change it:
  it is the router's `--response-header-timeout` flag, or the same key in the YAML config
  file the router reads from `--config` or the `SANDBOX_ROUTER_CONFIG` environment
  variable. agent-toolkit v2.0.1 sets neither, and re-running its installer re-applies the
  router's Deployment. The 20 s default fits it, with 5 s to spare for a command that
  ignores SIGTERM. Where the router's timeout is raised to
  180 s, set the key to about 170 in `asp-cluster-env`: commands whose timeout is at most
  170 s then go back to one blocking request, and longer ones, every Terminal-Bench 2
  verifier command among them, keep the in-pod wait, because `--proxy-timeout` still ends
  any request at 180 s. `docs/TOOLKIT_ONBOARDING.md` §8 lists the 502, and
  `docs/KUBERNETES.md` §1 the requirement.
- **A pod-up hook for measurement layers.** `RunContext.env_pod_known()` and an optional
  measurement hook `observe_env_pod()` are called when a task's environment reports its pod
  is up (`SandboxPodEnvironment.set_pod_hook`, wired by `phase_spans.env_cgroup_cpu`), so a
  layer can prepare for the pod during provisioning instead of at the next span.
  `l3_cgroup`'s "counters on <pod>" INFO line and its refusal warning now say how many
  `/pmu/start` requests the set took and over how many seconds.
- **`test_polled_exec_equivalence.py`**: 30 tests that run the same command on the blocking
  and the polled path through the real exec client, against a copy of the upstream
  runtime's `/execute`, and require the same stdout, stderr, exit status, timeout status,
  cwd and env. Cases include binary and control bytes, 3 MB of output, signals, stdin,
  background children, commands near the kernel's argument limit and a router that is
  gone. Seven of the first 27 failed against the polled path as rc5 first had it.

### Fixed

- **Commands that outlive one request through the sandbox router run to their end, and
  their tasks are scored.** The Python router cuts a request after
  `PROXY_TIMEOUT_SECONDS` (180 s on Toolkit Manager v1.2.0), and the Go router of
  Toolkit Manager v2.0.0 answers 502 once a response has not started after 30 s, while the
  runtime in the pod keeps running the command. So a verifier that ran past the cap got a
  504, the download of its results queued behind it and timed out too, and the run was
  stored unscored (mteb-retrieve at high density, for one); behind the Go router any
  command past 30 s failed, an agent's as well. A command whose timeout is above
  `AGENTSYSPERF_EXEC_POLL_ABOVE_S` (default 20 s) now runs detached in the pod and is
  waited on there, in requests that each wait at most 25 s: every Terminal-Bench 2
  verifier, every LiteLLM agent command, Terminus-2's tool install, the oracle's solution
  and Harbor and staging setup commands. The request that starts it returns as soon as it
  ends, so the driver never sleeps and a command shorter than 25 s costs one request.
  *Live*, with 50 s requests, a 200 s command completed through the Python router's 180 s
  cap in 4 requests (rc 0 at 200.02 s). Thomas Willhalm found this and first ran the
  verifier detached; rc5 waits on it in the pod instead of polling.
  - It returns what the blocking path returns: stdout, stderr, exit status (124 on a
    timeout), cwd and env. Output that is not UTF-8 gets the runtime's own decode error at
    once, at the same byte position, and a command killed by a signal keeps the shell's
    notice (Killed, Segmentation fault, Terminated, Hangup) on stderr.
  - It runs the command once. A start whose request was lost on its way is sent again
    (*live*, on rc5's first build, with the client's keep-alive raised to 30 s to provoke
    the router's keep-alive race, 4 of 20 starts sent at a 5 s idle gap were lost and
    returned rc 1 without running the command), and one whose answer was lost does not run
    it twice: the start creates the command's output file under noclobber and runs the
    command only if the file did not exist yet.
  - It fails as the blocking path does. A router 4xx (sandbox not found, a token refused)
    is returned at once. Other failures end the exec after 5 s until the pod has answered
    for the command (a router that is gone: about 5 s and 6 requests, where the blocking
    path fails at once), and after 60 s, counted from the end of the first failed request,
    once it has. The request after a failed one waits 1 s in the pod, so it answers within
    the Go router's 30 s even when the failed one had queued behind another window.
  - A start the runtime cannot run at all ("Failed to execute command: ...", usually
    E2BIG: the polled start is about 850-900 bytes longer than the blocking text) takes the
    blocking path, so a command of about 129.9-130.8 KB, which fits the kernel's 128 KiB
    argument limit only there, runs, and a longer one gets the runtime's own error at once.
  - A command that outlives its deadline, or whose caller is cancelled, is killed with
    SIGKILL after its runner is stopped: every process whose stdout is the command's output
    file goes with its process group, so a stopped (SIGSTOP) runner or command no longer
    survives the kill, and no process or state file is left.
  - Without mkfifo, the in-pod sleep loop is bounded by wall time (`$SECONDS`). The last
    window ends at the deadline, so an overrun in an image without `timeout` is killed at
    its timeout plus 30 s. A pod with no writable `/tmp` sends its later commands blocking,
    without a refused start each.
- **Image-mode pods start again, and every pod serves the runtime from the same
  packages.** Image mode pip-installs the runtime server's packages into each task
  container at boot. Unpinned, every pod took the newest releases, and opentelemetry-api
  1.46.0 broke `get_logger()` under fastapi 0.165's telemetry: pods reported ready, their
  runtime never answered (`_RuntimeNeverAnswered`), and almost no task could start. Thomas
  Willhalm's cap (`opentelemetry-api<1.46`) got pods starting again. rc5 installs an exact
  set on Python 3.11 to 3.15 (fastapi 0.166.0, starlette 1.10.0, pydantic 2.14.4, uvicorn
  0.56.0, python-multipart 0.0.34, opentelemetry-api 1.45.3 and their dependencies, 15
  packages) and keeps the capped list for other Pythons, so an upstream release can no
  longer change what every pod runs mid-experiment. The installed versions are stored on
  the provision row (`runtime_deps`), and `AGENTSYSPERF_RUNTIME_DEPS` still replaces the
  list. Offline, boot install time showed no change beyond noise.
- **The image-mode runtime wait no longer probes a dead container until
  `runtime_ready_timeout`**, with the held probe and the poll alike. After a failed probe
  (refused, 502, or a hold cut unanswered) the wait reads the pod, at most once per 5 s
  from the start of the wait, and when the pod is Failed or its container has terminated it
  raises `SandboxRuntimeExited` with the exit code and the end of the container's log. The
  wait for the read ends when the next probe is due or at the deadline, so a slow or
  stalled API server moves neither (locally, with a 40 s stall and a 12 s budget, the wait
  still ends at 12.0 s held and 15.5 s polled), and only one read is out at a time. rc4 had
  this too: *live*, a pip failure errored at 187-190 s after 39-40 probes.
- **Record/replay runs merge NO_PROXY by whole entry and keep both spellings.** A run adds
  the loopback hosts to NO_PROXY so the model call reaches the local replay proxy directly.
  127.0.0.1 is now added even when 127.0.0.10 is listed, a list set only in lowercase
  `no_proxy` is kept instead of being replaced by `localhost,127.0.0.1`, and the union of
  both spellings goes to both, in a stable order. Calls that went to the HTTP proxy by
  mistake (the model call to the replay proxy; in-cluster names in the driver and, with
  `AGENTSYSPERF_SANDBOX_PROXY_ENV`, in task pods) now go direct. Contributed by Shifani
  Rajabose.
- **A `*` in NO_PROXY or no_proxy means bypass-all.** urllib, requests, aiohttp (litellm's
  async transport), pip and curl read `*,127.0.0.1,localhost` as a host list and sent every
  unlisted host through the proxy; httpx did not.
  - A record/replay run's driver now sets both variables to exactly `*`, so the post-run
    Pushgateway push goes direct too. A `*` in either spelling now covers both.
  - With `AGENTSYSPERF_SANDBOX_PROXY_ENV`, task pods and Harbor's Docker task containers
    now get exactly `*` instead of `*,localhost,127.0.0.1,::1`, so the image-mode pip
    install of the runtime and the verifier's downloads no longer go through the proxy.
- **A cancelled task ends when its environment goes.** When the driver's per-task cap
  cancels a task on the k8s-sandbox engine, an agent command in flight ends as soon as the
  environment is torn down (1.0 s against 25.2 s on rc4 locally, with a router that never
  answers), and `cancel_task` still returns at once. A long (polled) command ends at once
  when its Sandbox is deleted (image mode; *live*, the task returned 2.2-4.0 s after the
  cap), and within one 25 s wait in a pool pod, where its command is now killed before the
  claim is released (next entry). When Harbor's own verifier timeout cancels it in a pool
  pod, its command is killed too. On the host engine a cancelled command still holds the
  task's thread until it ends, so the driver's grace window and `TaskOrphanedError` behave
  as before.
- **A cancelled verifier command no longer runs on in a pool pod.** When the per-task cap
  cancels a task while its verifier waits on a long (polled) command, that command's
  process groups are killed and its state files removed, in one request, before the claim
  is released; before, the claim went back with the command still running. If the pod or
  the router has stopped answering, the kill gives up 5 s after the window open in the pod
  ends, at most 30 s after the cancel, and the claim is released anyway, so the task ends
  inside the driver's 60 s grace instead of after up to 85 s with `TaskOrphanedError`
  aborting the run.
- **A task cancelled during its verifier's long command ends with `TaskCancelled`**, as
  agent commands already did, instead of the command returning rc 1. Harbor's Verifier
  then no longer downloads `/logs/verifier` from a pod that is being deleted or released,
  and a cancelled task no longer logs a `harbor_verifier_download_failed` UNSCORED error.
- **A `/logs/verifier` download cut by the task's cancel is logged as one WARNING line**
  instead of an ERROR with the teardown's traceback. The run is still unscored, as
  `harbor_verifier_download_failed`.
- **`l3_cgroup` makes no observer call on the task's thread at a span boundary.** Closing
  the previous pod's counter set (`/pmu/stop`, about 0.2 s) and the once-per-run observer
  lookup (about 20 ms) ran inside `admit`, between `admit/provision` and `admit/stage`;
  both now run on `l3_cgroup`'s own threads, and the pod's set is opened as soon as the
  pod is up. Only the observer's 404 "no pod" (a pod it has not listed yet) is retried,
  every 0.5 s for up to 6 s and never on a span; a 404 for a missing cgroup or route is a
  refusal at once. A node whose retries ran out is not retried until it lists a pod, so an
  observer that never lists pods costs one request per task, as before.
- **`l3_cgroup` opens no counter set after the layer has stopped.** A `stop()` while the
  pod's identity was still being read (a task failing right after its pod came up) left a
  set open on the observer, holding one of its 4 slots until the 2 h idle reap. A set
  closed while the previous pod's set was still closing is no longer opened only to be
  closed at once.
- **The sandbox pod read behind `pod_identity` and the provision facts is single-flight.**
  When `l3_cgroup`'s thread and the task's thread ask at the same moment (as a pool claim
  returns), they send one `read_namespaced_pod` instead of two.
- **A span closes when a cancellation interrupts its closing reads.** When a cancelled
  task's closing `net` or `cgroup_cpu` read raised `TaskCancelled`, the span stayed
  registered with the sampler, and its l1 record was lost with the enclosing task span's.
  Both records are now kept.
- **Provision rows keep `proxy_env` and `nameservers`.** The sandbox backend recorded both,
  but both stores dropped them, so runs that changed a task's network, and with it its pass
  rate, could not be told apart.
- **A run's provenance names the image the driver ran.** `runs.metadata.provenance`'s
  `driver_image` and `source_ref` now name the image the driver container ran and the ref
  that image was built from. Under the toolkit both used to copy the cluster contract
  (`asp-cluster-env`), so a Job on `toolkit.image` or `devRepoMount.image` was stored under
  the contract's image and ref. The driver chart (0.2.4) now passes the running image
  explicitly as `AGENTSYSPERF_DRIVER_IMAGE`, overriding the envFrom copy, and the driver
  trusts that value only from a chart that sets it.
- **`docs/TOOLKIT_ONBOARDING.md` §2a works on an agent-sandbox v1.x router** (Toolkit
  Manager v2.0.0). Step 5 now creates `agentsysperf-router-client`, a ServiceAccount with
  no rights, mints its token into `asp-runner-token` and names it in the contract with `AGENTSYSPERF_ROUTER_TOKEN_SECRET`
  and `AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY=token`. Before, the step created neither, so
  the driver Job fell back to `sandbox-router-auth`, which agent-toolkit v2.0.1 does not
  create, and never started. The token is minted without `--audience`: agent-toolkit
  v2.0.1's router lists no `--authz-tokenreview-audiences`, so TokenReview checks the API
  server's own audience, and the guide's earlier advice to mint it for a router audience
  would get a 401. §8 lists the 401 and the `CreateContainerConfigError`. Toolkit Manager
  v1.2.0 (agent-sandbox v0.5.x) skips the step. Documentation only.

### Upgrade notes

- **Rebuild both images as `2.0.0rc5`**, the tag the charts now default to.

### Known issues

2.0.0rc4's known issues still apply, with two changes: the runtime server's packages are
now pinned (image-mode pods still pip-install them from a package index at start), and the
gateway-key issue is restated below. Also:

- **Toolkit Manager v2.0.0 is validated on a single node only.** The figures marked *live*
  in *Measurement changes* were measured on Toolkit Manager v1.2.0; 2.0.0 measures them
  again on v2.0.0.
- **A router token the router rejects (HTTP 401) is reported as a runtime that never
  answered**: each task errors after the 180 s runtime wait with `_RuntimeNeverAnswered`
  and a hint about the image's PATH and PyPI. The router's log shows the 401s; check the
  token (`docs/TOOLKIT_ONBOARDING.md` §2a step 5).
- **A task pod deleted on its own, with its Sandbox left, is recreated by agent-sandbox
  v1.0.12 under the same name**, and the driver goes on in the fresh pod without noticing
  that the task's state is gone. Deleting the Sandbox fails the task's next command within
  about 10 s.
- **A blocking command that ignores the SIGTERM `timeout` sends** is killed 5 s after its
  timeout, when the driver's own wait for the request ends too, so the agent sees the
  kill's 137 or a timeout (124), whichever comes first, as in rc4. The 20 s default of
  `AGENTSYSPERF_EXEC_POLL_ABOVE_S` keeps that inside the Go router's 30 s. Set above 25, it
  lets such a command meet the router's 502 instead (locally 1 of 8 trials at 25 s).
- **The agent-sandbox v0.5.0 runtime, which image mode injects into every task pod,
  answers one `/execute` at a time**, so an exec sent to a pod while an in-pod wait is
  open there (a cancel's kill, an exec from another thread) queues behind it, for up to
  25 s: *live*, with 50 s requests, such execs took a median 20.5 s and up to 50.1 s
  (n=121), against 11 ms outside a window. An in-pod wait's own request queued that way
  can get one 502 at the Go router's 30 s before its 1 s retry answers. Upstream's
  v1.0.12 runtime runs each command in a worker thread.
- **The in-pod wait still differs from the blocking path in a few cases:**
  - stderr that ends in an incomplete UTF-8 sequence gives the runtime's "invalid
    continuation byte" message instead of "unexpected end of data";
  - a command that ignores SIGTERM at its timeout gives 137 with its output, where the
    blocking path's client returns 124;
  - where the image has no `timeout`, an overrun is killed at its timeout plus 30 s, and
    `SyncEnvironmentWrapper` called from inside a running loop stops waiting at plus 10 s;
  - a runner killed from outside ("died") leaves its command running. That includes a
    runner SIGSTOPped during the first request: the kernel ends it with SIGHUP when that
    request's shell exits, and the exec returns rc 137 "runner died" and loses the partial
    stdout;
  - the last such command's state, its output included, stays in the pod's `/tmp`
    (`.asp-polled-*`) until the next one starts or the verifier's download removes it, and
    the agent and the verifier can read it;
  - after the pod has answered for a command, a pod deleted mid-command still costs up to
    60 s of retries, because the Go router answers a missing sandbox with a 502;
  - the file transfers and `missing_binaries` stay one blocking request, so a transfer
    longer than 30 s still fails behind the Go router.
- **Behind the Go router, each held probe the driver cuts at 25 s is still an error to the
  router.** From the router's source and Go's ReverseProxy, it logs one
  `upstream connect failure` per cut and counts it in
  `sandbox_router_upstream_errors_total`, presumably with reason `other` instead of
  `timeout`. Not observed live.
- **A pod read stuck behind a stalled API server keeps the environment's event loop from
  closing** until the client gives up, up to 4 x 5 s with its retries. The runtime wait
  itself is not delayed (locally, `asyncio.run` returned at 26.6 s for a wait that raised
  at 12.0 s).
- **On the agent-sandbox v0.5.0 router, more than 100 image-mode pods booting at once on
  one router replica slow every request through it.** Each booting pod holds one
  router-to-pod connection until its runtime serves (the held probe), and a boot longer
  than 25 s one more per 25 s, because the Python router keeps a cut probe's request open
  to the pod until its own timeout. agent-sandbox v1.0.0 and later set no cap on those
  connections; the v0.5.0 router, which `docs/COMPATIBILITY.md` lists with Toolkit Manager
  v1.2.0 and the classic 1.3.x stack, caps them at 100 per replica, and past that the
  agents' execs of running tasks queue inside their timed `act` spans. Only v1.0.0 and
  later log `max_keepalive_connections` when the router starts (checked at release tags):
  where a router does not, set `AGENTSYSPERF_RUNTIME_HELD_PROBE=0` when more than 100 pods
  per replica can boot at once. A Toolkit Manager v1.2.0 cluster runs its router from the
  moving `latest-main` tag, so check each one: *live*, one ran upstream main's Python
  router, which logs that line and sets no cap.
- **A cancelled command can still be running in a pool pod after its claim is released.**
  A cancelled blocking command (timeout at most `AGENTSYSPERF_EXEC_POLL_ABOVE_S`) runs on
  until its own timeout (`timeout_sec` + 5 s). If the pod or the router stops answering,
  the kill of a cancelled verifier command cannot land, so the claim is released with that
  command still running.
- **Exec connections are kept through 4 s of idle time**, under the 5 s keep-alive of a
  uvicorn-served router (*live*, the Toolkit Manager v1.2.0 router runs uvicorn with its
  default 5 s: 0 of 120 execs failed at 4 s, against 2 of 24 at 30 s, at idle gaps of
  4.98-5.00 s, though only 3 of the 120 fell in that window). A hop that closes an idle
  connection sooner brings back execs that fail with rc 1. The Python router's own
  connections to the pods keep httpx's default 5 s, so whatever the driver keeps, it can
  answer 500 to a request that lands on a pod connection the pod is closing, in a window
  of a few milliseconds around a 5 s idle gap: a blocking exec then fails with rc 1, and
  the in-pod wait sends its start again. The Go router's idle limits are not yet checked.
- **An image whose first `timeout` on PATH rejects `-k`** (BusyBox 1.30.1's) returns rc 1
  for every exec, agent commands included. `scripts/screen_task_images.sh` does not probe
  for it yet.
- **The driver reads the router's token once, when its pod starts**, so on agent-sandbox
  v1.x a run that outlasts the token's `--duration` gets 401s partway through: mint it
  again before such a run (`docs/TOOLKIT_ONBOARDING.md` §2a step 5).
- **One gateway key and one mesh identity, the driver's ServiceAccount, serve every agent
  of a run**, so there is no per-agent metering. Task-pod egress is whatever policy selects
  the task pods, and they reach a package index at boot. On k8s-sandbox there is no tool
  gateway (`docs/KUBERNETES.md` §11).
- **uv in a task pod with `no_proxy=*`** matches `*` against host names only, so it sends
  IP-literal hosts, 127.0.0.1 included, to the proxy. **apt ignores `no_proxy=*`**: with
  a proxy that does not answer, `apt-get install` fails (*live*, fix-git's verifier, which
  installs curl, failed that way), while pip and uv go direct.
- **tau_bench's own NO_PROXY handling** still matches hosts as substrings and appends after
  a `*`. Only scripts that drive the adapter directly are affected: `agentsysperf run` does
  not run tau_bench.

## 2.0.0rc4

The fourth release candidate: 2.0.0rc3 plus the fixes from its security review and
validation. The cluster contract is unchanged. One chart value is retired
(`sandboxEgress.dnsCidrs`), and the driver and dashboard now run as a non-root user: read
the upgrade notes before upgrading.

### Security

- **A task's env templates cannot read the driver's credentials.** A Harbor task's
  `[environment.env]` and `[verifier.env]` may hold `${VAR}` templates. They were resolved
  from the driver's environment and exported into the task pod, so a task naming
  `${SANDBOX_ROUTER_TOKEN}` was handed the router token.
  - A template now reads only a variable listed in `AGENTSYSPERF_TASK_ENV_ALLOW`
    (comma-separated, empty by default), and never one of the driver's own credentials.
  - A task that asks for anything else is refused at admission, by name (skip reason
    `env_not_allowed`).
  - No Terminal-Bench task declares env. An LLM-judged task (tau3-bench) runs once its
    key is listed; listing a key shares it with the task's code, the agent's included.
- **Task pods never reach the cluster's resolver**, which answers every internal Service
  name. The driver chart's `sandboxEgress` is now the task pods' whole egress and lists
  only:
  - the proxy, by address (`proxyCidrs` on `proxyPorts`). The driver hands it to the pods
    as an IP, so they need no DNS;
  - named resolvers (`nameserverCidrs`);
  - public addresses (`publicInternet`), the Agent Toolkit's own containment, for a
    cluster without it.

  The same eight Terminal-Bench tasks score identically, test for test, through a public
  resolver or the proxy alone as through cluster DNS (a single-node Toolkit Manager v1.2.0
  cluster).
- **The dashboard admits only its ingress controller** (`networkPolicy`, on by default).
  Its login is the controller's basic-auth on the Ingress, and the app has none of its
  own, so any pod that reached the Service directly skipped it, launcher included. Both
  launchers refuse to render with the policy off.
- **The experiments page shows and cancels only Jobs it started.** The Job named in its
  URL was read, its pod's log shown and a Cancel offered, for any Job in the namespace.
- **The replay proxy's record mode binds loopback only.** It signs forwarded requests with
  the upstream key, and `sweep run` bound it to all interfaces. `sweep run` now binds
  127.0.0.1, and the proxy refuses record mode on any other address.
- **Task pods get no privilege escalation, no service links and the runtime's default
  seccomp profile**, which also denies them `perf_event_open` on sandbox nodes that keep
  `perf_event_paranoid` low for the counters.
- **The driver and dashboard run as a non-root user** (`asp`, 10001:10001): no
  capabilities, no privilege escalation, the default seccomp profile.
- **`scripts/screen_task_images.sh` contains its probes**: a deny-all NetworkPolicy per
  run, no API token, no privileges. The probes run third-party images.
- **The images upgrade pip first** (the base image's 25.0.1 had six advisories) and take
  **helm 3.22.1** (3.21.4 had 39 in its Go dependencies), still checksum-pinned.

### Changed

- `docs/TOOLKIT_ONBOARDING.md` §2a: with direct internet, name public resolvers in the
  contract's `AGENTSYSPERF_SANDBOX_NAMESERVERS`; behind a proxy, give the proxy by address
  to `sandboxEgress`. Use a proxy that reaches the internet only: whatever it can reach,
  the task pods can reach through it.
- `docs/ENGINES.md`: the docker engine's containerd namespace is a naming scope, not an
  isolation boundary; use that engine only with datasets you trust.
- Every shell script passes ShellCheck.

### Fixed

- **The role observer starts.** Its root file system is read-only, and importing
  agentsysperf needs a writable temp directory, so since 2.0.0rc1 it exited before
  serving: `--measurement-profile cluster` recorded "no role observer answered" instead
  of pod-scoped counters. It now has a scratch `/tmp`. Re-run `deploy/cluster/apply.sh`
  to roll it out.
- **`docs/TOOLKIT_ONBOARDING.md` puts the dashboard's namespace in the mesh.** The Agent
  Toolkit's mTLS is strict mesh-wide, so a dashboard installed as documented could not
  reach the store: every page that reads it failed with "server closed the connection
  unexpectedly".
- **`agentsysperf analytics` and `export` print the extra's name.** Without DuckDB (the
  images ship none) their hint read "pip install agentsysperf", because the console
  took `[analytics]` for markup.
- **`--record` forwards to the contract's endpoint.** It read only `OPENAI_BASE_URL`, and
  the toolkit's contract sets `OPENAI_API_BASE`, so recording a replay fixture in a Job,
  as documented, was refused with "record mode needs an upstream LLM URL".
- **A run stopped by SIGTERM exits at once.** It cleaned up and then waited for its
  in-flight task's thread, often still waiting on a sandbox pod, until the kubelet's
  SIGKILL 120 s later; the run's Sandbox, which the pod owns, went only then. A
  `helm uninstall` mid-task now takes the driver and its Sandbox in about 2 s (measured
  122 s before, on rc3 and rc4 images alike).
- **A failed `run-streams` names its errors.** A rung that failed printed only
  "unhandled errors in a TaskGroup (1 sub-exception)".
- **The role observer keeps a counter set two hours without a mark**, not 30 minutes.
  An agent whose whole loop is one span (terminus-2) marks only at its ends, and a task
  that ran past 30 minutes lost its counters before the driver closed them.

### Upgrade notes

- **`asp-runner` with `sandboxEgress.enabled=true` and nothing else listed is refused**:
  that was the DNS allow alone.
  - With direct internet: `--set sandboxEgress.enabled=false`, and
    `AGENTSYSPERF_SANDBOX_NAMESERVERS` in the contract.
  - Behind a proxy: add `proxyCidrs` and `proxyPorts`.

  A `dnsCidrs` you chose is refused; rc3's default, which `--reuse-values` carries, is
  ignored.
- **Rebuild both images**: they add the non-root user.
- **Upgrade a release installed from an older chart with `--reset-then-reuse-values`**
  (helm 3.14 and later). `--reuse-values` keeps the old chart's values, so the driver
  Job renders without the new security context and the dashboard chart stops at its new
  `networkPolicy` keys.
- **`persistence.mode=hostPath` and dev mode (`devRepoMount`)** run as
  `persistence.hostPathRunAs`, the owner of the directories or the checkout. The default
  `0:0` is root, as before; set the owner's `uid:gid` to run unprivileged. Set the same on
  the driver and the dashboard when they share a store, or each leaves SQLite journal
  files the other cannot write.
- **A `pvc` store written by rc3 or earlier** holds root-owned files the non-root driver
  and dashboard cannot write. Hand the claims to `10001:10001` once
  (`docs/KUBERNETES.md` §8).
- **A dashboard served through something other than ingress-nginx** names that proxy's
  pods in `networkPolicy.from`. A controller on the host network connects from its
  node's address: name that with an `ipBlock`.
- **An LLM-judged dataset** needs its key listed in `AGENTSYSPERF_TASK_ENV_ALLOW`.

### Known issues

Planned for 2.1:

- **Image-mode task pods run as the task image's user** (often root) with its default
  capabilities and a writable root file system, because Terminal-Bench tasks install
  packages and write under `/app`. A cluster whose admission control enforces the
  restricted pod profile rejects them.
- **The runtime server is pip-installed into each task pod at start, unpinned**, so a
  sandbox with no route to a package index (no internet, no proxy) cannot run image-mode
  tasks.
- **The role observer has no authentication**. It serves node facts and counters and
  starts and stops counter sets; only the task pods' egress policy keeps them off it.
- **Images are referenced by tag and unsigned**: the Terminal-Bench task images, the
  sandbox runtime image, and the driver and dashboard images built on the nodes.
- **The hardware-counter layers need `kernel.perf_event_paranoid <= 0`** on the sandbox
  nodes, node-wide, and the role observer without a seccomp profile: the runtime's
  default denies `perf_event_open` to a non-root process, so a kubelet that applies it to
  every pod stops the counting (the observer's `/healthz` reads only the sysctl).
- **One gateway key and one mesh identity serve every agent of a run.**
- **Under the toolkit's NRI policies the CPU admission gate is skipped**, and the run
  records the basis `toolkit_reserved_pool`.
- **Sandbox CRs carry no TTL**; their cleanup relies on the driver pod's owner reference.
- **The docker engine runs a task's own compose file unscreened**, as root, through the
  nerdctl shim.
- **The dashboard's Concurrency-ladder experiment reads its replay fixture
  (`launch.jobs.replayFixture`) only from inside the driver image**: its Job is
  ephemeral and mounts nothing else.
- **The dashboard's in-pod launcher (`launchEnabled`) cannot start the `scored`
  preset**: that preset reads the router token with kubectl, which the dashboard image
  does not ship, so it is refused with "could not read secret". Use the Experiments page,
  or the launcher on a host.
- **`AGENTSYSPERF_L3_HOST` (`perf stat` over ssh) works from a host run only**: the
  driver image has no ssh client. In a Job, use `--measurement-profile cluster`.

## 2.0.0rc3

The third release candidate. It runs on the open-source **Intel Agent Toolkit**: Toolkit
Manager v1.2.0, which installs agent-toolkit `release-2.0.0` with agent-sandbox v0.5.0,
LiteLLM v1.84.0, Istio ambient and Envoy Gateway. It also keeps running on the classic
agentic stack. `docs/TOOLKIT_ONBOARDING.md` §2a is the install on the new toolkit;
`docs/COMPATIBILITY.md` lists what each release has been run on. The contract is
unchanged: every key below is new and optional, and leaving them unset keeps rc2's
behaviour, except where *Changed* says otherwise.

### Added

- **`AGENTSYSPERF_CONTRACT_VERSION`** (absent means 1).
  - The driver chart, the dashboard's experiments and the `config/cluster.yaml` loader
    refuse another major, naming both versions.
  - `deploy/cluster/apply.sh` writes `1` where it is absent, and refuses another major
    before changing anything.
- **The task pods' egress on the Intel Agent Toolkit.**
  - Image-mode task pods, and the warm pool `deploy/cluster` renders, carry
    `istio.io/dataplane-mode: none` (out of the ambient mesh) and
    `app.kubernetes.io/managed-by: agentsysperf`.
  - The driver chart's `sandboxEgress` (off by default) adds a NetworkPolicy, so those
    pods can reach DNS (kube-dns and NodeLocal DNSCache `169.254.25.10`) and a proxy
    (`proxyCidrs`/`proxyPorts`) under the toolkit's `eat-sandbox-pool-egress`, which
    allows public addresses only. Set it once, on the `asp-runner` release.
  - `AGENTSYSPERF_SANDBOX_NAMESERVERS` gives image-mode task pods named resolvers
    instead of the cluster's.
- **`AGENTSYSPERF_NRI_OWNER`** (`toolkit` | `agentsysperf`): who owns the `node.<name>`
  NRI BalloonsPolicies.
  - `deploy/cluster/apply.sh` no longer overwrites the toolkit's `nri_cpu_balloons`
    policies.
  - Runs under them record CPU basis `toolkit_reserved_pool`, with the policy's reserved
    set (`policy_reserved_cpus`), which is not the pool's width: the reserved balloon is
    narrower and resized as its load changes (13 to 15 of 192 CPUs on one toolkit node).
    The CPUs a task pod could use are each provision's `cpus_allowed_list`.
  - `profile.py nri-owner` reports who owns them.
- **`runs.metadata.llm_path`**: the LLM path's class (`litellm`, `ai-gateway`, `edge`,
  `direct`) and how it was decided.
  - The class comes from the contract key `AGENTSYSPERF_LLM_PATH`, else from the toolkit
    service named in the base URL, else it is unknown.
  - It also records the gateway's guardrail, cache and hybrid-router settings
    (`AGENTSYSPERF_GATEWAY_{GUARDRAILS,CACHE,HYBRID_ROUTER}`), whether the cache bypass
    was sent, and the `x-litellm-version` the responses named. Never the URL or the key.
- **The response cache is bypassed and its hits are caught.**
  - On a LiteLLM path, the litellm agent sends `cache: {"no-cache": true}` with every
    request.
  - A call LiteLLM says its cache answered (`x-litellm-cache-key`) is marked
    `timing_invalid`. Its task is listed in `gateway_cache_hit_tasks`, left out of the
    analyzers, and named in the report.
  - On the toolkit's default path, a repeated temperature-0 request was otherwise
    answered from cache in under a millisecond of gateway time.
- **A content-safety guardrail block is failure kind `guardrail_block`**, whether LiteLLM
  answers it with HTTP 500 (1.84.0) or with HTTP 200 and `content_filter` (1.105.1).
  - The trial's error says so, and the block text never enters the conversation.
  - `guardrail_blocked_tasks` lists the tasks.
- **Provenance:** `provenance.mesh_ambient` (Istio ambient enrolment, read from the pod's
  sockets) and `sandbox_stack` (the agent-sandbox SDK version and runtime image), on
  k8s-sandbox runs.
- **Optional contract keys `AGENTSYSPERF_ROUTER_TOKEN_SECRET` and
  `AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY`** name the router-token Secret, for agent-sandbox
  v1.x routers that take a ServiceAccount token.
  - The driver chart and the host scripts read them; `config/cluster.yaml` gains
    `sandbox.router_secret_key`.
  - Defaults are unchanged.
- **The driver-chart value `run.defaultModel`, and the optional contract key
  `AGENTSYSPERF_LLM_MODEL`**: the model a preset calls when its arguments name none.
- **`docs/COMPATIBILITY.md`**: the toolkit releases this release runs on, the support
  window, and the contract's versioning.

### Changed

- **The dashboard serves the cluster launcher only where its login is enforced.**
  - `launch.jobs.enabled` now also needs `ingress.enabled`, an `ingress.className`, and
    an IngressClass of that name served by `k8s.io/ingress-nginx`, looked up at install.
  - It is refused on a Gateway-only cluster such as the Intel Agent Toolkit's, and under
    `helm template` or a client-side `--dry-run` (use `--dry-run=server`).
  - Classic clusters with ingress-nginx and the basic-auth Secret are unchanged.
- **`tb2-gateway` takes its model** from `AGENTSYSPERF_LLM_MODEL`, else from
  `run.defaultModel`; the classic default is unchanged. Its models recipe names both
  gateways.
- **An HTTP 403 on a cache control stops the run** and says how to mint the key.
- **`deploy/cluster/apply.sh` reports DRIFT at step 4 instead of overwriting** a
  `node.<name>` policy that the toolkit's NRI role wrote, until `AGENTSYSPERF_NRI_OWNER`
  is set.
- **Image-mode task pods, and the warm pool `deploy/cluster` renders, mount no
  ServiceAccount token** (`automountServiceAccountToken: false`). The runtime and the
  task's commands never call the Kubernetes API, so an agent's code in the pod has no
  token to call it with; the toolkit's own pool does the same.
- The driver chart is 0.2.2 and the dashboard chart 0.3.2.

### Fixed

- **The k8s-sandbox engine works on agent-sandbox v1.0.x.**
  - Sandbox, SandboxClaim and SandboxWarmPool are read at `v1beta1`, which v0.5.0 and
    later serve; the NRI policy stays at `config.nri/v1alpha1`.
  - A cluster that serves no `v1beta1` is refused with the missing API named, instead of
    "no warm pool has ready pods".
  - Cleanup deletes no longer report success when the API is missing.
- **`deploy/cluster/apply.sh` and the role observer recognise both routers**: v1.x's
  `sandbox-router` and v0.5.x's `sandbox-router-deployment`/`router`.
  - The router balloon follows the live router, so router CPU is attributed on both.
  - No router, or two, is refused when applying and reported as drift when verifying.
- **`deploy/cluster/apply.sh` sizes the store through the public agent-toolkit 2.x
  pgvector chart** (`charts/pgvector`), as well as the classic one.
- **The node-layer lease file is created `0o644` with `O_EXCL`**, not `0o666` with a
  plain `O_CREAT`. It no longer follows a planted `/tmp` symlink, and another user's
  process can still share the lease.
- **The observer's `/pmu` endpoints count and read only the cgroup path they checked**,
  strictly below the cgroup root.

### Upgrade notes

- **On a profile-shaped cluster where the toolkit's NRI role has run since the profile
  was applied**, `apply.sh` reports DRIFT at step 4 until
  `AGENTSYSPERF_NRI_OWNER=agentsysperf` is set. Set it once.
- **A dashboard release with `launch.jobs.enabled=true`** needs ingress-nginx serving its
  `ingress.className`; elsewhere, turn the launcher off before upgrading.
- **agent-sandbox older than v0.5.0 is refused.** It serves no `v1beta1`.

### Known issues

These come from checking this release against a hardened rack baseline (default-deny
network policy, a hardened sandbox profile, image signatures). None of them affects a run
on the Intel Agent Toolkit or the classic stack, which enforce none of these; they are
planned for 2.1.

- **Image-mode task pods are not hardened.** They run as the task image's user (often
  root), with the runtime's default capabilities, no seccomp profile of their own and a
  writable root file system, because Terminal-Bench tasks install packages and write under
  `/app`. A cluster whose admission control enforces a hardened pod profile rejects them.
  The runtime server is pip-installed into the pod at start, unpinned.
- **Images are referenced by tag and unsigned**: the Terminal-Bench task images, the
  sandbox runtime image, and the driver and dashboard images built on the nodes.
- **The hardware-counter layers need `kernel.perf_event_paranoid <= 0`** on the sandbox
  nodes, node-wide (`deploy/cluster/apply.sh` reports it as drift otherwise). That also
  lets code in a sandbox open CPU-wide counters.
- **One gateway key and one mesh identity serve every agent of a run**, and requests carry
  no per-agent or per-task attribution for the gateway's own metering.
- **Under the toolkit's NRI policies the CPU admission gate is skipped**, not applied: the
  task pods share the toolkit's reserved pool with its platform pods, and the run records
  that basis (`toolkit_reserved_pool`) instead of a width to admit against.
- **Sandbox CRs carry no TTL**; their cleanup relies on the driver pod's owner reference.
- **The `sandboxEgress` DNS allow lets task pods resolve cluster Service names**, though
  private addresses stay blocked. Where the site lets DNS out,
  `AGENTSYSPERF_SANDBOX_NAMESERVERS` avoids that.

## 2.0.0rc2

The second release candidate. It is 2.0.0rc1 plus the fixes below; the 2.0.0rc1 entry
that follows describes the whole 2.0 line against 1.0.x and is kept current.

- **Errors reach the operator, not the browser.** The dashboards show only an exception's
  type (the image and the chart set `showErrorDetails` to `type`), say "Could not open the
  result store" when the store is unreachable instead of reporting no results, and the
  failures that were swallowed are now logged or reported; SWE-bench's `_update_preds`
  keeps an unreadable predictions file and writes atomically.
- **litellm is held to the 1.103 line** so filelock can move to 4.2.9, which clears 13
  advisories (see the 2.0.0rc1 *Security* entry).
- **opentelemetry-api 1.45.2** (CVE-2026-126360).
- **typer is capped below 0.29**, whose vendored click broke the CLI-docs gate.
- **CI upgrades pip** to 25.1 or newer before installing the extras (see *Upgrade notes*),
  and gives pip-audit a cache directory of its own (platformdirs 4.14.6 and later refuse
  the job container's shared HOME).
- The Helm charts are 0.2.1 (driver) and 0.3.1 (dashboard); only their `appVersion`
  changed.

## 2.0.0rc1

The first release candidate for 2.0.0. The 2.0 line joins the public 1.0 line (one host,
Docker) and the pre-release multinode builds into one tree: the same
benchmarks and measurement layers, plus a Kubernetes execution engine for the Intel AI for
Enterprise Agent Toolkit, task-sized concurrency ladders, a shared PostgreSQL store and GPU
serving metrics. The entries below are written for a 1.0.x user; the last section is for
deployments of the pre-release multinode builds. The README's *Migrating from 1.0.0* table
is the short form. Every fix in 1.0.1 is included. `requirements.txt` carries 1.0.1's
refreshed pins except litellm and filelock (see *Security*) and streamlit, which is no
longer core.

### Added

- **Execution engines** (`agentsysperf.engines`). One name selects where a task's commands
  run and, for `run-streams`, the admission, preflight and cleanup gates for them, built
  together so they cannot disagree. Built-ins: `docker` (default), `k8s-sandbox`
  (Kubernetes agent-sandbox pods through the sandbox router: the Agent Toolkit path) and
  `host` (this machine, no container; refuses tasks that declare one). Third-party engines
  register under the new `agentsysperf.engines` entry-point group; `agentsysperf list`
  shows what is installed. Guide: `docs/ENGINES.md`.
- `--engine/-e` on `run` and `run-streams`, with `AGENTSYSPERF_ENGINE` as the fallback for
  both.
- Every run started by the CLI records `runs.metadata.engine`
  (`{"schema": "engine/v1", "name": ..., "selected_by": ...}`); in-process benchmarks record
  `host`.
- **Kubernetes runtime.** The `k8s-sandbox` engine runs each task in an agent-sandbox pod
  through the sandbox router (`--sandbox-router`, `--sandbox-provision auto|image|pool`,
  `--sandbox-node`); it needs the new `sandbox` extra (the Kubernetes client, aiohttp and
  the agent-sandbox SDK). `deploy/chart` runs the driver as a Kubernetes Job with its RBAC
  and volumes, from four presets (`smoke`, `tb2-gateway`, `streams-live`, `streams-replay`)
  against the cluster's `asp-cluster-env` contract (made by hand for now; see *Known
  issues*); `deploy/dashboard/chart` deploys the dashboard; `deploy/cluster/` applies a
  node-topology profile and runs the role observers that count hardware events on a task
  pod's own cgroup. A cluster-wide Lease runs one experiment at a time. Guides:
  `docs/KUBERNETES.md` and `docs/TOOLKIT_ONBOARDING.md`.
- **Concurrency ladders.** `run-streams --rungs 1,8,16` runs one rung per slot count and
  stores each task run of rung N as `<run-id>_n<N>_s<slot>_<task>[_r<k>]`, plus a
  `<run-id>_n<N>__nodewindow` row when the node window is on; no row is named after the
  rung itself (`docs/STREAMS.md`). `run-streams` also runs on the `k8s-sandbox` engine,
  which needs `--sandbox-provision image|pool` there (or `AGENTSYSPERF_STREAM_PROVISION`,
  which the flag overrides); it refuses a rung that a PostgreSQL store's connection budget
  cannot hold, and gains `--run-id` and `--output`. `scripts/run-streams/` holds the ladder
  and aggregation helpers; `docs/STREAMS.md` is the guide.
- **GPU serving metrics.** The `vllm_serving` measurement layer records GET-only windows of
  vLLM `/metrics` (prompt, cached and generated tokens, prefix-cache hits, latency
  histograms) and, optionally, per-GPU DCGM energy and activity. It is inert, with a stated
  reason, unless `AGENTSYSPERF_VLLM_METRICS` names an endpoint; the `serving` measurement
  profile selects it. The LiteLLM loop also records cached prompt tokens per turn.
- **Measurement profiles.** `run --measurement-profile` chooses the layers (`baseline`,
  `cluster`, `density`, `intel-deep`, `minimal`, `power`, `serving`, or a profile of your
  own in `./agentsysperf.toml` or `$AGENTSYSPERF_PROFILES`) and records the choice on the
  run; `agentsysperf measurements profiles` lists them. A profile's requirements are
  enforced (`baseline` needs a replay LLM); `--allow-profile-mismatch` runs anyway and
  stores the run as not comparable.
- **Measurement layers:** `cgroup_cpu` (per-container CPU), `l3_cgroup` (hardware counters
  scoped to a task pod, through the role observers), `net`, `power` (host package power
  from turbostat `PkgWatt`; it reads RAPL, so it composes with any PMU layer) and
  `vllm_serving`.
- **Analyzers:** `network_latency` and `task_signature` are registered.
- **Agent invokers are plugins.** The new `agentsysperf.agent_invokers` entry-point group
  ships `litellm`, `noop` and `terminus-2` (Harbor's own Terminus-2 agent, driven
  unmodified). `run --agent` selects one; `agentsysperf agents list` and
  `agentsysperf agents preflight` inspect them; `run --llm-base-url` and `--llm-api-key`
  point a live run at an endpoint.
- **PostgreSQL result store** (the `postgres` extra). `AGENTSYSPERF_STORE_DSN=postgresql://...`
  (or `AGENTSYSPERF_STORE_URL`, the name the charts inject) shares one store across nodes;
  SQLite stays the default. A DSN that is set but unusable aborts the run instead of falling
  back to a file, and the DSN's password is masked wherever it is printed.
- **Cluster dashboard.** `multinode_demo.py` (port 7870) reads the store for the node
  inventory and preflight across nodes, the concurrency ladder and where its CPU goes, and
  per-benchmark agent performance. It can launch experiments: that is off by default, and
  the cluster launcher is refused without a login (`deploy/dashboard/README.md`).
- `src/agentsysperf/data/tb2_screen.json`: a screen of all 89 Terminal-Bench 2 task images
  for `python3` and `pip` (54 pass; image-mode sandboxes need both), with each task's
  declared CPUs, memory and agent timeout. The cluster dashboard's *Characterize a task*
  offers the 54 that pass.
- **Multi-node sweep groups:** `agentsysperf sweep import --group-id --group-label --scenario`
  joins the sweeps of several nodes into one experiment, with each node's provenance probed
  from the node itself.
- `agentsysperf preflight` checks `AWS_EC2_METADATA_DISABLED`. Off EC2, boto3's metadata
  probe adds a fixed delay to every LLM call, and that time is charged to the agent's `act`
  phase.
- **litellm reads its packaged model-cost map in both images**, in the driver chart's Job,
  in runs the dashboard launches and in the `scripts/run-streams/` ladders
  (`LITELLM_LOCAL_MODEL_COST_MAP=True`), and `agentsysperf preflight` warns when an LLM
  endpoint or key is in the environment without it. Unset, every process that imports
  litellm fetches the map from GitHub as it starts; offline, the failed fetch leaves a retry
  thread running beside the measured tasks.
- **Documentation:** `docs/CLI.md` (generated from the CLI), `docs/CONFIGURATION.md` (every
  `AGENTSYSPERF_*` variable), `docs/ENGINES.md`, `docs/KUBERNETES.md`, `docs/STREAMS.md`
  and `docs/TOOLKIT_ONBOARDING.md`.
- **Project files:** `CONTRIBUTING.md` (DCO sign-off), `CODE_OF_CONDUCT.md`, this file, and
  a CI workflow (`.github/workflows/ci.yml`) that runs the suite on Python 3.12 and 3.13
  plus the ruff, bandit, pip-audit, helm, CLI-reference, document-reference, leak and
  copyright-header checks. Every code and configuration file carries the Apache-2.0 SPDX
  header. The leak check reads the commit messages a push or pull request adds along its
  first-parent line, after the commit named in `scripts/release/history_baseline.txt`.

### Changed

- **Breaking: the import package is `agentsysperf`.** `from src.protocols import ...`
  becomes `from agentsysperf.protocols import ...`. The source lives under
  `src/agentsysperf/` (a src layout), a wheel ships that one top-level package, and there
  is no `src` compatibility shim. Plugins must update their imports. The Harbor environment
  classes moved from `terminal_bench.environment` and `terminal_bench.harbor_environment` to
  `agentsysperf.benchmarks.environments.base` and `agentsysperf.benchmarks.environments.harbor`.
- **streamlit and plotly left core** for the `dashboard` extra (and `dev`, so
  `pip install -e ".[dev]"` collects the whole suite). Install `agentsysperf[dashboard]`
  before starting a dashboard. torch and transformers stay in the `inference` extra; the
  pre-release multinode builds had them in core.
- **harbor is pinned to exactly 0.21.0.** 1.0 accepted any harbor from 0.8.0 (1.0.1's
  `requirements.txt` pinned 0.22.0). The suite imports harbor's internal module paths, and
  0.21.0 is the version the scored path has been run against.
- **litellm is held to the 1.103 line** (`litellm>=1.103.10,<1.104`; `requirements.txt` locks
  1.103.10). 1.0 accepted any litellm from 1.73.0 (1.0.1's `requirements.txt` pinned
  1.100.4). Every release from 1.104.0 on caps filelock below 4 (see *Security*), and 1.106
  breaks native tool calls (see *Fixed*).
- **Both container images install with `requirements.txt` as a constraints file**, so every
  package the pip-audited lock pins ships at that version; before, the images resolved
  `requirements-driver.txt`'s floors on the day of the build. Packages the lock does not
  cover (the Kubernetes client, the agent-sandbox SDK, psycopg, streamlit, plotly and their
  dependencies) still resolve from their floors.
- **One PMU owner per run.** `l3_perf` and `perfspect` no longer both program the counters:
  the measurement profile chooses (`--measurement-profile intel-deep` selects PerfSpect) and
  is recorded on the run, and the layer that stands down says why in the run's coverage
  line. `AGENTSYSPERF_PMU_OWNER` is still accepted as an alias; it warns, naming the winner,
  when the probe it names cannot collect.
- **`openclaw` and `tau_bench` are unregistered** because neither can score. Both stay
  importable; `agentsysperf list` no longer offers them.
- **`agentsysperf run` defaults to `--max-turns 200 --timeout 3600`**, the 1.0 values (the
  pre-release multinode builds had 30 and 420). The toolkit presets pin their own.
- **The default `run-streams` task set is 19 tasks**, not 23: extract-elf, path-tracing,
  prove-plus-comm and winning-avg-corewars left it because their images have no `pip`,
  which costs a full timeout per task in an image-mode sandbox. The file keeps 1.0's name,
  `clean_tasks_23.txt`. Seven of the 19 still fail that screen, and an image-mode rung
  drops them (next entry).
- **The shipped image screen is enforced where a task's image boots its Sandbox.** On
  `k8s-sandbox`, `run-streams` with `--sandbox-provision image` runs the default
  set minus the tasks `src/agentsysperf/data/tb2_screen.json` did not pass (12 of the 19)
  and prints which it dropped, and `run` with `--sandbox-provision image` or `auto` (the
  default) trims a `-n`/`--full` slice the same way. A task named with `--tasks` that the
  screen failed is refused with its screen result and exit 2, before any Sandbox is
  created; it used to wait out `--timeout`. The screen reads a task by its name without
  the org prefix, as the task loaders do, so `terminal-bench/<task>` is refused too. A task the screen does not list runs with a
  warning. `AGENTSYSPERF_SANDBOX_SCREEN_OK` names tasks whose images were rebuilt and
  screened `OK`. Every `run-streams` task run, and a `run` the screen applied to, records
  its task set and what the screen did to it as `runs.metadata.task_selection`. Other
  engines and `pool` provisioning run the tasks they were given, as before.
- `scripts/run-streams/ladder.sh` without `SCREEN=1` ladders the size-1 default tasks the
  shipped screen passed, and says how many; it used to pass all of them, which
  `run-streams` now refuses at every rung. A rung that `run-streams` refuses (exit 2)
  stops the ladder, where the loop went on to the next rung and ended in an empty table.
- **`agentsysperf run` exits 1 when any task ended in an execution error** (stored with
  status `error`: it never started, or its agent never reached the model), and prints the
  number of such tasks in red, as `run-streams` already did. It used to print a green
  `0/1 passed` and exit 0. A task the agent ran and failed is still a scored result and
  exits 0. The throughput under the task table counts only the tasks that ran; a run whose
  every task errored shows none (one task that failed at provisioning in 0.04 s read as
  1670 tasks/min). The driver chart's fan-out Job (`run.parallelism>1`) therefore fails
  a shard on its own (`backoffLimitPerIndex`, `maxFailedIndexes`) instead of failing
  the whole Job at the first failed pod, which terminated every other shard mid-task;
  the Job still ends `Failed`. Fan-out now needs Kubernetes 1.29 or later.
- **Only a reply that names no action switches the `litellm` agent to ReACT text
  parsing.** A failed model call or an empty reply no longer counts towards the switch.
- **A trial that switched to ReACT text parsing says so where it is stored.** The switch was
  an INFO log line only, so a trial that changed agent mode part-way looked like any other.
  It is now a WARNING, and the trial records after which turn and why: in
  `runs.metadata.react_fallback_tasks`, in `extra.react_fallback` on that turn's `llm_call`
  span and on the task's span, as a ReACT fallback column in the task table
  `agentsysperf run` prints and in the cluster dashboard's remote-call ledger, and as
  `[ReACT fallback]` on the run's progress line.
- **A task stored with status `error` keeps no reward and never counts as passed**, even
  when the oracle ran: its verdict judged a task the agent did not finish.
- **Every reader leaves execution errors out of the pass rate, not only `run`.** The
  Markdown and pptx reports, `db ls`, `db show`, the dashboards' Start Here and launch
  results and the Concurrency Ladder tiles count passed over the scored tasks and show the
  execution errors beside it (`1/1 passed, 1 execution error`; `none scored, 2 execution
  errors`); a dead endpoint's run used to read `0/2 passed`, the same as two scored zeros
  (in `db show`, `total_tasks: 2` and `passed_tasks: 0`). The report's task table and the
  Agent Performance page's gain a Status column, and an Error column when a task has one;
  `db show` lists each task with its status and error, and an aborted run's reason.
  `run`'s own summary line and its task table's Total/Avg row count the same way, so an
  unscored task is out of their denominator too (`1/2 of the rest passed, 1 unscored`);
  the row used to divide by every task, the line by every task but the errors.
- **The analyzers leave out the tasks in status `error`**, whose spans time failed model
  calls or a wait for an environment: a run against an endpoint answering 500 was
  diagnosed `inference_dominant` and `phase_profile_reason`. The run records the tasks it
  left out as `runs.metadata.analysis_excluded_tasks`, and when every task errored no
  analyzer runs and the coverage line says why. The Agent Performance page's phase and
  network sections leave the same tasks out, and the report says under its verdicts
  whether they were left out or, for a run stored before, included.
- **A Concurrency Ladder rung's tasks/h counts the task runs that executed**, as the
  backend and multinode comparisons already did. A trial against a dead endpoint ends after
  three failed calls, so counting errored runs made a failing rung look faster. Its
  per-task costs (container CPU-s and granted core-s per task, tasks per core-hour) divide
  by the same count, so a cheap error no longer halves the cost per task; the CPU they
  divide is still everything the rung spent, errored runs included. A rung in which no
  task run executed shows no per-task cost instead of a 0. Allocation efficiency, a ratio
  of the rung's CPU to its grant, is unchanged.
- **`run --replay` requires `--tasks`** naming the recorded tasks, as in 1.0. It is refused
  before any work starts and says what the fixture holds.
- **A replay-fixture miss is fatal**: the replay proxy answers HTTP 400 and the trial ends
  at once with `fixture miss` in its log, as in 1.0 (the pre-release builds answered 503 and
  the client retried). The proxy also says it in an `X-AgentSysPerf-Fixture-Miss` header,
  and the `litellm` agent knows a miss by that header, not by the 400 or the message: it
  ends the trial as an execution error at the first miss, before or after a command, with
  an error that names the fixture and the request key (`fixture miss: replay fixture <path>
  has no reply for request key trial=<key> turn=<n>; ...`), and records the call's
  `failure_kind` as `replay_miss`. A miss used to be read as the model's own limit
  (`model_limit`), and the trial ended only because its error text contained `fixture
  miss`.
- **`agentsysperf sweep run` is back** (the pre-release builds had dropped it). As in 1.0,
  `--dry-run` cells are stored as synthetic, and `--emon` refuses a real sweep up front when
  no EMON plugin is installed. The default sweep id gains a random suffix
  (`sweep_<epoch>_<8 hex>`): two sweeps started in the same second used to share one id.
- **`sweep run` sizes each cell's trials to its concurrency.** `--attempts` (Harbor's
  `-k`, passes through the task set) is optional: unset, each cell gets
  `max(1, ceil(waves × concurrency / tasks))` attempts, where the new `--waves` (default 2)
  is the rounds of trials each concurrency slot gets, as `run-streams --stream-multiple` is
  for a rung. Density 2 on a 192-core basis is 384 agents: over the 10 default tasks, 77
  attempts and 770 trials. A given `--attempts` is used for every cell, and a sweep in which
  any cell's concurrency exceeds tasks × attempts is refused (exit 2) before it starts,
  naming the cells and the smallest `--attempts`, or number of tasks, that fills them. The
  plan table shows each cell's attempts and trials and the prompt the total; each point
  records `attempts` and `trials_planned`, and the sweep its `attempts` and `waves`
  (`docs/STORAGE_LAYER.md` §3.8–3.9). `SweepSpec.attempts` defaults to `None` (sized per
  cell) for Python callers too, `examples/run_scaling_sweep_tb2.py` included. `--waves`
  must be a finite number above 0: exit 2 otherwise, and `SweepSpec` raises `ValueError`. A
  `--dry-run` with an `--attempts` that cannot fill a cell is refused too, and its
  synthetic points store `completed_trials` as the cell's `trials_planned` (it was tasks ×
  attempts). For Python callers, `HarborSweep.run()` raises the new
  `agentsysperf.sweep.SweepRefused`, before it stores anything, for a cell that cannot
  fill, a sweep with no tasks and the image refusals below. Since a cell now holds several
  rounds of trials, the 2 h limit on its `harbor run` is per round
  (`ceil(trials / concurrency)` rounds), and a cell that outlasts it stops the sweep with a
  message naming the cell's output and trials, where it used to end in a bare
  `TimeoutExpired`.
- **`sweep run` runs the tasks' prebuilt images by default; `--force-build` is opt-in.** It
  used to pass Harbor `--force-build` on every cell, so every trial rebuilt its image from
  the task's Dockerfile inside the measured cell, a task's attempts started one build
  apart (Harbor runs the builds of one task's image one at a time), and the environment
  depended on what the Dockerfile fetched at build time. Now, after the confirmation and
  before the first cell, every task's declared prebuilt image is required locally and
  pulled where it is missing (with the helper `run-streams` uses); a task with none, or
  whose image cannot be pulled, refuses the sweep (exit 2), naming every such task, before
  any cell runs or any row is stored. `sweep run --force-build` (`SweepSpec.force_build`)
  builds each task's environment once first, from the context Harbor builds, so the cells'
  builds start warm, and refuses the sweep naming every task that does not build, with the
  last lines of its build output; its cells then pass `--force-build` to Harbor as before.
  `--dry-run` prepares nothing. The sweep records `image_source` (`prebuilt` or
  `local_build`) and, per task, the image it ran or that it was built locally
  (`task_images`).
- **Harbor telemetry is off by default**, as in 1.0.1: every `harbor run` the suite
  launches sets `HARBOR_TELEMETRY=0` unless you exported a value, and the driver image sets
  it too. `export HARBOR_TELEMETRY=1` opts back in.
- **The dashboard image turns Streamlit's usage statistics off**
  (`STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`) for every `streamlit` command in it. Only
  the dashboard chart's own command did; the image's default command left them on. The
  documented host `streamlit run` commands pass `--browser.gatherUsageStats false` too, as
  do the ones `agentsysperf run`, `sweep run` and `examples/run_scaling_sweep_tb2.py` print.
  `run` and `sweep run` print theirs only where the app is there to run (a checkout), not
  from a wheel or in the driver image, which has neither `demo_app.py` nor streamlit.
- **The dashboard image and chart no longer look up the host's external IP address when
  Streamlit starts.** Headless on `0.0.0.0`, as they run it, Streamlit 1.66.1 sent an HTTP
  GET to `checkip.amazonaws.com` (1 s timeout) for the "External URL" line of its start-up
  banner, and logged "Did not auto detect external IP" where that was blocked. They now
  hide the banner (`STREAMLIT_LOGGER_HIDE_WELCOME_MESSAGE=true` in the image,
  `--logger.hideWelcomeMessage true` in the chart's command), which skips the lookup.
- **An analyzer verdict's confidence is labelled "rule confidence" wherever it is shown**:
  the Markdown report (with a note under its verdict table), `agentsysperf analyze`, the
  pptx recommendation themes, and the dashboards' verdict lines, cards, tables and Compare
  rows. The value is the one each rule branch carries, the same for every task that
  matches it, not computed from the run's data or calibrated; `analyze` no longer colours
  it green, yellow or red as if it were. The stored value, the `analyzer_verdicts` column
  and the analyzer plugin API are unchanged. `docs/ANALYZER_GUIDE.md` says what the value
  is and replaces an FAQ answer that described it as a measure of closeness to a
  threshold.
- **`agentsysperf preflight`'s text report counts each status on its own** ("13 checks:
  11 OK, 1 warning, 1 skipped, 0 failed") and marks a skipped check with "–". It printed
  "13/13 passed, 0 issues" under rows marked ⚠ and ✗, counting warnings and skipped
  checks as passed and drawing a skipped check with the failure mark. Whether the host is
  ready, and `--json`, are unchanged.
- **CI runs where the repository says, and only there.** `.github/workflows/ci.yml` takes
  its runner labels and job image from two repository Actions variables, `CI_RUNS_ON`
  and `CI_PYTHON_IMAGE`, and every job is skipped in a copy that sets no `CI_RUNS_ON`,
  where it used to fail at checkout on a runner that could not reach the repository. It
  runs on pushes to `main`, `pre-rc/**` and `maint/**`, on pull requests and on demand,
  no longer on every branch push; each job runs in a Python container and installs
  helm itself.

### Removed

- **Not in this release:** EMON (Intel SEP) collection, which is out of core as in 1.0, and
  the experimental commands of the pre-release multinode builds (the README's *Migrating
  from 1.0.0* table lists the removed commands). The `run-streams` ladder on the `k8s-sandbox` engine is the
  concurrency path; the `density` measurement profile keeps its name.
- **No HW Recommendation section** on the Recommendations page (`demo_app.py`) or the
  Optimization Hypotheses page (`multinode_demo.py`). Its SKU, memory, SNC, power, CXL and
  I/O picks, the platform comparison table and the summary recommendation were fixed text
  chosen by the workload class, not results of a measurement. Both pages keep their
  optimization tables and the findings-ranked action plan.
- **No Bottleneck Analysis panel** on any of the three dashboards (`multinode_demo.py`,
  `demo_app.py` and `live_dashboard.py`). It ran `MemoryBandwidthAnalyzer`, whose patterns
  target LLM inference on the CPU and whose solution impacts are literature estimates,
  over the synthetic and Terminal-Bench runs, and in the live dashboard over the workloads
  it had just run. Its inputs are the driver process's RSS, a generic cache-miss ratio
  and, only where the `perfspect` layer ran, TMA, none of them the task pod's own memory,
  and its patterns name a bottleneck whatever the span ran (`kv_cache_pressure` on a shell
  command that runs no model). Gone with it, in the cluster dashboard and the single-host
  demo: its Solution Registry, its findings on the Recommendations and Optimization
  Hypotheses pages and their text naming it as a source, its row in the Architecture
  page's analyzer table, and the Workflows > Spec Decode Workflow page, whose
  before-and-after figures were fixed text. The live dashboard's Concurrency Sweep keeps
  its Bottleneck tile, which is `ScalingAnalyzer`'s rule over the sweep's measured node
  telemetry. The analyzer stays registered (`memory_bandwidth`) and its docstring says why
  it is not valid for agentic sandboxes, as `docs/ANALYZER_GUIDE.md` §4 and the decision
  trees in it and in `docs/GETTING_STARTED.md` now do.
- From the 1.0 tree: the 0.1.0 field-test scripts (`field_test_rc1.sh` and
  `field_test_verify.py`), the top-level `test_new_adapters.py` script, and eleven notes
  under `docs/` (plans, an incident write-up and an example-output mockup) that described
  work in progress rather than the shipped tree.

### Fixed

- **typer is capped below 0.29.** typer 0.29.0 vendors click, and its parameters no
  longer expose `.type`. `scripts/gen_cli_docs.py` then wrote every option type as
  `value`, so `gen_cli_docs.py --check` and `test_cli_docs.py` failed on any fresh
  install. The lock already pins typer 0.27.3, so `requirements.txt` does not change.
- **`vllm_serving` scrapes its endpoints directly, not through the host's HTTP proxy.**
  With `http_proxy` set and a `no_proxy` that did not name the endpoint exactly (a CIDR
  form such as `127.0.0.0/8` does not count for Python's `urllib`), every vLLM and DCGM
  scrape went to the proxy, which cannot reach an in-cluster or local endpoint and
  answered 403. `AGENTSYSPERF_VLLM_SCRAPE_PROXY=env` keeps the old behaviour for an
  endpoint only reachable through a proxy, and each window records the route in
  `endpoint.scrape_route`.
- **A fan-out Job on the `k8s-sandbox` engine (`run.parallelism>1`, `docs/KUBERNETES.md`
  recipe 3) runs all its shards.** Each shard took the cluster-wide experiment Lease under
  its own minted id, `run-<second>`, so a shard that started a second after a sibling was
  refused by it (exit 75, no row stored) and the Job ended `Failed`; shards that started
  in the same second shared the id, and the first to finish deleted the Lease while the
  others ran, leaving them unserialised against the next experiment. The chart now sets
  `AGENTSYSPERF_EXPERIMENT_HOLDER` to the Job's name in every shard (not in a one-pod
  Job, whose run id stays the holder), and the shards hold the Lease as one experiment:
  each records itself in the Lease's `agentsysperf.intel.com/members` annotation, a shard
  that ends removes only its own entry, and the last one out deletes the Lease. A shard
  that is killed stops counting once it has gone 120 s without renewing, the Lease's
  duration. Every Lease write is conditional on the `resourceVersion` it read and retried
  on a conflict, so two shards updating it at once keep both entries; a shard that ends
  waits for a renewal it has in flight before it leaves, as that renewal would put its
  entry back. Of two drivers that create it at once, the one whose create loses reads it
  again, and joins it or is refused; it used to run unserialised with a warning. A start
  whose Lease write conflicts 16 times in a row does not run: the driver says why and exits
  1, a `run-streams --rungs` ladder included.
- **`run --record` and `--replay` no longer hang after some hundreds of model calls.**
  The record/replay proxy's output went to pipes that nothing read while the run went on,
  and it logs a line per call, so once about 64 KiB had built up (some 850 replayed calls,
  fewer when recording) the proxy blocked and the agent's next call waited on it for
  litellm's 6000 s timeout. Its output now goes to `replay_proxy.log` in the run's
  artifact directory: a sweep cell's directory under `sweep run`, and under `run-streams`
  a directory named after the task run's id, in `--output` (which the task runs of a rung
  share) or in the default scratch directory. A proxy that fails to start names that file.
- Every `run-streams` task run stores the dataset revision its rung resolved
  (`dataset_resolved_ref`) and the rung's skipped-task counts (`dataset_tasks_skipped`,
  `dataset_skip_reasons`). The parent resolves the dataset once and hands the spawned
  workers its tasks, but the record of that resolution stayed in the parent process, so
  every task run stored them empty (and, with `AGENTSYSPERF_STREAM_PREFETCH` on, a
  worker's later task runs what its own lookup of one task resolved). The workers now get
  the parent's record with the tasks, and `run-streams --help` names the column under
  `--ref`.
- `agentsysperf report --format md` (its Provenance table) and `db show` show the source
  ref a run recorded, the image's own when it differs, and the driver image
  (`runs.metadata.provenance`). Neither showed any of them, and the AgentSysPerf version
  they do show is the same for every commit of a release, so a shared report could not
  name the build that measured it.
- The `l3_cgroup` layer's coverage reason says `no role observer answered
  (asp-role-observer)` when no observer answered at all, and `no role observer on node(s)
  <node>` for a task node none serves. Both read `observer refused: <node>: no observer for
  this node`, which sent an operator after an observer that had refused (its cap,
  `perf_event_paranoid`, an unknown pod) when there was none; `observer refused` now means
  an observer did.
- `task_results.num_commands` counts the shell commands the `litellm` agent issued, one per
  `tool_call` span: the `submit` action was counted too, one more than the commands on every
  row, and in the "after the agent ran K command(s)" of a trial's error.
  `docs/STORAGE_LAYER.md` said the column was NULL on every row.
- A failed model call's `llm_call` span (the `litellm` agent) records when the call ended
  and how long it took. It was stored with `end_ts_us` 0 and `duration_us` 0, ending before
  it started, while the `l1` record of the same span held the real time (1.4 s of client
  retries on one dead-endpoint run); the trial's `total_generation_ms` now counts that time
  as well.
- The `litellm` and `terminus-2` agents no longer let litellm print its red "Give Feedback
  / Get Help" block for every failed model call, nor a "Provider List" block each time it
  cannot name a model's provider: a replayed reply whose model is a gateway's name
  (`openai.gpt-5.4`) gave several per call, 288 lines in one 48-call replay ladder's log,
  which buried the run's own warnings and read as failed calls. The failures themselves
  are logged and stored as before.
- A record proxy given a fixture that does not exist yet logs that it is recording to a
  new fixture. It logged replay's warning, "Fixture <path> not found; replay will miss on
  every call.", which says nothing true of a record run.
- **The `vllm_inference` adapter's own vLLM server (`mode="process"`) no longer stops
  answering once it has logged about 64 KiB.** Its stdout and stderr went to pipes that
  nothing read, so the server blocked in `write()`. Its output now goes to
  `vllm_server.log` in the adapter's new `output_dir`, the run's artifact directory (an
  unnamed temporary file without one). A server that fails to start names that file and
  the tail of what it wrote is logged; one that exits during start-up is reported then,
  not after the 120 s wait.
- **Two `run --record` or `--replay` runs on one host no longer share one proxy.** Every
  `run` put its proxy on port 4001, and the health check accepted any proxy there in the
  same mode, so the second of two overlapping runs, whose proxy could not bind, took the
  first one's: that proxy answered its model calls from the other run's upstream or
  fixture, it wrote no fixture of its own, and it stored its results as measured against
  its own endpoint.
  `run`'s proxy now takes a free port, and the health check accepts only an answer from
  the process just started (its `/healthz` echoes a value set for that start) while that
  process is still running. A proxy given its port (a `run-streams` worker's, or a
  sweep's, which is 4001) keeps it, and where another process answers on that port the
  proxy is refused, as it already was when the answer came from a proxy in another mode.
- A command classified as retrieval keeps the span kind `execution` (its phase is still
  `retrieve`). With kind `retrieval`, BreakdownAnalyzer counted that command's time as
  orchestration overhead instead of execution.
- A task that hits its timeout is cancelled, and when its thread survives the grace period
  the run stops with the rows so far stored as `aborted`, instead of running the next task
  beside it.
- `preflight --json` writes only its JSON document to stdout. The "Re-run with --fix"
  hint followed it there whenever a check had a known fix, so a program that parsed the
  output failed; the hint now goes to stderr. `--json` with `--fix` is refused with exit
  code 2, because the fix prompts and prints a transcript.
- The `litellm` agent ends a trial after two empty model replies in a row (no text and no
  tool call). It used to re-send the identical request, and pay for the same empty reply,
  until the task timed out: a thinking model can spend the whole 4096-token output budget
  on reasoning. Before the agent has run a command the trial ends with an error that names
  `AGENTSYSPERF_LLM_MAX_TOKENS`, stored with status `error`. After that the oracle scores
  the trial as it stands, as it does when a model call after a command fails on the model's
  own limit, and `runs.metadata.stopped_early_tasks` records why (`[stopped early]` on the
  run's progress line, a Stopped early column in its task table and in the Markdown
  report, a line in `db show`): an empty reply is the model's own doing, its output budget spent on
  reasoning, and storing it as an error would take a solved task out of the pass rate. The
  new variable sets the output budget when the caller passes none, and the run records it
  as `agent_max_tokens`.
- The `litellm` agent's native tool calls work on a fresh install. From litellm 1.106.0 on,
  every completion call that passes tools imports `mcp`, which only litellm's proxy and mcp
  extras install, so each tool call raised `ModuleNotFoundError` and the agent fell back to
  ReACT text parsing after two turns. litellm is now held below 1.106, and
  `agent_loops/test_litellm_unmocked.py` makes a real tool call through litellm against a
  local endpoint, where every other agent-loop test mocks litellm.
- **A failed model call is no longer stored as the agent scoring 0.** The `litellm` agent
  caught every failed call, counted it as a reply with no action, switched to ReACT text
  parsing after two, and let the verifier score the untouched task, so an endpoint outage
  or a broken litellm install read as the agent failing the task. Now:
  - a failure every later call would repeat (litellm cannot import a module it needs, or
    the endpoint answers 401, 403 or 404) ends the trial and stops the run: exit 1, the
    run stored as `aborted` with the reason and the fix, and the remaining tasks as not run;
  - three turns in a row with no usable reply before the agent has run a command, failed
    calls and empty replies counted together, or no usable reply on any turn, end the
    trial with status `error`: `model generation failed N times: <last error>` when every
    one of them was a failed call, else `no usable model reply N times in a row: ...`,
    which counts each kind. `AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS` sets N, and the run
    records it as `agent_max_failed_generations`;
  - after the agent has run a command, N failed calls whose cause is the endpoint (HTTP
    5xx, 429 or 408, a timeout, a refused or reset connection, a failed DNS lookup, or a
    failure that names no cause) with no usable reply between them end the trial with
    status `error` too: `model generation failed N times after the agent ran K command(s),
    with no usable reply in between: <last error>`. An empty reply neither counts nor
    starts the count again. A failed call that is the model's own limit (another HTTP 4xx:
    a bad request, the context window, content policy) leaves the trial scored, since the
    agent's work up to it is its attempt. The cause each failed call was read as is
    stored in `extra.failure_kind` on that turn's `llm_call` span (`infrastructure`,
    `model_limit`, `configuration` or `unidentified`, and `replay_miss` for a replay
    fixture miss);
  - the cause comes from the HTTP status litellm reports, not from its exception class,
    which litellm picks from the error body's text: a 500 can arrive as a
    `BadRequestError`, and a 401 whose body said `invalid_request_error` was counted per
    trial instead of stopping the run. That status is the endpoint's except where litellm
    rewrites it from the body (a 400 that names a rate limit is reported as 429, one that
    names a timeout as 408), and a context-window or content-policy error is the model's
    own limit whatever its status, since a gateway can answer one with a 500;
  - under `run --record` the record proxy answers an upstream error with the upstream's
    own status, body and `Retry-After`, and journals nothing for it. It used to answer
    every one with HTTP 500, so a context-window 400 after a command ended the trial as an
    execution error and a refused key failed each task in turn instead of stopping the
    run, where the live run scored the one and stopped at the other.
- **`sweep run` ran no cell at more agents than it had trials, whatever its density.**
  Harbor builds a cell's trials as attempts × tasks and runs at most `-n` of them at once,
  so the most agents a cell ran at once was tasks × attempts: 10 with the defaults
  (`--attempts 1` over the 10 default tasks). Every cell whose concurrency was above that
  ran the same 10 trials while its point stored the concurrency it asked for: on a 128-core
  basis, every default density from 0.25 (32 agents) to 3.0 (384), so the knee was read off
  one operating point repeated. Each cell's attempts are now sized to its concurrency (see
  *Changed*); points stored before carry no `trials_planned`.
- **`sweep run` stored only the concurrency a cell asked for.** Each point now also records
  what the cell achieved, from its trials' Harbor timestamps: `achieved_concurrency_peak`
  (most trials running at once), `achieved_concurrency_mean` (time-weighted over the cell's
  trial span), `agent_concurrency_peak`, `env_setup_s_mean` and `env_setup_s_max`, and
  `trials_missing_timestamps`, a trial without them being counted, not guessed. A cell
  whose peak stays below its concurrency is kept, as measured data, with a warning and its
  `concurrency_shortfall` (`docs/STORAGE_LAYER.md` §3.9).
- `sweep run` refuses a cell in which a trial ended in an exception (Harbor's
  `exception_info`: Terminus-2 died of a failed model call, timed out, or was never set
  up). Such a trial did not complete, and one whose agent raised never reached the
  verifier, but it counted as a completed trial: an endpoint outage, or a replay fixture
  without the task, read as throughput. Like a cell with no trials, it stops the sweep,
  naming the trials and their exceptions: the cells before it stay stored, and no scaling
  verdict is written. `sweep import` refuses a shell runner's `incomplete_trials` cell for
  the same reason, but skips that cell and imports the rest.
- `sweep run --help` and `docs/CLI.md` show the default `--output-dir` as
  `$TMPDIR/agentsysperf_sweep`, resolved when the sweep runs. The default used to be
  computed when the CLI was imported, so the reference held the generating host's temp
  directory and the CLI-reference check failed wherever `TMPDIR` was set.
- `agentsysperf report --format pptx` without matplotlib, seaborn or python-pptx (the
  driver and dashboard images leave them out) prints one line naming what to install and
  exits 2, instead of ending in a `ModuleNotFoundError` traceback.
- `run-streams --engine --help` no longer offers `host`, which `run-streams` refuses; it
  shared `run`'s text.
- The live dashboard (`live_dashboard.py`) shows "not recorded" for an IPC or cache-miss
  rate the `l3` layer did not record (it derives them only from counters that counted),
  where it showed 0, and its averages say how many tasks recorded one.
- `agentsysperf report --format pptx` writes a deck for a run that stopped before its last
  task; the task it never got to has no duration, and formatting it raised `TypeError`.
- The pptx deck's title slide shows the run's own Date, Hardware and Model: the run's start
  date, the CPU model name the driver recorded for its host (`runs.hardware_sku`) and the
  agent's model (`runs.model`), and "not recorded" for any the run did not record. Every
  deck used to say "Intel Xeon EMR", name one fixed model and carry the day it was made.
  A run with no scored task reads "Passed: none scored", as the Markdown report says it,
  not "0 of 0 scored (0%)", and has no Failed line, where it read "Failed: 0".
- The `power` layer's turbostat no longer reads the caller's stdin. In a
  `while read ...; do agentsysperf run ...; done < list` loop or an `ssh host bash -s`
  script it consumed the rest of the input.
- Nor do `l3_perf` with `AGENTSYSPERF_L3_HOST` set and `perfspect` with
  `AGENTSYSPERF_PERFSPECT_HOST` set. Every ssh they started inherited the caller's stdin
  and forwarded it to the remote command, so `seq 1 5000 | { agentsysperf run ...; wc -l; }`
  counted 0 lines. A local `perfspect` collection no longer inherits it either.
- `scripts/screen_task_images.sh` names each probe pod `imgscreen-<task>-<8 hex>`, unique
  per invocation, and deletes only its own: two screens of the same task used to delete
  each other's pod and report `FAIL`. `SCREEN_NAMESPACE` picks the namespace (default
  `default`); the pod used to be created in the kubeconfig's current namespace and then
  waited for in `default`.
- The driver chart's run Job fits the 63 characters of its pods' `job-name` label for any
  release name Helm accepts: `<release>-agentsysperf-driver` is shortened before the
  `-<revision>`. With a 53-character release name the Job name was 65 characters, which
  the Job controller cannot copy into the label.
- Chart documentation: `docs/KUBERNETES.md` no longer offers `toolkit.clusterEnvValues` as
  the fix for a missing contract ConfigMap (it stands in for the ConfigMap in a render only;
  the Job still loads the ConfigMap), the `tb2-gateway` preset lists the gateway's models
  through a port-forward, which works from a node where the cluster DNS name does not
  resolve, and the `streams-replay` preset no longer says the driver image ships a fixture
  placeholder.
- Documentation that said what the code does not: `docs/STREAMS.md` listed a busy
  replay-proxy port among the gates that refuse a rung, where admission skips the port,
  records it, and refuses only when too few free ports remain; it and
  `docs/CONFIGURATION.md` named a rung's node-window row by the name only a `--slots` run's
  has, where a rung's is `<run-id>_n<N>__nodewindow`.
- The README's Ubuntu 22.04 prerequisite works: `apt install python3.12-venv` finds no
  package in the stock archive, so it now gives the deadsnakes PPA, or `uv python install
  3.12` without root. `docs/ENGINES.md` §2 documents the `docker` engine on a
  containerd-only host through `scripts/nerdctl_shim`.

### Security

- **opentelemetry-api 1.45.1 -> 1.45.2 (CVE-2026-126360).** It reaches the core lock
  through fastapi (`>=1.44.0`); `requirements.txt` was regenerated with
  `-P opentelemetry-api`, which moved only that pin. litellm 1.103.x pins it to
  `==1.45.1` only in its `proxy-runtime` extra, which nothing here installs; an
  environment that adds `litellm[proxy]` (a local litellm gateway, say) still gets
  1.45.1 there. `pip-audit -r requirements.txt` reports no known vulnerabilities.
- The `tb2-gateway` preset's command that lists the gateway's models cannot hand the
  gateway key to another local server. It port-forwarded the fixed local port 4000, the
  litellm proxy's default; where 127.0.0.1:4000 was already taken, kubectl bound only
  `[::1]:4000`, and curl sent the bearer key to whatever listened on 127.0.0.1:4000 and
  printed that server's answer as the gateway's. It now forwards `--address 127.0.0.1` from
  a local port kubectl picks and prints (`:4000`), so kubectl fails rather than bind
  elsewhere, and curl reads the key from stdin instead of its command line. A test checks
  that no shipped doc or preset port-forwards a fixed local port next to a key.
- `bandit -c pyproject.toml -r src scripts examples deploy -ll` reports no high- or
  medium-severity finding and is a release gate. Every `urlopen` of a configured URL (the
  vLLM adapter, the Pushgateway push, the serving-metrics scrape, the ladder aggregate push)
  accepts only `http` and `https`, so a URL from a spec or the environment cannot turn into
  a local file read.
- The role observer's `/pmu/start?cgroup=` refuses paths with empty, `.` or `..` segments
  (400) and paths that resolve outside the cgroup root (403).
- The sandbox router token is no longer carried inside the pickled environment factory; each
  worker reads `SANDBOX_ROUTER_TOKEN` from its environment.
- The driver chart's bundled PostgreSQL (`postgresql.deploy=true`) no longer ships a default
  password: an empty `postgresql.auth.password` mints a random 32-character one on first
  install and keeps it across upgrades; setting the value still pins it.
- In the Kubernetes runtime, a proxy URL that carries credentials is refused rather than
  copied into task pods.
- The Langfuse compose file (`monitoring/langfuse/docker-compose.yml`) no longer ships a
  database password: `LANGFUSE_DB_PASSWORD` is required, like `LANGFUSE_NEXTAUTH_SECRET`
  and `LANGFUSE_SALT` in 1.0.1, and sets both the Postgres password and the one in
  Langfuse's `DATABASE_URL`.
- **filelock 4.2.9 clears 13 advisories** in filelock 3.32.7, all fixed in 4.2.1 and all
  attacks by another local user on the same host against lock files: one HIGH
  (CVE-2026-112940), nine MODERATE (CVE-2026-112908 to -112911, -112915, -112935, -112936,
  -112938, -112939) and three LOW (CVE-2026-112907, -112912, -112913). Every litellm
  release from 1.104.0 on caps filelock below 4, so litellm moves back to 1.103.10, the
  newest release without the cap; litellm imports filelock only in its proxy CLI.
  `requirements.txt` and the CI pip-audit job no longer waive anything.

### Known issues

- **`helm upgrade` of a driver release deletes the previous revision's Job**, with its pod
  and logs, because the Job is no longer in the release, and so stops a run still in
  progress. `kubectl get jobs` is not a run history, as the docs and NOTES used to say; the
  result store is (`agentsysperf db ls`).
- **Node labels use the `agentsysperf.intel.com/` domain**, because the toolkit's deploy
  selects on it. Renaming it needs the toolkit side to move in the same release.
- **No toolkit release publishes the contract**, so it is made by hand
  (`docs/TOOLKIT_ONBOARDING.md` §2).
- **On the public agent-toolkit 1.x pgvector chart, `deploy/cluster/apply.sh` cannot set
  `max_connections` or `shared_buffers`**: that chart takes no `postgresql.parameters`.
  The 2.x chart (`charts/pgvector`, Toolkit Manager v1.2.0 and later) takes them, and the
  toolkit's role resets them to `pgvector_parameters` on a re-run; set that before the
  install (`docs/TOOLKIT_ONBOARDING.md` §2a).
- **Isolation runtimes** (Kata, Firecracker) are not engines yet; RuntimeClass options for
  `k8s-sandbox` are on the engine roadmap (`docs/ENGINES.md` §8).
- **psycopg is LGPL-3.0-only.** It is in the optional `postgres` extra, not in core, and the
  driver and dashboard images install it so a `postgresql://` store works. Its licensing
  treatment in the images is pending review.
- **After the `litellm` agent has run a command, a model-limit failure does not end its
  loop.** The trial stays scored, but a request the endpoint refused as the model's own
  limit (HTTP 400: the context window, content policy) is sent again unchanged on the next
  turn and, for as long as it is refused, on every turn up to `--max-turns` (200 by
  default); the time those calls take counts in the task's duration.
- **A trial that `--record` scored after a model-limit failure does not replay.** Under
  `--record` a refused model call reaches the agent and is not written to the fixture, so
  a trial whose calls after a command were refused as the model's own limit (a
  context-window or content-policy error) is scored, as on a live run, while its fixture
  holds no reply for the refused turn: `--replay` of it misses the fixture at that turn
  and stores the trial as an execution error.
- **The pptx deck, `db ls` and the dashboards do not mark a scored task whose agent loop
  stopped early** (two empty model replies after a command): there it reads as a plain
  pass or fail. `run`'s task table, `db show` and the Markdown report name it, from
  `runs.metadata.stopped_early_tasks`.
- **Under `--agent terminus-2`, a model failure the agent dies of is an execution error
  whatever its cause.** Terminus-2 retries a failed call itself and stops at the first
  failure that outlasts its retries, so a model-limit failure after it ran commands (a
  content-policy 400), which the `litellm` agent scores, is stored with status `error`, and
  a refused key fails every task instead of stopping the run (`docs/ENGINES.md` §3).
- **`sweep run` stops at the first cell in which a trial raised, an agent timeout
  included**, and so writes no scaling verdict for a sweep that reaches saturation, where
  timeouts are the expected result. Harbor still runs the verifier for a trial whose agent
  timed out (`AgentTimeoutError`). Whether such a cell should be skipped, as `sweep import`
  skips an incomplete one, or its timed-out trials kept, is not decided.
- **`sweep run` gives each round of a cell's trials 2 h**, then kills its `harbor run`
  and stops the sweep. The guard is not read from the tasks, and Harbor's own limits for
  one trial can add up to more: `reshard-c4-data`, `train-fasttext` and
  `video-processing`, three of the default tasks, declare a 3600 s agent and a 3600 s
  verifier timeout, so at the default `--agent-timeout-multiplier 2.0` the agent alone
  may run 2 h. The containers of the trials it kills may be left running.
- **`sweep run` does not work on a containerd-only host through `scripts/nerdctl_shim`**
  (nerdctl 1.7.7): the `harbor run` it launches names its compose projects `<trial>__env`
  (Harbor 0.21), which nerdctl's compose rejects. `run` and `run-streams` use the shim;
  sweeps need Docker (`docs/ENGINES.md` §2).
- **`sweep run` needs `--dataset-path` on a host that reaches the internet only through
  an HTTP proxy.** It starts `harbor run` with `NO_PROXY=*` so that Terminus-2's model
  calls reach the local replay proxy, and that also keeps Harbor from resolving its tasks
  from the registry through the proxy: the first cell stops with "harbor run produced no
  trials" (a `ConnectTimeout` in the cell's `harbor_stderr.txt`). A local dataset of real
  task directories works (`docs/GETTING_STARTED.md` §2b).
- **The `vllm_inference` benchmark talks to its vLLM server through the host's HTTP
  proxy settings.** Its health checks and requests use `urllib` with the environment's
  proxy, so on a proxied host whose `no_proxy` does not name the server (its default
  is `localhost`, which usually is named) they go to the proxy.
- **Under `sweep run --force-build`, a task whose Dockerfile no longer builds refuses the
  sweep.** Terminal-Bench's `fix-git` is one at this release: its setup clones a GitHub
  repository that now asks for credentials. Its prebuilt image runs, which is the default.
- **The scaling knee is still read against the requested concurrency.** `ScalingAnalyzer`
  and the dashboards' Concurrency Sweep pages plot and analyze each point at its requested
  density; the concurrency a `sweep run` cell achieved is only in the point's metadata
  (`achieved_concurrency_peak`, `concurrency_shortfall`), so a knee drawn through cells
  that fell short of their concurrency is not marked (`docs/ANALYZER_GUIDE.md` §8).
- **`sweep run` stores `p95_trial_latency_s` as 0.0 for every cell**: it reads a
  `duration_s` that Harbor's trial results do not carry (they record `started_at` and
  `finished_at`). `docs/STORAGE_LAYER.md` lists it among the documented defects.
- **On a containerd-only host, nerdctl leaves an iptables `nat` rule and chain behind for
  every container and network it tears down** (nerdctl 1.7.7), so a host running the
  `docker` engine through the shim accumulates them until it reboots (`docs/ENGINES.md` §2).
- **The `inference` extra installs PyTorch's CUDA build** by default, about 5.2 GB; on a
  CPU-only host install the CPU wheel first (README, *Install*).
- **Optimization profiles are not wired into `agentsysperf run`**: `runs.optimization_profile`
  is empty on every stored row (see the README's *Known limitations*).
- **`synthetic_cpu` needs a clone.** Its workloads are `harness/scripts/synthetic_tasks.py`,
  which the wheel does not contain, so from a wheel alone `agentsysperf run -b synthetic_cpu`
  stops with "workload script not found". An install from a clone (as the README says) and
  both container images, which copy the script, have it.
- **Test modules ship in the wheel and in both images** (the tests sit beside the code and
  the package build does not exclude them). Nothing imports them at run time.
- **The dashboards still call Streamlit's deprecated `use_container_width`**, which
  Streamlit has announced it will remove, and neither the `dashboard` extra nor the
  dashboard image caps `streamlit`. A Streamlit release that drops it breaks those pages
  until they move to `width=`.
- **On a host with no display, the documented `streamlit run` commands still look up the
  host's external IP address when Streamlit starts.** Streamlit runs headless there and
  sends an HTTP GET to `checkip.amazonaws.com` (1 s timeout) for the "External URL" line of
  its start-up banner. The dashboard image and chart hide the banner, which skips the
  lookup; the host commands, and the ones `run` and `sweep run` print, keep it for the
  local and network URLs it prints. `--logger.hideWelcomeMessage true` drops the banner and
  the lookup with it.
- **The driver chart's bundled PostgreSQL has no placement values** (no node selector,
  tolerations or affinity), and its data PVC outlives `helm uninstall`.
- **A `--agent noop` run and a replay run store the configured model name** (by default
  `gpt-4o-mini`) as the run's model. Neither records that no model was called, nor which
  fixture was replayed.
- **Under `run-streams --output`, the task runs share one artifact directory.** Each
  writes `measurement_records.json` there, so the file holds the last task run's records,
  and each run of a task, a repeat or a later rung's included, writes its verifier
  artifacts over the last one's in `trials/<task>/`. The result store holds every task
  run's own; only the replay proxy's log has a directory per task run
  (`<output>/<task-run-id>/`). Without `--output` each task run has its own scratch
  directory.
- **The driver chart cannot mount a replay fixture read-only.** It is copied into the
  directory mounted at `/work/results`, and with the default empty `podSecurityContext`
  the driver runs as root, so what it writes into a hostPath directory is owned by root.
- **The images' base, `python:3.12-slim`, is not pinned by digest**, so a rebuild can
  change the operating-system layer under an unchanged lock.
- **A fan-out shard that joins the experiment Lease just as the last other shard leaves
  can bring the Lease back with the departed shard still listed.** The join write is
  conditional on the `resourceVersion` it read but not on the Lease's `uid`, so when the
  last member's delete lands between that read and the write the Lease is re-created with
  the stale membership; another experiment is then refused (exit 75) until the entry
  expires, at most 120 s after the Job ended. The window is milliseconds and needs a
  shard that starts exactly as the last other one finishes.
- **An `llm_call` span can hold up to three HTTP attempts.** litellm's client retries a
  failed request inside the call (twice by default), so a span's duration and its one
  recorded outcome cover every attempt, and the attempts themselves are not recorded.
- **Whether a run held the experiment Lease is not stored.** A run started with the Lease
  switched off (`AGENTSYSPERF_EXPERIMENT_LEASE`) records nothing that says so.
- **`memory_bandwidth` still runs in every `agentsysperf run`**, although its own
  documentation calls it not valid for agentic sandbox workloads and the dashboards no
  longer show it. Its verdicts reach the Markdown report and the pptx, where a
  "100%" means the hand-tuned points of one pattern reached their cap; on a synthetic or
  sandbox task that is routinely `memory_bottleneck_severe`.
- **`breakdown` calls a task with no model calls and no agent commands
  `orchestration_heavy`**: with nothing measured, the whole duration is the residual it
  files as orchestration. Synthetic tasks and the sandbox provisioning sub-spans
  (`<task>/admit/provision`) read that way; their evidence (`task_duration_s` and the
  shares) is correct.
- **`cache` reads its miss ratio without checking that the counters were confined to the
  task.** On a host where `l3` counts node-wide (`perf -a`), its `l3_resident`,
  `l3_pressure` and `dram_bound` verdicts describe the whole node, and can disagree with
  `cpu_bound`, which does check and drops a node-wide rate.

### Upgrade notes

- Installing extras needs pip 25.1 or newer. An older pip, such as the one a Python 3.12
  venv bundles, backtracks into a pandas 2.1.0 source build that fails; run
  `pip install --upgrade pip` first. The container images are not affected.
- Replace `src.` imports with `agentsysperf.` in plugins and scripts, then reinstall
  (`pip install -e .` in a checkout) so the entry points are registered again.
- Add the `dashboard` extra wherever a dashboard runs.
- An existing 1.0 `results.db` is migrated in place (schema version 9 to 14) the first time
  2.0 opens it. Copy it first if you want to keep a 1.0-format store.
- Langfuse compose: export `LANGFUSE_DB_PASSWORD` too (`openssl rand -hex 32`; it is
  written into a URL, so keep it URL-safe). The Postgres image applies a password only when
  it initialises an empty volume, so an existing `langfuse_pg_data` volume keeps the old
  password `langfuse` until you change it; with the three variables exported:

  ```bash
  docker compose -f monitoring/langfuse/docker-compose.yml up -d langfuse-db
  docker compose -f monitoring/langfuse/docker-compose.yml exec langfuse-db \
      psql -U langfuse -d langfuse -c "ALTER USER langfuse PASSWORD '$LANGFUSE_DB_PASSWORD'"
  docker compose -f monitoring/langfuse/docker-compose.yml up -d
  ```

### Notes for deployments of the pre-release multinode line

- Still accepted, silently, throughout 2.x: `run --environment`, the engine names `sandbox`,
  `pods` and `k8s` (= `k8s-sandbox`), and `AGENTSYSPERF_STREAM_BACKEND` (read by
  `run-streams` only). Prefer `--engine` and `AGENTSYSPERF_ENGINE`. `-e` is now short for
  `--engine`.
- Driver chart and dashboard experiments: the `tb2-gateway` preset and the dashboard's
  Terminal-Bench experiments run `--engine k8s-sandbox`, and a `streams` Job sets
  `AGENTSYSPERF_ENGINE=k8s-sandbox`, in place of `--environment sandbox` and
  `AGENTSYSPERF_STREAM_BACKEND=sandbox`. The engine, its provisioning and what a run
  stores are the same except `runs.metadata.engine.selected_by`, which now reads
  `--engine` or `AGENTSYSPERF_ENGINE`. A driver image from before 2.0 reads neither, so
  the contract's `AGENTSYSPERF_DRIVER_IMAGE` (and a standalone chart's `image.tag`) must
  name a 2.0 build, as the toolkit upgrade notes already require.
- `scripts/run-streams/` (`_env.sh`, `ladder.sh`, `backend_ladder.sh`) export
  `AGENTSYSPERF_ENGINE` (`k8s-sandbox` or `docker`) in place of
  `AGENTSYSPERF_STREAM_BACKEND`, so their runs record `selected_by: AGENTSYSPERF_ENGINE`.
  They unset `AGENTSYSPERF_STREAM_BACKEND` first: one left in the caller's shell naming the
  other engine would be refused as a conflicting selection, where the scripts used to
  overwrite it.
- Now refused with exit code 2 before any work starts (each was a silent fallback): an
  unknown engine name (`run` used to run Docker; `run-streams` used to fail after taking the
  node lease); `--engine` and `--environment`, or `AGENTSYSPERF_ENGINE` and
  `AGENTSYSPERF_STREAM_BACKEND`, naming different engines; `--sandbox-router`,
  `--sandbox-provision` or `--sandbox-node` with an engine other than `k8s-sandbox`;
  `--engine docker|k8s-sandbox` with `-b synthetic_cpu`; `--engine host` with a Harbor
  benchmark; a bad `--sandbox-provision` value.
- A `run-streams --rungs` ladder whose engine configuration is refused stops at the first
  rung instead of failing every rung.
- The cluster-wide experiment Lease is taken by the `k8s-sandbox` engine only, so a host or
  Docker run no longer contacts the Kubernetes API; `AGENTSYSPERF_EXPERIMENT_LEASE=on`
  forces it for any engine and `off` skips it.
- Harbor verdicts no longer fall back to the test script's exit code, which is 0 whether the
  tests passed or failed. A task with no reward file is scored from pytest's CTRF report
  (`ctrf.json`) when there is one, and is otherwise UNSCORED.
- On the `k8s-sandbox` engine, a task command that starts a background process (`app &`)
  no longer wedges its pod. The runtime server waited for the child to close its output,
  so that command and every later one timed out. Commands now write their output to files
  and are bounded by `timeout` where the image has it (exit status 124 when it fires);
  the background process keeps running.
- `l3_cgroup` closes a finished task pod's counter set before the next task's starts. A
  serial run kept every set open until it ended, so a run of more tasks than the role
  observer's cap (`PMU_MAX_SETS`, 4) was refused counters from its fifth task on.
- Driver chart: `persistence.hostPath.results` and `.harborCache`, and
  `devRepoMount.hostPath` and `.harborCacheHostPath`, have no defaults and are required when
  their mode is on. `streams.replay` defaults to empty, and the `streams-replay` preset
  refuses to render until it names a recorded fixture: no recorded model output ships in
  this release.
- Driver chart: with `toolkit.enabled` (every preset sets it), `postgresql.deploy`,
  `postgresql.url` and `postgresql.urlSecret` are refused. The toolkit's store Secret
  always won over them, so adding `postgresql.deploy=true` to a preset brought up a
  bundled server while the rows went to the shared store. A separate store under the
  toolkit is `--set toolkit.storeSecret=<a Secret whose key dsn names it>`.
- Driver chart NOTES in `persistence.mode=hostPath` with a result store set (the toolkit's
  Secret or `postgresql.*`) say the rows go to that store and not into the hostPath
  directory. They used to say the run appears in the dashboard from that directory with
  no import step, beside the line naming the toolkit's store, while the directory
  received no row.
- Dashboard chart: `persistence.hostPath` defaults to `/var/lib/agentsysperf`. The
  dashboard's cluster experiments take `--sandbox-node` from the first entry of the
  contract's `AGENTSYSPERF_SANDBOX_NODES` instead of a fixed node name, and its concurrency
  ladder stays unavailable until `launch.jobs.replayFixture` names a fixture.
  `launch.jobs.spreadNodes` is gone: it set a variable that nothing read.
- Dashboard chart: `fullnameOverride` defaults to `""`, so its objects are
  `<release>-agentsysperf-dashboard`; the old default fixed the node-reader ClusterRole's
  name, and a second dashboard on a cluster failed to install. The node-reader
  ClusterRole and binding and the launch Role are now `<namespace>-<release>-dashboard-…`.
  A release installed without `fullnameOverride` is renamed on upgrade unless you pass
  `--set fullnameOverride=agent-sysperf-dashboard`; the toolkit's deploy passes its own.
- Driver chart: what a release creates outside its namespace is named from the namespace
  and the release, as in the dashboard chart: the node-reader ClusterRole and binding are
  `<namespace>-<release>-driver-node-reader` and the balloon-reader Role and binding
  `<namespace>-<release>-driver-balloon-reader`, at most 63 characters. They were
  `<release>-agentsysperf-driver-…`, so the same release name installed in a second
  namespace failed on the first one's objects. An upgrade replaces them under the new
  names (`deploy/chart/README.md`, *Upgrading*); a `toolkit.enabled` release has none.
- Images: the documented builds run as root (`sudo nerdctl -n k8s.io build`; the
  kubelet's namespace belongs to the rootful containerd), pass `--build-arg
  AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')"`, and tag
  the release instead of `:dev`. Both charts' `image.tag` defaults to their `appVersion`; an image
  still tagged `dev` needs `--set image.tag=dev`. Built as documented before, an image's
  revision read `unknown`. The dashboard image carries the same label.
- A run records the running image's own source ref: as `provenance.source_ref` when the
  contract has no `AGENTSYSPERF_SOURCE_REF`, and as `provenance.image_source_ref` beside
  the contract's when the two differ. Only the contract's was read before. The contract
  command in `docs/TOOLKIT_ONBOARDING.md` §2 now takes `git describe --always --dirty
  --match 'v[0-9]*'`, the value the images are built with, instead of `git rev-parse
  HEAD`. Both describe release tags only, which are named `v<version>`
  (`v2.0.0rc1-5-g<commit>`, or the bare commit where no release tag is reachable): without
  `--match` the nearest annotated tag of any kind named the build, and in a clone that
  holds an archive tag the images and every run they drove recorded that tag, the commits
  since it and the commit.
- A rung's `<run-id>_n<N>__nodewindow` row records `agentsysperf_version` and
  `provenance`, as the rung's task rows do; it had neither. The docs said each rung was
  stored under one id ending in `_n<N>`. No such row exists; `docs/STREAMS.md` now lists
  the rows a rung writes and how to read them back.
- Cluster dashboard (`multinode_demo.py`) pages: the Tau-Bench section is gone (its
  adapter cannot score and is unregistered); Terminal-Bench > Hardware Baselines, which
  reads synthetic-cpu runs and so describes a node, is now Cluster > Synthetic CPU
  Baselines, and the old key still opens it; Optimization Hypotheses is off the nav,
  because its rules read EMON columns that a cluster without the SEP driver never has, and
  still opens by name.
- `deploy/driver/rbac.yaml` grants the experiment Lease (`coordination.k8s.io` leases), as
  the driver chart's RBAC already did. Without it a driver bound to the hand-applied Role
  could not take the Lease, so its runs were not serialised against others (it logged a
  warning and ran).
- `deploy/cluster/apply.sh` takes the cluster profile as a required argument
  (`deploy/cluster/profiles/example.yaml` is the template), and the `scripts/run-streams/`
  ladder scripts require `NODE`.
- The unregistered mini-swe-agent SWE-bench adapter reads `AGENTSYSPERF_MINI_SWE_AGENT_SRC`
  and `AGENTSYSPERF_SWE_BENCH_DIR` instead of a fixed checkout path.
- The two top-level deployment READMEs are folded into `docs/KUBERNETES.md`;
  `docs/TOOLKIT_ONBOARDING.md` §9 lists what a toolkit deployment does when it upgrades.

## 1.0.1

A release of 1.0.0's single-host line: bug fixes, refreshed dependency pins,
documentation corrections, and the changes from a partner review (replay
validity, platform coverage, uncontrolled fallbacks, vendor-specific content,
integration depth). Several of the review changes make previously "passing"
results fail or become unscored; that is intended. **Read *Upgrade notes*
before upgrading:** existing replay fixtures must be re-recorded, and the Intel
components are now a separate plugin.

### Changed — replay validity

- **Replay checks every turn's observation.** Record mode stores a canonical
  fingerprint of the command output the agent saw before each turn; replay
  compares this host's output against it (timing figures, IDs and progress
  bars masked). A failed or unfinished command diverges: `--on-divergence
  abort` (default) fails the trial with a permanent `422 replay divergence`;
  `flag` continues. Any divergence stamps the run `status=invalid` (sweep
  cells `replay_valid=false`). Per-trial results: `GET /replay/stats`.
- **Legacy fixtures are refused** for replay (no fingerprints, so validity
  cannot be checked) unless `--allow-unverified-fixture`; such runs are
  stored invalid/unverified. **Re-record existing fixtures.**
- **Terminus-2 command waits:** `sweep run --command-wait completion` runs a
  Terminus-2 subclass that waits for each shell command to finish instead of
  sleeping the recorded `duration`. Fixtures record the mode and replay
  refuses a mismatch. Scripted fixed-wait seconds are recorded per turn and
  totalled in the replay report.

### Changed — no uncontrolled fall-back

- **Terminal-Bench:** a task with no sandbox is refused
  (`HostExecutionRefused`) instead of running LLM-generated commands on the
  host. Opt in with `allow_host_exec=True` or `AGENTSYSPERF_ALLOW_HOST_EXEC=1`.
  A setup step that cannot execute is fatal, not skipped. A task whose oracle
  produced no verdict is **unscored** (`extra.scored=false`) and no longer
  passes on the agent's self-report.
- **SWE-bench:** passes only when the SWE-bench harness resolves the patch
  (FAIL_TO_PASS / PASS_TO_PASS run in the evaluation image); "a patch exists"
  is no longer a pass or half credit. Missing mini-swe-agent or dataset
  raises; sample instances need `use_sample_instances=True` and are never
  scored. Image names follow the host architecture.
- **tau-bench:** passes only on tau2's reward 1.0 on every trial; a clean
  exit with reward 0 fails. Missing tau2 raises (the fallback passed any
  reply that did not crash). Results files are unique per run, so
  `--auto-resume` cannot re-score a previous run's simulations.
- Runs report `unscored` tasks separately from passes and failures.

### Changed — vendor-neutral core and controlled tuning

- **`agentsysperf run --profile NAME`:** checks ISA and declared host state
  (governor, THP, NUMA balancing, hugepages, boost, SMT; read-only) and that
  engagement counters are advertised, before any task; samples engagement
  during the run; aborts or stamps the run invalid (exit 2). Runs without
  `--profile` are recorded as `tuning_control.mode=uncontrolled` with a host
  state snapshot.
- New vendor-neutral `tuned_host` peak profile; `base` now targets the
  platform's default ISA (was AVX-512). The five AMX profiles are tagged
  `vendor="intel"`; `profiles list` shows vendor and host-state columns.
- Analyzer recommendations no longer advise Xeon SKUs or name AMX as the
  generic compute remedy; cache partitioning names resctrl (Intel RDT, AMD
  PQoS, Arm MPAM).
- `examples/tb2_workload_selection.txt` drops "Xeon EMR advantages to
  highlight in report"; the reference host is described as context, not a
  selection criterion.

### Fixed — platform detection

- **Arm hosts are identified** from `CPU implementer` / `CPU part` (Neoverse
  N1/N2/N3/V1/V2/V3, AmpereOne, TaiShan v110); SVE/SVE2/SME detected. Arm
  `lscpu` cluster topology handled. No bandwidth peak is invented for Arm.
- **AMD L3** counts every L3 instance (one per CCX) instead of `cpu0 x
  sockets`, which under-reported EPYC L3 by 8-16x.
- AMD microarchitecture from CPUID family/model (Milan, Genoa, Bergamo/Siena,
  Turin, Turin dense); **9B14 is Genoa** (was labelled Zen 5); Turin peak
  estimate uses DDR5-6000 (was DDR5-4800); no estimate where CPUID cannot
  tell 12-channel Bergamo from 6-channel Siena.
- The dashboard no longer claims "Works on Intel Xeon, AMD EPYC and ARM
  Neoverse"; it shows the detected platform and which layers are portable.
  The README states that end-to-end agentic runs are validated on x86_64
  only.

### Changed — vendor plugins

- Intel-only code moved out of the core into **`plugins/intel`**
  (`agentsysperf-intel`): the `perfspect` measurement, the five AMX /
  oneDNN / OpenVINO / QAT profiles (`amx_only`, `amx_onednn`,
  `amx_numa_hugepages`, `full_xeon`, `openvino_xeon`) and the Intel-branded
  `xeon_pptx` PowerPoint deck. It registers the same entry-point names, so
  `pip install -e plugins/intel` restores the previous behaviour on Intel
  hosts. **Without it, the core lists no Intel components and
  `report --format pptx` asks you to install the plugin.** Imports move from
  `src.measurements.perfspect`, `src.reporting.xeon_pptx` and
  `src.optimization_profiles.{AMX*,FullXeon*,OpenVINOXeon*}` to
  `agentsysperf_intel.*`.
- New **`plugins/amd`** and **`plugins/arm`** scaffolds (`agentsysperf-amd`,
  `agentsysperf-arm`): installable, vendor-gated, registering no components
  until one is validated on that vendor's silicon.
- PerfSpect now reports itself unavailable on non-Intel hosts.
- `agentsysperf report --format F` picks any installed report-generator
  plugin that produces `F` (`--generator NAME` when several do).
- Core helpers `PlatformInfo.vendor_family` and `src.platform.vendor_gate()`.

### Added — integration

- `agentsysperf run -b NAME` runs **any installed benchmark adapter** via the
  `agentsysperf.benchmarks` entry points (previously only `synthetic_cpu` and
  `terminal-bench`); constructor arguments via `-A KEY=VALUE`.

### Fixed

- **Concurrent runs** (`run-streams --slots N`): the node-wide layers
  (`l1_system`, `l3_perf`, `perfspect`) are kept out of concurrent slots. Each
  slot used to store the whole node's activity, every slot's work, as its own
  task's row, and the L3 analyzers published per-task verdicts from it.
- **One PMU owner per run:** `l3_perf` and `perfspect` no longer program the
  hardware counters at the same time. With both on, the counters multiplexed
  (each event enabled 41-89% of the time), and the scaled IPC and miss rows
  looked valid but moved from run to run.
- **PMU contention warning:** the check matched the other workers' own
  `pgrep` command lines, so every `run-streams` worker warned of contention
  with no `perf` running. It now matches the `perf` executable, and runs only
  when the run registered a node-wide layer.
- **`run-streams` proxy ports:** the port check binds with `SO_REUSEADDR`, as
  the replay proxy does, so a port the previous run left in `TIME_WAIT` is no
  longer refused. A live listener still is.
- **Live dashboard** (`live_dashboard.py`): no longer stops with
  `NameError: name '_TMP' is not defined` as soon as a benchmark run has
  produced results.
- **Demo dashboard** (`demo_app.py`): the Synth Density Study diagram names the
  detected platform instead of always reading "Detected Platform".
- **Replay proxy**: `python -m src.replay.proxy --mode record` without
  `--fixture` exits with a usage error (status 2). It used to start, pass its
  health check and fail every call it was asked to record.
- **Harness scripts**: container cleanup removes only the harbor trial
  containers of the tasks the script runs. It used to force-remove every Docker
  Compose container on the host, other users' included (and, in
  `numa_tb2_comparison.sh`, any container with "harbor" in its name).
- **Harness scripts**: `run_density_test.sh`, and `run_density_test_cwf.sh`
  with `REPLAY=1`, require `FIXTURE` instead of defaulting to a path that does
  not exist; `harness/config/local.yml` points at the shipped placeholder
  fixture.

### Changed

- **Harbor telemetry is off by default.** Every `harbor run` that AgentSysPerf
  launches (`agentsysperf sweep run` and the harness scripts) sets
  `HARBOR_TELEMETRY=0`, unless `HARBOR_TELEMETRY` is already set in your
  environment. `export HARBOR_TELEMETRY=1` opts back in.
- **Langfuse compose** (`monitoring/langfuse/docker-compose.yml`):
  `LANGFUSE_NEXTAUTH_SECRET` and `LANGFUSE_SALT` are required and have no
  built-in defaults, and Postgres is pinned to `postgres:17-alpine`. The file
  now states that a complete Langfuse v3 deployment also needs ClickHouse,
  Redis, S3-compatible storage and the Langfuse worker, which it does not run.

### Security

- Refreshed dependency pins in `requirements.txt`: aiohttp 3.14.5, certifi
  2026.10.23, filelock 4.2.4, litellm 1.100.4, multidict 7.1.0, pillow 13.0.0,
  pyjwt 2.15.1, streamlit 1.66.1, urllib3 2.8.0 and yarl 1.25.1. This clears
  the 81 advisories known on 2026-11-04 against the 1.0.0 pins;
  `pip-audit -r requirements.txt` reports none. CVE-2026-114612 in litellm is in
  the LiteLLM proxy server, which AgentSysPerf does not run; litellm moves to a
  fixed version anyway.
- If you installed 1.0.0 from `requirements.txt`, reinstall from the 1.0.1 file
  (`pip install -r requirements.txt`): updating the source does not update the
  packages already in your environment.

### Documentation

- `docs/GETTING_STARTED.md`: clone from https://github.com/intel/agentsysperf;
  `agentsysperf db show` takes an exact run id; record/replay examples pass
  `--tasks`, which `--replay` requires; troubleshooting entries that described
  messages and options that do not exist are corrected or removed; the
  phase-tagging `track_span` example passes its `RunContext`.
- `docs/PLUGIN_DEVELOPMENT.md`: every example now matches the plugin protocols
  in `src/protocols.py` (the Measurement lifecycle, `MeasurementRecord` fields,
  benchmark adapter and optimization profile signatures), and the test suite
  runs them.
- `README.md`, `docs/README.md` and the task-sized replay example: the fixtures
  description is corrected, links to missing documents are removed, commands
  use the plain virtualenv instead of `poetry run`, the harbor telemetry
  default is documented, and the slot sweep takes `--slots-values 12,24,48,96`.

### Upgrade notes

- **Re-record replay fixtures.** A fixture recorded before 1.0.1 has no
  observation fingerprints and is refused; `--allow-unverified-fixture` replays
  it and stores the run as invalid.
- **On Intel hosts, install the Intel plugin** (`pip install -e plugins/intel`)
  for PerfSpect, the AMX profiles and the PowerPoint report, and import them
  from `agentsysperf_intel`.
- **Terminal-Bench tasks without a sandbox are refused.** Set
  `AGENTSYSPERF_ALLOW_HOST_EXEC=1` only where running LLM-generated commands on
  the host is acceptable.
- **SWE-bench and tau-bench pass rates are not comparable with 1.0.0's**, which
  could count unscored fallback results as passes.
- Langfuse compose: export `LANGFUSE_NEXTAUTH_SECRET` and `LANGFUSE_SALT`
  before `docker compose up` (`openssl rand -base64 32` for each), and keep
  them stable: SALT hashes the stored API keys. If you kept the old public
  defaults, the new values invalidate existing sessions and API keys. An
  existing `langfuse_pg_data` volume initialised by a PostgreSQL major other
  than 17 must be migrated (dump and restore) or recreated.
- Scripts that started the replay proxy in record mode without `--fixture`
  now stop at startup; pass the fixture path to record into.
