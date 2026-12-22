# Execution engines

An **engine** names where a task's commands run. `agentsysperf run` and
`agentsysperf run-streams` take one with `--engine` (short `-e`). Three engines ship with
AgentSysPerf, and others can be installed as plugins. `agentsysperf list` shows what is
installed under "Execution engines".

## 1. What an engine is

An engine has two halves, and it builds them together:

* **per task:** an `environment_factory(task, run_id="")`. It returns the
  `EnvironmentBackend` that the agent's commands and the verifier run in. `None` means
  the benchmark adapter's own Harbor Docker path.
* **per concurrent run:** a `StreamBackend`. For `run-streams` it answers capacity,
  preflight, image preparation, cleanup and storage evidence.

Chosen separately, the two could disagree: the admission gates could read the pod
cluster while every task still tried Docker. `Engine.bind()` returns both halves from
one object. For `k8s-sandbox` they are built from one resolved pool, one provisioning
mode and one run-group label.

```
agentsysperf run | run-streams
   │  --engine / $AGENTSYSPERF_ENGINE / docker
   ▼
resolve_engine()  ─►  Engine.bind(EngineContext)  ─►  EngineBinding
                                                       ├─ environment_factory ─► RunConfig.adapter_kwargs
                                                       └─ stream_backend      ─► run_task_sized_streams(backend=)
```

The binding is made once per invocation (once per rung of a `--rungs` ladder), before
any work starts. In `run-streams` both halves cross `multiprocessing` `spawn` into the
worker processes, so both must be picklable.

## 2. Built-in engines

| Engine | Commands | Options | Per-task environment | Stream backend | Stored strings | Measured in the environment |
|---|---|---|---|---|---|---|
| `docker` (default) | `run`, `run-streams` | none | Harbor's Docker container (the adapter's own path) | Docker gates: `docker info` CPUs, one bridge network per worker, image pre-pull, a verified container cleanup | `stream_scheduling.backend = docker`; `environment_provisions.backend = harbor` | the container's own cgroup CPU (`cgroup_cpu`) and interfaces (`net`) |
| `k8s-sandbox` | `run`, `run-streams` | `run`: `--sandbox-router`, `--sandbox-provision`, `--sandbox-node`; `run-streams`: the environment (§4) | an agent-sandbox pod per task, through the sandbox router | warm-pool capacity and readiness, then a verified delete of the run's Sandboxes and claims, selected by label | `stream_scheduling.backend = sandbox`; `environment_provisions.backend = k8s_sandbox` | the pod's own cgroup CPU and interfaces, plus `l3_cgroup` hardware counters for the pod's cgroup when the role observer runs on the pod's node |
| `host` | `run` | none | this machine, no container (`StandaloneEnvironment`) | none | no provision rows | the host's interfaces (`net`, shared with everything else on the machine); no `cgroup_cpu` |

`sandbox` (and `pods`, `k8s`) is accepted as a name for `k8s-sandbox`. The stored strings
above are unchanged from before 2.0, so older rows and newer rows compare directly.

Node-wide layers (`l1_system`, `l3_perf`, `power`, `perfspect`) read the machine the
AgentSysPerf process runs on, whatever the engine. With `k8s-sandbox` that is the
driver's node, which need not be the node the task pod runs on.

`host` exists for benchmarks whose tasks declare no container. It refuses a task that
declares one rather than running that task's commands on this machine's shell.

### The `docker` engine on a containerd-only host

A host that runs containerd and no Docker, a Kubernetes node for example, can still run
the `docker` engine, for `run` and `run-streams`, through `scripts/nerdctl_shim/docker`:
a `docker` command implemented over nerdctl. What it needs:

- **The shim first on `PATH`** in the shell that starts `agentsysperf`, from the
  repository root: `export PATH="$PWD/scripts/nerdctl_shim:$PATH"`.
- **Passwordless `sudo`.** The shim runs `sudo -E` on every call: nerdctl needs the root
  containerd socket, and `-E` keeps the environment through which Harbor passes the task
  image to `docker compose`.
- **nerdctl at `/usr/local/bin/nerdctl`.** The path is fixed in the shim; edit it there if
  yours is elsewhere.
- **The containerd namespace `agentsysperf`.** Every container, image and network the run
  creates lives there, never in `k8s.io`, so the run's names do not collide with cluster
  workloads. An image the kubelet already pulled into `k8s.io` is not visible there and is
  pulled again. A namespace is a naming scope, **not an isolation boundary**: the shim runs
  every task's own `docker-compose.yaml` as root through `sudo`, unscreened, so a task that
  asks for a privileged container, a host path or the host's network gets it, on the node.
  Use this engine only with datasets you trust, and not on a node that runs other tenants'
  workloads; on a cluster, the `k8s-sandbox` engine runs each task in a contained pod.

The shim adapts nerdctl where it differs: it drops `compose up --wait`, which nerdctl 1.7
does not implement (Terminal-Bench task services declare no healthcheck, so the two
coincide), and it makes `compose exec` work without a terminal. One gap is left: there is
no `nerdctl system df`, so the run records an error string where Docker's storage usage
would be, which is not fatal.

`agentsysperf sweep run` does not work through the shim with nerdctl 1.7.7. The
`harbor run` it launches drives `docker compose` with Harbor 0.21's own project names
(`<trial>__env`, with a double underscore), which nerdctl's compose rejects. Run sweeps on
a host with Docker. nerdctl's compose also lacks the `compose down --rmi` that Harbor runs
when it deletes an environment, but `sweep run` passes `--no-delete`, so its trials end
with a plain `compose down`.

nerdctl leaves an iptables `nat` POSTROUTING rule and chain behind each time it tears
down a container or a compose network (measured with nerdctl 1.7.7), even when the run's
cleanup check finds no container or network left. Every task brings its own container and,
unless `AGENTSYSPERF_DOCKER_SHARED_NETWORK` is set, its own network, so on a host that runs
many tasks these accumulate until it reboots. `sudo iptables -t nat -S POSTROUTING` lists
them, each commented with its network's name.

## 3. Selecting an engine

**Three ways to run.** The two built-in container engines make three execution
configurations. They differ in where the driver runs, where the tasks run and where the
results go; `host` (§2) is a fourth engine, for benchmarks whose tasks declare no container.

| Configuration | Engine | Driver | Where tasks run | Result store | Guide |
|---|---|---|---|---|---|
| Docker, one host | `docker` (the default) | a host process | containers on this host | SQLite under `$AGENTSYSPERF_HOME`, or a PostgreSQL DSN | README, Quickstart B |
| Kubernetes, the Helm chart | `k8s-sandbox` | the host CLI, or a Job from `deploy/chart` with `toolkit.enabled=false` (the default) | pods on the nodes the run names: `--sandbox-node`, `AGENTSYSPERF_STREAM_NODE(S)`, or `streams.nodes` in a Job | as above; in a Job, SQLite on the chart's volume, or `postgresql.*` | `docs/KUBERNETES.md` |
| Kubernetes, toolkit cluster | `k8s-sandbox` | a Job from `deploy/chart` with `toolkit.enabled=true`, reading the `asp-cluster-env` contract | pods on the contract's `AGENTSYSPERF_SANDBOX_NODES`; `streams.nodes` overrides it | the toolkit's PostgreSQL (Secret `asp-pg-dsn`) | `docs/TOOLKIT_ONBOARDING.md` |

One named node is pinned and several are spread round-robin by slot; a plain `run` takes
the first. With no node named, a chart Job puts a ladder's task pods on the driver's node,
and every other run leaves them unpinned. Each run records its engine (§5) and, on
`k8s-sandbox`, each task pod's node where it is known (`environment_provisions.node`), so
do not compare results across configurations without saying so.

The engine is selected in this order:

```
run:          --engine/-e  |  --environment        >  $AGENTSYSPERF_ENGINE                                  >  docker
run-streams:  --engine/-e                          >  $AGENTSYSPERF_ENGINE  |  $AGENTSYSPERF_STREAM_BACKEND  >  docker
```

* A flag beats the environment, and the environment is not read when a flag is set.
* Inputs at the same tier must name the same engine after aliasing, or the run is refused
  and every source is named.
* Names are case-insensitive and stripped. `sandbox`, `pods` and `k8s` mean `k8s-sandbox`.
* `run --environment` and `AGENTSYSPERF_STREAM_BACKEND` are the pre-2.0 spellings. They
  are accepted silently throughout 2.x; prefer `--engine` and `AGENTSYSPERF_ENGINE`.
  `AGENTSYSPERF_STREAM_BACKEND` is read by `run-streams` only, as it always was, so a
  shell that exports it for a ladder does not move a later `run`. `AGENTSYSPERF_ENGINE`
  steers both commands.
* **In-process benchmarks** (`-b synthetic_cpu`) run their tasks in the AgentSysPerf
  process and take no environment factory. They always run on `host`:
  * `--engine host` is accepted and recorded as named;
  * any other engine named by a flag is refused;
  * an engine exported in the environment is not a request about this run: the run
    binds `host` and records `selected_by = adapter`;
  * `--sandbox-*` flags are refused, because `host` takes no options.

**Refusals exit 2 before the node lease is taken,** so nothing has started:

```
unknown --engine='kata'; installed engines: docker, host, k8s-sandbox
unknown AGENTSYSPERF_STREAM_BACKEND='actor'; installed engines: docker, host, k8s-sandbox
conflicting engine selection: --engine -> docker, --environment -> k8s-sandbox
conflicting engine selection: AGENTSYSPERF_ENGINE -> docker, AGENTSYSPERF_STREAM_BACKEND -> k8s-sandbox
--sandbox-node does not apply to engine 'docker'
--engine docker does not apply to benchmark 'synthetic_cpu': it runs its tasks in this process
benchmark 'terminal-bench' runs each task in its own container; engine 'host' would run those commands on this machine. Use docker or k8s-sandbox.
engine 'host' does not support `run-streams` (supports: run)
The k8s-sandbox engine needs --sandbox-provision or AGENTSYSPERF_STREAM_PROVISION set to `image` or `pool` (got 'nothing').
Refused: under image provisioning a task image needs python3 and pip, and the shipped image screen (agentsysperf/data/tb2_screen.json) failed 1 of the named task(s):
provision must be auto|pool|image, got 'warm'
engine 'toy' (toy_pkg:Engine) failed to load: ModuleNotFoundError: ...
engine 'docker' is registered more than once (agentsysperf.engines.builtin:DockerEngine, other_pkg:Engine); uninstall the distribution that reuses the name
```

A `run-streams --rungs` ladder checks the engine name once, before its lease. A refused
configuration found while binding (a missing `AGENTSYSPERF_STREAM_PROVISION`, say)
exits 2 at the first rung and stops the ladder, instead of failing every rung. The other
exit codes: 1 for a run that failed, and for a run in which any task ended in an execution
error, 75 when another experiment holds the lease, 143 after SIGTERM.

**An execution error is not a wrong answer.** A task is stored with status `error` when
its environment never came up; when, before its agent ran a command, the agent could not
reach the model or had two empty replies in a row from it; or when, after the agent had
run one, the model endpoint failed `AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS` times (3)
with no usable reply between (HTTP 5xx, 429 or 408, a timeout, a refused or reset
connection, a failed DNS lookup, or a failure that names no cause; an empty reply neither
counts nor starts the count again). Such a task is not scored, and it is left out of
the pass rate and the throughput wherever they are shown (`run`, `report`, `db ls`, the
dashboards and a ladder's tasks/h) and out of the analyzers' input. `run` prints the number
of such tasks in red and exits 1, as `run-streams` does. A task the agent ran and failed is
scored (reward 0) and leaves the exit code 0, and so is one whose model calls, after the
agent ran a command, hit the model's own limit (another HTTP 4xx: a bad request, the
context window, content policy) or came back empty twice in a row. The cause is read from
the HTTP status litellm reports, not from its exception class, which litellm picks from the
error body's text. That status is the endpoint's except where litellm rewrites it from the
body: a 400 that names a rate limit is reported as 429, one that names a timeout as 408.
A context-window or content-policy error is the model's own limit whatever its status (a
gateway in front of the model can answer one with a 500). A model client that cannot import a module it needs, or
an endpoint that refuses the key or the model (401, 403, 404), stops the run at the first
task, with status `aborted` and the remaining tasks stored as not run.

**Under `--agent terminus-2` the retries are Harbor's.** Harbor's model client and
Terminus-2 each retry a failed model call (three attempts each, with the client's own
retries of a 5xx inside every attempt), and the agent stops at the first failure that
outlasts them. The task is then an execution error whatever the failure's cause, and
whether or not the agent had run a command: `AGENTSYSPERF_LLM_MAX_FAILED_GENERATIONS` does
not apply, a failure that is the model's own limit after a command (a content-policy 400,
say) is an error where the `litellm` agent scores it, and a refused key or model fails
each task instead of stopping the run. A context window that overflows is not such a
failure: Terminus-2 summarizes the conversation and goes on, and if the call after that
fails too it goes on with a canned reply in place of the model's, which Harbor logs and
nothing it returns marks as a failure. `sweep run`, which drives Terminus-2 through
`harbor run`, refuses a cell in which any trial ended in an exception (Harbor's
`exception_info`, an agent timeout included) and stops the sweep there: the cells before
it stay stored, and no scaling verdict is written. `sweep import` refuses a shell runner's
incomplete cell too, but skips it and imports the rest.

## 4. The k8s-sandbox engine

Tasks run in agent-sandbox pods on a Kubernetes cluster, reached through the sandbox
router. The AgentSysPerf process (the driver) stays where it is and drives each pod over
the router.

**`run`** takes three flags:

| Flag | Default | Meaning |
|---|---|---|
| `--sandbox-router` | `$SANDBOX_ROUTER_URL`, else discovered from the cluster's router Service | the router URL |
| `--sandbox-provision` | `auto` | `image`: the task's own image (runs the agent, scores it). `pool`: a generic warm pod (no task tooling, cannot score Terminal-Bench). `auto`: `image` when the task's image resolves, else `pool`, with a warning |
| `--sandbox-node` | `$AGENTSYSPERF_STREAM_NODE` | pin the task pod to this node |

**`run-streams`** takes `--sandbox-provision` too, `image` or `pool` and **required** on
this engine: given, it wins over `AGENTSYSPERF_STREAM_PROVISION`, which a chart Job sets
instead. The rest is configured through the environment, so a chart Job and a host
script set it the same way:

| Variable | |
|---|---|
| `AGENTSYSPERF_STREAM_PROVISION` | `image` or `pool`; required when `--sandbox-provision` is not given |
| `AGENTSYSPERF_STREAM_POOL` | the warm pool the admission gates read; unset, the one pool with ready pods |
| `AGENTSYSPERF_STREAM_NODE` | pin every task pod to one node |
| `AGENTSYSPERF_STREAM_NODES` | comma-separated nodes; task pods are spread round-robin by slot |
| `SANDBOX_ROUTER_URL`, `SANDBOX_ROUTER_TOKEN` | the router and its bearer token |
| `AGENTSYSPERF_SANDBOX_TRANSPORT` | `httpx` (default) or `aiohttp`, the exec client |

**Why provisioning is required for `run-streams`.** The two modes measure different
things. `image` runs and scores the agent, but claims no warm pool, so the pool gates
describe capacity the run does not use. `pool` is what the gates measure, but a
Terminal-Bench task cannot execute in a pool pod (no `bash`, uid 1000, read-only `/`):
every task errors after its claim, and only admission and provisioning are measured. A
silent default would have produced a run that measured nothing and still looked like
one, so the engine refuses to choose. A `pool` run prints that warning when it starts.

**The image screen.** A pod booted from the task's own image starts the sandbox runtime
with `exec python3` and then `pip install`s its dependencies, so on an image without
either the Sandbox never becomes ready and the task waits out `--timeout`.
`src/agentsysperf/data/tb2_screen.json` ships one screen of every Terminal-Bench 2 task
image, and it applies wherever this engine boots tasks from their images: `run-streams`
with `--sandbox-provision image` (or `AGENTSYSPERF_STREAM_PROVISION=image` without the
flag), and `run` with `--sandbox-provision image` or
`auto` (the default, which boots every task whose image resolves from that image). A task
you named that the screen failed is refused before any Sandbox is created (exit 2), with
its screen result. The screen reads a task by its name without the org prefix, so
`terminal-bench/<task>`, the stored task id, is refused as `<task>` is. A set the tool
chose, `run-streams`' default set or a `run -n`/`--full` slice, drops those tasks instead
and prints which (`run` can then hold fewer tasks than `-n`). A task the screen does not
list runs with a warning, and another dataset is not screened at all.
`AGENTSYSPERF_SANDBOX_SCREEN_OK` names tasks whose images you rebuilt and screened `OK`
with `scripts/screen_task_images.sh`. The run records the set it was given and what the
screen did to it as `runs.metadata.task_selection`.

**Pool and placement.** The pool is resolved once per binding, and the admission gates
and the task factory use the same answer. Discovery refuses to choose between several
ready pools, because the choice decides which machine was measured. Placement is
deterministic, so a re-run of the same point lands identically. A spread run should not
be compared with a pinned one without saying so; `environment_provisions.node` records
where each pod ran. A serial `run` with `AGENTSYSPERF_STREAM_NODES` set uses the first
node.

**The router token** is never stored on the environment factory, which is pickled into
every worker. Each worker reads `SANDBOX_ROUTER_TOKEN` from its own environment.

**On an Agent Toolkit cluster** the driver chart supplies all of this. It
consumes the `asp-cluster-env` contract (`docs/TOOLKIT_ONBOARDING.md` §3): the router
URL arrives through `envFrom`, the token from the router's Secret, and the chart
derives `AGENTSYSPERF_STREAM_POOL` and `AGENTSYSPERF_STREAM_NODE(S)` from
`AGENTSYSPERF_SANDBOX_POOL` and `AGENTSYSPERF_SANDBOX_NODES` at install. The chart and
its presets name the engine `--engine k8s-sandbox` (a `run` Job) and
`AGENTSYSPERF_ENGINE=k8s-sandbox` (a `run-streams` Job), so they need a 2.0 driver image
(the contract's `AGENTSYSPERF_DRIVER_IMAGE`); a values file that still carries
`--environment sandbox` or `AGENTSYSPERF_STREAM_BACKEND=sandbox` selects the same engine.
See §4 of that guide for the presets and §6 for multinode placement.

## 5. What a run records

Every run started by the CLI stores a block in `runs.metadata`:

```json
"engine": {"schema": "engine/v1", "name": "k8s-sandbox", "selected_by": "--engine"}
```

| `selected_by` | The engine was named by |
|---|---|
| `--engine` | the flag |
| `--environment` | the pre-2.0 `run` flag |
| `AGENTSYSPERF_ENGINE` | the environment variable |
| `AGENTSYSPERF_STREAM_BACKEND` | the pre-2.0 `run-streams` variable |
| `default` | nothing: `docker` |
| `adapter` | an in-process benchmark, which always runs on `host` |
| `library` | code that called `agentsysperf.engines.bind()` itself |

The block names no secret and no address. Each task row of a `run-streams` point carries
the block of its point. It is `null` when the caller recorded none, for example a library
caller that passed its own `environment_factory`; the engine is never guessed. Rows from
before 2.0 have no block.

To tell rows apart, read `runs.metadata.engine.name` first, then
`stream_scheduling.backend` (`docker` | `sandbox`), then
`environment_provisions.backend` (`harbor` | `k8s_sandbox`).

## 6. Writing an engine plugin

An engine is a class with three attributes and one method:

```python
class Engine(Protocol):
    name: str                      # the registry key, lower-case
    commands: tuple[str, ...]      # "run" and/or "run-streams"
    options: tuple[str, ...]       # EngineContext.options keys it consumes
    def bind(self, ctx: EngineContext) -> EngineBinding: ...
```

`EngineContext` carries `command`, `run_id` (for `run-streams`, the point's base id: use
it as the run-group label), `options` (`None` = not given) and `benchmark` (the `-b`
value for `run`). `EngineBinding(engine, environment_factory, stream_backend, banner="",
warnings=())` is what `bind` returns; the CLI prints the banner and warnings.

`agentsysperf.engines.bind()` enforces these rules for every engine:

1. a command the engine does not list is refused;
2. a given option the engine does not list is refused;
3. the binding must carry the engine's registered name;
4. `run-streams` needs a stream backend;
5. `selected_by` is stamped by `bind()`, never by the engine.

**Picklability is a contract** (tested for the built-ins, not enforced at run time). Use
module-level classes with plain attributes. Keep clients, sockets and secrets off the
factory and the backend: read secrets from the environment inside the worker.

**Names.** Do not reuse a built-in name or an alias (`docker`, `k8s-sandbox`, `host`,
`sandbox`, `pods`, `k8s`). A reused name becomes unselectable, with an error naming both
targets, until one distribution is uninstalled; every other engine keeps working.

**Imports.** `agentsysperf list` imports every engine module, and selection imports the
chosen one. Keep heavy imports inside `bind` and `__call__`.

A worked example: an engine whose tasks run in containers on this machine's Docker
daemon, started by your own `EnvironmentBackend` (`exec`, `start`, `stop`) instead of
Harbor's, and admitted by the Docker gates.

```python
# my_engine/__init__.py
import os

from agentsysperf.engines import EngineBinding, EngineContext, EngineError


class MyEnvironmentFactory:
    """Module-level with plain attributes: it is pickled into every worker."""

    def __init__(self, runtime: str) -> None:
        self.runtime = runtime                         # a setting, never a secret

    def __call__(self, task, run_id: str = ""):
        from my_engine.environment import MyEnvironment     # heavy import, in the worker
        return MyEnvironment(task, run_id=run_id, runtime=self.runtime)


class MyEngine:
    name = "my-engine"
    commands = ("run", "run-streams")
    options = ()                                       # takes no --sandbox-* flags

    def bind(self, ctx: EngineContext) -> EngineBinding:
        runtime = os.environ.get("MY_ENGINE_RUNTIME", "").strip()
        if not runtime:
            raise EngineError("engine 'my-engine' needs MY_ENGINE_RUNTIME")
        backend = None
        if ctx.command == "run-streams":
            from agentsysperf.streams.backends import DockerStreamBackend
            backend = DockerStreamBackend()            # same daemon, same gates
        return EngineBinding(self.name, MyEnvironmentFactory(runtime), backend)
```

```toml
# the plugin's pyproject.toml
[project.entry-points."agentsysperf.engines"]
my-engine = "my_engine:MyEngine"
```

Reusing `DockerStreamBackend` is right only when your environments are containers on
the local Docker daemon. Its cleanup barrier, which runs after every task, removes and
then verifies zero containers whose names start with the task's run id as Docker Compose
normalises a project name (lower-cased; characters other than `a-z 0-9 _ -` become
`-`), followed by `_`. Name your containers that way, or the barrier verifies an empty
set. For any other substrate, write a `StreamBackend` (`agentsysperf.streams.backends`):
`name`, `supports_cpu_pinning`, and `capacity`, `preflight`, `ensure_images`, `cleanup`,
`storage_stats`, `metadata`.

A test for it binds both commands and round-trips every half through pickle:

```python
import pickle

from agentsysperf.engines import EngineContext, bind


def test_my_engine_binds_and_pickles(monkeypatch):
    monkeypatch.setenv("MY_ENGINE_RUNTIME", "runc")
    run = bind("my-engine", EngineContext("run"))
    streams = bind("my-engine", EngineContext("run-streams", run_id="t1"))
    assert run.stream_backend is None and streams.stream_backend.name == "docker"
    for half in (run.environment_factory, streams.environment_factory, streams.stream_backend):
        pickle.loads(pickle.dumps(half))
```

After `pip install -e .` in the plugin's directory, `agentsysperf list` shows `my-engine`
under "Execution engines", and `agentsysperf run --engine my-engine` selects it. An
engine that fails to import is skipped with a warning by `list` and is an error when it
is selected.

## 7. Stability in 2.x

Stable: the entry-point group `agentsysperf.engines`; the fields of `Engine`,
`EngineBinding` and `EngineContext` (fields are only added); the built-in names and their
aliases; the `engine/v1` block (fields are only added); the selection precedence.

Not stable: `SandboxPodEnvironment` and the other environment classes' internals, and the
private factory classes. A plugin that subclasses or imports them should pin a minor
version of AgentSysPerf.

## 8. Roadmap

Planned, each additive to this interface: RuntimeClass isolation options for
`k8s-sandbox`, an engine-neutral measurement identity, declared engine capabilities, a
per-worker lifecycle hook for engines that keep one environment per slot, and generic
engine options on the command line.
