# `run-streams`: the task-sized concurrency ladder

`agentsysperf run-streams` runs Terminal-Bench tasks concurrently in N worker **slots**,
each sized from its task's own metadata (CPU count, memory), with admission gates that
refuse to start rather than oversubscribe, and stores every task it runs as a run of its
own. A **ladder** is the same task set at rising N; a **rung** is one N. The
dashboards' Streams pages draw a ladder as throughput, per-task cost and provisioning
time against N.

```bash
agentsysperf run-streams --slots 8 --replay fixture.jsonl                 # one rung
agentsysperf run-streams --rungs 1,8,16 --replay fixture.jsonl            # a ladder: rows <run-id>_n1_…, _n8_…, _n16_…
agentsysperf run-streams --rungs 1,8,16 --engine k8s-sandbox --sandbox-provision image --replay fixture.jsonl   # tasks in sandbox pods
```

**What is stored.** One `runs` row per task run; no row is named after the rung itself.

| row | holds |
|---|---|
| `<run-id>_n<N>_s<slot>_<task>` | one task run of rung N, in worker slot `<slot>`; `<task>` is the task's short name (`fix-git`) |
| `<run-id>_n<N>_s<slot>_<task>_r<k>` | repeat k (from 1) of that task, when `--stream-multiple` runs a task more than once; `<slot>` is wherever the repeat ran |
| `<run-id>_n<N>__nodewindow` | the rung's node-scoped readings (`l1_system`, `power`, the role observers' load, the sandbox nodes' counters). Not a task: written only when the node window is on (`AGENTSYSPERF_STREAM_NODE_WINDOW=1`; the chart's `streams.nodeWindow`, on by default) |

`--slots N` alone writes the same rows without the `_n<N>` part: `<run-id>_s<slot>_<task>`.
§3 says how to read a rung back.

The worked single-host example, with the fixture you record first, is
[`examples/terminal_bench_task_sized_replay/README.md`](../examples/terminal_bench_task_sized_replay/README.md).
The scripts that wrap a ladder with its entry gates are in
[`scripts/run-streams/`](../scripts/run-streams/README.md). On a toolkit cluster the
`streams-replay` and `streams-live` chart presets run the same ladder as a Job
(`TOOLKIT_ONBOARDING.md` §4). The components, one task's sequence and the task-item
state machine are drawn in `diagrams/run-streams/`.

## 1. What a rung does

1. **Resolve** every selected task's metadata from the Harbor dataset before anything
   starts, and pre-pull its image. Default task set: the 19 tasks of
   `src/agentsysperf/data/clean_tasks_23.txt` (1.0's file name; the four tasks whose
   images have no `pip` have left it); `--tasks` overrides it. Where the task's own
   image boots the sandbox runtime, which is an image-mode `k8s-sandbox` rung
   (`--sandbox-provision image`, or `AGENTSYSPERF_STREAM_PROVISION=image` without the
   flag), the `python3` and `pip` screen shipped as
   `src/agentsysperf/data/tb2_screen.json` applies, and seven of the 19 fail it:
   dna-insert, extract-moves-from-video, git-leak-recovery, overfull-hbox,
   polyglot-rust-c and write-compressor have no `python3`, and install-windows-3-11's
   image was not pulled. There the default set drops them, says so in one line and runs
   the other 12. A `--tasks` entry the screen failed is refused, naming the task and its
   result, with exit 2 before any Sandbox is created (`terminal-bench/<task>` is screened
   as `<task>`, as the loaders read it); a task the screen does not list
   runs, with a warning. Every task run records its set in `runs.metadata.task_selection`
   (`source`, `tasks`, and under `image_screen` what was dropped). A task whose image you
   rebuilt and screened `OK` (`scripts/screen_task_images.sh`) runs when
   `AGENTSYSPERF_SANDBOX_SCREEN_OK` names it, and the run records that too. Other
   engines and `pool` provisioning run the full set.
2. **Plan** the slots: one queue per task CPU-size class, and a task is only ever
   dispatched to a matching-size slot. `--slots N` is the exact number of unpinned
   slots; `--pin-cores` with `--total-cores` restores NUMA-local CPU sets and the pinned
   planner.
3. **Admit** or refuse. The engine's stream backend answers capacity (`docker info`
   CPUs; the warm pool's ready pods and each placement node's `maxPods` on
   `k8s-sandbox`), and the orchestrator checks the driver's own CPU affinity and the
   result store's connection budget (one connection per slot plus ten, on PostgreSQL). A
   rung that would not pass every gate is refused before it starts, with the gate named;
   nothing is degraded. Each slot also gets a free replay-proxy port at or above 4001: a
   port already in use is skipped, not refused, and the rung records the ports it used
   and the ones it skipped (`stream_scheduling.proxy_ports`, `proxy_ports_skipped`). The
   rung is refused only when too few free ports remain.
4. **Run** N worker processes, each owning one slot and its own replay proxy, pulling
   `repeats = max(1, ceil(stream_multiple x slots / len(tasks)))` passes over the task
   set (`--stream-multiple`, default 2.0) so every slot sees work. Each task run is a
   normal `agentsysperf run` of one task, measured with the `density` profile
   (`l1_subspan`, `cgroup_cpu`, `net`: task-scoped layers only), and stored. Under
   `--replay` its proxy logs every model call to `replay_proxy.log` in a directory named
   after the task run's id: `<output>/<task-run-id>/` with `--output`, else
   `$TMPDIR/agentsysperf_scratch/<task-run-id>/`.
5. **Clean up** after every task: the engine removes the task's container or Sandbox
   and verifies zero remain, before the slot takes its next task.
6. **Store** the rung: the scheduling plan, each gate's reading, every task run, and
   (with `AGENTSYSPERF_STREAM_NODE_WINDOW=1`, which the chart sets) a
   `<run-id>_n<N>__nodewindow` row carrying the node-scoped layers and the per-role load
   the role observers measured over the rung's window.

## 2. Why the defaults are what they are

Each one is a measurement that went wrong first.

**One CPU size per ladder.** The planner refuses `slot_count < number of distinct sizes`,
so a mixed task list makes N=1 unobtainable and efficiency `eta(N) = (T(N)/N)/T(1)` loses
its denominator. `scripts/run-streams/build_task_set.sh` builds a one-size set.

**Watch `--stream-multiple` across a ladder.** With the default 2.0 on an 11-task set,
`repeats` is 1 at N=1, 2, 4 and 2 at N=6, 8: 11 task runs at the low rungs, 22 at the
high ones. A ladder on that default divides a 22-task point by an 11-task point and calls
it a speedup; the same N=6 point once measured 125 s with 22 tasks and 79 s with 11. The
ladder scripts set `STREAM_MULTIPLE=1.0` and skip any `N > len(tasks)`, so `repeats == 1`
at every rung by construction. The dashboard **refuses to draw an efficiency curve when
the rungs do not share one task set**; that guard is what caught this.

**`--launch-stagger 0`.** A stagger halves `image_ready` at the cost of about 8% of
throughput: the saving is parallel (divided by N slots), the cost is serial
((N-1) x stagger, up front). It is a latency knob. Use it only when latency is the
question, and record which.

**Prefetch is opt-in** (`AGENTSYSPERF_STREAM_PREFETCH`): provisioning the next task's
environment while the current one runs changes what a rung measures, so an unset
variable reproduces the stored rows exactly.

**A `pip` screen, not just `python3`.** Image-mode sandbox pods bootstrap with
`exec python3` and then `pip install` the runtime's dependencies; either missing hangs
the Sandbox for the full `--timeout`. Raising the timeout makes it worse. Only tasks the
screen marks `OK` go in a set (`scripts/screen_task_images.sh`), and on an image-mode
rung the shipped screen is enforced (§1).

## 3. Reading a rung

A rung has no row of its own, so `agentsysperf db show` and `agentsysperf report` take a
task row: `agentsysperf db ls` lists them, newest first, and

```bash
agentsysperf report <run-id>_n8_s0_fix-git --format md       # one task run of rung 8
RUN_PREFIX=<run-id> python scripts/run-streams/summarize.py  # every rung of the ladder
```

`scripts/run-streams/summarize.py` reads the rung as a whole. It groups a ladder's rows by
their `_n<N>`, keeps the node-window row out of the task counts, reads the **store only**
(a SQLite store; on a PostgreSQL store the dashboards' Streams pages are the reader), and
prints per rung:

```
  N  task  ran  fail  pass  wall_s  tasks/h  drvCPUs/task  ctrCPUs/task  nodeCPU%  busyCPU  nodeMemGB  pkgW  thr%
```

summarize.py's `tasks/h` (`thru` in the script) counts every task run of the rung,
execution errors included, so read it with the `fail` column; the dashboards' tasks/h
counts only the task runs that executed (`ran`).

| column | scope: mixing these is the recorded failure mode |
|---|---|
| `drvCPUs/task` | the harness process, **root span only**. `l1` emits one row per *nested* span, so a flat sum over-counts (2.14x measured on one task) |
| `ctrCPUs/task` | the task's own container (`cgroup_cpu`), the only layer whose scope *is* the unit of work; `quota_cores` is 1.0 per task |
| `nodeCPU%`, `nodeMemGB`, `pkgW` | the **driver host**, which may also be the control plane and host every router replica: **mixed**. Never read as driver cost |
| `thr%` | worst CFS `throttled_period_pct`: per-task CPU is quota-limited, not node-limited |

Three derived blocks follow the table: **provisioning stage breakdown** (where added
wall clock goes; `image_ready` and `runtime_ready` per rung), **slot occupancy**
(`STARVED`, idle while work was un-started, is the signal; `tail` is task-set
exhaustion, and conflating them would send you to fix a working dispatcher), and
**before/after** against another ladder (`BASELINE_PREFIX`). A task that never started
has no row, so an aborted run under-reports `STARVED`.

**On the dashboards' Concurrency Ladder**, a rung's tasks/h and its per-task costs
(container CPU-s per task, granted core-s per task, tasks per core-hour) count the task
runs that executed: the rung's task runs minus its execution errors. The CPU and the grant
they divide are the whole rung's, errored task runs included, so a rung whose task runs
failed fast shows a higher cost per executed task, not a lower one, and a rung in which
nothing executed shows no per-task cost at all. Harness CPU-s per task is the mean over
the task runs with a root-span reading.

**What a replay ladder measures.** Every replayed task reports `0/1 oracle checks
passed` and the ladder still exits 0: recorded turns do not solve tasks, and the outcome
is recorded rather than treated as a failure. A replay ladder measures throughput,
provisioning and placement, and it discards the recorded model wait unless
`AGENTSYSPERF_REPLAY_INJECT_LATENCY=true`, so every replay point is an upper bound on
harness-attributable cost and a lower bound on achievable N. For a scored task use a
live model (`streams-live`, or `agentsysperf run`).

## 4. Traps that cost real time

**Proxy ports collide between consecutive rungs.** The replay proxies bind `[4001,
4001+N)`, and the admission check fails closed while the previous rung's proxies are
still releasing. Measured once: N=1 succeeded, then four rungs each died in under a
second with identical logs and **shell exit 0**. `ladder.sh` waits for the range and
aborts the rung rather than running one it cannot vouch for.

**Worker-side `logger.info` is discarded.** Logging is configured only in the parent
process, so worker INFO lines fall to the last-resort handler (WARNING and above) even
with `-v`. A feature once looked like it "never fired" from a grep that returned zero, on
a run whose stored rows proved it had. **Verify worker behaviour from the store, never
from the log.**

**A fixture miss shows up as a 400.** The proxy logs `fixture miss: trial=... turn=...`
with the turns it does hold for that trial, in the task run's `replay_proxy.log` (§1),
and says it is a miss in the 400's `X-AgentSysPerf-Fixture-Miss` header. Driver-side the
task run's error reads `fixture miss: replay fixture <path> has no reply for request key
trial=... turn=...`, and its `llm_call` span's `failure_kind` is `replay_miss`. A miss is
permanent, so the proxy answers with a status the client does not retry and the trial
fails at once, as an execution error whether or not the agent had run a command; a 503,
which clients retry, once burned 1200 s on 370 misses for one task. `grep -c "fixture
miss"` over a rung's log must be 0.

**A replay divergence shows up as a 422.** The task's commands printed something other than
the recording, so the turns after it answer a terminal that does not exist. The proxy
refuses the turn (`--on-divergence flag` serves it), names it in the
`X-AgentSysPerf-Replay-Divergence` header, and the span's `failure_kind` is
`replay_diverged`. The task run is stored `invalid` and the rung exits 1. A fixture
recorded before 2.0.1 is refused at the start; record it again, or pass
`--allow-unverified-fixture` (`streams.extraArgs` in the chart, `REPLAY_ARGS` for the
ladder scripts) and get `invalid` task runs (`docs/benchmark/methodology.md`, *Replay
validity*).

**Leaked Sandboxes change the substrate.** Pods from *failed* tasks once survived for
hours on the node under measurement while cleanup reported zero remaining; `ladder.sh`
warns if any run-group Sandboxes exist before it starts
(`kubectl get sandboxes -n agent-sandbox-system`).

**`maxPods`, not CPU, is often the limit.** A 16-wide spread rung was refused by a node
at 112 running pods plus 8 for the rung against `maxPods 120` less a margin; two
104-pod warm pools had eaten the slots. With three tasks per slot, a finished task's pod
is still terminating when the next is created, so a node can pass `maxPods` for a moment
and the kubelet refuses a pod the driver then waits 300 s for. Keep each sandbox node's
share of N well under its `maxPods`.

**The driver's own affinity caps N.** `run-streams` refuses more slots than the driver
process may run on; a driver pod on a node whose containerd is confined to 16 CPUs caps
at N <= 16 whatever the sandbox nodes could hold.

**`--slots`, never `--streams`.** `--streams` does not exist; passing it exits 2.

## 5. Multinode configurations

| Configuration | As a Job (chart) | On a host (scripts) |
|---|---|---|
| pinned (every task pod on one node) | `streams.placement=pinned` | `scripts/run-streams/backend_ladder.sh` |
| spread (round-robin over nodes, one driver) | `streams.placement=spread` | `NODES=a,b backend_ladder.sh` |
| lockstep (one driver per node, rungs stepped together) | not yet; the chart refuses it with this pointer | `scripts/run-streams/multinode_lockstep.sh` |

A spread run should not be compared with a pinned one without saying so;
`environment_provisions.node` records where each pod ran. To make the *roles* (driver,
router, sandboxes) attributable, each in a fixed cpuset on its own node, see
`deploy/cluster/README.md`.

## 6. Not yet runnable

**A mixed-size ladder.** Of Terminal-Bench 2's 89 tasks, 84 declare one CPU; of the
multi-CPU ones only two screen `OK`, and a fixture recorded on one-CPU tasks does not
hold them. It needs one `--record` run of a multi-CPU task first.
