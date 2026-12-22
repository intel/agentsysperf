# `run-streams` experiment scripts

The concurrency ladder and its readers, as scripts you can run yourself. The ladder,
its gates and how to read one are explained in [`docs/STREAMS.md`](../../docs/STREAMS.md);
this page lists the scripts and their variables. Nothing here needs a literal cluster
address: the router URL and token are **discovered from the cluster on every run**, and
every node name is a variable you set.

All scripts resolve the repo root themselves, so run them from anywhere.

---

## 0. Quick start: a full ladder from scratch

```bash
export NODE=<node>                                     # the task-pod node (kubectl get nodes)

# 1. build a ladder-ready task set (one CPU size, screened for python3 AND pip)
scripts/run-streams/build_task_set.sh                  # -> /tmp/rs_tasks_ok.txt

# 2. prove the scoring path before spending a ladder (expects 0/N passed; see below)
scripts/run-streams/oracle_control.sh

# 3. run the ladder
FIXTURE=/path/to/your/fixture.jsonl TASKS_FILE=/tmp/rs_tasks_ok.txt N_VALUES="1 2 4 6 8" \
  RUN_PREFIX=myrun LOGDIR=/tmp/myrun scripts/run-streams/ladder.sh

# 4. re-read it any time (store only, no cluster access)
RUN_PREFIX=myrun .venv/bin/python scripts/run-streams/summarize.py
```

Budget about 20 min for 5 rungs on 11 tasks, plus about 8 min for the image screen on
first use.

---

## 1. The scripts

| script | what it does |
|---|---|
| `_env.sh` | Shared env. `source` it; don't run it. Discovers the router URL and token, pins engine/provision/pool/node from `NODE` and `POOL`, sets `AWS_EC2_METADATA_DISABLED=true` and `LITELLM_LOCAL_MODEL_COST_MAP=True`, disables the PMU-exclusive layers. |
| `build_task_set.sh` | Resolves one CPU-size class from `clean_tasks_23.txt`, screens each image for `python3` **and** `pip`, writes only the `OK` ones. |
| `oracle_control.sh` | The **negative** control. `--agent noop` on Terminal-Bench must score **0**: that proves the tests ran and the verdict came from the reward file, not an exit code. |
| `ladder.sh` | The ladder itself: six fail-closed entry gates (no leaked `perf` collector, an explicit warm pool, router URL *and* token discovered from the cluster, images screened for `python3` and `pip`, one task CPU-size class, the same task set at every rung), then `run-streams` at each N, then the summary. |
| `backend_ladder.sh` | The same ladder on one node with `BACKEND=docker` or `BACKEND=k8s`, same task set and fixture, for a Docker-versus-Kubernetes comparison. |
| `multinode_lockstep.sh` | One driver per target node, stepped through the ladder together (`LOCKSTEP_NODES="a b"`). |
| `multinode_interleaved.sh` | Single-node and two-node Kubernetes ladders interleaved **by rung**, so time cannot masquerade as a scaling effect (`NODE_A`, `NODE_B`). |
| `bootstrap_node.sh <node>` | Put a run-streams driver on another node: syncs the checkout and the fixture, builds the venv there. |
| `summarize.py` | Reads the **store only**. Per-rung table, efficiency, provisioning-stage attribution, slot occupancy, before/after against another ladder. |
| `compare_backends.py` | Docker-versus-Kubernetes ladder comparison as one self-contained HTML file. |
| `time_split.py` | Orchestrator versus execution time, as ratios per task and aggregate, to CSV and PNG. |
| `aggregate_multinode.py` | Single-node versus multinode ladders to CSV and charts, one `--variant` per ladder. |
| `merge_stores.py <node...>` | Bring per-node `run-streams` rows (SQLite on each node) into this host's canonical store. |
| `push_ladder_aggregates.py` | Push per-rung ladder aggregates to a Prometheus Pushgateway for the Grafana streams dashboard. |
| `test_time_split.py` | The partition math of `time_split.py` on an in-memory store (`python -m pytest scripts/`). |

### Variables

`ladder.sh`: `NODE` (required: the task-pod node) `FIXTURE` (required: a replay fixture you
recorded) `POOL` `N_VALUES` `TIMEOUT` `STREAM_MULTIPLE` `STAGGER` `PREFETCH` `LOGDIR`
`RUN_PREFIX` `TASKS_FILE` `SCREEN` `NODE_WINDOW` `NODES`

`backend_ladder.sh`: `BACKEND` (`docker` | `k8s`), `NODE` and `FIXTURE` (all three required), `NODES` `POOL`
`N_VALUES` `STREAM_MULTIPLE` `TIMEOUT` `TASKS` `RUN_PREFIX` `LOGDIR`

`summarize.py`: `RUN_PREFIX` (required), `BASELINE_PREFIX` (optional: adds the before/after table)

Scratch output goes under `${TMPDIR:-/tmp}/agentsysperf_ladder/`. The fixture is one you
recorded (`agentsysperf run -b terminal-bench --tasks <tasks> --record fixture.jsonl`); the
repository ships only a format placeholder whose every lookup misses.

---

## 2. Defaults that differ from the CLI, and why

`STREAM_MULTIPLE=1.0`, not the CLI's 2.0: the orchestrator computes
`repeats = max(1, ceil(stream_multiple x slots / len(tasks)))`, and at 2.0 the high rungs
of an 11-task ladder run twice the task count of the low rungs, which turns a per-rung
division into a false speedup. `STAGGER=0.0` and `PREFETCH=0` keep stored rows
comparable. `docs/STREAMS.md` §2 has the measurements behind each.

---

## 3. Reading the output

The per-rung table and its three derived blocks (provisioning stages, slot occupancy,
before/after) are described in `docs/STREAMS.md` §3. Two checks after every ladder:

```bash
grep -c "fixture miss" /tmp/myrun/n8.log                                  # must be 0
kubectl get sandboxes -n agent-sandbox-system --no-headers | grep '^asp-'  # must be empty
```

Never read an exit code through a pipe, and do not trust a pytest tally from a
redirected log: parse `--junit-xml`.

---

## 4. Example results, one cluster

Taken on one 3-node cluster to show the shape of what the scripts report. They illustrate
the method and are not performance results; your numbers will differ.

| experiment | command | result |
|---|---|---|
| Ladder, 5 rungs | `ladder.sh` | 3.77x on 8 slots, 47.2% efficiency, nearly every node CPU idle. Container CPU/task flat (1.03x) while driver CPU/task rose 1.40x: the marginal cost is the harness, not the workload. |
| Efficiency decomposition | `summarize.py` | 47.2% overstated contention: a 43 s long pole capped N=8 at 6.21x, and 11 tasks filled 8 slots only 64% of the time. Against achievable: 60.6%. |
| Provisioning attribution | `summarize.py` | `image_ready` 3534 to 9031 ms across the ladder; +69 s of the +83.5 s slowdown attributed. |
| `image_ready` isolation | bare Sandbox CRs | Growth is per node, not in the controller: N=8 cost 13.4 s on one node and 8.1 s over two. |
| Slot occupancy | `summarize.py` | `STARVED` 6 s against a 435 s tail: no dispatch starvation within a size class. |

Refuted, so not re-tried: kubelet pull serialization (`imagePullPolicy: IfNotPresent` and
both images cached, so no pull happens), and copying the runtime image's site-packages to
remove the per-pod pip (a different Python minor with 250 native extensions, and larger
than what pip fetches).
