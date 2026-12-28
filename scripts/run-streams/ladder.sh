#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# The run-streams concurrency ladder. Zero code change to the harness — this script only
# establishes the entry gate and drives the frozen CLI at several slot counts.
#
# WHY THIS EXISTS AS A SCRIPT
# The ladder is not one command. Before any point may be taken, six things have
# to be true, and five of them fail *silently or slowly* rather than loudly:
#
#   1. No leaked `perf` collector. An orphaned `perf stat -a` keeps contending the
#      node's PMU until killed, and the measurement flock cannot see orphans.
#      Checked as `comm == perf`, NOT `pgrep -a perf` -- the latter matches the
#      kernel's always-present irq/NN-dmarNN-perf threads, so it can never pass.
#   2. An explicit warm pool. SandboxStreamBackend.pool() refuses to choose
#      while two pools are READY, because the choice decides which machine the
#      benchmark measured.
#   3. Router URL *and* token, discovered from the cluster. The in-code default
#      ClusterIP is stale. Omitting the token does not fail fast: the Sandbox
#      goes READY and the runtime probe then 401s for 180 s (40 attempts) per
#      task. /healthz answers 200 without auth, so it is NOT a credential check
#      -- this script calls an authenticated endpoint instead.
#   4. Task images screened for python3 AND pip. Both are bootstrap steps and
#      either one missing costs a full 300 s "did not become ready". Only OK is
#      runnable; see scripts/screen_task_images.sh.
#   5. One task CPU-size class. resources.py refuses slot_count < number of
#      distinct sizes, so on the mixed default list N=1 is unobtainable and
#      eta(N) = (T(N)/N)/T(1) has no denominator.
#   6. The same task set at every point, or the points are not one curve.
#
# WHAT THIS MEASURES, AND WHAT IT DOES NOT
# --replay serves recorded responses with NO latency injection (inject_latency
# defaults to False and run_driver never passes it), so ~3345 s of recorded
# model wait is discarded across the fixture. Every point here is therefore
# `llm_wait=stripped`: an upper bound on harness-attributable dCost/dN and a
# lower bound on achievable N. It is NOT comparable with a live-LLM run.
#
# USAGE
#   SCREEN=1 scripts/run-streams/ladder.sh             # first run on a new cluster: screen, then ladder
#   NODE=<node> scripts/run-streams/ladder.sh          # default ladder (N = 1 2 4 6 8) on the
#                                                      # size-1 tasks the shipped screen passed
#   N_VALUES="1 2 4" scripts/run-streams/ladder.sh     # fewer points
#   TASKS_FILE=/tmp/mine.txt scripts/run-streams/ladder.sh
#   NODE=<node> scripts/run-streams/ladder.sh          # POOL follows: python-pool-<node>
#   RUN_PREFIX=w0x LOGDIR=/tmp/w0x scripts/run-streams/ladder.sh
#   RUN_PREFIX=w0x .venv/bin/python scripts/run-streams/summarize.py   # re-print the table later
#
# Env: NODE POOL N_VALUES TIMEOUT STREAM_MULTIPLE FIXTURE LOGDIR RUN_PREFIX
#      TASKS_FILE SCREEN STAGGER PREFETCH NODE_WINDOW NODES REPLAY_ARGS
# FIXTURE is required: a replay fixture you recorded. None ships with the repo.
# REPLAY_ARGS="--allow-unverified-fixture" replays one recorded before 2.0.1 (its runs
# are stored invalid: nothing can say whether they diverged).
#
# Writes logs and a summary table to $LOGDIR (printed at the end). Reads
# nothing from, and writes nothing to, harness/results/.
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1  # repo root: this script is 2 levels deep

NODE="${NODE:?set NODE to the sandbox node (kubectl get nodes)}"
POOL="${POOL:-python-pool-${NODE}}"
N_VALUES="${N_VALUES:-1 2 4 6 8}"
TIMEOUT="${TIMEOUT:-900}"
# 1.0, NOT the CLI default of 2.0. streams/orchestrator.py computes
#   repeats = max(1, ceil(stream_multiple * slots / len(tasks)))
# so the CLI default silently REPEATS the whole task list once N rises past
# len(tasks)/2 -- measured on an 11-task set: 11 task-runs at N=1,2,4 and 22 at
# N=6,8. That makes the workload a step function of N, so a ladder built on the
# default compares an 11-task point against a 22-task point and calls the ratio
# a speedup. With 1.0, and because this script skips any N > len(tasks),
# repeats is 1 at every point by construction.
STREAM_MULTIPLE="${STREAM_MULTIPLE:-1.0}"
# Seconds between worker starts. The CLI default is 0.0 -- all N workers launch
# simultaneously, which is the worst case for a per-NODE container-start queue,
# and image_ready was measured growing 3.66x under exactly that burst. Exposed
# here so it can be swept without editing the command.
STAGGER="${STAGGER:-0.0}"
# Prefetch: provision the next task's pod while the current task still runs, so
# image_ready leaves the critical path instead of merely shrinking. Default off,
# so an unset variable reproduces today's behaviour exactly.
PREFETCH="${PREFETCH:-0}"
export AGENTSYSPERF_STREAM_PREFETCH="$PREFETCH"
# Node window: let the PARENT own l1_system + power for the whole window, instead of
# N workers fighting over a node lease that only one can hold. Writes one extra
# `runs` row per point (`<base>__nodewindow`), which is why it is opt-in.
NODE_WINDOW="${NODE_WINDOW:-0}"
export AGENTSYSPERF_STREAM_NODE_WINDOW="$NODE_WINDOW"
# Spread: place pods round-robin over these nodes instead of pinning to $NODE.
# image_ready is a PER-NODE term — the same N=8 burst cost 13.4 s on one node and
# 8.1 s over two — so this is the largest measured lever on the dominant cost, and
# unlike --launch-stagger it costs no serial ramp. Empty = pinned, exactly as before.
# Placement decides which silicon a number describes: a spread run must not be
# compared with a pinned one. environment_provisions.node records it per pod.
NODES="${NODES:-}"
export AGENTSYSPERF_STREAM_NODES="$NODES"
FIXTURE="${FIXTURE:?set FIXTURE to a replay fixture you recorded (agentsysperf run ... --record); the repository ships only the fixtures/ placeholder, whose every lookup misses}"
STAMP="$(date +%m%d_%H%M)"
LOGDIR="${LOGDIR:-/tmp/w0_ladder_${STAMP}}"
RUN_PREFIX="${RUN_PREFIX:-w0_${STAMP}}"
mkdir -p "$LOGDIR"

die () { echo "GATE FAIL: $*" >&2; exit 1; }

# --- gate 1: no leaked PMU collector ----------------------------------------
LEAKED="$(pgrep -cx perf)"
[ "$LEAKED" -eq 0 ] || die "$LEAKED process(es) with comm==perf are running; kill them and re-run"

# --- gate 2/3: pool + router, from the cluster, never from a literal ---------
kubectl get sandboxwarmpool "$POOL" -n agent-sandbox-system >/dev/null 2>&1 \
  || die "warm pool $POOL not found"
READY="$(kubectl get sandboxwarmpool "$POOL" -n agent-sandbox-system \
  -o jsonpath='{.status.readyReplicas}' 2>/dev/null)"
[ -n "${READY:-}" ] && [ "$READY" -gt 0 ] || die "warm pool $POOL has no ready replicas"

export AGENTSYSPERF_STREAM_POOL="$POOL"
export AGENTSYSPERF_STREAM_NODE="$NODE"
# The 2.0 spelling; a stale pre-2.0 AGENTSYSPERF_STREAM_BACKEND would conflict with it.
unset AGENTSYSPERF_STREAM_BACKEND
export AGENTSYSPERF_ENGINE=k8s-sandbox
# image, not pool: pool pods are uid 1000 on a read-only / and cannot score TB2,
# so a pool-mode ladder would compare 0 == 0.
export AGENTSYSPERF_STREAM_PROVISION=image
SANDBOX_ROUTER_URL="http://$(kubectl get svc sandbox-router-svc -n agent-sandbox-system \
  -o jsonpath='{.spec.clusterIP}'):8080"
SANDBOX_ROUTER_TOKEN="$(kubectl get secret "${AGENTSYSPERF_ROUTER_TOKEN_SECRET:-sandbox-router-auth}" -n agent-sandbox-system \
  -o jsonpath="{.data.${AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY:-ROUTER_AUTH_TOKEN}}" | base64 -d)"
export SANDBOX_ROUTER_URL SANDBOX_ROUTER_TOKEN
[ -n "$SANDBOX_ROUTER_TOKEN" ] || die "router token is empty"

# Exactly "true": botocore ignores 1/yes, and off EC2 every boto3 call otherwise
# probes 169.254.169.254 and times out at ~2.01 s, charged to the act phase.
export AWS_EC2_METADATA_DISABLED=true
# litellm's packaged model-cost map: no fetch from GitHub as each process starts.
export LITELLM_LOCAL_MODEL_COST_MAP=True
# Both are node-scoped and PMU-exclusive; at N>1 a node-wide counter cannot be
# attributed to one of N tasks. They still *register* (these vars act at
# collection time), so expect the PMU-election warning in the logs.
export AGENTSYSPERF_DISABLE_PERFSPECT=1
export AGENTSYSPERF_DISABLE_EMON=1

# --- gate 3b: no leaked image-mode Sandboxes from a previous run -------------
# A leaked `asp-*` Sandbox holds pod resources on the node under measurement, so
# it silently changes the substrate later points are measured on. Two were found
# 5+ hours old on worker1 after a ladder, both from tasks that FAILED, while
# cleanup() reported verified_zero=True. Warn rather than refuse: they may belong
# to another user's run, and deciding that is not this script's call.
LEAKS="$(kubectl get sandboxes -n "${NAMESPACE:-agent-sandbox-system}" --no-headers 2>/dev/null \
  | grep -c '^asp-' || true)"
if [ "${LEAKS:-0}" -gt 0 ]; then
  echo "WARNING: ${LEAKS} image-mode Sandbox(es) already exist before this ladder:"
  kubectl get sandboxes -n "${NAMESPACE:-agent-sandbox-system}" --no-headers 2>/dev/null \
    | grep '^asp-' | awk '{print "    "$1"  (age "$2")"}'
  echo "  They hold pod resources on the node under measurement. Check whether they are"
  echo "  yours (match creationTimestamp against runs.start_time) and delete if so."
fi

# --- gate 4/5: the task set -------------------------------------------------
TASKS_FILE="${TASKS_FILE:-$LOGDIR/tasks_ok.txt}"
if [ ! -s "$TASKS_FILE" ]; then
  echo "== building a single-size, screened task set =="
  .venv/bin/python - > "$LOGDIR/tasks_size1.txt" <<'PY'
import pathlib
from agentsysperf.run_driver import RunConfig
from agentsysperf.streams.orchestrator import _selected_tasks, _short_name
names = [n.strip() for n in pathlib.Path(
    'src/agentsysperf/data/clean_tasks_23.txt').read_text().strip().split(',') if n.strip()]
for t in _selected_tasks(RunConfig(benchmark="terminal-bench"), names):
    if int(getattr(t, 'cpus', 1)) == 1:      # one size class, so N=1 is admissible
        print(_short_name(t.task_id))
PY
  [ -s "$LOGDIR/tasks_size1.txt" ] || die "could not resolve the size-1 task set"
  if [ "${SCREEN:-0}" = "1" ]; then
    # shellcheck disable=SC2046  # one argument per task name, split on purpose
    bash scripts/screen_task_images.sh "$NODE" $(tr '\n' ' ' < "$LOGDIR/tasks_size1.txt") \
      > "$LOGDIR/screen.txt" 2>&1
    awk '$2=="OK"{print $1}' "$LOGDIR/screen.txt" > "$TASKS_FILE"
    echo "screened: $(awk '{print $2}' "$LOGDIR/screen.txt" | sort | uniq -c | tr '\n' ' ')"
  else
    # run-streams applies the shipped screen to a named task set and refuses one it
    # failed (exit 2), so keep only the tasks that screen passed.
    .venv/bin/python - "$LOGDIR/tasks_size1.txt" > "$TASKS_FILE" <<'PY'
import pathlib, sys
from agentsysperf.image_screen import load_screen
screen = load_screen().results
for name in pathlib.Path(sys.argv[1]).read_text().split():
    if screen.get(name) == "OK":
        print(name)
    else:
        print(f"   left out {name}: {screen.get(name, 'not in the screen')}", file=sys.stderr)
PY
    echo "NOTE: SCREEN=1 not set; using the $(wc -l < "$TASKS_FILE") of" \
         "$(wc -l < "$LOGDIR/tasks_size1.txt") size-1 tasks that the shipped screen" \
         "(src/agentsysperf/data/tb2_screen.json) passed. SCREEN=1 screens the images" \
         "on this cluster instead."
  fi
fi
TASKS="$(paste -sd, "$TASKS_FILE")"
NTASKS="$(wc -l < "$TASKS_FILE")"
[ "$NTASKS" -gt 0 ] || die "task set is empty"

echo "== run-streams ladder =="
echo "  node=$NODE pool=$POOL ready=$READY router=$SANDBOX_ROUTER_URL"
echo "  tasks=$NTASKS from $TASKS_FILE"
echo "  N values: $N_VALUES   per-task timeout: ${TIMEOUT}s"
echo "  logs: $LOGDIR"

# Out-of-band node sampler. The parent process owns no RunContext, so this is
# the only node-level reading available at zero code -- and master1 is the
# driver host AND the control plane AND hosts every router replica, so this
# series is node_cpu(master1, MIXED) and must never be published as driver cost.
( while sleep 2; do
    printf '%s %s %s\n' "$(date +%s)" "$(head -1 /proc/stat | tr -s ' ' ',')" \
      "$(awk '/MemTotal|MemAvailable/{printf "%s=%s,", $1, $2}' /proc/meminfo)"
  done > "$LOGDIR/node_cpu_mem.txt" ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# Proxy-port reuse, in the form it actually bites: _check_proxy_ports() test-binds every port in
# [4001, 4001+N) and fails closed on EADDRINUSE. Consecutive ladder points
# therefore collide -- the previous point's replay proxy is still releasing 4001
# when the next point is admitted, and the run is REFUSED outright
# ("run-streams failed: proxy port 4001 is unavailable"). Measured: N=1 succeeded
# and N=2,4,6,8 all died this way, back to back, in under a second each. The CLI
# exposes no way to offset the base port, so the ladder waits for the range
# instead of sleeping a guessed interval -- and gives up rather than running a
# point whose admission we cannot vouch for.
wait_for_ports () {
  local base=$1 count=$2 deadline=$(( $(date +%s) + 120 ))
  while : ; do
    if .venv/bin/python - "$base" "$count" <<'PY'
import socket, sys
base, count = int(sys.argv[1]), int(sys.argv[2])
for p in range(base, base + count):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", p))
    except OSError:
        sys.exit(1)
    finally:
        s.close()
sys.exit(0)
PY
    then return 0; fi
    [ "$(date +%s)" -lt "$deadline" ] || return 1
    sleep 3
  done
}

for N in $N_VALUES; do
  # Task runs this point will dispatch, as orchestrator.py computes them:
  # ceil(STREAM_MULTIPLE * N / NTASKS) whole repeats of the set. Fewer runs than
  # slots leaves slots that never get work, which measures admission, not a curve.
  # At the default 1.0 this is exactly the old `N > NTASKS` skip.
  RUNS="$(awk -v m="$STREAM_MULTIPLE" -v n="$N" -v t="$NTASKS" \
    'BEGIN{r=m*n/t; c=int(r); if (c<r) c++; if (c<1) c=1; print c*t}')"
  if [ "$RUNS" -lt "$N" ]; then
    echo "-- skip N=$N: $RUNS task runs for $N slots ($NTASKS tasks x STREAM_MULTIPLE=$STREAM_MULTIPLE), which measures admission, not a curve"
    continue
  fi
  if ! wait_for_ports 4001 "$N"; then
    echo "-- ABORT N=$N: proxy ports 4001-$((4001+N-1)) still occupied after 120 s"
    continue
  fi
  echo "-- N=$N ..."
  START=$(date +%s)
  timeout $((TIMEOUT * NTASKS + 600)) .venv/bin/agentsysperf run-streams \
    --slots "$N" \
    --tasks "$TASKS" \
    --replay "$FIXTURE" ${REPLAY_ARGS:-} \
    --stream-multiple "$STREAM_MULTIPLE" \
    --launch-stagger "$STAGGER" \
    --timeout "$TIMEOUT" \
    --run-id "${RUN_PREFIX}_n${N}" \
    -v > "$LOGDIR/n${N}.log" 2>&1
  RC=$?                                   # captured directly, never through a pipe
  echo "   N=$N rc=$RC wall=$(( $(date +%s) - START ))s"
  # Exit 2 is a refusal before any task (the engine, or the image screen), and every
  # later rung would get the same one.
  if [ "$RC" -eq 2 ]; then
    echo "-- STOP: run-streams refused this ladder at N=$N; see $LOGDIR/n${N}.log"
    break
  fi
  # A fixture miss is the one failure that yields a fast, smooth, FALSE curve.
  # strict_miss is on by default so it fails with a 400, but grep anyway: the
  # no-agent oracle control cannot catch this, since it never exercises the LLM
  # path. The proxy's line reads "fixture miss: trial=...", so match that marker
  # (as backend_ladder.sh does), not the old "MISS trial=".
  MISS="$(grep -ac 'fixture miss' "$LOGDIR/n${N}.log")"
  [ "$MISS" -eq 0 ] || echo "   !! $MISS fixture misses -- DISCARD this point"
done

kill $SAMPLER 2>/dev/null; trap - EXIT

echo
echo "== summary (from the store, not from the logs) =="
RUN_PREFIX="$RUN_PREFIX" .venv/bin/python scripts/run-streams/summarize.py | tee "$LOGDIR/summary.txt"
echo
echo "logs + summary: $LOGDIR"
