#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Docker-vs-Kubernetes run-streams ladder on ONE node, same task set, same fixture.
#
#   BACKEND=docker FIXTURE=my_fixture.jsonl scripts/run-streams/backend_ladder.sh
#   BACKEND=k8s    FIXTURE=my_fixture.jsonl scripts/run-streams/backend_ladder.sh
#   BACKEND=k8s N_VALUES="1 8" RUN_PREFIX=try1 scripts/run-streams/backend_ladder.sh
#   RUN_PREFIX=rs_docker_m1 .venv/bin/python scripts/run-streams/summarize.py
#
# docker = task containers via scripts/nerdctl_shim (containerd ns `agentsysperf`,
#          no kubelet, no API server) on THIS host.
# k8s    = image-mode Sandbox pods pinned to $NODE with spec.nodeName.
# Both get the driver's proxy env (AGENTSYSPERF_SANDBOX_PROXY_ENV=1), or the
# verifier's apt-get/uvx time out and `commit` measures network timeouts, and
# both get a 1-CPU limit per task (see AGENTSYSPERF_DOCKER_CPU_LIMIT below).
#
# STREAM_MULTIPLE=3.0 reproduces the reference ladder on 10 tasks:
#   N:    1  8 16  32  64  96 128 192
#   runs: 10 30 50 100 200 290 390 580
#
# Env: BACKEND NODE NODES POOL N_VALUES STREAM_MULTIPLE TIMEOUT TASKS FIXTURE RUN_PREFIX LOGDIR
#      REPLAY_ARGS (more replay options, e.g. --allow-unverified-fixture)
# FIXTURE is required: a replay fixture you recorded. None ships with the repo.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

BACKEND="${BACKEND:?set BACKEND=docker or BACKEND=k8s}"
NODE="${NODE:?set NODE to the node the ladder runs on (kubectl get nodes)}"
POOL="${POOL:-python-pool}"
N_VALUES="${N_VALUES:-1 8 16 32 64 96 128 192}"
STREAM_MULTIPLE="${STREAM_MULTIPLE:-3.0}"
TIMEOUT="${TIMEOUT:-900}"
TASKS="${TASKS:-cancel-async-tasks,circuit-fibsqrt,custom-memory-heap-crash,distribution-search,fix-git,gcode-to-text,headless-terminal,regex-chess,video-processing,vulnerable-secret}"
FIXTURE="${FIXTURE:?set FIXTURE to a replay fixture you recorded (agentsysperf run ... --record); the repository ships only the fixtures/ placeholder, whose every lookup misses}"
RUN_PREFIX="${RUN_PREFIX:-rs_${BACKEND}_${NODE}}"
LOGDIR="${LOGDIR:-${TMPDIR:-/tmp}/agentsysperf_ladder/${RUN_PREFIX}}"
mkdir -p "$LOGDIR"
NTASKS="$(tr ',' '\n' <<<"$TASKS" | grep -c .)"

die () { echo "GATE FAIL: $*" >&2; exit 1; }

export AWS_EC2_METADATA_DISABLED=true LITELLM_LOCAL_MODEL_COST_MAP=True
export AGENTSYSPERF_DISABLE_PERFSPECT=1 AGENTSYSPERF_DISABLE_EMON=1
export AGENTSYSPERF_SANDBOX_PROXY_ENV=1
# Docker containers get the task's declared cpus as a hard CFS limit, the same
# `limits.cpu` image-mode pods get -- without it Docker runs unlimited.
export AGENTSYSPERF_DOCKER_CPU_LIMIT=1
# One shared bridge instead of a network per task: nerdctl's per-project network
# create races under churn (4/100 tasks failed at N=32), and pods get one shared
# network too.
export AGENTSYSPERF_DOCKER_SHARED_NETWORK=1
# Proxy passed into tasks as an IP: a new pod's first DNS query is lost and retried
# after 5 s, which made pod bootstrap bimodal (~4 s / ~9 s). See sandbox._resolve_proxy_host.
export AGENTSYSPERF_PROXY_AS_IP=1

# SKIP_PERF_GATE=1 is for a caller that runs several drivers at once and has checked
# for leaked collectors itself: the other drivers' own perf collectors are expected.
[ "${SKIP_PERF_GATE:-0}" = 1 ] || [ "$(pgrep -cx perf)" -eq 0 ] \
  || die "a leaked perf collector is running"

# The engine, the 2.0 way (AGENTSYSPERF_ENGINE). The pre-2.0 AGENTSYSPERF_STREAM_BACKEND
# still works, but one left in the caller's environment naming the other engine would
# conflict with the one set here: drop it.
unset AGENTSYSPERF_STREAM_BACKEND
case "$BACKEND" in
  docker)
    [ "$(hostname)" = "$NODE" ] || die "docker backend runs on this host ($(hostname)); set NODE=$(hostname)"
    export AGENTSYSPERF_ENGINE=docker
    export PATH="$PWD/scripts/nerdctl_shim:$PATH"
    ;;
  k8s)
    export AGENTSYSPERF_ENGINE=k8s-sandbox AGENTSYSPERF_STREAM_PROVISION=image
    export AGENTSYSPERF_STREAM_POOL="$POOL" AGENTSYSPERF_STREAM_NODE="$NODE"
    RIP="$(kubectl get svc sandbox-router-svc -n agent-sandbox-system -o jsonpath='{.spec.clusterIP}')"
    [ -n "$RIP" ] || die "sandbox-router-svc not found"
    export SANDBOX_ROUTER_URL="http://$RIP:8080"
    # Literal IP: urllib/httpx ignore the CIDR 10.0.0.0/8 already in no_proxy.
    export NO_PROXY="${NO_PROXY:-${no_proxy}},$RIP"
    export no_proxy="${no_proxy:-},$RIP"
    SANDBOX_ROUTER_TOKEN="$(kubectl get secret "${AGENTSYSPERF_ROUTER_TOKEN_SECRET:-sandbox-router-auth}" -n agent-sandbox-system \
      -o jsonpath="{.data.${AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY:-ROUTER_AUTH_TOKEN}}" | base64 -d)"
    export SANDBOX_ROUTER_TOKEN
    [ -n "$SANDBOX_ROUTER_TOKEN" ] || die "router token is empty"
    # NODES=a,b: spread pods round-robin over these nodes from this one driver.
    # Empty = pinned to $NODE, exactly as before.
    export AGENTSYSPERF_STREAM_NODES="${NODES:-}"
    PLACE="$(tr ',' ' ' <<<"${NODES:-$NODE}")"
    NPLACE="$(wc -w <<<"$PLACE")"
    ;;
  *) die "BACKEND must be docker or k8s" ;;
esac

# TRACE=1: send every LLM call to the toolkit's Langfuse. Off by default: the
# callback serializes each prompt in the driver, on the host being measured, so a
# traced point is not comparable with an untraced one. Keys are read live from
# the gateway deployment, never stored.
if [ "${TRACE:-0}" = 1 ]; then
  LF_IP="$(kubectl get svc genai-gateway-trace-web -n genai-gateway -o jsonpath='{.spec.clusterIP}')"
  [ -n "$LF_IP" ] || die "Langfuse service genai-gateway-trace-web not found"
  lf_env () { kubectl get deploy genai-gateway-deployment -n genai-gateway \
    -o jsonpath="{.spec.template.spec.containers[0].env[?(@.name==\"$1\")].value}"; }
  export AGENTSYSPERF_LANGFUSE=1 LANGFUSE_HOST="http://$LF_IP:3000"
  LANGFUSE_PUBLIC_KEY="$(lf_env LANGFUSE_PUBLIC_KEY)"; LANGFUSE_SECRET_KEY="$(lf_env LANGFUSE_SECRET_KEY)"
  export LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY
  [ -n "$LANGFUSE_SECRET_KEY" ] || die "could not read Langfuse keys"
  export NO_PROXY="${NO_PROXY:-${no_proxy}},$LF_IP"
  export no_proxy="${no_proxy:-},$LF_IP"
  curl -sf -m 10 -o /dev/null "$LANGFUSE_HOST/api/public/health" || die "Langfuse unhealthy at $LANGFUSE_HOST"
fi

echo "== $BACKEND ladder on ${NODES:-$NODE}: N=[$N_VALUES] x$STREAM_MULTIPLE, $NTASKS tasks, prefix=$RUN_PREFIX, logs=$LOGDIR"

for N in $N_VALUES; do
  if [ "$BACKEND" = k8s ]; then
    # Pods are pinned with spec.nodeName, so the scheduler never sees them and
    # kubelet rejects everything past maxPods as OutOfpods: those tasks error
    # instead of queueing. Refuse the point rather than publish it. With NODES set,
    # each node gets ceil(N / nodes) pods (round-robin by slot) and each is checked.
    SKIP=""
    for ND in $PLACE; do
      SHARE=$(( (N + NPLACE - 1) / NPLACE ))
      ND_MAX="$(kubectl get node "$ND" -o jsonpath='{.status.allocatable.pods}')"
      USED="$(kubectl get pods -A --field-selector "spec.nodeName=$ND,status.phase!=Succeeded,status.phase!=Failed" --no-headers | wc -l)"
      [ $(( USED + SHARE + 4 )) -le "$ND_MAX" ] || SKIP="$ND: $USED pods + $SHARE > maxPods=$ND_MAX"
    done
    if [ -n "$SKIP" ]; then
      echo "-- SKIP N=$N: $SKIP (raise kubelet maxPods)"
      continue
    fi
    LEAKS="$(kubectl get sandboxes -n agent-sandbox-system --no-headers 2>/dev/null | grep -c '^asp-' || true)"
    [ "${LEAKS:-0}" -eq 0 ] || echo "   WARNING: $LEAKS asp-* Sandbox(es) exist before N=$N"
  fi
  RUNS="$(awk -v m="$STREAM_MULTIPLE" -v n="$N" -v t="$NTASKS" \
    'BEGIN{r=m*n/t; c=int(r); if (c<r) c++; if (c<1) c=1; print c*t}')"
  echo "-- N=$N ($RUNS task runs) ..."
  START=$(date +%s)
  timeout $(( TIMEOUT * (RUNS / N + 2) + 900 )) .venv/bin/agentsysperf run-streams \
    --slots "$N" --tasks "$TASKS" --replay "$FIXTURE" ${REPLAY_ARGS:-} \
    --stream-multiple "$STREAM_MULTIPLE" --timeout "$TIMEOUT" \
    --run-id "${RUN_PREFIX}_n${N}" -v > "$LOGDIR/n${N}.log" 2>&1
  RC=$?
  echo "   N=$N rc=$RC wall=$(( $(date +%s) - START ))s  $(grep -a 'task runs complete' "$LOGDIR/n${N}.log")"
  MISS="$(grep -ac 'fixture miss' "$LOGDIR/n${N}.log")"
  [ "$MISS" -eq 0 ] || echo "   !! $MISS fixture misses -- DISCARD this point"
done

echo
RUN_PREFIX="$RUN_PREFIX" .venv/bin/python scripts/run-streams/summarize.py | tee "$LOGDIR/summary.txt"
