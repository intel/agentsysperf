#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Single-node vs multinode Kubernetes ladders, interleaved BY RUNG so time cannot
# masquerade as a scaling effect.
#
#   TOTAL_N="2 16 32 64 128" NODE_A=master1 NODE_B=master2 TAG=r2 \
#     scripts/run-streams/multinode_interleaved.sh
#
# For each total N, back to back:
#   1. baseline  -- N pods pinned to NODE_A, one driver   (prefix mn1<TAG>_k8s_<NODE_A>)
#   2. spread    -- N pods round-robin over both nodes    (prefix mn2A<TAG>_k8s_spread)
#   3. lockstep  -- one driver per node, N/2 pods each    (prefixes mn2B<TAG>_k8s_<node>)
# Run sequentially, ladders measured at different times were exposed to a corporate
# proxy that degraded mid-run (2026-10-01 ~18:15-18:45: pip in pods stopped finishing
# within 180 s), and the failures read as a property of the later variant. A proxy
# probe (three timed fetches through $https_proxy from this host) is logged before
# each rung, so a slow rung can be told apart from a slow proxy.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
TOTAL_N="${TOTAL_N:-2 16 32 64 128}"
NODE_A="${NODE_A:?set NODE_A to the first driver node (kubectl get nodes)}"
NODE_B="${NODE_B:?set NODE_B to the second driver node}"
TAG="${TAG:?set TAG, which keeps each repetition in its own run-id prefixes}"
LOG="${LOG:-${TMPDIR:-/tmp}/agentsysperf_ladder/mn_interleaved_${TAG}}"
mkdir -p "$LOG"

probe () {
  for _ in 1 2 3; do
    # shellcheck disable=SC2154  # https_proxy comes from the caller's environment
    curl -s -o /dev/null -m 30 -x "$https_proxy" -w '%{time_total} ' https://pypi.org/simple/fastapi/
  done
}

for N in $TOTAL_N; do
  P="$(probe)"
  echo "== total N=$N $(date +%T)  proxy_probe_s=[$P]"
  BACKEND=k8s NODE="$NODE_A" NODES='' N_VALUES="$N" RUN_PREFIX="mn1${TAG}_k8s_${NODE_A}" \
    LOGDIR="$LOG/baseline" scripts/run-streams/backend_ladder.sh > "$LOG/baseline_n$N.out" 2>&1
  echo "   baseline $(grep -h 'rc=' "$LOG/baseline_n$N.out")"
  BACKEND=k8s NODE="$NODE_A" NODES="$NODE_A,$NODE_B" N_VALUES="$N" RUN_PREFIX="mn2A${TAG}_k8s_spread" \
    LOGDIR="$LOG/spread" scripts/run-streams/backend_ladder.sh > "$LOG/spread_n$N.out" 2>&1
  echo "   spread   $(grep -h 'rc=' "$LOG/spread_n$N.out")"
  LOCKSTEP_NODES="$NODE_A $NODE_B" PER_NODE_N="$(( N / 2 ))" RUN_PREFIX="mn2B${TAG}_k8s" \
    LOGROOT="$LOG/lockstep" scripts/run-streams/multinode_lockstep.sh > "$LOG/lockstep_n$N.out" 2>&1
  echo "   lockstep $(grep -h 'rc=' "$LOG/lockstep_n$N.out" | tr '\n' ' ')"
done
echo "== done $(date +%T)"
