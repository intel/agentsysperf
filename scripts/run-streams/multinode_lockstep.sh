#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Two run-streams drivers, one per target node, stepped through the ladder together.
#
#   LOCKSTEP_NODES="master1 master2" PER_NODE_N="1 8 16 32 64" RUN_PREFIX=mn2B \
#     scripts/run-streams/multinode_lockstep.sh
#
# Each rung starts one backend_ladder.sh per node (BACKEND=k8s, pods pinned to that
# node, run-id prefix <RUN_PREFIX>_<node>), waits for ALL of them, then moves to the
# next rung -- so at every moment both nodes run the same per-node N, and the rung
# can be read as one point at total N = per-node N x nodes. Combine the per-node
# ladders with scripts/run-streams/aggregate_multinode.py.
#
# The drivers run on this host. They share its replay-proxy port range, and port
# allocation is test-bind-then-use, so drivers that admit at the same instant can
# pick the same ports: each later driver starts STAGGER_S after the previous one,
# by which time the earlier driver's proxies hold their ports.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
LOCKSTEP_NODES="${LOCKSTEP_NODES:?set LOCKSTEP_NODES, e.g. \"master1 master2\"}"
PER_NODE_N="${PER_NODE_N:?set PER_NODE_N, e.g. \"1 8 16 32 64\"}"
RUN_PREFIX="${RUN_PREFIX:?set RUN_PREFIX}"
STAGGER_S="${STAGGER_S:-20}"
LOGROOT="${LOGROOT:-${TMPDIR:-/tmp}/agentsysperf_ladder/${RUN_PREFIX}}"
mkdir -p "$LOGROOT"

# Not NODES: backend_ladder.sh reads NODES (comma list) as "spread over these", and
# inheriting it pinned every pod to the non-existent node "master1 master2".
[ "$(pgrep -cx perf)" -eq 0 ] || { echo "GATE FAIL: a leaked perf collector is running" >&2; exit 1; }
for N in $PER_NODE_N; do
  echo "== rung per-node N=$N on [$LOCKSTEP_NODES] $(date +%T)"
  pids=()
  first=1
  for ND in $LOCKSTEP_NODES; do
    [ $first -eq 1 ] || sleep "$STAGGER_S"
    first=0
    NODES='' SKIP_PERF_GATE=1 BACKEND=k8s NODE="$ND" N_VALUES="$N" RUN_PREFIX="${RUN_PREFIX}_${ND}" \
      LOGDIR="$LOGROOT/$ND" scripts/run-streams/backend_ladder.sh \
      > "$LOGROOT/${ND}_n${N}.out" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for ND in $LOCKSTEP_NODES; do grep -h "rc=" "$LOGROOT/${ND}_n${N}.out" | sed "s/^/   $ND/"; done
done
