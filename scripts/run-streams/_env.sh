#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Shared environment for every run-streams experiment. `source` it; do not run it.
#
# Everything cluster-specific is DISCOVERED, never a literal: the router ClusterIP
# moves when the stack is redeployed and the in-code default is already stale.
#
#   source scripts/run-streams/_env.sh
#
# Set before sourcing: NODE (the sandbox node, as `kubectl get nodes` prints it).
# Overridable: POOL (defaults to python-pool-<NODE>).
set -u

: "${NODE:?set NODE to the sandbox node before sourcing _env.sh}"
POOL="${POOL:-python-pool-${NODE}}"

# The engine, the 2.0 way. The pre-2.0 AGENTSYSPERF_STREAM_BACKEND still works, but one
# left in the caller's environment naming another engine would conflict: drop it.
unset AGENTSYSPERF_STREAM_BACKEND
export AGENTSYSPERF_ENGINE=k8s-sandbox
# image, not pool: pool pods are uid 1000 on a read-only / and cannot score TB2,
# so a pool-mode run would compare 0 == 0.
export AGENTSYSPERF_STREAM_PROVISION=image
export AGENTSYSPERF_STREAM_POOL="$POOL"
export AGENTSYSPERF_STREAM_NODE="$NODE"

SANDBOX_ROUTER_URL="http://$(kubectl get svc sandbox-router-svc -n agent-sandbox-system \
  -o jsonpath='{.spec.clusterIP}'):8080"
SANDBOX_ROUTER_TOKEN="$(kubectl get secret "${AGENTSYSPERF_ROUTER_TOKEN_SECRET:-sandbox-router-auth}" -n agent-sandbox-system \
  -o jsonpath="{.data.${AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY:-ROUTER_AUTH_TOKEN}}" | base64 -d)"
export SANDBOX_ROUTER_URL SANDBOX_ROUTER_TOKEN

# Exactly "true": botocore ignores 1/yes, and off EC2 every boto3 call otherwise
# probes 169.254.169.254 and times out at ~2.01 s per LLM call — charged to `act`,
# which once inverted PhaseProfiler's verdict.
export AWS_EC2_METADATA_DISABLED=true
# litellm's packaged model-cost map: no fetch from GitHub as each process starts.
export LITELLM_LOCAL_MODEL_COST_MAP=True

# Node-scoped and PMU-exclusive; at N>1 a node-wide counter cannot be attributed to
# one of N tasks. These act at COLLECTION time, so the probes still register and you
# will still see the PMU-election warning.
export AGENTSYSPERF_DISABLE_PERFSPECT=1
export AGENTSYSPERF_DISABLE_EMON=1

echo "env: node=$NODE pool=$POOL router=$SANDBOX_ROUTER_URL token=${#SANDBOX_ROUTER_TOKEN}B"
