#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

#
# Screen TB2 task images for the two conditions that silently cost a full
# per-task timeout: a missing python3, and a python3 that cannot pip install.
#
#   scripts/screen_task_images.sh <node> fix-git regex-log ...
#
# Prints one line per task:
#   "<task> OK" | "<task> NOPY" | "<task> NOPIP" | "<task> FAIL(<phase>)".
# Only OK is runnable. NOPY and NOPIP both cost a full timeout, for different
# reasons at different points in the bootstrap.
#
# WHY THIS EXISTS
# Image-mode provisioning bootstraps the sandbox runtime with `exec python3`.
# On an image without python3 the runtime container exits 127 in under a
# second -- but the sandbox controller never reports the Sandbox ready, and
# `agentsysperf run` sits in "Watching for Sandbox ... to become ready" until
# its --timeout expires. Observed on regex-log: a 29.7 MB image, already
# cached on the node, consumed the whole 150 s cap. Raising the timeout makes
# this *worse*, not better, which is why screening beats waiting.
#
# WHY PIP IS CHECKED TOO (added 2026-09-25)
# `python3` on PATH is necessary but NOT sufficient: the bootstrap then pip
# installs the runtime server's dependencies, so an image with python3 and no
# `pip` module fails one step later and produces the SAME 300 s
# "did not become ready" timeout. Measured on an early ladder point: 4 of 16
# images that this script had already passed as OK each burned 300 s, and the
# correlation with `python3 -m pip --version` was 7 for 7 --
#   extract-elf (3.12.3), path-tracing (3.12.3), prove-plus-comm (3.12.3) and
#   winning-avg-corewars (3.13.5) all lack pip and all timed out;
#   fix-git, distribution-search, vulnerable-secret and headless-terminal
#   (all 3.13.7) have pip and all ran.
# Those 4 failures consumed 1197 s of a 937 s wall clock across 4 slots --
# i.e. the dominant term in that ladder point was a screening gap, not
# concurrency.
#
# Side benefit: each probe pod pulls the image onto the node, so a subsequent
# benchmark run provisions from a warm cache instead of paying a cold pull
# inside a measured window.
#
# Images are assumed to follow the TB2 convention alexgshaw/<task>:20251031.
# A task whose image does not exist reports FAIL(Pending) rather than hanging.
#
# Environment:
#   SCREEN_NAMESPACE  where the probe pods run (default: default)
#   SCREEN_TIMEOUT    seconds to wait for each probe pod (default: 900)
# Each invocation names its pods imgscreen-<task>-<8 hex>, so concurrent screens
# of the same task cannot delete each other's probe; each deletes only its own.
# An interrupted screen's pods carry its suffix as a label:
#   kubectl delete pod,networkpolicy -n <namespace> -l asp-imgscreen-run=<8 hex>
#
# The probe runs the task image's own python3, which is third-party code, and needs no
# network: each run first applies a NetworkPolicy denying its probes all traffic, and
# screens nothing if it cannot. The probes also get no API token, no Service addresses,
# no privilege escalation and the runtime's default seccomp profile.
set -uo pipefail

NODE="${1:?usage: screen_task_images.sh <node> <task> [task...]}"
shift
TIMEOUT="${SCREEN_TIMEOUT:-900}"
NS="${SCREEN_NAMESPACE:-default}"
RUN="$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"

kubectl apply -n "$NS" -f - >/dev/null <<YAML || { echo "cannot apply the probes' deny-all NetworkPolicy in $NS; screening nothing" >&2; exit 1; }
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: imgscreen-deny-$RUN
  labels: {app: asp-imgscreen, asp-imgscreen-run: "$RUN"}
spec:
  podSelector: {matchLabels: {asp-imgscreen-run: "$RUN"}}
  policyTypes: [Ingress, Egress]
YAML
trap 'kubectl delete networkpolicy "imgscreen-deny-$RUN" -n "$NS" --ignore-not-found >/dev/null 2>&1' EXIT

screen_one() {
  local task="$1" image="alexgshaw/$1:20251031"
  local pod
  pod="imgscreen-$(printf '%s' "$task" | tr -c 'a-z0-9-' '-' | cut -c1-40)-$RUN"
  kubectl apply -n "$NS" -f - >/dev/null 2>&1 <<YAML
apiVersion: v1
kind: Pod
metadata:
  name: $pod
  labels: {app: asp-imgscreen, asp-imgscreen-run: "$RUN"}
spec:
  nodeName: $NODE
  restartPolicy: Never
  activeDeadlineSeconds: $TIMEOUT
  automountServiceAccountToken: false
  enableServiceLinks: false
  securityContext: {seccompProfile: {type: RuntimeDefault}}
  containers:
  - name: probe
    image: $image
    command: ["sh","-c","command -v python3 >/dev/null 2>&1 || { echo ASP_NOPY; exit 0; }; python3 -m pip --version >/dev/null 2>&1 && echo ASP_OK || echo ASP_NOPIP"]
    resources: {requests: {cpu: 100m, memory: 64Mi}}
    securityContext: {allowPrivilegeEscalation: false}
YAML
  kubectl wait --for=jsonpath='{.status.phase}'=Succeeded pod/"$pod" -n "$NS" \
    --timeout="${TIMEOUT}s" >/dev/null 2>&1
  local out
  out="$(kubectl logs "$pod" -n "$NS" 2>/dev/null | tr -d '\r' | tail -1)"
  case "$out" in
    ASP_OK)    echo "$task OK" ;;
    ASP_NOPY)  echo "$task NOPY" ;;
    ASP_NOPIP) echo "$task NOPIP" ;;
    *) echo "$task FAIL($(kubectl get pod "$pod" -n "$NS" \
              -o jsonpath='{.status.phase}' 2>/dev/null || echo gone))" ;;
  esac
  kubectl delete pod "$pod" -n "$NS" --ignore-not-found --wait=false >/dev/null 2>&1
}

for t in "$@"; do screen_one "$t" & done
wait
