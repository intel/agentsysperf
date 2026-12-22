#!/usr/bin/env bash
# shellcheck disable=SC2015  # every `A && ok || drift`: ok only prints, so drift runs exactly when A is false
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Make the cluster match a profile, or say where it does not. Idempotent.
#
#   deploy/cluster/apply.sh            profiles/<cluster>.yaml   apply, then verify
#   deploy/cluster/apply.sh --verify   profiles/<cluster>.yaml   verify only; exit 1 on drift
#
# The profile is required: there is no default cluster. Start from
# profiles/example.yaml (deploy/cluster/README.md §1). TOOLKIT must name the toolkit
# checkout whose pgvector chart this cluster was deployed from (the classic toolkit's
# core/helm-charts/pgvector, or charts/pgvector in the public agent-toolkit); it is read
# only when applying the store section.
#
# RUN IT AFTER ANY TOOLKIT DEPLOY. The toolkit's playbooks revert most of this, and a
# reverted topology does not fail: it measures a different machine (README.md §3).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
VERIFY_ONLY=0
if [[ "${1:-}" == "--verify" ]]; then VERIFY_ONLY=1; shift; fi
PROFILE="${1:?usage: apply.sh [--verify] profiles/<cluster>.yaml  (start from profiles/example.yaml)}"
# The toolkit checkout whose pgvector chart this cluster was deployed from. Required
# only when the store section is applied (below); a verify-only run never reads it.
TOOLKIT="${TOOLKIT:-}"
NS_SANDBOX=agent-sandbox-system
L=agentsysperf.intel.com
ROLES=(platform sandbox driver router)

eval "$(python3 -I "$HERE/profile.py" env "$PROFILE")"

DRIFT=0
say()   { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()    { printf '   ok     %s\n' "$*"; }
drift() { printf '   DRIFT  %s\n' "$*"; DRIFT=1; }
applying() { [[ $VERIFY_ONLY -eq 0 ]]; }
roles_of() { local v="ROLES_${1^^}"; v="${v//-/_}"; echo "${!v}"; }
# The pgvector chart in a toolkit checkout: core/helm-charts/pgvector in the classic
# toolkit (and the public 1.x), else charts/pgvector in the public agent-toolkit 2.x.
pgvector_chart() {
  local c
  for c in "$1/core/helm-charts/pgvector" "$1/charts/pgvector"; do
    if [[ -f "$c/Chart.yaml" ]]; then echo "$c"; return 0; fi
  done
  return 1
}

printf 'profile %s (%s, sha %s)%s\n' "$PROFILE" "$PROFILE_CLUSTER" "$PROFILE_SHA" \
  "$([[ $VERIFY_ONLY -eq 1 ]] && echo ' — verify only')"

# A contract of a version this script does not write (step 6) is refused before anything
# on the cluster is changed: the cluster it describes is not one this script knows how
# to shape. profile.py contract makes the call, as it does in step 6.
for ns in agent-sysperf "$NS_SANDBOX"; do
  ver=$(kubectl -n "$ns" get cm asp-cluster-env -o jsonpath='{.data.AGENTSYSPERF_CONTRACT_VERSION}' 2>/dev/null || true)
  python3 -I "$HERE/profile.py" contract "$PROFILE" "" "" "$ver" >/dev/null
done

# ── 1. role labels ───────────────────────────────────────────────────────────
# Everything else selects on these, so they come first. asp.intel.com/* was this
# directory's first scheme; it is removed. agentsysperf.io/role is a separate scheme
# this script does not own, and is left alone.
say "1. Role labels ($L/<role>=true)"
for node in $NODES; do
  want=" $(roles_of "$node") "
  if applying; then
    args=()
    for r in "${ROLES[@]}"; do
      if [[ "$want" == *" $r "* ]]; then args+=("$L/$r=true"); else args+=("$L/$r-"); fi
    done
    args+=(asp.intel.com/role- asp.intel.com/platform- asp.intel.com/sandbox-
           asp.intel.com/driver- asp.intel.com/router-)
    kubectl label node "$node" "${args[@]}" --overwrite >/dev/null 2>&1
  fi
  have=$(kubectl get node "$node" -o json | python3 -I -c '
import json, sys
lab = json.load(sys.stdin)["metadata"]["labels"]
roles = sorted(k.split("/", 1)[1] for k, v in lab.items()
               if k.startswith("agentsysperf.intel.com/") and v == "true")
if any(k.startswith("asp.intel.com/") for k in lab):
    roles.append("LEGACY")
print(" ".join(roles))')
  wantsorted=$(tr ' ' '\n' <<<"$want" | sed '/^$/d' | sort | xargs)
  if [[ "$have" == "$wantsorted" ]]; then ok "$node: $wantsorted"
  else drift "$node: has [$have], profile says [$wantsorted]"; fi
done

# ── 1b. maxPods on the sandbox nodes ─────────────────────────────────────────
# Host state, verified only: edit maxPods in /etc/kubernetes/kubelet-config.yaml on the
# node and `systemctl restart kubelet` (running pods survive). A node's allocatable pod
# count is what the kubelet admits against; past it, image-mode task pods are refused.
say "1b. maxPods on the sandbox nodes"
for node in $NODES; do
  v="MAX_PODS_${node^^}"; v="${v//-/_}"; want="${!v:-}"
  [[ -z "$want" ]] && continue
  have=$(kubectl get node "$node" -o jsonpath='{.status.allocatable.pods}')
  [[ "$have" == "$want" ]] && ok "$node: allocatable pods $have" \
    || drift "$node: allocatable pods $have, profile says $want (kubelet-config.yaml maxPods, then restart kubelet)"
done

# ── 2. router: placement and replicas ────────────────────────────────────────
# Neither is a toolkit variable: a toolkit re-run pins the router to the
# inference-eligibility label and re-applies the upstream manifest (2 replicas), so this
# re-asserts both.
say "2. Router: $ROUTER_REPLICAS replicas on [$ROUTER_NODES]"
# Which router this cluster runs, read off it: agent-sandbox v0.5.x's is Deployment
# sandbox-router-deployment (container router), v1.x's is sandbox-router (container
# sandbox-router). Steps 4 and 9 match its container. Missing or two of them: refused
# when applying, drift when verifying.
eval "$(python3 -I "$HERE/profile.py" router "$PROFILE")"
ROUTER_POD_RE="^${ROUTER_DEPLOY}-[a-z0-9]+-[a-z0-9]+\$"
if [[ -n "$ROUTER_PROBLEM" ]]; then
  if applying; then echo "   REFUSED: $ROUTER_PROBLEM" >&2; exit 1; fi
  drift "$ROUTER_PROBLEM"
else
  if applying; then
    # Built by a serializer: a hand-escaped version shipped one closing brace short.
    patch=$(python3 -I -c '
import json, sys
term = {"matchExpressions": [{"key": sys.argv[2], "operator": "In", "values": ["true"]}]}
print(json.dumps({"spec": {"replicas": int(sys.argv[1]), "template": {"spec": {"affinity": {
    "nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [term]}}}}}}}))
' "$ROUTER_REPLICAS" "$L/router")
    kubectl -n "$NS_SANDBOX" patch deploy "$ROUTER_DEPLOY" --type=merge -p "$patch" >/dev/null
    # The affinity is ...IgnoredDuringExecution: moving the router label to another node
    # leaves the spec unchanged, so no rollout happens and the replicas stay where they are.
    stray=$(kubectl -n "$NS_SANDBOX" get pods --no-headers -o custom-columns='N:.metadata.name,NODE:.spec.nodeName' \
            | awk -v re="$ROUTER_POD_RE" '$1 ~ re {print $2}' | grep -vxF -f <(tr ' ' '\n' <<<"$ROUTER_NODES") | sort -u | xargs || true)
    if [[ -n "$stray" ]]; then
      kubectl -n "$NS_SANDBOX" rollout restart deploy/"$ROUTER_DEPLOY" >/dev/null
    fi
    kubectl -n "$NS_SANDBOX" rollout status deploy/"$ROUTER_DEPLOY" --timeout=300s >/dev/null
  fi
  placed=$(kubectl -n "$NS_SANDBOX" get pods -o custom-columns='N:.metadata.name,NODE:.spec.nodeName,P:.status.phase' \
           --no-headers 2>/dev/null | awk -v re="$ROUTER_POD_RE" '$1 ~ re && $3=="Running" {print $2}')
  n=$(grep -c . <<<"$placed" || true)
  off=$(grep -vxF -f <(tr ' ' '\n' <<<"$ROUTER_NODES") <<<"$placed" | sort -u | xargs || true)
  [[ "$n" == "$ROUTER_REPLICAS" ]] && ok "deploy/$ROUTER_DEPLOY: $n running" || drift "deploy/$ROUTER_DEPLOY: $n running, profile says $ROUTER_REPLICAS"
  [[ -z "$off" ]] && ok "all on [$ROUTER_NODES]" || drift "replicas on non-router node(s): $off"
fi

# ── 3. warm pool, pinned ─────────────────────────────────────────────────────
say "3. Warm pool $POOL_NAME: $POOL_REPLICAS on $POOL_NODE"
if applying; then
  python3 -I "$HERE/profile.py" warm-pool "$PROFILE" | kubectl apply -f - >/dev/null
  # The toolkit's unpinned pool drifts onto measured nodes. Park it.
  kubectl -n "$NS_SANDBOX" patch sandboxwarmpool python-pool --type=merge \
    -p '{"spec":{"replicas":0}}' >/dev/null 2>&1 || true
  for _ in $(seq 1 30); do
    r=$(kubectl -n "$NS_SANDBOX" get sandboxwarmpool "$POOL_NAME" -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
    [[ "${r:-0}" -ge "$POOL_REPLICAS" ]] && break; sleep 5
  done
fi
r=$(kubectl -n "$NS_SANDBOX" get sandboxwarmpool "$POOL_NAME" -o jsonpath='{.status.readyReplicas}' 2>/dev/null)
[[ "${r:-0}" -ge "$POOL_REPLICAS" ]] && ok "${r:-0} ready" || drift "${r:-0} ready, profile says $POOL_REPLICAS"
u=$(kubectl -n "$NS_SANDBOX" get sandboxwarmpool python-pool -o jsonpath='{.spec.replicas}' 2>/dev/null || echo 0)
[[ "${u:-0}" == "0" ]] && ok "unpinned python-pool parked" || drift "unpinned python-pool wants $u replicas"

# ── 4. per-node CPU balloons ─────────────────────────────────────────────────
# Only where this profile owns the node.<name> policies. Where the toolkit owns NRI, its
# nri_cpu_balloons role writes the same names, sized for its model pods: writing these
# would take its balloons away, and its next run would put them back over these. There
# every pod without a balloon annotation, ours included, shares the toolkit's reserved
# pool, and a run records that as its CPU basis (toolkit_reserved_pool).
# AGENTSYSPERF_NRI_OWNER in the contract says whose they are; unset, a policy the toolkit
# wrote on a profile node is left alone until it says (README.md §3).
say "4. Per-node CPU balloons"
nri_key=$(kubectl -n "$NS_SANDBOX" get cm asp-cluster-env -o jsonpath='{.data.AGENTSYSPERF_NRI_OWNER}' 2>/dev/null || true)
owner_sh=$(python3 -I "$HERE/profile.py" nri-owner "$PROFILE" "$nri_key")   # a refused value stops here
eval "$owner_sh"
if [[ "$NRI_OWNER" == toolkit ]]; then
  ok "not written ($NRI_WHY): the toolkit's policies stay, and runs record CPU basis toolkit_reserved_pool"
elif [[ "$NRI_OWNER" == conflict ]]; then
  drift "not written: $NRI_WHY. Set AGENTSYSPERF_NRI_OWNER in asp-cluster-env ($NS_SANDBOX): toolkit to keep them (runs record CPU basis toolkit_reserved_pool), or agentsysperf to replace them with this profile's"
else
  rendered=$(python3 -I "$HERE/profile.py" balloons "$PROFILE" "$ROUTER_CONTAINER")
  if applying; then
    kubectl apply -f - <<<"$rendered" >/dev/null
    sleep 15   # the NRI agent re-balloons running containers asynchronously
  fi
  verdicts=$(python3 -I -c '
import json, subprocess, sys
for item in json.loads(sys.stdin.read())["items"]:
    name = item["metadata"]["name"]
    got = subprocess.run(["kubectl", "-n", "kube-system", "get", "balloonspolicy", name, "-o", "json"],
                         capture_output=True, text=True)
    if got.returncode:
        print(f"DRIFT {name}: absent"); continue
    live = json.loads(got.stdout)
    same = all(json.dumps(live["spec"].get(k), sort_keys=True) == json.dumps(item["spec"].get(k), sort_keys=True)
               for k in ("balloonTypes", "reservedResources"))
    status = (live.get("status", {}).get("nodes", {}).get(name.split(".", 1)[1], {}) or {}).get("status", "?")
    spec = "== profile" if same else "differs"
    print("ok" if same and status == "Success" else "DRIFT", f"{name}: spec {spec}, agent {status}")
  ' <<<"$rendered")
  while read -r verdict rest; do
    if [[ "$verdict" == ok ]]; then ok "$rest"; else drift "$rest"; fi
  done <<<"$verdicts"
fi

# ── 5. result store ──────────────────────────────────────────────────────────
# Through the toolkit's own chart, so the sizing is in the release, not patched onto
# the pod. --reset-then-reuse-values keeps the release's auth.*: a plain
# `helm upgrade --set ...` resets the passwords to the chart's empty defaults.
# The classic chart and the public agent-toolkit 2.x chart take postgresql.parameters;
# the public 1.x chart does not, so against it only the CPU and memory sizing applies and
# the check below reports the server as drifted. A toolkit re-deploy of pgvector resets
# all of this: the classic pgvector-controller.sh passes only auth.*, and the public
# pgvector role passes its own pgvector_resources and pgvector_parameters, so set those
# to this sizing before the toolkit installs (README.md §4). Changing the spec restarts
# the store and a run in flight would abort ("the store refused its measurements"), so
# refuse during one.
say "5. Result store: max_connections=$STORE_MAX_CONNECTIONS"
if applying; then
  active=$(kubectl -n "$NS_SANDBOX" get jobs -l app.kubernetes.io/name=agentsysperf-driver \
           -o jsonpath='{range .items[*]}{.status.active}{"\n"}{end}' 2>/dev/null | grep -c '^[1-9]' || true)
  if [[ "$active" -gt 0 ]]; then
    echo "   REFUSED: $active driver Job(s) active; resizing the store would abort them." >&2
    exit 1
  fi
  # A claim template is immutable. The chart omits storageClassName when empty and the
  # API server filled in the cluster default at install, so a render without it reads
  # as "remove it" and the upgrade is refused. Pin the live value.
  sc=$(kubectl -n pgvector get sts pgvector \
       -o jsonpath='{.spec.volumeClaimTemplates[0].spec.storageClassName}' 2>/dev/null)
  [[ -n "$TOOLKIT" ]] || { echo "   REFUSED: set TOOLKIT to the toolkit checkout (its pgvector chart is upgraded here)." >&2; exit 1; }
  chart=$(pgvector_chart "$TOOLKIT") || {
    echo "   REFUSED: no pgvector chart in TOOLKIT=$TOOLKIT (core/helm-charts/pgvector or charts/pgvector)." >&2; exit 1; }
  helm upgrade pgvector "$chart" -n pgvector \
    --reset-then-reuse-values \
    ${sc:+--set-string "persistence.storageClassName=$sc"} \
    --set-string "postgresql.parameters.max_connections=$STORE_MAX_CONNECTIONS" \
    --set-string "postgresql.parameters.shared_buffers=$STORE_SHARED_BUFFERS" \
    --set-string "resources.requests.cpu=$STORE_CPU_REQUEST" \
    --set-string "resources.limits.cpu=$STORE_CPU_LIMIT" \
    --set-string "resources.requests.memory=$STORE_MEM_REQUEST" \
    --set-string "resources.limits.memory=$STORE_MEM_LIMIT" \
    --atomic --wait --timeout 5m >/dev/null
fi
# The server's own command line, not the release: it is what postgres obeys.
cmdline=$(kubectl -n pgvector exec pgvector-0 -- sh -c 'tr "\0" " " < /proc/1/cmdline' 2>/dev/null || true)
[[ "$cmdline" == *"max_connections=$STORE_MAX_CONNECTIONS"* && "$cmdline" == *"shared_buffers=$STORE_SHARED_BUFFERS"* ]] \
  && ok "running: $cmdline" || drift "running: ${cmdline:-unreadable}"
lim=$(kubectl -n pgvector get pod pgvector-0 -o jsonpath='{.spec.containers[0].resources.limits.cpu}/{.spec.containers[0].resources.limits.memory}')
[[ "$lim" == "$STORE_CPU_LIMIT/$STORE_MEM_LIMIT" ]] && ok "limits $lim" || drift "limits $lim, profile says $STORE_CPU_LIMIT/$STORE_MEM_LIMIT"

# ── 6. contract: where the driver and the task pods go ───────────────────────
# The driver chart reads these at install, so a run needs no placement value: the
# driver Job lands on the driver node, its task pods on the sandbox node(s), and the
# admission gate reads the sandbox pool. Whatever wrote the ConfigMap may rewrite it
# later; this step re-asserts the profile's keys. It also states the contract version
# (AGENTSYSPERF_CONTRACT_VERSION=1) where none is, and refuses a contract of another
# major: its keys may not mean what this step writes.
say "6. Contract: driver -> $DRIVER_NODE, task pods -> [$SANDBOX_NODES], pool $POOL_NAME"
for ns in agent-sysperf "$NS_SANDBOX"; do
  sel=$(kubectl -n "$ns" get cm asp-cluster-env -o jsonpath='{.data.AGENTSYSPERF_NODE_SELECTOR}' 2>/dev/null)
  url=$(kubectl -n "$ns" get cm asp-cluster-env -o jsonpath='{.data.AGENTSYSPERF_DASHBOARD_URL}' 2>/dev/null)
  ver=$(kubectl -n "$ns" get cm asp-cluster-env -o jsonpath='{.data.AGENTSYSPERF_CONTRACT_VERSION}' 2>/dev/null)
  want=$(python3 -I "$HERE/profile.py" contract "$PROFILE" "$sel" "$url" "$ver")
  if applying; then
    kubectl -n "$ns" patch cm asp-cluster-env --type=merge \
      -p "$(python3 -I -c 'import json,sys; print(json.dumps({"data": json.loads(sys.argv[1])}))' "$want")" >/dev/null
  fi
  live=$(kubectl -n "$ns" get cm asp-cluster-env -o json)
  # Compared as values: the toolkit and this script serialise the same selector with
  # its keys in a different order, which a string comparison reads as drift. An absent
  # contract version is version 1, so verifying a contract from before it is no drift.
  bad=$(python3 -I -c '
import json, sys
want, data = json.loads(sys.argv[1]), json.loads(sys.argv[2])["data"]
data.setdefault("AGENTSYSPERF_CONTRACT_VERSION", "1")
def value(s):
    try: return json.loads(s)
    except (TypeError, ValueError): return s
print(", ".join(k for k, v in want.items() if value(data.get(k)) != value(v)))' "$want" "$live")
  [[ -z "$bad" ]] && ok "$ns: driver pin, sandbox nodes, sandbox pool, dashboard URL, contract version" || drift "$ns: differs in $bad"
done

# ── 7. dashboard: the platform node, at the host root ────────────────────────
# A redeploy of the dashboard chart can leave it at baseUrlPath=<release>, with only the
# images label as nodeSelector, so it can land on a sandbox node. This puts both back.
# --atomic: the Deployment stops the old pod before the new one is scheduled, so a
# selector no node matches took the URL down until the 5-minute wait expired.
say "7. Dashboard on [$PLATFORM_NODES], path '/${DASHBOARD_BASE_URL_PATH}'"
if applying; then
  helm upgrade agent-sysperf "$REPO/deploy/dashboard/chart" -n agent-sysperf \
    --reset-then-reuse-values \
    --set-string "baseUrlPath=$DASHBOARD_BASE_URL_PATH" \
    --set-string "nodeSelector.agentsysperf\.intel\.com/platform=true" \
    --set "nodeSelector.asp\.intel\.com/platform=null" \
    --set "nodeSelector.agentsysperf\.intel\.com/driver=null" \
    --atomic --wait --timeout 5m >/dev/null
fi
dnode=$(kubectl -n agent-sysperf get pods -l app.kubernetes.io/instance=agent-sysperf \
        -o jsonpath='{.items[0].spec.nodeName}' 2>/dev/null || true)
[[ " $PLATFORM_NODES " == *" $dnode "* ]] && ok "running on $dnode" || drift "running on ${dnode:-nothing}"
# Pinned, not merely placed: with only the images label it can land anywhere, and
# landing on the platform node by chance would pass the line above. Found by its release,
# not by name: the Deployment's name follows the release's fullnameOverride, if any.
dsel=$(kubectl -n agent-sysperf get deploy -l app.kubernetes.io/instance=agent-sysperf \
       -o jsonpath='{.items[0].spec.template.spec.nodeSelector}' 2>/dev/null)
[[ "$dsel" == *"\"$L/platform\":\"true\""* && "$dsel" != *"$L/driver"* ]] \
  && ok "pinned to $L/platform" || drift "selector $dsel"

# ── 8. role observers ────────────────────────────────────────────────────────
# One per node, reading every pod's cgroup read-only, so each rung records the driver,
# router, sandbox and store load (src/agentsysperf/streams/role_load.py). The image is the
# driver's from the contract: it is on every node and carries the observer's code.
say "8. Role observers on [$NODES]"
OBS_IMAGE=$(kubectl -n agent-sysperf get cm asp-cluster-env -o jsonpath='{.data.AGENTSYSPERF_DRIVER_IMAGE}')
if applying; then
  python3 -I "$HERE/profile.py" observer "$PROFILE" "$OBS_IMAGE" | kubectl apply -f - >/dev/null
  kubectl -n agent-sysperf rollout status ds/asp-role-observer --timeout=180s >/dev/null 2>&1 || true
fi
for node in $NODES; do
  st=$(kubectl -n agent-sysperf get pods -l app.kubernetes.io/name=asp-role-observer \
       --field-selector "spec.nodeName=$node" \
       -o jsonpath='{.items[0].status.containerStatuses[0].ready}/{.items[0].spec.containers[0].image}' 2>/dev/null)
  if [[ "$st" == "true/$OBS_IMAGE" ]]; then ok "$node: ready, $OBS_IMAGE"
  else drift "$node: ${st:-no observer} (want ready on $OBS_IMAGE)"; fi
done
# PMU counting per cgroup (agentsysperf/pmu) needs perf_event_paranoid <= 0 on the node;
# the observer reports it on /healthz. Required on sandbox nodes, informational elsewhere.
for node in $NODES; do
  ip=$(kubectl -n agent-sysperf get pods -l app.kubernetes.io/name=asp-role-observer \
       --field-selector "spec.nodeName=$node" -o jsonpath='{.items[0].status.podIP}' 2>/dev/null)
  pmu=$(curl -s --max-time 3 --noproxy '*' "http://$ip:9105/healthz" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("pmu"))' 2>/dev/null)
  if [[ "$pmu" == "True" ]]; then ok "$node: PMU counting available to the observer"
  elif [[ " $(roles_of "$node") " == *" sandbox "* ]]; then drift "$node: observer cannot count PMU events (perf_event_paranoid > 0?)"
  else ok "$node: PMU counting not available (perf_event_paranoid > 0); not a sandbox node"; fi
done

# ── 9. measured masks and governors — the only proof that matters ────────────
# One probe pod per (node, role container), named like the real container so NRI puts
# it in the same balloon. /sys is mounted read-only in every container, so the same
# probe reads the node's governor: no ssh. A role whose container matches no balloon
# silently lands in `reserved` and shows a small mask; that is the failure this catches.
say "9. Measured cpusets, governors and clocks"
probe() {   # node container -> "<cpus> <governor> <epp> <node epoch>"
  local pod="asp-probe-${2}-${1}"
  kubectl -n "$NS_SANDBOX" delete pod "$pod" --ignore-not-found --wait=true >/dev/null 2>&1
  kubectl -n "$NS_SANDBOX" run "$pod" --restart=Never --image=busybox:1.36 \
    --overrides="{\"spec\":{\"nodeName\":\"$1\",\"containers\":[{\"name\":\"$2\",\"image\":\"busybox:1.36\",
      \"command\":[\"sh\",\"-c\",\"echo \$(nproc) \$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) \$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference) \$(date +%s)\"],
      \"resources\":{\"requests\":{\"cpu\":\"100m\",\"memory\":\"16Mi\"}}}]}}" >/dev/null 2>&1
  for _ in $(seq 1 40); do
    case "$(kubectl -n "$NS_SANDBOX" get pod "$pod" -o jsonpath='{.status.phase}' 2>/dev/null)" in
      Succeeded|Failed) break ;;
    esac; sleep 2
  done
  kubectl -n "$NS_SANDBOX" logs "$pod" 2>/dev/null | tail -1
  kubectl -n "$NS_SANDBOX" delete pod "$pod" --wait=false >/dev/null 2>&1
}
want_width() {  # node container -> the fixed width the profile gives it, or ""
  python3 -I -c '
import sys, yaml
p = yaml.safe_load(open(sys.argv[1]))
# A profile may name the router container either way (profile.py ROUTERS).
router = {"router", "sandbox-router"}
for t in p["balloons"].get(sys.argv[2], {}).get("types", []):
    if (t["container"] == sys.argv[3] or {t["container"], sys.argv[3]} <= router) \
            and t.get("one_balloon", True):
        print(t["cpus"])' "$PROFILE" "$1" "$2"
}
# The router probe is named like the container the live router runs (step 2).
declare -A CONTAINER=([sandbox]=runtime [driver]=driver [router]="${ROUTER_CONTAINER:-router}")
for node in $NODES; do
  containers=()
  for r in $(roles_of "$node"); do [[ -n "${CONTAINER[$r]:-}" ]] && containers+=("${CONTAINER[$r]}"); done
  [[ ${#containers[@]} -eq 0 ]] && containers=(governor)   # platform: governor only
  for c in "${containers[@]}"; do
    before=$(date +%s)
    read -r cpus gov epp clock <<<"$(probe "$node" "$c")"
    after=$(date +%s)
    # The profile's widths hold only where its balloons were written (step 4); under the
    # toolkit's policies every role shares its reserved pool, whose width is the toolkit's.
    w=""
    if [[ "$NRI_OWNER" == agentsysperf ]]; then w=$(want_width "$node" "$c"); fi
    msg="$node/$c: ${cpus:-?} CPUs, governor ${gov:-?}/${epp:-?}"
    # The node's clock must fall inside this host's before/after bracket. A worker here
    # once ran 506 s ahead with NTP never synced, which shifts every timestamp it writes.
    if [[ -z "$clock" ]] || (( clock < before - 2 || clock > after + 2 )); then
      drift "$msg, clock ${clock:-?} outside this host's [$before, $after] — check its NTP"
    elif [[ "$gov" != performance || "$epp" != performance ]]; then drift "$msg (want performance/performance)"
    elif [[ -n "$w" && "$cpus" != "$w" ]]; then drift "$msg (profile says $w)"
    else ok "$msg"; fi
  done
done

verdict=$([[ $DRIFT -eq 0 ]] && echo MATCHES || echo DRIFT)
# Leave the verdict where the dashboard can show it ("verified 00:41 · MATCHES"): an
# annotation on the contract ConfigMap, which the dashboard already reads.
for ns in agent-sysperf "$NS_SANDBOX"; do
  kubectl -n "$ns" annotate cm asp-cluster-env --overwrite \
    "agentsysperf.intel.com/verified=$(date -u +%Y-%m-%dT%H:%M:%SZ) $verdict $PROFILE_SHA" >/dev/null 2>&1 || true
done
say "$verdict profile $PROFILE_SHA$([[ $DRIFT -eq 0 ]] || echo ' — see above')"
exit $DRIFT
