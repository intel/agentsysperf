#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Run one dashboard-launched benchmark and account for it. Proof of concept.
#
# WHY A SHELL SCRIPT. This is the status of record, so it must not depend on importing
# anything: if the Streamlit process dies, is restarted, or the browser closes, the run
# still completes and still writes its own terminal state. Bash also gets the two things
# this needs for free — a redirect for log capture, and `flock`/`timeout` semantics the
# kernel enforces rather than the caller.
#
# Called by src/agentsysperf/launch/launcher.py as:
#   asp_launch.sh <launch-dir> <cap-seconds> <agentsysperf-argv...>
#
# NO `set -x`, deliberately: console.log is tailed straight into an unauthenticated web
# page, and the environment built below contains a cluster token.
set -uo pipefail

LAUNCH_DIR="${1:?launch dir required}"; shift
CAP_S="${1:?cap seconds required}"; shift
# Remaining "$@" is the agentsysperf argv, already an array. It is never re-parsed,
# re-quoted or passed through a shell, so there is no injection point here.

STATUS="$LAUNCH_DIR/status.json"
LOG="$LAUNCH_DIR/console.log"
LEAKS="$LAUNCH_DIR/leaks.json"
LOCK="/tmp/agentsysperf-launch.lock"
KEEP=20

exec >>"$LOG" 2>&1

RUN_ID="$(basename "$LAUNCH_DIR")"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Atomic status write: a reader polling every 2 s must never see half a document.
write_status() {
  local tmp="$STATUS.tmp.$$"
  printf '%s\n' "$1" >"$tmp" && mv -f "$tmp" "$STATUS"
}

now() { date +%s; }

echo "=== $RUN_ID :: $(date -Is) ==="

# Prune old launch dirs. There is no cron and no systemd available on this host, so
# housekeeping happens here or not at all.
PARENT="$(dirname "$LAUNCH_DIR")"
if [ -d "$PARENT" ]; then
  # shellcheck disable=SC2012
  ls -1d "$PARENT"/*/ 2>/dev/null | sort -r | tail -n "+$((KEEP + 1))" \
    | while read -r old; do
        [ "$(basename "$old")" = "$RUN_ID" ] || rm -rf -- "$old"
      done
fi

# Single flight. Held for the life of this run: the kernel drops a flock when the holder
# exits, including on SIGKILL, which a PID file or a timestamp lease gets wrong.
exec 9>"$LOCK"
if ! flock -n 9; then
  HOLDER="$(cat "$LOCK" 2>/dev/null || echo unknown)"
  echo "refused: $LOCK held by ${HOLDER}"
  write_status "$(printf '{"state":"rejected","run_id":"%s","reason":"another launch holds %s (%s)","ended_at":%s}' \
    "$RUN_ID" "$LOCK" "$HOLDER" "$(now)")"
  exit 0
fi
echo "$$ $RUN_ID" >&9

# The environment is BUILT, never inherited. The dashboard process that spawned us holds
# AWS_BEARER_TOKEN_BEDROCK and other vendor tokens; launcher.py already filtered
# them out, and this is the second line of defence. AWS_EC2_METADATA_DISABLED must be
# exactly "true" (botocore ignores 1/yes) or every LLM call pays a ~2.01 s IMDS timeout
# charged to the wrong phase. LITELLM_LOCAL_MODEL_COST_MAP keeps litellm from fetching its
# model-cost map from GitHub as the run starts.
export AWS_EC2_METADATA_DISABLED=true LITELLM_LOCAL_MODEL_COST_MAP=True
unset AWS_BEARER_TOKEN_BEDROCK AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN OPENAI_API_KEY

# The sandbox preset needs the router bearer token, which is absent from the dashboard's
# environment and has no discovery path (the router URL itself auto-discovers from
# ~/.kube/config). Fetch it here and fail fast with a named reason rather than letting the
# run die inside provisioning five minutes later.
NEEDS_CLUSTER=0
case " $* " in *" sandbox "*) NEEDS_CLUSTER=1 ;; esac
if [ "$NEEDS_CLUSTER" = 1 ]; then
  # The Secret and key the contract names (AGENTSYSPERF_ROUTER_TOKEN_SECRET[_KEY]), else
  # agent-sandbox v0.5.x's sandbox-router-auth / ROUTER_AUTH_TOKEN.
  TOKEN_SECRET="${AGENTSYSPERF_ROUTER_TOKEN_SECRET:-sandbox-router-auth}" TOKEN_KEY="${AGENTSYSPERF_ROUTER_TOKEN_SECRET_KEY:-ROUTER_AUTH_TOKEN}"
  TOKEN="$(kubectl -n agent-sandbox-system get secret "$TOKEN_SECRET" \
            -o jsonpath="{.data.$TOKEN_KEY}" 2>/dev/null | base64 -d 2>/dev/null)"
  if [ -z "${TOKEN:-}" ]; then
    echo "refused: could not read the sandbox router token"
    write_status "$(printf '{"state":"failed","run_id":"%s","reason":"could not read secret %s as this user","ended_at":%s}' \
      "$RUN_ID" "$TOKEN_SECRET" "$(now)")"
    exit 1
  fi
  export SANDBOX_ROUTER_TOKEN="$TOKEN"
  unset TOKEN
fi

STARTED="$(now)"
write_status "$(printf '{"state":"running","run_id":"%s","pid":%s,"pgid":%s,"started_at":%s,"cap_s":%s}' \
  "$RUN_ID" "$$" "$(ps -o pgid= -p $$ | tr -d ' ')" "$STARTED" "$CAP_S")"

# `timeout -s INT`, matching the repo's existing idiom: SIGINT raises KeyboardInterrupt so
# context managers unwind and atexit runs (measurement teardown). SIGTERM does not.
# --kill-after is the backstop for a run that ignores even that.
echo "--- exec: agentsysperf $* (cap ${CAP_S}s) ---"
# Prefer the dev venv; fall back to the PATH binary for a container/system install (no .venv).
BIN="$REPO/.venv/bin/agentsysperf"
[ -x "$BIN" ] || BIN="$(command -v agentsysperf)"
timeout -s INT --kill-after=120 "$CAP_S" "$BIN" "$@"
RC=$?
ENDED="$(now)"

case "$RC" in
  0)   STATE='done' ;;
  124) STATE=timeout ;;      # timeout(1) fired
  130) STATE=killed ;;       # SIGINT — a cancel, or the cap
  *)   STATE=failed ;;
esac
echo "--- exit rc=$RC state=$STATE after $((ENDED - STARTED))s ---"

# Leak audit, always. REPORT, never reap: killing a stray `perf` could destroy a
# colleague's legitimate capture, which is the PMU-contention mistake from the other side.
PERFS="$(pgrep -x perf 2>/dev/null | wc -l | tr -d ' ')"
TSTATS="$(pgrep -x turbostat 2>/dev/null | wc -l | tr -d ' ')"
SANDBOXES="$(kubectl get sandboxes -A -o name 2>/dev/null | grep -c "$RUN_ID" || true)"
printf '{"perf":%s,"turbostat":%s,"sandboxes_for_this_run":%s,"checked_at":%s}\n' \
  "${PERFS:-0}" "${TSTATS:-0}" "${SANDBOXES:-0}" "$ENDED" >"$LEAKS"

write_status "$(printf '{"state":"%s","run_id":"%s","rc":%s,"pid":%s,"started_at":%s,"ended_at":%s,"cap_s":%s}' \
  "$STATE" "$RUN_ID" "$RC" "$$" "$STARTED" "$ENDED" "$CAP_S")"
exit "$RC"
