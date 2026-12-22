#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# The NEGATIVE control. Run before spending a ladder.
#
# Terminal-Bench has NO gold patch to stage, so `--agent noop` must score **0** —
# and 0 is the PASS condition: it proves the tests really executed and that scoring
# read reward.txt rather than test.sh's always-zero exit code. What fails this gate
# is `3/3 passed` (scoring fabricates) or no pytest output at all (tests never ran).
#
# (SWE-bench is the opposite: its tests/config.json carries a gold patch, so there
# the control is positive — 4/5 at reward 1.0.)
#
#   scripts/run-streams/oracle_control.sh [task ...]
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/run-streams/_env.sh

TASKS="${*:-fix-git,distribution-search,vulnerable-secret}"
TASKS="${TASKS// /,}"
RUN_ID="${RUN_ID:-oracle_control_$(date +%m%d_%H%M)}"
LOG="${LOG:-/tmp/${RUN_ID}.log}"

echo "oracle control on: $TASKS  -> $LOG"
timeout "${TIMEOUT_TOTAL:-2700}" .venv/bin/agentsysperf run \
  -b terminal-bench --agent noop --tasks "$TASKS" \
  -e sandbox --sandbox-provision image --sandbox-node "$NODE" \
  --measurement-profile minimal --timeout "${TIMEOUT:-900}" \
  --run-id "$RUN_ID" -v > "$LOG" 2>&1
echo "rc=$?"
echo "--- expect 0/N passed WITH real pytest output ---"
grep -E "passed|FAILED|short test summary" "$LOG" | tail -6
