#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Build a ladder-ready task set: ONE CPU size, screened OK for python3 AND pip.
#
# Both constraints are load-bearing:
#  * ONE size, because resources.py refuses slot_count < number of distinct sizes,
#    so a mixed list makes N=1 unobtainable and eta(N) = (T(N)/N)/T(1) loses its
#    denominator. The 23-task default resolves to {1: 21, 2: 2}.
#  * Screened OK, because image-mode bootstraps with `exec python3` and then pip
#    installs the runtime's deps — either missing hangs the Sandbox for a full 300 s
#    "did not become ready". On the 21 size-1 tasks the split is 12 OK / 5 NOPY /
#    4 NOPIP, i.e. the python3-only screen over-admitted by 25%.
#
#   NODE=<node> scripts/run-streams/build_task_set.sh            # -> /tmp/rs_tasks_ok.txt
#   OUT=/tmp/mine.txt NODE=<node> scripts/run-streams/build_task_set.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

NODE="${NODE:?set NODE to the sandbox node (kubectl get nodes)}"
OUT="${OUT:-/tmp/rs_tasks_ok.txt}"
SIZE="${SIZE:-1}"
WORK="$(mktemp -d)"

.venv/bin/python - "$SIZE" > "$WORK/size.txt" <<'PY'
import pathlib, sys
from agentsysperf.run_driver import RunConfig
from agentsysperf.streams.orchestrator import _selected_tasks, _short_name
want = int(sys.argv[1])
names = [n.strip() for n in pathlib.Path(
    'src/agentsysperf/data/clean_tasks_23.txt').read_text().strip().split(',') if n.strip()]
for t in _selected_tasks(RunConfig(benchmark="terminal-bench"), names):
    if int(getattr(t, 'cpus', 1)) == want:
        print(_short_name(t.task_id))
PY

COUNT=$(wc -l < "$WORK/size.txt")
echo "size-$SIZE tasks in clean_tasks_23: $COUNT"
echo "screening on $NODE (one probe pod each; also warms the node's image cache)..."
# shellcheck disable=SC2046  # one argument per task name, split on purpose
bash scripts/screen_task_images.sh "$NODE" $(tr '\n' ' ' < "$WORK/size.txt") > "$WORK/screen.txt" 2>&1
awk '$2=="OK"{print $1}' "$WORK/screen.txt" > "$OUT"
echo "screen: $(awk '{print $2}' "$WORK/screen.txt" | sort | uniq -c | tr '\n' ' ')"
echo "usable -> $OUT ($(wc -l < "$OUT") tasks)"
echo "EXCLUDED (never runnable, not a timeout to raise):"
awk '$2!="OK"{printf "   %-28s %s\n", $1, $2}' "$WORK/screen.txt"
