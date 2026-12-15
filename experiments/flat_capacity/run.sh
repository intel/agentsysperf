#!/usr/bin/env bash
# Flat Memory Mode sandbox capacity (experiments/flat_capacity).
#
# How many agent sandboxes (Cloud Hypervisor microVMs, 8 GiB each) a CXL
# server holds when the sandboxes may use the Flat Memory Mode node next to
# the DRAM node, and what their tool steps cost there, against the same
# server with the sandboxes on the DRAM node only.
#
# This is a wrapper. The experiment itself lives in the internal
# agentic-sandboxes repo (host kernel, hypervisor build, guest images, fleet
# controller); this script pins that repo, drives its
# experiments/accel/engines.sh once per memory layout and hands the cells to
# analysis.py, which writes them in the scaling experiment's shape.
#
#   run.sh fetch          clone agentic-sandboxes at the pinned revision
#   run.sh kernel         build and install the mm_offload host kernel, arm a one-time boot into it
#   run.sh build          hypervisor + offload daemon, guest kernel, the three workload images
#   run.sh check          what this boot can run, and the cells a run would do (changes nothing)
#   run.sh run            the cells (a finished cell is skipped: run it again after an interruption)
#   run.sh report         all_results.json, analysis_report.json and the printed comparison
#
# Environment:
#   FC_HOME        work directory ($AGENTSYSPERF_HOME/flat_capacity, default ~/.agentsysperf/flat_capacity)
#   AS_REPO AS_REV agentic-sandboxes source and pinned commit (AS_REV= keeps the checkout in AS_SRC as it is)
#   AS_SRC         the checkout ($FC_HOME/agentic-sandboxes); point it at a clone you already have
#   AS_WORK        sources, binaries and images the builds write ($FC_HOME/work)
#   RUN            name of the result set (capacity); cells land in $FC_HOME/results/$RUN (or AS_OUT)
#   LAYOUTS        "dramonly flat": dramonly = node 0 only, flat = node 0 + node 1
#   WORKLOADS      "steps agent9 traj"
#   ENGINES        none (no checkpoints, no accelerator needed); cpu dsa iaa dsaiaa add a checkpoint per step
#   REPS           1; a later run with REPS=3 adds reps 2 and 3
#   IMAGES         what the build stage builds ("kernel steps agent9 traj")
#   WARMUP         seconds after a cell's first step that the report leaves out of the latency (60)
#   DRY_RUN        1: the kernel, build and run stages print their commands and run nothing
# Every other knob of engines.sh passes through unchanged: DUR, DUR_TRAJ, VM_GIB, RESERVE0, FAST_OVERRIDE,
# CAP_OVERRIDE, OVH_<workload>, THINK, THINK_CAP, DISK_DIR.
# The kernel stage and the cells use sudo.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FC_HOME=${FC_HOME:-${AGENTSYSPERF_HOME:-$HOME/.agentsysperf}/flat_capacity}
AS_REPO=${AS_REPO:-git@github.com:intel-sandbox/agentic-sandboxes.git}
AS_REV=${AS_REV-c395a13d0b6cdbbc5d6a6e8306f77aaed2722ca0}   # main, 2026-12-15
AS_SRC=${AS_SRC:-$FC_HOME/agentic-sandboxes}
export AS_WORK=${AS_WORK:-$FC_HOME/work}
RUN=${RUN:-capacity}
export AS_OUT=${AS_OUT:-$FC_HOME/results/$RUN}
LAYOUTS=${LAYOUTS:-"dramonly flat"}
export WORKLOADS=${WORKLOADS:-"steps agent9 traj"}
export ENGINES=${ENGINES:-none}
export REPS=${REPS:-1}
IMAGES=${IMAGES:-"kernel steps agent9 traj"}
DRY_RUN=${DRY_RUN:-0}
# the sizing knobs of engines.sh, mirrored here only for the check stage's cell list
VM_GIB=${VM_GIB:-8}; RESERVE0=${RESERVE0:-40}; DUR=${DUR:-600}; DUR_TRAJ=${DUR_TRAJ:-900}
OVH_steps=${OVH_steps:-2}; OVH_agent9=${OVH_agent9:-5}; OVH_traj=${OVH_traj:-1}
NODES=/sys/devices/system/node

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { log "FATAL: $*" >&2; exit 1; }
doit() { if [ "$DRY_RUN" = 1 ]; then log "dry run: $*"; else "$@"; fi; }
have_src() { [ -f "$AS_SRC/experiments/accel/engines.sh" ] || die "no agentic-sandboxes checkout at $AS_SRC (run.sh fetch)"; }
node_gib() { awk '/MemTotal/ {printf "%d", $4/1048576}' "$NODES/node$1/meminfo" 2>/dev/null || echo 0; }
flat_mode() { [ -d "$NODES/node1/memory_side_cache" ]; }
node0_devs() { local d; for d in /sys/bus/dsa/devices/"$1"*; do if [ -e "$d/numa_node" ] && [ "$(cat "$d/numa_node")" = 0 ]; then basename "$d"; fi; done | sort -V | tr '\n' ' '; }

stage_fetch() {
    command -v git >/dev/null || die "missing tool: git"
    mkdir -p "$FC_HOME"
    if [ ! -d "$AS_SRC/.git" ]; then
        [ ! -e "$AS_SRC" ] || die "$AS_SRC exists and is not a git checkout"
        log "fetch: cloning $AS_REPO"
        git clone -q "$AS_REPO" "$AS_SRC"
    fi
    if [ -n "$AS_REV" ]; then
        git -C "$AS_SRC" cat-file -e "$AS_REV^{commit}" 2>/dev/null || git -C "$AS_SRC" fetch -q origin
        git -C "$AS_SRC" checkout -q --detach "$AS_REV" || die "cannot check out $AS_REV in $AS_SRC (local changes?)"
    fi
    log "fetch: $AS_SRC at $(git -C "$AS_SRC" log -1 --format='%h %ad %s' --date=short | cut -c1-100)"
    [ -z "$(git -C "$AS_SRC" status --porcelain)" ] || log "fetch: WARNING $AS_SRC has local changes"
}

stage_kernel() {
    have_src
    log "kernel: building under $AS_WORK/src and installing beside the default kernel (a one-time boot is armed)"
    doit env INSTALL="${INSTALL:-1}" BOOT_ONCE="${BOOT_ONCE:-1}" bash "$AS_SRC/kernel/build_host_kernel.sh"
    log "kernel: reboot to use it (check 'who' on a shared server); the reboot after that returns to the default kernel"
}

stage_build() {
    have_src
    doit bash "$AS_SRC/vmm/build_ch.sh"
    # shellcheck disable=SC2086
    doit bash "$AS_SRC/images/build.sh" $IMAGES
}

# slots per node as engines.sh sizes them: "<node 0> <node 1>" for a workload and a layout
slots() { # workload layout
    local ovh n0 n1 fast cap=0
    case $1 in steps) ovh=$OVH_steps ;; agent9) ovh=$OVH_agent9 ;; traj) ovh=$OVH_traj ;; *) die "workload $1 (steps|agent9|traj)" ;; esac
    n0=$(node_gib 0); n1=$( [ -e "$NODES/node1" ] && node_gib 1 || echo 0 )
    fast=${FAST_OVERRIDE:-$(( (n0 - RESERVE0) / (VM_GIB + ovh) ))}
    [ "$2" = flat ] && cap=${CAP_OVERRIDE:-$(( (n1 - 6) / (VM_GIB + ovh) ))}
    echo "$fast $cap"
}

stage_check() {
    have_src
    local bad=0 f lay wl eng n0 n1 cells=0 secs=0 fc dsas iaxs
    no() { log "check: MISSING $*"; bad=1; }
    log "check: host $(hostname), kernel $(uname -r), $(nproc) CPUs"
    if modinfo dcbm >/dev/null 2>&1; then log "check: mm_offload modules present (dcbm)"
    else no "the dcbm module: boot the mm_offload kernel (run.sh kernel, then reboot)"; fi
    grep -q 'intel_iommu=on,sm_on' /proc/cmdline || log "check: WARNING no intel_iommu=on,sm_on on the kernel command line (shared work queues need it)"
    n0=$(node_gib 0); n1=$( [ -e "$NODES/node1" ] && node_gib 1 || echo 0 )
    if flat_mode; then
        log "check: Flat Memory Mode: node 0 $n0 GiB DRAM, node 1 $n1 GiB behind a $(( $(cat "$NODES/node1/memory_side_cache/index1/size") >> 30 )) GiB cache"
    elif [ ! -e "$NODES/node1" ]; then
        log "check: one NUMA node of $n0 GiB: only LAYOUTS=dramonly can run"
    elif [ -n "$(cat "$NODES/node1/cpulist")" ]; then
        log "check: node 1 has CPUs (a second socket, $n1 GiB): only LAYOUTS=dramonly can run"
    else
        log "check: WARNING node 1 is $n1 GiB of memory without a memory-side cache: CXL as a plain NUMA node, not Flat"
        log "check:         Memory Mode. A flat cell runs, but it measures sandboxes placed on bare CXL."
    fi
    dsas=$(node0_devs dsa); iaxs=$(node0_devs iax)
    log "check: accelerators on node 0: DSA [${dsas% }] IAA [${iaxs% }]"
    for eng in $ENGINES; do
        case $eng in
            none|cpu) ;;
            dsa) [ -n "$dsas" ] || no "a DSA device on node 0 for ENGINES=$eng" ;;
            iaa) [ -n "$iaxs" ] || no "an IAA device on node 0 for ENGINES=$eng" ;;
            dsaiaa) [ -n "$dsas" ] && [ -n "$iaxs" ] || no "DSA and IAA devices on node 0 for ENGINES=$eng" ;;
            *) die "engine $eng (none|cpu|dsa|iaa|dsaiaa)" ;;
        esac
    done
    [ -n "$dsas" ] || log "check: WARNING no DSA on node 0: the per-cell accelerator setup has only run on servers that have one"
    for f in cloud-hypervisor ch-remote offload_daemon libdto_explicit.so; do
        [ -e "$AS_WORK/bin/$f" ] || no "$AS_WORK/bin/$f (run.sh build)"
    done
    for f in vmlinuz-guest initrd-guest; do [ -e "$AS_WORK/images/$f" ] || no "$AS_WORK/images/$f (run.sh build)"; done
    for wl in $WORKLOADS; do
        case $wl in
            steps|agent9) [ -e "$AS_WORK/images/rootfs_$wl.ext4" ] || no "$AS_WORK/images/rootfs_$wl.ext4 (run.sh build)" ;;
            traj) compgen -G "$AS_WORK/images/rootfs_traj_*.ext4" >/dev/null || no "$AS_WORK/images/rootfs_traj_*.ext4 (run.sh build)" ;;
        esac
    done
    command -v numactl >/dev/null || no "numactl"
    log "check: cells of this run (reps $REPS, engines [$ENGINES]) -> $AS_OUT"
    for lay in $LAYOUTS; do
        case $lay in
            dramonly) ;;
            flat) { [ -e "$NODES/node1" ] && [ -z "$(cat "$NODES/node1/cpulist")" ] && [ "$n1" -gt 0 ]; } || no "a memory-only node 1 for LAYOUTS=flat" ;;
            *) die "layout $lay (dramonly|flat)" ;;
        esac
        for wl in $WORKLOADS; do
            read -r f fc <<<"$(slots "$wl" "$lay")"
            log "check:   $(printf '%-8s %-6s' "$lay" "$wl") $f on node 0 + $fc on node 1 = $((f + fc)) sandboxes of $VM_GIB GiB"
            [ "$f" -gt 0 ] || no "room on node 0 for one $wl sandbox ($n0 GiB, RESERVE0=$RESERVE0)"
            for eng in $ENGINES; do
                cells=$((cells + REPS)); secs=$((secs + REPS * ($([ "$wl" = traj ] && echo "$DUR_TRAJ" || echo "$DUR") + 180)))
            done
        done
    done
    log "check: $cells cells, at most about $((secs / 60)) min if none is done yet (cell length + about 3 min of boot and settle each)"
    f=${DISK_DIR:-$AS_WORK/fleetdisks}; while [ ! -e "$f" ]; do f=$(dirname "$f"); done
    fc=$(stat -f -c %T "$f" 2>/dev/null || echo unknown)
    case $fc in xfs|btrfs) ;; *) log "check: note: ${DISK_DIR:-$AS_WORK/fleetdisks} is on $fc (no reflinks): each traj sandbox copies a 1-2 GB disk; DISK_DIR= moves it" ;; esac
    [ "$bad" = 0 ] || die "check failed"
    log "check: ok"
}

# one record per run.sh run invocation, so a result set gathered over several boots keeps each boot's kernel
note_run() { # start|end
    python3 - "$AS_OUT/run.json" "$1" "$AS_SRC" "$AS_WORK" "$LAYOUTS" <<'EOF'
import json, os, socket, subprocess, sys, time
path, what, src, work, layouts = sys.argv[1:6]
runs = json.load(open(path)) if os.path.exists(path) else []
if what == "end":
    if runs:
        runs[-1]["t_end"] = time.time()
else:
    def sh(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    def node(i):
        p = f"/sys/devices/system/node/node{i}"
        if not os.path.isdir(p):
            return None
        kb = int(open(f"{p}/meminfo").read().split("MemTotal:")[1].split()[0])
        c = f"{p}/memory_side_cache/index1/size"
        return {"gib": round(kb / 2**20, 1), "cpus": open(f"{p}/cpulist").read().strip(),
                "memory_side_cache_gib": round(int(open(c).read()) / 2**30, 1) if os.path.exists(c) else None}
    ver = f"{work}/bin/VERSIONS.ch"
    runs.append({"t_start": time.time(), "hostname": socket.gethostname(), "kernel": os.uname().release,
                 "cmdline": open("/proc/cmdline").read().strip(), "cpus": os.cpu_count(),
                 "nodes": {str(i): node(i) for i in (0, 1) if node(i)},
                 "agentic_sandboxes": {"rev": sh("git", "-C", src, "rev-parse", "HEAD"),
                                       "dirty": bool(sh("git", "-C", src, "status", "--porcelain"))},
                 "bin_versions": open(ver).read().splitlines() if os.path.exists(ver) else None,
                 "layouts": layouts.split(), "workloads": os.environ["WORKLOADS"].split(),
                 "engines": os.environ["ENGINES"].split(), "reps": int(os.environ["REPS"])})
json.dump(runs, open(path, "w"), indent=1)
EOF
}

stage_run() {
    stage_check
    local lay cap
    if [ "$DRY_RUN" != 1 ]; then mkdir -p "$AS_OUT"; note_run start; fi
    for lay in $LAYOUTS; do
        log "run: layout $lay, workloads [$WORKLOADS], engines [$ENGINES], reps $REPS"
        # before its commit aa2f0b0, engines.sh let CAP_OVERRIDE put sandboxes on node 1 whatever the layout:
        # dramonly gets none, also with an AS_REV older than the pin
        if [ "$lay" = dramonly ]; then cap=(CAP_OVERRIDE=0); else cap=(); fi
        doit env LAYOUT="$lay" ${cap[@]+"${cap[@]}"} bash "$AS_SRC/experiments/accel/engines.sh" || die "engines.sh failed on layout $lay (see $AS_OUT/engines.out)"
    done
    [ "$DRY_RUN" = 1 ] || note_run end
    log "run: done; cells in $AS_OUT (run.sh report)"
}

stage_report() {
    python3 "$HERE/analysis.py" "$AS_OUT" --print
}

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

[ $# -gt 0 ] || { usage; exit 2; }
for s in "$@"; do
    case $s in
        fetch|kernel|build|check|run|report) log "== $s"; "stage_$s" ;;
        -h|--help|help) usage; exit 0 ;;
        *) die "unknown stage $s (fetch kernel build check run report)" ;;
    esac
done
log "FLAT_CAPACITY_DONE"
