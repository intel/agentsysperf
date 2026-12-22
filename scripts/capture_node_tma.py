#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Capture PerfSpect TMA metrics on several nodes at once.

Why this exists: the dashboard's "Hardware Health" panel was written against
**emon**, and emon is not installed on this cluster — no binary, no SEP driver,
on either node. It is not a dashboard bug and no analyzer run can fix it. The
substitute that *is* installed is PerfSpect, which computes the same TMA level-1
breakdown from the raw perf subsystem (PerfSpect's own docs: "works without SEP
driver, unlike emon") and needs no sudo here, because perf_event_paranoid is 0
on both nodes.

The single-node measurement plugin (``measurements/perfspect``) already collects
this per span. What it cannot do is profile several nodes in one window, which is
what a two-node comparison needs — so this script fans out over ssh and writes
one directory per node plus a manifest.

    # profile both nodes for 60s while a workload runs elsewhere
    python scripts/capture_node_tma.py --label sweep_d1.5 --duration 60 \
        --note "density sweep, 12 agents"

    # profile whatever the cluster is doing right now (nodes from kubectl)
    python scripts/capture_node_tma.py --label idle --duration 45

Two things this records that a bare perfspect invocation does not, both because
a TMA breakdown with no workload attached is worse than no TMA at all:

* ``cpu_utilization_pct`` per node, so an idle capture is visibly idle. A node at
  0.4% utilization produces a perfectly valid TMA breakdown *of the idle kernel*.
  Presented without that number it reads as the workload's profile.
* ``note`` — free text naming what was running. Unverifiable by construction, so
  it is stored as a claim, labelled as one, and never used in a calculation.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentsysperf.multinode.perfspect_summary import read_node_summary  # noqa: E402

# PerfSpect writes nothing until configure+metadata+one interval completes; on a
# 384-CPU Granite Rapids host the first file appears at 30.3s. Mirrors
# measurements/perfspect/measurement.py:MIN_SPAN_S — a shorter capture yields an
# empty directory and a confusing "no metrics" result.
MIN_DURATION_S = 35

DEFAULT_ROOT = Path.home() / ".agentsysperf" / "node_tma"
REMOTE_PERFSPECT = "~/perfspect/perfspect"
_SSH_OPTS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
             "-o", "ConnectTimeout=10")


def discover_nodes() -> List[str]:
    """Cluster node names from kubectl; empty list if it cannot answer."""
    try:
        proc = subprocess.run(
            ["kubectl", "get", "nodes", "-o",
             "jsonpath={range .items[*]}{.metadata.name}{'\\n'}{end}"],
            capture_output=True, text=True, timeout=15,
        )
        if proc.returncode == 0:
            return [n.strip() for n in proc.stdout.splitlines() if n.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def _capture_local(out_dir: Path, duration: int,
                   cpus: str = "") -> Dict[str, Any]:
    binary = Path(os.path.expanduser(REMOTE_PERFSPECT))
    if not binary.is_file():
        found = shutil.which("perfspect")
        if not found:
            return {"ok": False, "error": f"perfspect not found at {binary} or on PATH"}
        binary = Path(found)
    # Start from an empty directory. perfspect APPENDS to an existing
    # <host>_metrics.csv, and the second header row makes its own summarize step
    # fail with `strconv.Atoi: parsing "TS"` — so a re-run under the same label
    # would silently produce no summary at all.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # stdout/stderr to a file, never PIPE: perfspect streams a progress spinner
    # and an unread pipe fills its buffer, blocks, and the metric files are
    # never flushed (the failure the measurement plugin documents).
    with open(out_dir / "perfspect.log", "w") as log:
        proc = subprocess.run(
            [str(binary), "metrics", "--noupdate", "--duration", str(duration),
             *(["--cpus", cpus] if cpus else []),
             "--output", str(out_dir)],
            stdout=log, stderr=subprocess.STDOUT, timeout=duration + 180,
        )
    return {"ok": proc.returncode == 0, "returncode": proc.returncode}


def _capture_remote(host: str, out_dir: Path, duration: int,
                    cpus: str = "") -> Dict[str, Any]:
    # The REMOTE host's /tmp, reached over ssh; this host's TMPDIR says nothing about it.
    remote_dir = f"/tmp/agentsysperf_node_tma_{int(time.time())}"  # nosec B108
    run = subprocess.run(
        ["ssh", *_SSH_OPTS, host,
         f"mkdir -p {remote_dir} && {REMOTE_PERFSPECT} metrics --noupdate "
         f"--duration {duration} {f'--cpus {cpus} ' if cpus else ''}"
         f"--output {remote_dir} "
         f"> {remote_dir}/perfspect.log 2>&1; echo rc=$?"],
        capture_output=True, text=True, timeout=duration + 180,
    )
    if "rc=0" not in (run.stdout or ""):
        return {"ok": False,
                "error": (run.stderr or run.stdout or "").strip()[:400],
                "remote_dir": remote_dir}
    # Copy the remote directory ONTO out_dir (which must not exist yet), rather
    # than `remote_dir/.` into an existing one: OpenSSH 9's SFTP-backed scp
    # rejects "." as a filename ("unexpected filename: ."), so the older form
    # fails on this cluster.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fetch = subprocess.run(
        ["scp", "-q", *_SSH_OPTS, "-r", f"{host}:{remote_dir}", str(out_dir)],
        capture_output=True, text=True, timeout=120,
    )
    if fetch.returncode != 0:
        return {"ok": False, "error": f"scp failed: {fetch.stderr.strip()[:200]}",
                "remote_dir": remote_dir}
    # Best-effort cleanup; a leftover /tmp dir on a worker is not worth failing on.
    subprocess.run(["ssh", *_SSH_OPTS, host, f"rm -rf {remote_dir}"],
                   capture_output=True, timeout=30)
    return {"ok": True, "remote_dir": remote_dir}


def capture(nodes: List[str], *, label: str, duration: int, note: str,
            cpus: str = "", root: Path = DEFAULT_ROOT) -> Dict[str, Any]:
    """Capture on every node concurrently and write a manifest.

    Concurrent on purpose: the point is one shared time window. Serial captures
    would profile different moments and could not be compared.
    """
    if duration < MIN_DURATION_S:
        raise SystemExit(
            f"--duration {duration} is below PerfSpect's {MIN_DURATION_S}s floor; "
            "it would produce an empty output directory, not a short capture.")

    dest = root / label
    dest.mkdir(parents=True, exist_ok=True)
    me = socket.gethostname()
    started = int(time.time())

    def one(node: str) -> Dict[str, Any]:
        node_dir = dest / node
        t0 = time.time()
        try:
            res = (_capture_local(node_dir, duration, cpus) if node == me
                   else _capture_remote(node, node_dir, duration, cpus))
        except (OSError, subprocess.SubprocessError) as e:
            res = {"ok": False, "error": str(e)}
        res.update({"node": node, "is_local": node == me,
                    "elapsed_s": round(time.time() - t0, 1)})
        if res.get("ok"):
            summary = read_node_summary(node_dir)
            metrics = summary.means
            res["n_metrics"] = len(metrics)
            # Scope is read back from the CSV header, not assumed from the flag we
            # passed: if --cpus were ignored, the file would be node-wide and the
            # number would be a hundredth of the truth for the same label.
            res["metric_scope"] = summary.scope
            res["cpus_monitored"] = summary.n_cpus
            res["cpu_utilization_pct"] = metrics.get("CPU utilization %")
            res["ipc"] = metrics.get("IPC")
            res["tma"] = {k: metrics.get(f"TMA_{k}(%)") for k in
                          ("Frontend_Bound", "Backend_Bound",
                           "Bad_Speculation", "Retiring")}
            # Per-CPU spread on the utilization: a cpuset whose CPUs range 2%-98%
            # has a meaningless mean, and only the spread reveals it.
            _u = summary.spread.get("CPU utilization %")
            if _u:
                res["cpu_utilization_min_pct"] = round(_u[0], 2)
                res["cpu_utilization_max_pct"] = round(_u[1], 2)
            if not metrics:
                res["ok"] = False
                res["error"] = "no *_metrics_summary.csv produced"
        return res

    with ThreadPoolExecutor(max_workers=max(1, len(nodes))) as pool:
        results = list(pool.map(one, nodes))

    manifest = {
        "label": label,
        "note": note,
        "note_is_unverified_claim": True,
        "duration_s": duration,
        # The scope the capture was ASKED for. Each node's entry carries the scope
        # actually found in its CSV, so the two can be compared.
        "cpus_requested": cpus,
        "scope_requested": "cpus" if cpus else "system",
        "started_at": started,
        "finished_at": int(time.time()),
        "captured_from": me,
        "tool": "perfspect metrics",
        # Stated because the Hardware Health panel was written for emon and a
        # reader will otherwise wonder why these are not emon numbers.
        "why_not_emon": "emon is not installed on this cluster (no binary, no SEP "
                        "driver); PerfSpect computes the same TMA level-1 "
                        "breakdown from the perf subsystem.",
        "nodes": results,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True,
                    help="capture name, e.g. 'idle' or 'sweep_d1.5'")
    ap.add_argument("--duration", type=int, default=60,
                    help=f"seconds (floor {MIN_DURATION_S}; default 60)")
    ap.add_argument("--nodes", default="",
                    help="comma-separated node list (default: kubectl, else this host)")
    ap.add_argument("--note", default="",
                    help="what was running during the capture (stored as an unverified claim)")
    ap.add_argument("--cpus", default="",
                    help="restrict to these CPUs, e.g. '97-104,289-296' (the sandbox "
                         "balloon's cpuset). WITHOUT this the capture is node-wide, and "
                         "a 16-of-384-CPU workload cannot move node-wide utilization "
                         "above a few percent no matter how saturated it is.")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    args = ap.parse_args(argv)

    nodes = ([n.strip() for n in args.nodes.split(",") if n.strip()]
             or discover_nodes() or [socket.gethostname()])
    print(f"capturing {args.duration}s on: {', '.join(nodes)}"
          + (f"  (CPUs {args.cpus})" if args.cpus else "  (node-wide)"))
    man = capture(nodes, label=args.label, duration=args.duration,
                  note=args.note, cpus=args.cpus, root=Path(args.root))

    print(f"\n-> {Path(args.root) / args.label}")
    for n in man["nodes"]:
        if not n.get("ok"):
            print(f"  {n['node']:<12} FAILED  {n.get('error', '')[:120]}")
            continue
        util = n.get("cpu_utilization_pct")
        tma = n.get("tma") or {}
        _scope = (f"{n.get('cpus_monitored')} CPUs" if n.get("metric_scope") == "per_cpu"
                  else "node-wide")
        print(f"  {n['node']:<12} util={util:.2f}%  IPC={n.get('ipc'):.2f}  "
              f"FE={tma.get('Frontend_Bound'):.1f}%  BE={tma.get('Backend_Bound'):.1f}%  "
              f"Ret={tma.get('Retiring'):.1f}%  [{_scope}]")
        _lo, _hi = n.get("cpu_utilization_min_pct"), n.get("cpu_utilization_max_pct")
        if _lo is not None:
            # Only flag a spread that actually undermines the mean. At density 1.5
            # the 16 CPUs sat at 48-56%, which is uniform enough for an unweighted
            # TMA mean; warning on that too would train the reader to ignore it.
            _wide = (_hi - _lo) > 20.0
            print(f"  {'':<12} per-CPU utilization {_lo:.1f}%–{_hi:.1f}%"
                  + ("  ^ uneven: the TMA mean averages unlike CPUs" if _wide else ""))
        if util is not None and util < 5.0:
            print(f"  {'':<12} ^ near-idle: this profiles the idle kernel, "
                  f"not a workload."
                  + ("" if n.get("metric_scope") == "per_cpu" else
                     " If a pinned workload WAS running, re-run with --cpus: "
                     "16 busy CPUs of 384 cannot exceed ~4% node-wide."))
    return 0 if all(n.get("ok") for n in man["nodes"]) else 1


if __name__ == "__main__":
    sys.exit(main())
