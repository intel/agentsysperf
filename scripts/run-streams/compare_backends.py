#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Docker-vs-Kubernetes run-streams ladder comparison -> one self-contained HTML file.

    .venv/bin/python scripts/run-streams/compare_backends.py \
        --docker rs_docker_master1 --k8s rs_k8s_master1 --out /tmp/agentsysperf_ladder/compare.html

Reads the SQLite store only (same source as summarize.py, whose per-point rows are
reused verbatim so the report and the CLI table cannot disagree). Adds the per-task
phase split that says WHERE each backend spends its time:

  admit  = provisioning (docker: compose up; k8s: CR create + image + runtime bootstrap)
  agent  = the agent loop, dominated by tool-call exec round trips
  commit = verification (tests/test.sh inside the task environment)
  exec   = mean latency of one tool-call exec (turn_<i>_cmd span)

Also writes <out>.csv with every number plotted.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import sqlite3
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

# Scratch root for run artifacts. gettempdir() honours TMPDIR and falls
# back to "/tmp", so this resolves to the same paths as the hardcoded
# /tmp literals it replaced while no longer pinning output to a
# world-writable directory on systems that configure TMPDIR elsewhere.
_TMP = tempfile.gettempdir()

# Categorical slots 1-2 of the validated reference palette (light surface).
COLORS = {"docker": "#2a78d6", "k8s": "#eb6834"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
_CMD = re.compile(r"/turn_\d+_cmd$")


def _load_summarize():
    spec = importlib.util.spec_from_file_location("rs_summarize", HERE / "summarize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _phases(con, ids_by_n: dict[int, list[str]]) -> dict[int, dict[str, float]]:
    """Mean seconds per task in admit/agent/commit, and mean exec latency, per N."""
    out: dict[int, dict[str, float]] = {}
    for n, ids in ids_by_n.items():
        per: dict[str, list[float]] = {"admit": [], "agent": [], "commit": [], "task": [], "exec": []}
        for rid in ids:
            rows = list(con.execute(
                "SELECT span_id, duration_us FROM measurements "
                "WHERE run_id=? AND layer='l1' AND duration_us IS NOT NULL", (rid,)))
            if not rows:
                continue
            root = min((s for s, _ in rows), key=len)
            for sid, us in rows:
                s = us / 1e6
                if sid == root:
                    per["task"].append(s)
                elif sid in (f"{root}/admit", f"{root}/agent", f"{root}/commit"):
                    per[sid.rsplit("/", 1)[1]].append(s)
                elif _CMD.search(sid):
                    per["exec"].append(s)
        out[n] = {k: (statistics.fmean(v) if v else float("nan")) for k, v in per.items()}
    return out


def _collect(summ, con, prefixes: str):
    """Rows for one backend; ``prefixes`` may be comma-separated, one rung each.

    Lets a ladder be assembled from runs taken under several prefixes (e.g. a
    rerun of one rung). A rung present under two prefixes is refused rather than
    silently averaged.
    """
    out: dict[int, dict] = {}
    for prefix in [p.strip() for p in prefixes.split(",") if p.strip()]:
        summ.PREFIX = prefix      # _collect reads it for the node-window row id
        rows, ids_by_n = summ._collect(con, prefix)
        if not rows:
            continue
        ph = _phases(con, ids_by_n)
        for r in rows:
            if r["N"] in out:
                raise SystemExit(f"N={r['N']} appears under more than one prefix in {prefixes!r}")
            r.update({f"{k}_s": v for k, v in ph.get(r["N"], {}).items()})
            r["prefix"] = prefix
            out[r["N"]] = r
    return [out[n] for n in sorted(out)]


def _fig(title: str, ytitle: str, series: dict, *, ref: float | None = None):
    import plotly.graph_objects as go

    # Rungs are categories, evenly spaced: a log axis would crowd 1/8/16 and place
    # annotations in log10 space.
    allx = [str(x) for x in sorted({x for xs, _, _ in series.values() for x in xs})]
    series = {k: ([str(x) for x in xs], ys, fmt) for k, (xs, ys, fmt) in series.items()}
    fig = go.Figure()
    for name, (xs, ys, fmt) in series.items():
        fig.add_trace(go.Scatter(
            x=xs, y=ys, name=name, mode="lines+markers",
            line={"width": 2, "color": COLORS.get(name, INK)},
            marker={"size": 8, "line": {"width": 2, "color": SURFACE}},
            hovertemplate=f"{name}<br>N=%{{x}}<br>{ytitle}: %{{y:{fmt}}}<extra></extra>",
        ))
        if xs:  # direct label at the last point, so identity is never color-alone
            # x is the category's POSITION: a numeric-looking string such as "16"
            # is coerced to category index 16, not to the category named "16".
            fig.add_annotation(x=allx.index(xs[-1]), y=ys[-1], text=name, showarrow=False,
                               xanchor="left", xshift=8, font={"color": INK2, "size": 12})
    if ref is not None:
        fig.add_hline(y=ref, line={"color": INK2, "width": 1, "dash": "dot"})
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": INK}},
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font={"color": INK2},
        height=340, margin={"l": 60, "r": 70, "t": 50, "b": 45},
        hovermode="x unified", legend={"orientation": "h", "y": -0.2},
        xaxis={"title": "slots (N)", "type": "category", "categoryorder": "array",
               "categoryarray": allx, "gridcolor": GRID, "linecolor": GRID},
        yaxis={"title": ytitle, "gridcolor": GRID, "zeroline": False, "rangemode": "tozero"},
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docker", required=True, help="run-id prefix(es) of the Docker ladder, comma-separated")
    ap.add_argument("--k8s", required=True, help="run-id prefix(es) of the Kubernetes ladder, comma-separated")
    ap.add_argument("--out", type=Path, default=Path(f"{_TMP}/agentsysperf_compare/compare_backends.html"))
    ap.add_argument("--png-dir", type=Path, default=None,
                    help="also write every figure as PNG here (for slides)")
    args = ap.parse_args()

    from agentsysperf.home import sqlite_store_path

    summ = _load_summarize()
    con = sqlite3.connect(f"file:{sqlite_store_path()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    data = {"docker": _collect(summ, con, args.docker), "k8s": _collect(summ, con, args.k8s)}
    if not any(data.values()):
        print("no ladder rows for either prefix", file=sys.stderr)
        return 1
    for rows in data.values():
        for r in rows:
            r["fail_pct"] = 100.0 * r["failed"] / r["tasks"] if r["tasks"] else float("nan")
            # summarize's `thru` counts every task run, so a pod that timed out at
            # 300 s still counts as throughput. Charts use runs that executed.
            r["thru_ran"] = r["ran"] / r["wall"] * 3600 if r["wall"] else float("nan")

    def s(key, fmt=".1f"):
        return {b: ([r["N"] for r in rows], [r[key] for r in rows], fmt)
                for b, rows in data.items() if rows}

    figs = [
        _fig("Throughput (task runs that executed)", "tasks / hour", s("thru_ran")),
        _fig("Rung wall clock", "seconds", s("wall", ".0f")),
        _fig("Per-task duration (mean)", "seconds", s("task_s", ".2f")),
        _fig("admit — provisioning per task", "seconds", s("admit_s", ".2f")),
        _fig("agent — agent loop per task", "seconds", s("agent_s", ".2f")),
        _fig("commit — verification per task", "seconds", s("commit_s", ".2f")),
        _fig("One tool-call exec (mean)", "seconds", s("exec_s", ".3f")),
        _fig("Container CPU per task", "CPU-seconds", s("cg_cpu_per_ran", ".2f")),
        _fig("Task execution failures", "% of task runs", s("fail_pct", ".1f")),
    ]
    both = sorted({r["N"] for r in data["docker"]} & {r["N"] for r in data["k8s"]})
    if both:
        d = {r["N"]: r for r in data["docker"]}
        k = {r["N"]: r for r in data["k8s"]}
        figs.insert(1, _fig("Kubernetes ÷ Docker throughput (1.0 = parity)", "ratio",
                            {"k8s": (both, [k[n]["thru_ran"] / d[n]["thru_ran"] if d[n]["thru_ran"] else float("nan")
                                            for n in both], ".3f")}, ref=1.0))

    cols = ["N", "prefix", "tasks", "ran", "failed", "fail_pct", "passed", "wall", "thru", "thru_ran", "task_s", "admit_s",
            "agent_s", "commit_s", "exec_s", "cg_cpu_per_ran", "throttle_pct",
            "drv_cpu_per_task", "node_cpu_busy", "node_mem_gb", "power_w"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["backend", *cols])
        for b, rows in data.items():
            for r in rows:
                w.writerow([b, *(r.get(c) for c in cols)])

    def cell(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    table = "".join(
        f"<tr><td>{b}</td>" + "".join(f"<td>{cell(r.get(c))}</td>" for c in cols) + "</tr>"
        for b, rows in data.items() for r in rows)
    parts = [f.to_html(full_html=False, include_plotlyjs=(i == 0)) for i, f in enumerate(figs)]
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>run-streams: Docker vs Kubernetes</title>
<style>body{{font-family:system-ui,sans-serif;background:{SURFACE};color:{INK};margin:24px;max-width:1300px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} p,li{{color:{INK2}}}
table{{border-collapse:collapse;font-size:12px}} td,th{{border-bottom:1px solid {GRID};padding:4px 8px;text-align:right}}</style>
</head><body>
<h1>run-streams ladder — Docker vs Kubernetes</h1>
<p>Prefixes <b>{args.docker}</b> (Docker: nerdctl/containerd, no kubelet) and <b>{args.k8s}</b>
(Kubernetes: image-mode Sandbox pods). Same node, same 10 tasks, same replay fixture, both with a
1-CPU limit per task and the driver's proxy env. LLM wait is replayed with latency stripped, so these
are harness/substrate costs, not end-to-end agent latency.</p>
<ul><li><b>admit</b>: provisioning. <b>agent</b>: agent loop (dominated by tool-call exec round trips).
<b>commit</b>: verification. <b>exec</b>: one tool call.</li>
<li>Rows exist only for tasks that started; check <i>failed</i> in the table before reading a point.</li></ul>
<div class="grid">{''.join(f'<div>{p}</div>' for p in parts)}</div>
<h2>All numbers</h2><table><tr><th>backend</th>{''.join(f'<th>{c}</th>' for c in cols)}</tr>{table}</table>
</body></html>"""
    args.out.write_text(html)
    print(f"wrote {args.out} and {args.out.with_suffix('.csv')}")
    if args.png_dir:  # same figures as static images, for slides (needs kaleido>=1)
        args.png_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(figs):
            f.write_image(args.png_dir / f"fig{i:02d}.png", width=900, height=420, scale=2)
        print(f"wrote {len(figs)} PNGs to {args.png_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
