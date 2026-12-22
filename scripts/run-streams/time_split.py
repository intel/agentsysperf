#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Orchestrator vs execution time, as ratios, per task and aggregate -> CSVs + PNGs.

    .venv/bin/python scripts/run-streams/time_split.py \
        --docker rs3_docker_master1,netfix_docker --k8s rs2_k8s_master1 \
        [--serial <run_id>=<label> ...] --fixture <the fixture the ladders replayed> \
        --out-dir /tmp/agentsysperf_ladder/time_split

Reads the SQLite store read-only. Every wall second is an ``l1`` span duration
(span ids are relative to the task root ``terminal-bench/<task>``):

  T    = ''            whole task          A   = /admit       provisioning
  G    = /agent        agent loop          C   = /commit      verification
  Cst  = /commit/stage stage tests in      cmd = /turn_<i>_cmd one tool exec
  llm  = /turn_<i>_llm one model call

and is split into five buckets that sum to T:

  O  orchestrator (measured)  = A + (G - Σcmd - Σllm) + (T - A - G - C) + Cst
  E  tool execution (measured upper bound, includes exec transport)
                              = Σcmd over tool calls with exit_code != -1
  F  failed execs             = Σcmd over exit_code == -1. Those are the 120 s
                                command_timeout, not work, so they are kept out of E.
  V  verification             = C - Cst (verifier bootstrap + tests), its own bucket
  M  model (measured)         = Σllm; ~0 under replay, real for live runs

Estimates, never mixed into the buckets above:

  E_net = E - n_cmd_ok * floor, floor = fastest ok tool call of that backend at N=1
          (the exec round trip of a no-op-sized command: transport, not work)
  M_rec = Σ recorded latency_ms of the task's trial in the replay fixture the ladders
          ran (--fixture). Replay runs only: it is what M would have been live.

breakdown.py (analyzer_verdicts) calls everything that is not inference or
execution "orchestration"; here admit/commit are split apart, verification is
its own bucket, and failed execs are not execution. Its ``execution`` equals E+F.

Ratios are RATIOS OF SUMS per (backend, N) — ΣO/ΣE — so long tasks weigh what
they cost; the per-task O/E median and IQR are reported next to them. Task runs
that never reached /commit (e.g. a Sandbox that was not ready in 300 s) carry no
split and are counted as ``skipped``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import compare_backends as cb  # noqa: E402 — chart style/palette/_fig shared with the backend report

#: Router model name every replay run is recorded under; only these get M_rec.
REPLAY_MODEL = "openai/agentsysperf-proxy"
#: task -> fixture trial_key, used when the command match below is not unique.
TRIALS = {
    "cancel-async-tasks": "d21aca4d41c2ae75", "circuit-fibsqrt": "b6201597139bdcb8",
    "custom-memory-heap-crash": "0b501bf1a15b010d", "distribution-search": "aa547000f3277e5d",
    "fix-git": "f5dff8644a0c146a", "gcode-to-text": "7d1ca287c995c2f4",
    "headless-terminal": "2f4dea456fdd856a", "regex-chess": "920d238b806bdf93",
    "video-processing": "3fb50d7b62263e93", "vulnerable-secret": "3a0e55ded35aff3c",
}
#: O/E/V/M take categorical slots 1-4 in order; F (timeouts, not work) is neutral.
PARTS = {"O": "#2a78d6", "E": "#eb6834", "V": "#1baf7a", "M": "#eda100", "F": "#b5b3ad"}
PART_NAMES = {"O": "orchestrator", "E": "execution", "V": "verification", "M": "model",
              "F": "failed exec"}
BACKEND_OF = {"harbor": "docker", "k8s_sandbox": "k8s"}  # environment_provisions.backend
_POINT = re.compile(r"_n(\d+)_s(\d+)_")
_CMD = re.compile(r"/turn_\d+_cmd$")
_LLM = re.compile(r"/turn_\d+_llm$")


def split(d: dict[str, float], exit_codes: dict[str, int | None]) -> dict | None:
    """The five-bucket partition of one task from its relative l1 span seconds.

    ``exit_codes`` maps a ``/turn_<i>_cmd`` suffix to its tool_call exit code; a
    missing one counts as ok. None when the task never reached /commit.
    """
    if any(k not in d for k in ("", "/admit", "/commit", "/commit/stage")):
        return None
    t, a, c, cst = d[""], d["/admit"], d["/commit"], d["/commit/stage"]
    g = d.get("/agent", math.nan)  # runs older than the /agent span still split: G cancels in O
    cmds = {k: v for k, v in d.items() if _CMD.search(k)}
    ok = [v for k, v in cmds.items() if exit_codes.get(k) != -1]
    bad = [v for k, v in cmds.items() if exit_codes.get(k) == -1]
    m = sum(v for k, v in d.items() if _LLM.search(k))
    r = {"T": t, "A": a, "G": g, "C": c, "Cst": cst,
         # = A + (G - Σcmd - Σllm) + (T - A - G - C) + Cst, with G cancelled
         "O": t - c + cst - sum(cmds.values()) - m,
         "E": sum(ok), "n_cmd_ok": len(ok), "cmd_min": min(ok, default=math.nan),
         "F_n": len(bad), "F_s": sum(bad), "V": c - cst, "M": m}
    r["resid"] = t - (r["O"] + r["E"] + r["F_s"] + r["V"] + r["M"])
    return r


def load_tasks(con, run_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """(split rows, skipped rows) for every task of every run in ``run_ids``.

    One run_id holds one task for run-streams and many for a serial
    ``agentsysperf run``; either way a task's spans are its task_id and the
    span ids under ``<task_id>/``.
    """
    rows, skipped = [], []
    for rid in run_ids:
        model = (con.execute("SELECT model FROM runs WHERE run_id=?", (rid,)).fetchone() or [None])[0]
        l1 = list(con.execute("SELECT span_id, duration_us FROM measurements "
                              "WHERE run_id=? AND layer='l1' AND duration_us IS NOT NULL", (rid,)))
        tools = list(con.execute("SELECT span_id, extra FROM spans "
                                 "WHERE run_id=? AND span_kind='tool_call'", (rid,)))
        for (tid,) in con.execute("SELECT task_id FROM task_results WHERE run_id=?", (rid,)):
            pre = tid + "/"
            d = {(s[len(tid):]): us / 1e6 for s, us in l1 if s == tid or s.startswith(pre)}
            codes, commands = {}, []
            for s, extra in tools:
                if s.startswith(pre):
                    x = json.loads(extra or "{}")
                    codes[s[len(tid):]] = x.get("exit_code")
                    commands.append(x.get("command"))
            base = {"run_id": rid, "task": tid.split("/", 1)[-1], "replay": model == REPLAY_MODEL}
            r = split(d, codes)
            if r is None:
                skipped.append(base)
                continue
            rows.append({**base, **r, "commands": commands})
    return rows, skipped


def _fixture(path: Path) -> tuple[dict[str, set], dict[str, float]]:
    """trial_key -> recorded tool-call commands, and -> Σ latency_ms in seconds."""
    cmds, lat = defaultdict(set), defaultdict(float)
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        lat[rec["trial_key"]] += rec["latency_ms"] / 1e3
        for ch in rec["response"]["choices"]:
            for tc in ch["message"].get("tool_calls") or []:
                cmds[rec["trial_key"]].add(json.loads(tc["function"]["arguments"]).get("command"))
    return cmds, lat


def trial_map(rows: list[dict], fx_cmds: dict[str, set]) -> dict[str, str]:
    """task -> trial: the unique trial sharing the most commands, else TRIALS."""
    seen = defaultdict(set)
    for r in rows:
        seen[r["task"]].update(c for c in r["commands"] if c)
    out, matched = {}, 0
    for task, cs in seen.items():
        hits = sorted(((len(cs & v), k) for k, v in fx_cmds.items()), reverse=True)
        unique = hits and hits[0][0] > 0 and (len(hits) == 1 or hits[1][0] < hits[0][0])
        out[task] = hits[0][1] if unique else TRIALS.get(task)
        matched += bool(unique)
        if unique and task in TRIALS and out[task] != TRIALS[task]:
            print(f"  WARNING: {task}: commands match trial {out[task]}, table says {TRIALS[task]}")
    print(f"tasks->trials: {matched} by command match, "
          f"{sum(1 for t in out.values() if t) - matched} from the table, "
          f"{sum(1 for t in out.values() if not t)} unmapped")
    return out


def _ladder(con, prefixes: str) -> dict[int, tuple[str, list[str]]]:
    """N -> (prefix, run ids) for one backend; a rung under two prefixes is refused."""
    out: dict[int, tuple[str, list[str]]] = {}
    for prefix in [p.strip() for p in prefixes.split(",") if p.strip()]:
        by_n = defaultdict(list)
        # GLOB, not LIKE: '_' is a LIKE wildcard and every prefix is full of them.
        for (rid,) in con.execute("SELECT run_id FROM runs WHERE run_id GLOB ?", (prefix + "_n*",)):
            m = _POINT.match(rid, len(prefix))
            if m:
                by_n[int(m.group(1))].append(rid)
        for n, ids in by_n.items():
            if n in out:
                raise SystemExit(f"N={n} appears under more than one prefix in {prefixes!r}")
            out[n] = (prefix, sorted(ids))
    return out


def _sum(rows, k):
    return sum(r[k] for r in rows if not math.isnan(r[k]))


def _div(a, b):
    return a / b if b else math.nan


def aggregate(rows: list[dict]) -> dict:
    """Ratio-of-sums shares and ratios over ``rows``, plus per-task O/E spread."""
    s = {k: _sum(rows, k) for k in ("T", "O", "E", "E_net", "F_s", "V", "M", "M_rec")}
    s["F_n"] = sum(r["F_n"] for r in rows)
    pt = sorted(r["R"] for r in rows if not math.isnan(r["R"]))
    q = statistics.quantiles(pt, n=4, method="inclusive") if len(pt) > 1 else [math.nan] * 3
    has_rec = bool(rows) and all(not math.isnan(r["M_rec"]) for r in rows)
    if not has_rec:  # a partial ΣM_rec would understate the projection, not estimate it
        s["M_rec"] = math.nan
    return {
        "tasks": len(rows), **s,
        "R": _div(s["O"], s["E"]), "R_net": _div(s["O"], s["E_net"]),
        "R_med": statistics.median(pt) if pt else math.nan, "R_q1": q[0], "R_q3": q[2],
        "O_T": _div(s["O"], s["T"]), "E_T": _div(s["E"], s["T"]), "F_T": _div(s["F_s"], s["T"]),
        "V_T": _div(s["V"], s["T"]), "M_T": _div(s["M"], s["T"]),
        "R_live_est": _div(s["O"], s["E"] + s["M_rec"]) if has_rec else math.nan,
        "O_share_live_est": (_div(s["O"], s["O"] + s["E"] + s["V"] + s["M_rec"])
                             if has_rec else math.nan),
    }


def _finish(rows: list[dict], floor: float, trials: dict[str, str], lat: dict[str, float]) -> None:
    for r in rows:
        r["E_net"] = r["E"] - r["n_cmd_ok"] * floor
        trial = trials.get(r["task"])
        r["trial"] = trial or ""
        r["M_rec"] = lat[trial] if r["replay"] and trial in lat else math.nan
        r["R"] = _div(r["O"], r["E"])
        for k in ("O", "E", "V", "M"):
            r[f"{k}_T"] = _div(r[k], r["T"])


def _write(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.6g}" if isinstance(r.get(c), float) else r.get(c) for c in cols])


def _layout(fig, title: str, **kw):
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": cb.INK}},
        paper_bgcolor=cb.SURFACE, plot_bgcolor=cb.SURFACE, font={"color": cb.INK2},
        margin={"l": 60, "r": 30, "t": 50, "b": 45}, legend={"orientation": "h", "y": -0.18},
        **kw)
    fig.update_xaxes(gridcolor=cb.GRID, linecolor=cb.GRID, zeroline=False)
    fig.update_yaxes(gridcolor=cb.GRID, linecolor=cb.GRID, zeroline=False)
    return fig


def _stack(title: str, cats: list[str], parts: dict[str, list[float]], *, pct: bool,
           horizontal: bool = False):
    """Stacked bars, one per category; parts in O/E/V/M/F order, 2 px surface gaps."""
    import plotly.graph_objects as go

    fig = go.Figure()
    # Label only segments wide enough to hold the text: 4% of the tallest bar.
    lim = 0.04 * max(map(sum, zip(*parts.values())), default=0.0)
    for k, vals in parts.items():
        if not any(v > 0 for v in vals):
            continue  # an all-zero part (no failed execs) would only add a legend entry
        fmt = (lambda v: f"{v:.0%}" if v >= lim else "") if pct else (lambda v: f"{v:.0f}s" if v >= lim else "")
        xy = {"y": cats, "x": vals} if horizontal else {"x": cats, "y": vals}
        fig.add_trace(go.Bar(
            **xy, name=PART_NAMES[k], orientation="h" if horizontal else "v",
            marker={"color": PARTS[k], "line": {"width": 2, "color": cb.SURFACE}},
            text=[fmt(v) for v in vals], textposition="inside", insidetextanchor="middle",
            textfont={"color": "#ffffff", "size": 12},
            hovertemplate=f"{PART_NAMES[k]}<br>%{{{'y' if horizontal else 'x'}}}: "
                          f"%{{{'x' if horizontal else 'y'}:{'.1%' if pct else '.1f'}}}<extra></extra>"))
    axis = {"title": "share of task wall time" if pct else "seconds",
            "tickformat": ".0%" if pct else None, "rangemode": "tozero"}
    _layout(fig, title, barmode="stack", bargap=0.35,
            **({"xaxis": axis, "yaxis": {"autorange": "reversed"}} if horizontal else {"yaxis": axis}))
    # Legend in O/E/V/M order (plotly reverses it for stacks); no grid across the bars.
    fig.update_layout(legend={"traceorder": "normal"})
    if horizontal:  # height follows the task count; a legend below would hit the axis title
        fig.update_layout(legend={"y": 1.0, "yanchor": "bottom", "x": 0},
                          margin={"l": 170, "r": 30, "t": 80, "b": 45})
    fig.update_yaxes(showgrid=not horizontal)
    fig.update_xaxes(showgrid=horizontal)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docker", default="", help="run-id prefix(es) of the Docker ladder, comma-separated")
    ap.add_argument("--k8s", default="", help="run-id prefix(es) of the Kubernetes ladder, comma-separated")
    ap.add_argument("--serial", action="append", default=[], metavar="RUN_ID=LABEL",
                    help="a serial 'agentsysperf run' (one run_id, many tasks); repeatable")
    ap.add_argument("--fixture", type=Path, required=True,
                    help="the replay fixture the ladders ran; its recorded latency and commands key M_rec")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    from agentsysperf.home import sqlite_store_path

    con = sqlite3.connect(f"file:{sqlite_store_path()}?mode=ro", uri=True)
    fx_cmds, lat = _fixture(args.fixture)

    tasks, skipped = [], defaultdict(int)
    for backend, prefixes in (("docker", args.docker), ("k8s", args.k8s)):
        for n, (prefix, ids) in sorted(_ladder(con, prefixes).items()):
            rows, skip = load_tasks(con, ids)
            skipped[backend, n] = len(skip)
            for r in rows:
                r.update(backend=backend, prefix=prefix, N=n,
                         slot=int(_POINT.match(r["run_id"], len(prefix)).group(2)))
            tasks += rows
    serial = []
    for spec in args.serial:
        rid, _, label = spec.partition("=")
        rows, skip = load_tasks(con, [rid])
        if not rows:
            raise SystemExit(f"--serial {rid}: no task with a commit span")
        prov = con.execute("SELECT backend FROM environment_provisions WHERE run_id=? LIMIT 1",
                           (rid,)).fetchone()
        for r in rows:
            r.update(label=label or rid, backend=BACKEND_OF.get(prov[0] if prov else "", ""))
        serial += rows
        if skip:
            print(f"  {rid}: {len(skip)} task(s) without a commit span skipped")
    if not tasks and not serial:
        print("no task runs with a full span tree for the given prefixes", file=sys.stderr)
        return 1

    floors = {b: min((r["cmd_min"] for r in tasks if r["backend"] == b and r["N"] == 1
                      and not math.isnan(r["cmd_min"])), default=math.nan)
              for b in ("docker", "k8s")}
    trials = trial_map(tasks + serial, fx_cmds)
    for rows in (tasks, serial):
        for b in ("docker", "k8s", ""):
            _finish([r for r in rows if r["backend"] == b], floors.get(b, math.nan), trials, lat)

    rungs = []
    for b, n in sorted({(r["backend"], r["N"]) for r in tasks}):
        sel = [r for r in tasks if r["backend"] == b and r["N"] == n]
        rungs.append({"backend": b, "N": n, "prefix": sel[0]["prefix"], "skipped": skipped[b, n],
                      **aggregate(sel)})
    serial_out = list(serial)
    for label in dict.fromkeys(r["label"] for r in serial):
        sel = [r for r in serial if r["label"] == label]
        serial_out.append({"label": label, "run_id": sel[0]["run_id"], "task": "ALL",
                           "backend": sel[0]["backend"], "replay": sel[0]["replay"], **aggregate(sel)})

    print(f"exec floor (fastest ok tool call at N=1): "
          + ", ".join(f"{b}={f:.4f}s" for b, f in floors.items()))
    print(f"partition check: max |T - (O+E+F+V+M)| = "
          f"{max((abs(r['resid']) for r in tasks + serial), default=0.0):.2e} s over {len(tasks) + len(serial)} task runs")
    print()
    hdr = (f"{'backend':<7} {'N':>4} {'tasks':>5} {'skip':>4} {'ΣO/ΣE':>6} {'medO/E':>6} "
           f"{'IQR':>13} {'O/T':>5} {'E/T':>5} {'V/T':>5} {'F/T':>5} {'M/T':>5} {'Rlive':>6} {'Olive':>5}")
    print(hdr)
    print("-" * len(hdr))
    for g in rungs:
        print(f"{g['backend']:<7} {g['N']:>4} {g['tasks']:>5} {g['skipped']:>4} {g['R']:>6.2f} "
              f"{g['R_med']:>6.2f} {g['R_q1']:>6.2f}-{g['R_q3']:<6.2f} {g['O_T']:>5.1%} {g['E_T']:>5.1%} "
              f"{g['V_T']:>5.1%} {g['F_T']:>5.1%} {g['M_T']:>5.1%} {g['R_live_est']:>6.3f} "
              f"{g['O_share_live_est']:>5.1%}")
    print("  Rlive = ΣO/(ΣE+ΣM_rec), Olive = ΣO/(ΣO+ΣE+ΣV+ΣM_rec): recorded GPT-5.4 latency put back.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    num = ["T", "A", "G", "C", "Cst", "O", "E", "n_cmd_ok", "F_n", "F_s", "E_net", "V", "M",
           "M_rec", "resid", "R", "O_T", "E_T", "V_T", "M_T"]
    agg = ["tasks", "T", "O", "E", "E_net", "F_n", "F_s", "V", "M", "M_rec", "R", "R_net",
           "R_med", "R_q1", "R_q3", "O_T", "E_T", "F_T", "V_T", "M_T", "R_live_est", "O_share_live_est"]
    _write(args.out_dir / "time_split_tasks.csv",
           ["backend", "prefix", "N", "slot", "run_id", "task", "replay", "trial", *num], tasks)
    _write(args.out_dir / "time_split_rungs.csv", ["backend", "N", "prefix", "skipped", *agg], rungs)
    if serial:
        _write(args.out_dir / "time_split_serial.csv",
               ["label", "run_id", "task", "backend", "replay", "trial", *num, "R_live_est"],
               serial_out)

    figs = {}
    s = lambda key: {b: ([g["N"] for g in rungs if g["backend"] == b],  # noqa: E731
                         [g[key] for g in rungs if g["backend"] == b], ".2f")
                     for b in ("docker", "k8s") if any(g["backend"] == b for g in rungs)}
    if rungs:
        figs["ratio_vs_n"] = cb._fig("Orchestrator ÷ execution time, ΣO/ΣE (1.0 = equal)", "ratio",
                                     s("R"), ref=1.0)
        f = cb._fig("Projected orchestrator share with recorded model latency",
                    "ΣO / (ΣO+ΣE+ΣV+ΣM_rec)", s("O_share_live_est"))
        f.update_yaxes(tickformat=".0%")
        figs["live_share_vs_n"] = f
        by = {(g["backend"], g["N"]): g for g in rungs}
        shared = sorted({n for b, n in by if b == "docker"} & {n for b, n in by if b == "k8s"})
        cats = [(b, n) for n in dict.fromkeys([1, shared[-1]] if shared else [1])
                for b in ("docker", "k8s") if (b, n) in by]
        figs["shares"] = _stack("Where a task's wall time goes (share of ΣT)",
                                [f"{b} N={n}" for b, n in cats],
                                {k: [by[c][f"{k}_T"] for c in cats] for k in "OEVMF"}, pct=True)
        figs["per_task_n1"] = _per_task_n1(tasks)
    for label in dict.fromkeys(r["label"] for r in serial):
        sel = [r for r in serial if r["label"] == label]
        figs[f"serial_{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}"] = _stack(
            f"{label}: per-task time split (model measured)", [r["task"] for r in sel],
            {k: [r["F_s" if k == "F" else k] for r in sel] for k in "OEVMF"},
            pct=False, horizontal=True)
    for name, f in figs.items():
        h = (180 + 36 * len(f.data[0].y) if name.startswith("serial_")
             else 520 if name == "per_task_n1" else 420)
        f.write_image(args.out_dir / f"{name}.png", width=900, height=h, scale=2)
    print(f"\nwrote time_split_{{tasks,rungs{',serial' if serial else ''}}}.csv and "
          f"{len(figs)} PNGs to {args.out_dir}")
    return 0


def _per_task_n1(tasks: list[dict]):
    """O and E per task at N=1, one panel per backend on a shared seconds axis."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    backends = [b for b in ("docker", "k8s") if any(r["backend"] == b and r["N"] == 1 for r in tasks)]
    names = sorted({r["task"] for r in tasks if r["N"] == 1})
    fig = make_subplots(rows=1, cols=max(len(backends), 1), shared_yaxes=True,
                        subplot_titles=backends, horizontal_spacing=0.04)
    for i, b in enumerate(backends, 1):
        for k in "OE":
            vals = []
            for t in names:  # mean, in case a rung repeats a task
                v = [r[k] for r in tasks if r["backend"] == b and r["N"] == 1 and r["task"] == t]
                vals.append(statistics.fmean(v) if v else math.nan)
            fig.add_trace(go.Bar(
                y=names, x=vals, orientation="h", name=PART_NAMES[k], showlegend=i == 1,
                marker={"color": PARTS[k], "line": {"width": 2, "color": cb.SURFACE}},
                hovertemplate=f"{b} {PART_NAMES[k]}<br>%{{y}}: %{{x:.2f}} s<extra></extra>"),
                row=1, col=i)
        fig.update_xaxes(title_text="seconds", rangemode="tozero", row=1, col=i)
    _layout(fig, "Per task at N=1: orchestrator O vs execution E", barmode="group", bargap=0.3)
    fig.update_yaxes(autorange="reversed")
    fig.update_annotations(font={"color": cb.INK, "size": 13})
    fig.update_layout(margin={"l": 170, "r": 30, "t": 70, "b": 45})
    return fig


if __name__ == "__main__":
    sys.exit(main())
