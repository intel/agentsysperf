#!/usr/bin/env python3
"""Analyse a flat-memory capacity run: sandboxes held and tool-step latency,
Flat Memory Mode against DRAM only.

    analysis.py $FC_HOME/results/capacity [--print] [--plots] [--out DIR] [--warmup S]

Reads every <run>/eng_<workload>_<layout>_n<N>_<engine>_r<rep>/result.json
written by agentic-sandboxes' fleet controller (run.sh run) and writes

  all_results.json      one record per cell in the scaling experiment's shape
                        (config, agents[] with turn_durations and throughput,
                        one agent per sandbox) plus a `vm` block: sandboxes
                        per NUMA node, tool-step latency per tool and per
                        node, steps per hour, checkpoints, memory
  analysis_report.json  per workload and engine: each layout's capacity and
                        latency (reps pooled, with the spread over reps),
                        flat against dramonly, and inside the flat layout the
                        sandboxes on node 1 against those on node 0; findings
  plots/*.png           with --plots (matplotlib)

Layouts: dramonly = every sandbox on node 0; flat = node 0 full, the rest on
node 1 (the Flat Memory Mode node). A sandbox never moves between nodes.

Latency is the steady state: tool steps that start WARMUP s (default 60, as
agentic-sandboxes' own engines report) or more after the cell's first step.
A layout's change against another is the geometric mean over tools (traj:
over recorded sessions) of the per-tool p50 and p99 ratios, so a tool that
runs more often does not weigh more.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

LABEL = re.compile(r"eng_(\w+?)_(flat|dramonly)_n(\d+)_(none|cpu|dsa|iaa|dsaiaa)_r(\d+)$")
WORKLOADS = ["steps", "agent9", "traj"]
ENGINES = ["none", "cpu", "dsa", "iaa", "dsaiaa"]
LAYOUTS = ["dramonly", "flat"]


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1))))]


def geo(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def r(x, n=1):
    return None if x is None else round(x, n)


def ms(x):
    return None if x is None else round(x * 1000.0, 2)


def med(xs):
    return pct(xs, 50)


def tool_of(step, workload):
    return step[0].split(":")[0] if workload == "traj" else step[0]


def lat(xs):
    return {"n": len(xs), "p50_ms": ms(pct(xs, 50)), "p99_ms": ms(pct(xs, 99))}


def tool_table(steps, workload):
    """steps: [tool, secs, node, t start, vm, ...] -> {tool: {n, p50_ms, p99_ms, node0: {...}, node1: {...}}}"""
    by = {}
    for s in steps:
        by.setdefault(tool_of(s, workload), []).append(s)
    out = {}
    for t, ss in sorted(by.items()):
        out[t] = lat([s[1] for s in ss])
        for node in (0, 1):
            xs = [s[1] for s in ss if s[2] == node]
            if xs:
                out[t][f"node{node}"] = lat(xs)
    return out


def host_of(runs, t):
    """The run.sh invocation a cell belongs to: the last one that started before the cell's first step."""
    hit = None
    for h in runs:
        if h.get("t_start", 0) <= t:
            hit = h
    return hit or (runs[0] if runs else {})


def summarize(path, warmup, runs):
    res = json.load(open(path))
    label = os.path.basename(os.path.dirname(path))
    m = LABEL.search(label)
    if not m:
        raise ValueError("not an engines cell")
    workload, layout, n, engine, rep = m.group(1), m.group(2), int(m.group(3)), m.group(4), int(m.group(5))
    steps = [s for s in res["steps"] if s[0] != "idle"]
    if not steps:
        raise ValueError("no tool steps")
    t0 = min(s[3] for s in steps)
    steady = [s for s in steps if s[3] >= t0 + warmup]
    span = max(s[3] + s[1] for s in steady) - (t0 + warmup) if steady else 0.0
    vm_node = {int(k): v for k, v in (res.get("vm_node") or {}).items()}
    sessions = res.get("vm_sessions") or {}
    n0 = sum(1 for v in vm_node.values() if v == 0)
    n1 = sum(1 for v in vm_node.values() if v == 1)
    window = res.get("window") or res.get("elapsed") or 0.0

    ckpts = res.get("ckpts") or []
    ok = [c for c in ckpts if "failed" not in c and "skipped" not in c]
    diffs = [c["pause_wall"] for c in ok if c.get("type") == "diff" and "pause_wall" in c]
    fulls = [c["pause_wall"] for c in ok if c.get("type") == "full" and "pause_wall" in c]
    cpu = [c["cpu_ms"] for c in ok if "cpu_ms" in c]
    mem = res.get("mem_samples") or []

    # the scaling experiment's shape: one agent per sandbox, over the whole cell
    agents = []
    for vm in sorted(vm_node) or sorted({s[4] for s in steps}):
        st = [s for s in steps if s[4] == vm]
        agents.append({"agent_id": vm, "phase_mix": workload, "cpuset": [], "node": vm_node.get(vm),
                       "session": sessions.get(str(vm)), "turns_completed": len(st),
                       "total_duration_s": round(window, 3),
                       "throughput_turns_per_s": round(len(st) / window, 4) if window > 0 else 0.0,
                       "mean_turn_ms": ms(sum(s[1] for s in st) / len(st)) if st else 0.0,
                       "turn_durations": [{"total_s": s[1], "tool": tool_of(s, workload), "t": round(s[3] - t0, 3)} for s in st],
                       "error": None})
    rates = [a["throughput_turns_per_s"] for a in agents]
    deaths = res.get("deaths") or 0
    vm = {
        "sandboxes": n, "node0": n0, "node1": n1, "booted": res.get("booted"), "ready": res.get("ready"),
        "deaths": deaths, "live_end": res.get("live_end"),
        "steady_steps": len(steady), "steady_span_s": r(span, 1),
        "steps_per_hour": r(len(steady) / span * 3600, 1) if span > 0 else None,
        "steps_per_hour_per_sandbox": r(len(steady) / span * 3600 / n, 2) if span > 0 and n else None,
        "step": lat([s[1] for s in steady]),
        "tools": tool_table(steady, workload),
        "ckpt": {"n": len(ok), "failed": sum(1 for c in ckpts if "failed" in c),
                 "full_pause_p50_ms": ms(pct(fulls, 50)), "full_pause_max_ms": ms(max(fulls)) if fulls else None,
                 "diff_pause_p50_ms": ms(pct(diffs, 50)), "diff_pause_p99_ms": ms(pct(diffs, 99)),
                 "daemon_cpu_ms_mean": r(sum(cpu) / len(cpu), 1) if cpu else None,
                 "mib_mean": r(sum(c.get("output_bytes", 0) for c in ok) / len(ok) / 2**20, 1) if ok else None},
        "node0_gib": r(res.get("fast_gib")), "node1_gib": r(res.get("cap_gib")) if n1 else None,
        "mem_available_min_gib": r(min(x["MemAvailable"] for x in mem) / 2**20, 1) if mem else None,
        "store_mib": res.get("store_mib"),
    }
    h = host_of(runs, t0)
    return {"label": label, "cell_dir": os.path.dirname(path),
            "config": {"density": n, "placement": layout, "phase_mix": workload, "workload": workload, "layout": layout,
                       "engine": engine, "rep": rep, "n_node0": n0, "n_node1": n1, "guest_mem_gib": res.get("vm_gib"),
                       "backing": res.get("backing"), "duration_s": res.get("duration"), "stagger_s": res.get("stagger"),
                       "think": res.get("think"), "think_cap_s": res.get("think_cap"), "warmup_s": warmup},
            "mean_throughput_turns_per_s": round(sum(rates) / len(rates), 4) if rates else 0.0,
            "aggregate_throughput_turns_per_s": round(sum(rates), 4),
            "total_duration_s": round(window, 1),
            "agents": agents, "error": f"{deaths} sandboxes died" if deaths else None, "vm": vm,
            "host": {"hostname": h.get("hostname"), "kernel": h.get("kernel"), "t_start": t0, "nodes": h.get("nodes"),
                     "agentic_sandboxes": h.get("agentic_sandboxes"), "bin_versions": h.get("bin_versions")},
            "_steady": steady}


def point(cells, workload):
    """One layout of one workload and engine: reps pooled, spread over reps beside it."""
    steady = [s for c in cells for s in c["_steady"]]
    ns = sorted({c["config"]["density"] for c in cells})
    v = [c["vm"] for c in cells]
    p = {"reps": len(cells), "labels": [c["label"] for c in cells],
         "sandboxes": ns[-1], "sandboxes_by_rep": ns if len(ns) > 1 else None,
         "node0": v[-1]["node0"], "node1": v[-1]["node1"], "node0_gib": v[-1]["node0_gib"], "node1_gib": v[-1]["node1_gib"],
         "guest_mem_gib": cells[-1]["config"]["guest_mem_gib"],
         # cells whose boot (run.json) had a node 1 without a memory-side cache: CXL as a plain NUMA node
         "node1_uncached_cells": sum(1 for c in cells if ((c["host"].get("nodes") or {}).get("1") or {"memory_side_cache_gib": 1})
                                     ["memory_side_cache_gib"] is None),
         "deaths": sum(x["deaths"] for x in v),
         "steps_per_hour": med([x["steps_per_hour"] for x in v]),
         "steps_per_hour_per_sandbox": med([x["steps_per_hour_per_sandbox"] for x in v]),
         "step": lat([s[1] for s in steady]), "tools": tool_table(steady, workload),
         "ckpt": {"n": sum(x["ckpt"]["n"] for x in v), "failed": sum(x["ckpt"]["failed"] for x in v),
                  "diff_pause_p50_ms": med([x["ckpt"]["diff_pause_p50_ms"] for x in v]),
                  "diff_pause_p99_ms": med([x["ckpt"]["diff_pause_p99_ms"] for x in v]),
                  "daemon_cpu_ms_mean": med([x["ckpt"]["daemon_cpu_ms_mean"] for x in v])}}
    for t, row in p["tools"].items():
        for k in ("p50_ms", "p99_ms"):
            xs = [x["tools"][t][k] for x in v if t in x["tools"] and x["tools"][t][k] is not None]
            row[f"rep_{k}"] = [min(xs), max(xs)] if len(xs) > 1 else None
    return p


def ratios(num, den):
    """Per-tool p50 / p99 ratios of two {tool: {p50_ms, p99_ms}} tables and their geometric means."""
    tools = {}
    for t in sorted(set(num) & set(den)):
        a, b = num[t], den[t]
        if a["p50_ms"] and b["p50_ms"] and a["p99_ms"] and b["p99_ms"]:
            tools[t] = {"p50": r(a["p50_ms"] / b["p50_ms"], 4), "p99": r(a["p99_ms"] / b["p99_ms"], 4)}
    return {"tools": tools, "p50": r(geo([x["p50"] for x in tools.values()]), 4),
            "p99": r(geo([x["p99"] for x in tools.values()]), 4)}


def div(a, b, n=3):
    return r(a / b, n) if a and b else None


def build(cells):
    groups = {}
    for c in cells:
        cf = c["config"]
        groups.setdefault((cf["workload"], cf["engine"]), {}).setdefault(cf["layout"], []).append(c)
    out = {}
    order = sorted(groups, key=lambda k: (WORKLOADS.index(k[0]) if k[0] in WORKLOADS else 9, ENGINES.index(k[1])))
    for wl, eng in order:
        lay = {name: point(sorted(cs, key=lambda c: c["config"]["rep"]), wl) for name, cs in groups[(wl, eng)].items()}
        g = {"workload": wl, "engine": eng, "layouts": lay}
        if "flat" in lay and "dramonly" in lay:
            f, d = lay["flat"], lay["dramonly"]
            g["flat_vs_dramonly"] = {
                "sandboxes": [d["sandboxes"], f["sandboxes"]], "capacity_gain": div(f["sandboxes"], d["sandboxes"]),
                "steps_per_hour_gain": div(f["steps_per_hour"], d["steps_per_hour"]),
                "steps_per_hour_per_sandbox": div(f["steps_per_hour_per_sandbox"], d["steps_per_hour_per_sandbox"]),
                "latency": ratios(f["tools"], d["tools"])}
        if "flat" in lay:
            t = lay["flat"]["tools"]
            a = {k: v["node1"] for k, v in t.items() if "node1" in v and "node0" in v}
            b = {k: v["node0"] for k, v in t.items() if "node1" in v and "node0" in v}
            if a:
                g["flat_node1_vs_node0"] = ratios(a, b)
        out[f"{wl}_{eng}"] = g
    return out


def chg(x):
    return "n/a" if x is None else f"{(x - 1) * 100:+.1f} %"


def dash(x):
    return "-" if x is None else x


def unit(wl):
    return "session" if wl == "traj" else "tool"


def findings(groups):
    out = []
    for g in groups.values():
        wl, eng, lay = g["workload"], g["engine"], g["layouts"]
        who = wl if eng == "none" else f"{wl}, {eng} checkpoints"
        fv = g.get("flat_vs_dramonly")
        if fv:
            la = fv["latency"]
            line = f"{who}: flat holds {fv['sandboxes'][1]} sandboxes against {fv['sandboxes'][0]} on DRAM only ({fv['capacity_gain']}x)"
            if la["tools"]:
                line += (f"; tool steps p50 {chg(la['p50'])}, p99 {chg(la['p99'])} (geomean over {len(la['tools'])} "
                         f"{unit(wl)}s); steps per hour {fv['steps_per_hour_gain']}x")
            out.append(line)
        nv = g.get("flat_node1_vs_node0")
        if nv and nv["tools"]:
            f = lay["flat"]
            out.append(f"{who}: in the flat layout the {f['node1']} sandboxes on node 1 against the {f['node0']} on "
                       f"node 0: p50 {chg(nv['p50'])}, p99 {chg(nv['p99'])}")
        for name, p in lay.items():
            if name == "flat" and p["node1_uncached_cells"]:
                out.append(f"{who}: {p['node1_uncached_cells']} of {p['reps']} flat cells ran on a boot whose node 1 has no "
                           f"memory-side cache: sandboxes on bare CXL, not Flat Memory Mode")
            if not p["step"]["n"]:
                out.append(f"{who}: no {name} step starts after the warm-up: cells too short for it (--warmup)")
            if name == "dramonly" and p["node1"]:
                out.append(f"{who}: the dramonly cells ran {p['node1']} sandboxes on node 1: not a DRAM-only baseline")
            if p["deaths"]:
                out.append(f"{who}: {p['deaths']} sandboxes died in the {name} cells: not a valid result")
            if p["ckpt"]["failed"]:
                out.append(f"{who}: {p['ckpt']['failed']} checkpoints failed in the {name} cells")
            if p["sandboxes_by_rep"]:
                out.append(f"{who}: the {name} reps ran different sandbox counts {p['sandboxes_by_rep']}")
        if "flat" in lay and "dramonly" not in lay:
            out.append(f"{who}: no dramonly cell, so no capacity comparison (LAYOUTS=dramonly run.sh run)")
    return out


def print_report(groups):
    for g in groups.values():
        wl, lay = g["workload"], g["layouts"]
        names = [n for n in LAYOUTS if n in lay]
        print(f"\n## {wl}, engine {g['engine']}\n")
        print("| layout | reps | sandboxes | node 0 + node 1 | node GiB | steps/h | steps/h per sandbox |")
        print("|---|---|---|---|---|---|---|")
        for n in names:
            p = lay[n]
            gib = f"{p['node0_gib']:.0f}" + (f" + {p['node1_gib']:.0f}" if p["node1_gib"] else "")
            print(f"| {n} | {p['reps']} | {p['sandboxes']} | {p['node0']} + {p['node1']} | {gib} | {dash(p['steps_per_hour'])} "
                  f"| {dash(p['steps_per_hour_per_sandbox'])} |")
        cols = [(n, None) for n in names]
        if "flat" in lay and lay["flat"]["node1"]:
            cols += [("flat", "node0"), ("flat", "node1")]
        head = [n if k is None else f"{n} {k.replace('node', 'node ')}" for n, k in cols]
        print(f"\n| {unit(wl)} | " + " | ".join(f"{h} p50 / p99 ms" for h in head)
              + (" | flat vs dramonly p50 / p99 |" if "flat_vs_dramonly" in g else " |"))
        print("|---|" + "---|" * (len(cols) + ("flat_vs_dramonly" in g)))
        tools = sorted({t for n in names for t in lay[n]["tools"]})
        for t in tools:
            row = []
            for n, k in cols:
                v = lay[n]["tools"].get(t)
                v = v.get(k) if v and k else v
                row.append(f"{v['p50_ms']} / {v['p99_ms']}" if v else "-")
            if "flat_vs_dramonly" in g:
                x = g["flat_vs_dramonly"]["latency"]["tools"].get(t)
                row.append(f"{chg(x['p50'])} / {chg(x['p99'])}" if x else "-")
            print(f"| {t} | " + " | ".join(row) + " |")


def plots(groups, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib: plots skipped", file=sys.stderr)
        return []
    os.makedirs(outdir, exist_ok=True)
    files = []
    both = [g for g in groups.values() if "flat_vs_dramonly" in g]
    if not both:
        return files
    names = [g["workload"] if g["engine"] == "none" else f"{g['workload']}\n{g['engine']}" for g in both]
    x = range(len(both))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.38
    for i, (lay, color) in enumerate((("dramonly", "0.55"), ("flat", "tab:blue"))):
        ys = [g["layouts"][lay]["sandboxes"] for g in both]
        bars = ax.bar([k + (i - 0.5) * w for k in x], ys, w, color=color, label=lay)
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(list(x), names)
    ax.set_ylabel("sandboxes held")
    ax.set_title("Sandbox capacity: DRAM only vs Flat Memory Mode")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    f = f"{outdir}/capacity.png"
    fig.savefig(f, dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append(f)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (k, color) in enumerate((("p50", "tab:blue"), ("p99", "tab:orange"))):
        ys = [(g["flat_vs_dramonly"]["latency"][k] or 0) for g in both]
        bars = ax.bar([j + (i - 0.5) * w for j in x], ys, w, color=color, label=f"tool step {k}")
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_ylim(0, max(1.0, *ys, *[(g["flat_vs_dramonly"]["latency"]["p50"] or 0) for g in both]) * 1.25)
    ax.set_xticks(list(x), names)
    ax.set_ylabel("flat / dramonly (geomean over tools)")
    ax.set_title("Tool-step latency in the flat layout relative to DRAM only")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    f = f"{outdir}/latency_ratio.png"
    fig.savefig(f, dpi=130, bbox_inches="tight")
    plt.close(fig)
    files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a run.sh result directory (or any directory of eng_* cell directories)")
    ap.add_argument("--out", default=None, help="where to write (default: the run directory)")
    ap.add_argument("--warmup", type=float, default=float(os.environ.get("WARMUP", 60)),
                    help="seconds after a cell's first step that are left out of the latency (60)")
    ap.add_argument("--print", action="store_true", help="print the tables")
    ap.add_argument("--plots", action="store_true", help="write plots/*.png")
    a = ap.parse_args()
    out = a.out or a.run_dir
    paths = sorted(glob.glob(f"{a.run_dir}/eng_*/result.json"))
    if not paths:
        sys.exit(f"no eng_*/result.json under {a.run_dir}")
    runs = []
    if os.path.exists(f"{a.run_dir}/run.json"):
        runs = json.load(open(f"{a.run_dir}/run.json"))
    cells = []
    for p in paths:
        try:
            cells.append(summarize(p, a.warmup, runs))
        except (KeyError, ValueError, IndexError, ZeroDivisionError) as e:
            print(f"skipping {p}: {e!r}", file=sys.stderr)
    if not cells:
        sys.exit("no usable cell")
    groups = build(cells)
    fd = findings(groups)
    for c in cells:
        del c["_steady"]
    os.makedirs(out, exist_ok=True)
    json.dump(cells, open(f"{out}/all_results.json", "w"), indent=1)
    report = {"summary": {"cells": len(cells), "groups": len(groups), "warmup_s": a.warmup,
                          "hosts": sorted({c["host"]["hostname"] for c in cells if c["host"]["hostname"]}),
                          "kernels": sorted({c["host"]["kernel"] for c in cells if c["host"]["kernel"]})},
              "groups": groups, "findings": fd}
    json.dump(report, open(f"{out}/analysis_report.json", "w"), indent=1)
    print(f"{len(cells)} cells, {len(groups)} workload and engine groups -> {out}/all_results.json, analysis_report.json")
    if a.print:
        print_report(groups)
        print()
    for f in fd:
        print("  " + f)
    if a.plots:
        for f in plots(groups, f"{out}/plots"):
            print("  " + f)


if __name__ == "__main__":
    main()
