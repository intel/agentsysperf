#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Push per-rung run-streams ladder aggregates to the Pushgateway, for Grafana.

    .venv/bin/python scripts/run-streams/push_ladder_aggregates.py \
        --docker rs3_docker_master1,netfix_docker --k8s rs2_k8s_master1 \
        --pushgateway http://<asp-pushgateway ClusterIP>:9091 [--dry-run]

Reads the SQLite store only, read-only. Ladder rows come from summarize.py's
_collect (loaded the way compare_backends.py loads it), so the dashboard, the CLI
table and the HTML report cannot disagree on tasks/wall/busyCPU/throttle. The
orchestrator/execution/verification/model/failed_exec split and the ΣO/ΣE ratio
come from time_split.py's load_tasks, for the same reason. Phase means are the
same as compare_backends.py's.

One push per ladder group, HTTP PUT to
``{pgw}/metrics/job/agentsysperf_ladder/ladder/<backend>_<mode>``: PUT replaces
the whole group, so a rerun overwrites rather than accumulates, and a rung that
was dropped from the prefixes disappears from the dashboard.

Every series carries backend, n (a STRING label — the dashboard converts it to a
number before sorting) and mode=replay_ladder|serial_live. ``--serial
<run_id>=<backend>`` adds one ``agentsysperf run`` run (all tasks in one run_id,
one task at a time) as n="1", mode=serial_live.

PROXY: the Pushgateway is a ClusterIP and urllib ignores CIDR entries in
no_proxy, so put the literal IP in no_proxy (``no_proxy=$no_proxy,10.233.x.y``)
or the corporate proxy swallows the PUT.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sqlite3
import statistics
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from agentsysperf.safe_url import require_http_url  # noqa: E402

JOB = "agentsysperf_ladder"
#: time_split.py bucket -> component label. Its five buckets sum to T; F (execs
#: that raised or hit the 120 s command_timeout, exit_code=-1) is kept out of E.
SPLIT = {"O": "orchestrator", "E": "execution", "V": "verification", "M": "model",
         "F_s": "failed_exec"}

HELP = {
    "tasks_per_hour": "Executed task runs per hour of rung wall clock (ran / wall * 3600).",
    "tasks": "Task runs in the rung by status (failed = harness error, ran = total - failed).",
    "wall_seconds": "Rung wall clock, max(end_time) - min(start_time) over its task runs.",
    "phase_seconds": "Mean seconds per task in the admit/agent/commit l1 span.",
    "time_split_seconds": "Mean seconds per task by component (time_split.py); the five sum to the task span.",
    "orch_exec_ratio": "Sum of orchestrator seconds over sum of execution seconds over the rung (time_split.py R).",
    "provision_stage_seconds": "Mean seconds per provision in each environment_provision_stages stage.",
    "node_busy_cpus": "Driver-host l1_system cpu_avg as logical CPUs (MIXED: driver + routers + control plane).",
    "throttle_pct": "Worst CFS throttled_period_pct over the rung's task cgroup_cpu rows.",
    "window_start_timestamp_seconds": "min(start_time) over the rung's runs, unix seconds.",
    "window_end_timestamp_seconds": "max(end_time) over the rung's runs, unix seconds.",
    "info": "Provenance of the rung; value is always 1.",
}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"rs_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _phases(con, rid: str) -> list[dict]:
    """admit/agent/commit seconds of every task inside one run (None if absent).

    compare_backends._phases takes the shortest span id as the one root, which
    holds for run-streams (one task per run) but not for an ``agentsysperf run``
    run holding all ten; roots come from task_results here so both read. A task
    without a phase span (it failed earlier) is skipped for that phase's mean,
    as compare_backends does.
    """
    dur = {sid: us / 1e6 for sid, us in con.execute(
        "SELECT span_id, duration_us FROM measurements "
        "WHERE run_id=? AND layer='l1' AND duration_us IS NOT NULL", (rid,))}
    if not dur:
        return []
    roots = [t for (t,) in con.execute("SELECT task_id FROM task_results WHERE run_id=?", (rid,))
             if t in dur] or [min(dur, key=len)]
    return [{p: dur.get(f"{root}/{p}") for p in ("admit", "agent", "commit")} for root in roots]


def _rung_extras(ts, con, ids: list[str]) -> dict:
    """Everything the dashboard needs that summarize's row does not carry."""
    q = ",".join("?" * len(ids))
    ex: dict = {}
    ph = [t for rid in ids for t in _phases(con, rid)]
    ex["phase"] = {p: statistics.fmean(v) for p in ("admit", "agent", "commit")
                   if (v := [t[p] for t in ph if t[p] is not None])}
    # time_split's partition, so this and its CSVs/PNGs agree. Tasks that never
    # reached /commit carry no split and are left out of the means, as there.
    split, _skipped = ts.load_tasks(con, ids)
    if split:
        ex["split"] = {name: statistics.fmean(r[k] for r in split) for k, name in SPLIT.items()}
        se = sum(r["E"] for r in split)
        ex["ratio"] = sum(r["O"] for r in split) / se if se else float("nan")
    st: dict[str, list[float]] = defaultdict(list)
    # B608 below: the f-strings splice only `q`, a "?" placeholder list; every
    # value travels as a bound parameter.
    for name, us in con.execute(
            f"SELECT s.name, s.duration_us FROM environment_provision_stages s "  # nosec B608
            f"JOIN environment_provisions p ON p.provision_id = s.provision_id "
            f"WHERE p.run_id IN ({q})", ids):
        if us is not None:
            st[name].append(us / 1e6)
    ex["stages"] = {k: statistics.fmean(v) for k, v in st.items()}
    ex["window"] = tuple(con.execute(
        f"SELECT min(start_time), max(end_time) FROM runs WHERE run_id IN ({q})", ids).fetchone())  # nosec B608
    ex["model"] = ",".join(sorted({m for (m,) in con.execute(
        f"SELECT DISTINCT model FROM runs WHERE run_id IN ({q})", ids) if m})) or "unrecorded"  # nosec B608
    return ex


def _ladder(summ, ts, con, backend: str, prefixes: str) -> list[dict]:
    """Rungs of one backend; ``prefixes`` comma-separated, a rung under two is refused."""
    out: dict[int, dict] = {}
    for prefix in [p.strip() for p in prefixes.split(",") if p.strip()]:
        summ.PREFIX = prefix      # _collect reads it for the node-window row id
        rows, ids_by_n = summ._collect(con, prefix)
        if not rows:
            raise SystemExit(f"{backend}: prefix {prefix!r} matched no ladder rows")
        for r in rows:
            ids = ids_by_n[r["N"]]
            # _collect matches with LIKE, where '_' is a wildcard and case is
            # ignored; re-check every id with the exact prefix it was asked for.
            stray = [i for i in ids if not i.startswith(f"{prefix}_n{r['N']}_s")]
            if stray:
                raise SystemExit(f"{backend}: {prefix!r} N={r['N']} picked up foreign run ids, "
                                 f"e.g. {stray[0]!r}")
            if r["N"] in out:
                raise SystemExit(f"{backend}: N={r['N']} appears under more than one prefix in {prefixes!r}")
            r.update(_rung_extras(ts, con, ids), prefix=prefix)
            out[r["N"]] = r
    return [out[n] for n in sorted(out)]


def _serial(ts, con, rid: str) -> dict:
    """One ``agentsysperf run`` run as a single n=1 rung, same fields as a ladder row."""
    run = con.execute("SELECT start_time, end_time FROM runs WHERE run_id=?", (rid,)).fetchone()
    if run is None:
        raise SystemExit(f"--serial: no run {rid!r}")
    tr = list(con.execute("SELECT passed, error FROM task_results WHERE run_id=?", (rid,)))
    wall = (run[1] - run[0]) if run[0] and run[1] else 0
    failed = sum(1 for t in tr if t[1])
    cg = [json.loads(p) for (p,) in con.execute(
        "SELECT payload FROM measurements WHERE run_id=? AND layer='cgroup_cpu'", (rid,))]
    sysr = [json.loads(p) for (p,) in con.execute(
        "SELECT payload FROM measurements WHERE run_id=? AND layer='l1_system'", (rid,))]
    ca = [p["cpu_avg"] for p in sysr if p.get("cpu_avg") is not None]
    logical = (sysr[0].get("logical_cpus") if sysr else None) or None
    r = {"N": 1, "tasks": len(tr), "ran": len(tr) - failed, "failed": failed,
         "passed": sum(1 for t in tr if t[0]), "wall": wall,
         "throttle_pct": max((p.get("throttled_period_pct", 0.0) for p in cg), default=0.0),
         "node_cpu_busy": (statistics.fmean(ca) / 100.0 * logical) if ca and logical else float("nan"),
         "prefix": rid}
    r.update(_rung_extras(ts, con, [rid]))
    return r


def _esc(v) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _exposition(backend: str, mode: str, rows: list[dict], *, fixture: str, llm_wait: str) -> str:
    """Prometheus text format for one ladder group. NaN/None samples are omitted."""
    series: dict[str, list[tuple[dict, float]]] = defaultdict(list)
    for r in rows:
        base = {"backend": backend, "n": str(r["N"]), "mode": mode}

        def add(name, value, _base=base, **extra):
            if value is not None and not (isinstance(value, float) and math.isnan(value)):
                series[name].append(({**_base, **extra}, float(value)))

        add("tasks_per_hour", r["ran"] / r["wall"] * 3600 if r["wall"] else None)
        for status in ("total", "ran", "failed", "passed"):
            add("tasks", r["tasks" if status == "total" else status], status=status)
        add("wall_seconds", r["wall"])
        for p, v in r.get("phase", {}).items():
            add("phase_seconds", v, phase=p)
        for c, v in r.get("split", {}).items():
            add("time_split_seconds", v, component=c)
        add("orch_exec_ratio", r.get("ratio"))
        for s, v in r["stages"].items():
            add("provision_stage_seconds", v, stage=s)
        add("node_busy_cpus", r["node_cpu_busy"])
        add("throttle_pct", r["throttle_pct"])
        add("window_start_timestamp_seconds", r["window"][0])
        add("window_end_timestamp_seconds", r["window"][1])
        add("info", 1, model=r["model"], fixture=fixture, llm_wait=llm_wait)

    lines = []
    for name, samples in series.items():
        full = f"agentsysperf_ladder_{name}"
        lines += [f"# HELP {full} {HELP[name]}", f"# TYPE {full} gauge"]
        for labels, v in samples:
            lab = ",".join(f'{k}="{_esc(x)}"' for k, x in labels.items())
            lines.append(f"{full}{{{lab}}} {v!r}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docker", default="", help="run-id prefix(es) of the Docker ladder, comma-separated")
    ap.add_argument("--k8s", default="", help="run-id prefix(es) of the Kubernetes ladder, comma-separated")
    ap.add_argument("--serial", action="append", default=[], metavar="RUN_ID=BACKEND",
                    help="an 'agentsysperf run' run to push as n=1, mode=serial_live (repeatable)")
    ap.add_argument("--fixture", default="unrecorded",
                    help="replay fixture of the ladders, for the info series (the store does not hold it)")
    ap.add_argument("--pushgateway", default="", help="e.g. http://10.233.x.y:9091")
    ap.add_argument("--dry-run", action="store_true", help="print the exposition text, push nothing")
    args = ap.parse_args()
    if not args.dry_run and not args.pushgateway:
        ap.error("--pushgateway is required unless --dry-run")

    from agentsysperf.home import sqlite_store_path

    db = sqlite_store_path()
    if db is None:
        print("AGENTSYSPERF_STORE_DSN is a Postgres store; this script reads only SQLite.", file=sys.stderr)
        return 2
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    summ, ts = _load("summarize"), _load("time_split")

    # (backend, mode) -> (rows, fixture, llm_wait). Replay ladders run with
    # inject_latency off (ladder.sh), so the recorded model wait is stripped.
    groups: dict[tuple[str, str], tuple[list[dict], str, str]] = {}
    for backend, prefixes in (("docker", args.docker), ("k8s", args.k8s)):
        if prefixes:
            groups[(backend, "replay_ladder")] = (_ladder(summ, ts, con, backend, prefixes),
                                                  args.fixture, "stripped")
    for spec in args.serial:
        rid, sep, backend = spec.rpartition("=")
        if not sep or backend not in ("docker", "k8s"):
            ap.error(f"--serial {spec!r}: expected RUN_ID=docker|k8s")
        if (backend, "serial_live") in groups:
            ap.error(f"--serial: two runs for backend {backend!r} would overwrite one group")
        groups[(backend, "serial_live")] = ([_serial(ts, con, rid)], "none", "live")
    if not groups:
        ap.error("nothing to push: give --docker, --k8s and/or --serial")

    total = 0
    for (backend, mode), (rows, fixture, llm_wait) in groups.items():
        body = _exposition(backend, mode, rows, fixture=fixture, llm_wait=llm_wait)
        n_series = sum(1 for ln in body.splitlines() if ln and not ln.startswith("#"))
        total += n_series
        url = f"{args.pushgateway.rstrip('/')}/metrics/job/{JOB}/ladder/{backend}_{mode}"
        if args.dry_run:
            print(f"# --- would PUT {n_series} series to {url}")
            print(body, end="")
            continue
        req = urllib.request.Request(require_http_url(url), data=body.encode(), method="PUT",
                                     headers={"Content-Type": "text/plain; version=0.0.4"})
        # scheme gated above
        with urllib.request.urlopen(req, timeout=30) as resp:  # nosec B310
            print(f"PUT {url}: HTTP {resp.status}, {n_series} series, "
                  f"N={[r['N'] for r in rows]}", file=sys.stderr)
    print(f"{total} series in {len(groups)} group(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
