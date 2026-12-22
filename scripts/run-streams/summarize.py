#!/usr/bin/env python
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Summarize a concurrency ladder from the store — the headline table.

Reads the SQLite store the CLI would write -- ``$AGENTSYSPERF_STORE_DSN`` when it
is a ``sqlite:`` DSN, else ``$AGENTSYSPERF_HOME/results.db`` -- and only that. Nothing here recomputes a number the
run did not persist, because the point of a ladder is that the curve must be
re-derivable from stored rows alone.

WHY THE AGGREGATION IS NOT OBVIOUS
``run-streams`` writes **one ``runs`` row per task**, not one per ladder point:
``--run-id w0_n4`` is a *base* and rows come out as ``w0_n4_s{slot}_{task}``. No
stored field holds a point's own wall clock, so it is derived as
``max(end_time) - min(start_time)`` over the group. ``spans.end_ts_us`` is 0 in
every stored row, so spans cannot be used for this.

UNITS, STATED BECAUSE MIXING THEM IS THE RECORDED FAILURE MODE HERE
* ``l1``        -> the **harness process** on the driver host. ``cpu_time_s`` is
                   CPU-seconds. This approximates the driver's per-task CPU
                   cost, without a proper per-task denominator.
* ``l1_system`` -> the **node**. ``cpu_avg``/``cpu_peak`` are **percent of ALL
                   logical CPUs** (probe.py:172 computes
                   ``100*(1-idle/total)``), so on a 384-logical host 1.0 % is
                   ~3.84 logical CPUs. Reported both ways below.
                   When the driver host is also the control plane and hosts
                   every router replica, this is node_cpu(MIXED) and must
                   never be read as driver cost.
* ``cgroup_cpu``-> the **task's own container** on the worker. ``cpu_seconds``
                   is the per-task figure the curve is actually about, and
                   ``quota_cores`` is 1.0 per task, so ``quota_fill_pct`` says
                   how much of its one allowed CPU a task used.
* ``power``     -> **host package** watts, node-scoped like l1_system.

Every point below is ``llm_wait=stripped`` when the ladder ran with --replay:
inject_latency defaults to False and run_driver never passes it, so the
fixture's recorded model wait is discarded. These are harness+provisioning
numbers, not live-workload numbers.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections import defaultdict

PREFIX = os.environ.get("RUN_PREFIX", "w0")
#: Set to a second prefix to print a before/after table instead of one ladder.
#: A change is reported as before/after, never as "it works".
BASELINE_PREFIX = os.environ.get("BASELINE_PREFIX", "")
_N_RE = re.compile(r"_n(\d+)(?:_s\d+_|$)")
#: Mirrors orchestrator.NODE_WINDOW_SUFFIX. Duplicated rather than imported so
#: this script stays runnable against a store written by another checkout.
NODE_WINDOW_SUFFIX = "__nodewindow"


def _point_of(run_id: str) -> int | None:
    m = _N_RE.search(run_id)
    return int(m.group(1)) if m else None


def _collect(con, prefix: str):
    """Per-point rows for one ladder, plus its point -> run-id index.

    Returns ``(rows, ids_by_n)``, or ``(None, None)`` when the prefix matches
    nothing usable — the caller prints the reason.
    """
    runs = [r for r in con.execute(
        "SELECT run_id, start_time, end_time, total_tasks, passed_tasks, metadata "
        "FROM runs WHERE run_id LIKE ?", (prefix + "%",))]
    if not runs:
        print(f"no runs matching {prefix!r}")
        return None, None

    pts: dict[int, dict] = defaultdict(lambda: {"runs": [], "slots": None})
    for r in runs:
        # The parent's node-window row is NOT a task. run-streams
        # writes one runs row per task, so counting this one would inflate the task
        # count and silently skew every per-task average derived from it.
        if str(r["run_id"]).endswith(NODE_WINDOW_SUFFIX):
            continue
        n = _point_of(r["run_id"])
        if n is None:
            continue
        pts[n]["runs"].append(r)
        if pts[n]["slots"] is None:
            try:
                ss = (json.loads(r["metadata"]) or {}).get("stream_scheduling") or {}
                pts[n]["slots"] = ss.get("requested_slots")
            except Exception:  # noqa: BLE001 — metadata is provenance, not control flow  # nosec B110
                pass

    if not pts:
        print(f"{len(runs)} run(s) matched {prefix!r} but none carry a _n<N> point id")
        return None, None

    rows = []
    for n in sorted(pts):
        group = pts[n]["runs"]
        ids = [r["run_id"] for r in group]
        qmarks = ",".join("?" * len(ids))

        starts = [r["start_time"] for r in group if r["start_time"]]
        ends = [r["end_time"] for r in group if r["end_time"]]
        wall = (max(ends) - min(starts)) if starts and ends else 0

        # B608 in this function: the f-strings splice only `qmarks` (a "?"
        # placeholder list) and `col`, a column name from this file's own
        # literals; every value travels as a bound parameter.
        tr = list(con.execute(
            f"SELECT task_id, passed, duration_s, elapsed_s, error "  # nosec B608
            f"FROM task_results WHERE run_id IN ({qmarks})", ids))
        ntasks = len(tr) or len(group)
        failed = sum(1 for t in tr if t["error"])
        passed = sum(1 for t in tr if t["passed"])
        ran = ntasks - failed

        # qmarks/ids bound as defaults, not closed over: they are loop variables,
        # and a closure that reads them late would silently query the WRONG point
        # if this call ever moved out of the iteration.
        def agg(layer, col, _qmarks=qmarks, _ids=ids):
            return [r[0] for r in con.execute(
                f"SELECT {col} FROM measurements WHERE run_id IN ({_qmarks}) AND layer=?",  # nosec B608
                (*_ids, layer)) if r[0] is not None]

        # Driver CPU per task. **Not** a sum over l1 rows: l1 emits one row per SPAN
        # and the spans are nested, so a flat sum counts the same driver CPU two or
        # three times. Measured on one regex-chess task at N=8: task-level span 1.12 CPU-s,
        # flat sum over its 13 rows 2.40 CPU-s — a **2.14x overstatement** — with
        # `admit` 0.320 visibly containing `admit_provision` 0.300.
        #
        # ``measurements.span_id`` is a path (``terminal-bench/regex-chess``,
        # ``…/admit``, ``…/admit/provision``), so the task-level row is the one
        # whose span_id is a PREFIX of every other span_id in that run. That is
        # prefix containment, not slash counting — task ids contain a slash
        # themselves — and ``spans.parent_span_id IS NULL`` agrees with it
        # (``kind=agent_step``, ``node=task``).
        drv_cpu = 0.0
        for rid_one in ids:
            rows_l1 = [
                (sid, cpu) for sid, cpu in con.execute(
                    "SELECT span_id, cpu_time_s FROM measurements "
                    "WHERE run_id=? AND layer='l1' AND cpu_time_s IS NOT NULL",
                    (rid_one,))
            ]
            if not rows_l1:
                continue
            root = min((sid for sid, _ in rows_l1), key=len)
            if not all(sid == root or sid.startswith(root + "/") for sid, _ in rows_l1):
                # Not a single tree — refuse rather than pick one, because a wrong
                # root silently halves or doubles the metric this phase exists for.
                print(f"  WARNING: {rid_one}: l1 span_ids do not form one tree; "
                      f"driver CPU skipped for it", file=sys.stderr)
                continue
            drv_cpu += next(cpu for sid, cpu in rows_l1 if sid == root)
        drv_rss = max(agg("l1", "rss_kb_peak"), default=0) / 1024.0

        cg_cpu = node_cpu_avg = node_cpu_pk = node_mem = pwr = thr = 0.0
        cg_rows = [json.loads(r[0]) for r in con.execute(
            f"SELECT payload FROM measurements WHERE run_id IN ({qmarks}) AND layer='cgroup_cpu'",  # nosec B608
            ids)]
        if cg_rows:
            cg_cpu = sum(p.get("cpu_seconds", 0.0) for p in cg_rows)
            thr = max((p.get("throttled_period_pct", 0.0) for p in cg_rows), default=0.0)
        # Node layers may live on the PARENT's window row rather than
        # on the task rows. Prefer the window: it covers the whole point once, with
        # the lease held by one process, instead of whichever worker won it. Fall
        # back to task rows so ladders taken before the window existed still read.
        window_id = f"{PREFIX}_n{n}{NODE_WINDOW_SUFFIX}"
        sys_rows = [json.loads(r[0]) for r in con.execute(
            "SELECT payload FROM measurements WHERE run_id=? AND layer='l1_system'",
            (window_id,))]
        node_src = "window"
        if not sys_rows:
            node_src = "tasks"
            sys_rows = [json.loads(r[0]) for r in con.execute(
                f"SELECT payload FROM measurements WHERE run_id IN ({qmarks}) AND layer='l1_system'",  # nosec B608
                ids)]
        if sys_rows:
            ca = [p["cpu_avg"] for p in sys_rows if p.get("cpu_avg") is not None]
            cp = [p["cpu_peak"] for p in sys_rows if p.get("cpu_peak") is not None]
            mm = [p["mem_used_mb_max"] for p in sys_rows if p.get("mem_used_mb_max") is not None]
            node_cpu_avg = sum(ca) / len(ca) if ca else 0.0
            node_cpu_pk = max(cp, default=0.0)
            node_mem = max(mm, default=0.0)
        pw_rows = [json.loads(r[0]) for r in con.execute(
            "SELECT payload FROM measurements WHERE run_id=? AND layer='power'", (window_id,))]
        if not pw_rows:
            pw_rows = [json.loads(r[0]) for r in con.execute(
                f"SELECT payload FROM measurements WHERE run_id IN ({qmarks}) AND layer='power'", ids)]  # nosec B608
        if pw_rows:
            aw = [p["avg_power_w"] for p in pw_rows if p.get("avg_power_w") is not None]
            pwr = sum(aw) / len(aw) if aw else 0.0

        # Unrecorded stays unknown: a hardcoded count is one SKU's, and busyCPU
        # scaled by it reads as a measurement on every other.
        logical = (sys_rows[0].get("logical_cpus") if sys_rows else None) or None

        rows.append({
            "N": n, "slots": pts[n]["slots"], "tasks": ntasks, "ran": ran,
            "failed": failed, "passed": passed, "wall": wall,
            "thru": (ntasks / wall * 3600) if wall else 0.0,
            "drv_cpu_per_task": (drv_cpu / ntasks) if ntasks else 0.0,
            "drv_rss_mb": drv_rss,
            "cg_cpu_per_ran": (cg_cpu / ran) if ran else 0.0,
            "node_cpu_pct": node_cpu_avg, "node_cpu_pk": node_cpu_pk,
            "node_cpu_busy": (node_cpu_avg / 100.0 * logical) if logical else float("nan"),
            "node_mem_gb": node_mem / 1024.0, "power_w": pwr, "throttle_pct": thr,
            "logical": logical, "node_src": node_src,
        })

    return rows, {n: [r["run_id"] for r in pts[n]["runs"]] for n in pts}


def _print_table(rows: list[dict], prefix: str) -> None:
    print(f"Ladder — prefix {prefix!r}   (llm_wait=stripped if run with --replay)")
    print()
    h = (f"{'N':>3} {'task':>5} {'ran':>4} {'fail':>5} {'pass':>5} {'wall_s':>7} "
         f"{'tasks/h':>8} {'drvCPUs/task':>13} {'ctrCPUs/task':>13} "
         f"{'nodeCPU%':>9} {'busyCPU':>8} {'nodeMemGB':>10} {'pkgW':>6} {'thr%':>5}")
    print(h)
    print("-" * len(h))
    for r in rows:
        print(f"{r['N']:>3} {r['tasks']:>5} {r['ran']:>4} {r['failed']:>5} {r['passed']:>5} "
              f"{r['wall']:>7} {r['thru']:>8.1f} {r['drv_cpu_per_task']:>13.2f} "
              f"{r['cg_cpu_per_ran']:>13.2f} {r['node_cpu_pct']:>9.2f} "
              f"{r['node_cpu_busy']:>8.1f} {r['node_mem_gb']:>10.1f} "
              f"{r['power_w']:>6.0f} {r['throttle_pct']:>5.1f}")
    print()
    # A speedup across points with DIFFERENT task sets is not a speedup, it is a
    # ratio of two unrelated workloads. Refusing beats printing it: the whole
    # reason a ladder exists is that a plausible-looking false curve is worse than none.
    counts = {r["tasks"] for r in rows}
    if len(counts) > 1:
        print("HEADLINE: REFUSED — the points do not share one task set "
              f"(task counts: {sorted(counts)}).")
        print("  eta(N) and any speedup would divide two different workloads. Re-run the")
        print("  ladder with one task list across every N (scripts/run-streams/ladder.sh does this).")
        print("  The per-point columns above are still valid on their own.")
    elif len(rows) < 2:
        print("HEADLINE: only one point — no curve yet.")
    else:
        print("HEADLINE — is the marginal cost per added agent flat?")
        base = rows[0]
        for r in rows:
            dv = (r["drv_cpu_per_task"] / base["drv_cpu_per_task"]) if base["drv_cpu_per_task"] else 0.0
            ct = (r["cg_cpu_per_ran"] / base["cg_cpu_per_ran"]) if base["cg_cpu_per_ran"] else 0.0
            sp = (base["wall"] / r["wall"]) if r["wall"] else 0.0
            eff = sp / (r["N"] / base["N"]) if r["N"] else 0.0
            flag = ""
            if r["failed"] != base["failed"]:
                flag = "  <- differing exec-failure count; wall clock not comparable"
            print(f"  N={r['N']:<3} speedup_vs_N{base['N']}={sp:5.2f}x  "
                  f"efficiency={eff*100:5.1f}%  driverCPU/task={dv:5.2f}x  "
                  f"containerCPU/task={ct:5.2f}x{flag}")
        print()
        print("  efficiency = speedup / (N/N_base). 100% is perfect scaling; a falling value is")
        print("  the marginal cost of an added agent showing up. driverCPU/task and")
        print("  containerCPU/task rising above 1.00x is dCost/dN > 0 directly.")
    print()
    print("  drvCPUs/task = layer 'l1', HARNESS PROCESS on the driver host. Approximates the")
    print("                 driver's per-task CPU cost.")
    print("  ctrCPUs/task = layer 'cgroup_cpu', the TASK'S OWN CONTAINER on the worker,")
    print("                 averaged over tasks that ran. quota_cores is 1.0 per task.")
    print(f"  nodeCPU%     = layer 'l1_system', percent of ALL {rows[0]['logical'] or '(unrecorded: busyCPU=nan)'} logical CPUs on the")
    print("                 driver host = MIXED (driver + every router replica + control plane).")
    print("                 busyCPU is that percent expressed as logical CPUs.")
    print("  nodeMemGB    = mem_used_mb_max on the driver host, same MIXED scope.")
    print("  pkgW         = host package watts, node-scoped. thr% = worst CFS throttled_period_pct.")


def main() -> int:
    from agentsysperf.home import sqlite_store_path

    db = sqlite_store_path()
    if db is None:
        # The run wrote to Postgres; the local file holds whatever an older run
        # left. Summarizing it would print a plausible table for the wrong data.
        print("AGENTSYSPERF_STORE_DSN is a Postgres store, but this script reads only "
              "a SQLite file; refusing rather than summarizing stale rows.", file=sys.stderr)
        return 2
    if not os.path.exists(db):
        print(f"no store at {db}", file=sys.stderr)
        return 1
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    rows, ids_by_n = _collect(con, PREFIX)
    if rows is None:
        return 0
    _print_table(rows, PREFIX)
    _provision_attribution(con, ids_by_n, rows)
    _slot_occupancy(con, ids_by_n)

    if BASELINE_PREFIX:
        base_rows, base_ids = _collect(con, BASELINE_PREFIX)
        if base_rows:
            _print_compare(base_rows, rows, BASELINE_PREFIX, PREFIX)
            print()
            print(f"Baseline ladder ({BASELINE_PREFIX!r}) provisioning stages, for reference:")
            _provision_attribution(con, base_ids, base_rows)
    return 0


def _print_compare(before: list[dict], after: list[dict],
                   before_name: str, after_name: str) -> None:
    """Before/after at each shared N.

    Refuses the comparison where the two ladders did not run the same amount of
    work, for the same reason the eta guard does: a ratio of two different
    workloads is not a speedup.
    """
    b = {r["N"]: r for r in before}
    a = {r["N"]: r for r in after}
    shared = sorted(set(b) & set(a))
    print()
    print(f"BEFORE/AFTER — {before_name!r} -> {after_name!r}")
    if not shared:
        print("  no shared N values; nothing comparable")
        return
    h = (f"  {'N':>3} {'wall_s':>15} {'tasks/h':>15} {'drvCPUs/task':>17} "
         f"{'ctrCPUs/task':>17} {'fail':>9}")
    print(h)
    print("  " + "-" * (len(h) - 2))
    mismatched = []
    for n in shared:
        if b[n]["tasks"] != a[n]["tasks"]:
            mismatched.append(n)
            continue
        def pair(key, fmt="{:.2f}"):
            x, y = b[n][key], a[n][key]
            d = ((y - x) / x * 100) if x else 0.0
            return f"{fmt.format(x)}->{fmt.format(y)} ({d:+.0f}%)"
        print(f"  {n:>3} {pair('wall', '{:.0f}'):>15} {pair('thru', '{:.0f}'):>15} "
              f"{pair('drv_cpu_per_task'):>17} {pair('cg_cpu_per_ran'):>17} "
              f"{str(b[n]['failed']) + '->' + str(a[n]['failed']):>9}")
    if mismatched:
        print(f"  SKIPPED N={mismatched}: the two ladders ran different task counts there,")
        print("  so any ratio would divide two different workloads.")
    print()
    print("  drvCPUs/task falling means the change removed harness cost. ctrCPUs/task should")
    print("  NOT move — it is the task's own work, and a change there means something")
    print("  altered the workload rather than the harness.")


def _slot_occupancy(con, ids_by_n: dict[int, list[str]]) -> None:
    """Dispatch starvation, DERIVED from stored rows — no new instrumentation.

    The result dict is **closed** at 17 keys, so a per-worker idle
    counter cannot be added to it. It does not need to be: each task has its own
    ``runs`` row with ``start_time``/``end_time`` and its slot index is in the
    run_id (``…_s<slot>_<task>``), so a slot's timeline reconstructs exactly.
    Zero cost in the hot path, and it works retroactively on ladders already run.

    The question is whether dispatch is on the curve. The discriminator is
    **which kind** of idleness a slot shows:

    * ``gaps`` — idle BETWEEN two of its own tasks. Work existed and this slot
      could not take it. That is the signature of dispatch starvation (fixed
      pre-enqueued per-size queues, no work stealing).
    * ``tail`` — idle after its last task, because the task set ran out. That is
      task-set exhaustion, a property of the experiment, **not** of the dispatcher.
    * ``head`` — idle before its first task, i.e. launch/stagger cost.

    Conflating tail with gaps would send someone to fix a dispatcher that is
    behaving correctly.
    """
    from collections import defaultdict

    slot_re = re.compile(r"_s(\d+)_")
    ns = sorted(ids_by_n)
    out = []
    for n in ns:
        ids = ids_by_n[n]
        if not ids:
            continue
        qmarks = ",".join("?" * len(ids))
        rows = []
        for rid, st, en in con.execute(
                f"SELECT run_id, start_time, end_time FROM runs WHERE run_id IN ({qmarks})",  # nosec B608
                ids):
            m = slot_re.search(rid or "")
            if m and st and en:
                rows.append((int(m.group(1)), st, en))
        if not rows:
            continue
        t0 = min(s for _, s, _ in rows)
        t1 = max(e for _, _, e in rows)
        wall = t1 - t0
        per: dict = defaultdict(list)
        for sid, s, e in rows:
            per[sid].append((s, e))
        # The discriminator that actually matters: was there UN-STARTED work while
        # a slot sat idle? Splitting idleness into gaps/tail is not enough — a slot
        # that cannot steal another size class's work idles *after its own last
        # task*, so cross-size starvation (no work stealing) would be
        # filed as "tail" and read as harmless exhaustion. Work is pending until
        # the last task starts, so idle time overlapping [t0, last_start) is
        # starvation regardless of where in the slot's timeline it falls.
        # BLIND SPOT, guarded rather than ignored: a task that never STARTED has no
        # runs row, so work still pending when a run is aborted is invisible and
        # `last_start` under-estimates the pending window. Measured on a killed
        # mixed-size point: three slots idled ~1119 s each while a size-4 task sat
        # un-started, and this derivation scored 1 s of starvation because that task
        # had no row.
        last_start = max(s for _, s, _ in rows)
        busy = head = gaps = tail = starved = 0
        for iv in per.values():
            iv.sort()
            busy += sum(e - s for s, e in iv)
            head += iv[0][0] - t0
            tail += t1 - iv[-1][1]
            gaps += sum(iv[i + 1][0] - iv[i][1] for i in range(len(iv) - 1))
            idle = [(t0, iv[0][0])] + \
                   [(iv[i][1], iv[i + 1][0]) for i in range(len(iv) - 1)] + \
                   [(iv[-1][1], t1)]
            for a, b in idle:
                lo, hi = max(a, t0), min(b, last_start)
                if hi > lo:
                    starved += hi - lo
        cap = wall * len(per) or 1
        out.append((n, len(per), wall, busy, busy / cap * 100, head, gaps, tail,
                    starved))

    if not out:
        return
    print()
    print("SLOT OCCUPANCY — dispatch starvation (derived from stored rows)")
    h = (f"  {'N':>3} {'slots':>6} {'wall':>6} {'busy':>7} {'occupancy':>10} "
         f"{'head':>6} {'gaps':>6} {'tail':>7} {'STARVED':>8}")
    print(h)
    print("  " + "-" * (len(h) - 2))
    for n, nslots, wall, busy, occ, head, gaps, tail, starved in out:
        print(f"  {n:>3} {nslots:>6} {wall:>5}s {busy:>6}s {occ:>9.1f}% "
              f"{head:>5}s {gaps:>5}s {tail:>6}s {starved:>7}s")
    tot_tail = sum(o[7] for o in out)
    tot_gaps = sum(o[8] for o in out)      # STARVED is the real signal, not gaps
    print()
    print(f"  STARVED total {tot_gaps}s (idle while work was un-started) vs "
          f"tail-after-exhaustion {tot_tail}s.")
    if tot_gaps <= max(2, tot_tail // 20):
        print("  => gaps are negligible: NO dispatch starvation. A slot never waited")
        print("     while work was available, so dispatch is not on this curve.")
    else:
        print("  => gaps are material: work existed that an idle slot could not take.")
        print("     That is dispatch starvation, and the dispatcher is on the curve.")
    print()
    print("  LIMIT: only tasks that STARTED have rows, and the store keeps no record of")
    print("  the intended task list — so an aborted run is indistinguishable here from a")
    print("  short one, and its STARVED is UNDER-reported. Measured: a killed mixed-size")
    print("  point left 3 slots idle ~1119 s each while a size-4 task sat un-started, and")
    print("  this scored 1 s. Only read a point whose task count matches what you launched.")
    print("  CAVEAT: this rules out starvation only WITHIN a size class. The specific")
    print("  failure is no work stealing ACROSS sizes, which cannot appear in a")
    print("  single-size task set — and a single size is what makes N=1 admissible")
    print("  (resources.py refuses slot_count < distinct sizes). A mixed-size point at")
    print("  N>=2 is required to close the other half.")


def _provision_attribution(con, ids_by_n: dict[int, list[str]], rows: list[dict]) -> None:
    """Attribute the per-task slowdown to a provisioning stage.

    The tables already carry this — ``environment_provision_stages`` records one
    timed row per stage per provision (``cr_create``, ``image_ready``,
    ``runtime_ready``, ``sdk_connect``) from ``SandboxPodEnvironment._timed_stage``.
    Nothing was reading it per-N, which is why "tasks wait 1.35x longer" could be
    measured without being *attributed*.
    """
    from collections import defaultdict

    # Match on the EXACT run ids of this ladder, never a LIKE pattern. A pattern
    # such as "%_n4_s%" also matches every other ladder that ever ran an N=4 point
    # (w0c, w0d, w0_n4 ...) and silently averages them together — it produced an
    # "image_ready 35714 ms" that contradicted a direct query, which is how the
    # bug was caught.
    ns = sorted(ids_by_n)
    agg: dict[tuple[int, str], list[float]] = defaultdict(list)
    for n in ns:
        ids = ids_by_n[n]
        if not ids:
            continue
        qmarks = ",".join("?" * len(ids))
        for name, us in con.execute(
            f"SELECT s.name, s.duration_us FROM environment_provision_stages s "  # nosec B608 (qmarks only)
            f"JOIN environment_provisions p ON p.provision_id = s.provision_id "
            f"WHERE p.run_id IN ({qmarks})", ids):
            if us is not None:
                agg[(n, name)].append(us / 1000.0)
    if not agg:
        return

    stages = sorted({k[1] for k in agg})
    print()
    print("PROVISIONING STAGE BREAKDOWN — where the added wall clock goes (mean ms/task)")
    head = f"  {'stage':<16}" + "".join(f"{('N=' + str(n)):>9}" for n in ns) + f"{'N_hi/N_lo':>11}"
    print(head)
    print("  " + "-" * (len(head) - 2))
    lo, hi = ns[0], ns[-1]
    deltas: list[tuple[str, float]] = []
    for st in stages:
        row = f"  {st:<16}"
        for n in ns:
            v = agg.get((n, st))
            row += f"{(sum(v) / len(v)):>9.0f}" if v else f"{'-':>9}"
        a, b = agg.get((lo, st)), agg.get((hi, st))
        if a and b:
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            row += f"{(mb / ma if ma else 0):>10.2f}x"
            deltas.append((st, (mb - ma) / 1000.0))
        print(row)

    tasks = rows[-1]["tasks"] if rows else 0
    if deltas and tasks:
        deltas.sort(key=lambda kv: -kv[1])
        total = sum(d for _s, d in deltas if d > 0) * tasks
        print()
        print(f"  Attributed growth from N={lo} to N={hi}, x{tasks} tasks:")
        for st, d in deltas:
            if abs(d) < 0.001:
                continue
            print(f"    {st:<16} {d * tasks:+7.1f} s")
        print(f"    {'TOTAL':<16} {total:+7.1f} s of added provisioning wall clock")
        print("  Compare against the measured rise in the sum of per-task durations: a")
        print("  provisioning stage that grows with N is a CLUSTER-side serialization")
        print("  point, not driver Python — and no driver-side change touches it.")


if __name__ == "__main__":
    sys.exit(main())
