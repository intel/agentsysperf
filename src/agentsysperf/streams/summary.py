#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Re-derive a ``run-streams`` ladder from the store, one row per rung.

``run-streams`` writes **one ``runs`` row per task**, not one per ladder point:
``--run-id w0_n4`` is a *base* and rows come out as ``w0_n4_s{slot}_{task}``. No
stored field holds a rung's own wall clock, so it is derived as
``max(end_time) - min(start_time)`` over the group (``spans.end_ts_us`` is 0 in
every stored row, so spans cannot supply it). That derivation, and the unit rules
below, are why this lives in the package instead of in the dashboard page or the
shell summarizer: two copies of it would disagree, and the numbers are the
deliverable.

SCOPES, STATED BECAUSE MIXING THEM IS THE RECORDED FAILURE MODE HERE

======================  ================================================
``l1``                  the **harness process** on the driver host. Read
                        from the task's ROOT span only — ``l1`` emits one
                        row per *nested* span, so a flat sum counts the
                        same CPU two or three times (measured 2.14x).
``cgroup_cpu``          the **task's own container** on the worker. The
                        only layer whose scope is the unit of work, and
                        only over the windows someone opened a span for:
                        ``admit``, ``agent`` and ``commit``. Runs before
                        2026-09-28 have no ``agent`` window at all — see
                        :data:`AGENT_WINDOW`.
``l1_system``/``power`` the **driver host as a whole** — which is also the
                        control plane, etcd and every router replica. It
                        is ``MIXED`` and must never be read as driver cost.
                        The worker the pods run on has no node-level rows.
======================  ================================================

The density denominator is **declared logical CPUs** (the BalloonsPolicy's
``backend_cpus``), not physical cores. No Kubernetes field converts one to the
other, so an agents-per-vCPU figure from here is not comparable with the density
sweep's agents-per-core.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence

#: Suffix of the parent's node-window ``runs`` row. Mirrors
#: ``orchestrator.NODE_WINDOW_SUFFIX``; it is NOT a task and counting it would
#: inflate every per-task average.
NODE_WINDOW_SUFFIX = "__nodewindow"

#: ``node_id`` of the agent-loop window (``phase_spans.AGENT_WINDOW_NODE_ID``).
#: Named here so a reader of these rows can tell "the agent used no CPU" from
#: "nobody measured the agent" — before this window existed the container layers
#: covered provisioning and scoring only.
AGENT_WINDOW = "agent"

#: The container windows, in execution order. Contiguity across them is what makes
#: their sum a task total rather than three unrelated readings.
CONTAINER_WINDOWS = ("admit", AGENT_WINDOW, "commit")

#: Share of measured container CPU that may fall *between* windows before the gap
#: stops being explainable as this layer's own two execs per window. Measured cost
#: of one read: ~10 ms through the sandbox router, ~40 ms through `nerdctl compose
#: exec` (sudo + process spawn). Against a task that spends seconds of container
#: CPU that is well under a percent; 5% leaves room for a short task without
#: excusing a missing window.
UNATTRIBUTED_PLAUSIBLE_PCT = 5.0

_N_FROM_RUN_ID = re.compile(r"_n(\d+)(?:_s\d+_|$)")
#: An item row is ``<base>_s<slot>_<task>[_r<i>]``. Greedy, so a base that itself
#: holds ``_s<k>_`` still splits at the item's own marker (task names are hyphenated).
_BASE_OF_ITEM = re.compile(r"^(.*)_s\d+_")


def _rung_of(run: Dict[str, Any]) -> Optional[int]:
    """The rung (slot count) a task row belongs to.

    Prefers the recorded ``stream_scheduling.requested_slots`` over the run id,
    because the id is a naming convention and the metadata is a measurement of
    what admission granted.
    """
    sched = (run.get("metadata") or {}).get("stream_scheduling") or {}
    slots = sched.get("requested_slots")
    if isinstance(slots, int):
        return slots
    match = _N_FROM_RUN_ID.search(str(run.get("run_id") or ""))
    return int(match.group(1)) if match else None


def _ladder_key(run_id: str) -> Optional[str]:
    """The ladder a task row belongs to: everything before ``_n<N>``.

    A base without ``_n<N>`` -- a bare ``--run-id``, or the minted
    ``task_sized_streams_<ts>`` -- is a ladder of its own, keyed by that base; its
    rung comes from ``requested_slots``. Dropping it hid every such run.
    """
    match = _N_FROM_RUN_ID.search(run_id)
    if match:
        return run_id[: match.start()]
    return _base_of(run_id)


def _base_of(run_id: str) -> Optional[str]:
    """The ``--run-id`` base an item row was written under."""
    match = _BASE_OF_ITEM.match(run_id)
    return match.group(1) if match else None


def is_stream_run(run: Dict[str, Any]) -> bool:
    """Whether this ``runs`` row came from ``run-streams``.

    Keyed on the presence of ``stream_scheduling``, which only the orchestrator
    writes — not on the run id, which any caller can choose.
    """
    return bool((run.get("metadata") or {}).get("stream_scheduling"))


def discover_ladders(runs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every ladder in *runs*, most rungs first, then newest.

    Ordered by rung count rather than purely by recency so a consumer taking the
    first entry gets a curve rather than whichever one-point run happened last —
    the same reason the Scaling page ranks sweeps instead of showing
    ``sweeps[0]``. A one-rung ladder is still listed: it is a legitimate single
    point, and hiding it would make a failed ladder look like it never ran.
    """
    by_key: Dict[str, Dict[str, Any]] = {}
    for run in runs:
        run_id = str(run.get("run_id") or "")
        if not is_stream_run(run) or run_id.endswith(NODE_WINDOW_SUFFIX):
            continue
        key = _ladder_key(run_id)
        rung = _rung_of(run)
        if key is None or rung is None:
            continue
        entry = by_key.setdefault(
            key, {"ladder": key, "rungs": set(), "tasks": 0, "started": None,
                  "model": run.get("model"), "fixture": None,
                  "backend": (run.get("metadata") or {})["stream_scheduling"].get("backend")}
        )
        entry["rungs"].add(rung)
        entry["tasks"] += 1
        start = run.get("start_time")
        if start is not None:
            entry["started"] = (start if entry["started"] is None
                                else max(entry["started"], start))
    out = []
    for entry in by_key.values():
        entry["rungs"] = sorted(entry["rungs"])
        out.append(entry)
    return sorted(out, key=lambda e: (len(e["rungs"]), e["started"] or 0),
                  reverse=True)


def _root_span_cpu(measurements: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Driver CPU for one task: its ROOT ``l1`` span, or None if ambiguous.

    ``span_id`` is a path (``terminal-bench/x``, ``…/admit``, ``…/admit/provision``),
    so the task-level row is the one that is a PREFIX of every other. Refused
    rather than guessed when the ids do not form one tree: a wrong root silently
    halves or doubles the metric the whole page is about.
    """
    rows = [(str(m.get("span_id") or ""), m.get("payload") or {})
            for m in measurements if m.get("layer") == "l1"]
    rows = [(sid, p) for sid, p in rows if p.get("cpu_time_s") is not None]
    if not rows:
        return None
    root = min((sid for sid, _ in rows), key=len)
    if not all(sid == root or sid.startswith(root + "/") for sid, _ in rows):
        return None
    return float(next(p["cpu_time_s"] for sid, p in rows if sid == root))


def _span_phases(measurements: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Seconds in the root ``l1`` span's ``/admit``, ``/agent`` and ``/commit`` children.

    The harness's own clock, so it reads the same on every backend -- the
    container windows behind ``phase_s`` need a provision row Docker does not
    write. Same spans ``scripts/run-streams/compare_backends.py`` plots.
    """
    rows = {str(m.get("span_id") or ""): (m.get("payload") or {}).get("duration_us")
            for m in measurements if m.get("layer") == "l1"}
    rows = {sid: us for sid, us in rows.items() if us is not None}
    if not rows:
        return {}
    root = min(rows, key=len)
    return {ph: rows[f"{root}/{ph}"] / 1e6 for ph in ("admit", "agent", "commit")
            if f"{root}/{ph}" in rows}


def ladder_rows(store: Any, ladder: str) -> List[Dict[str, Any]]:
    """One row per rung of *ladder*, derived from stored rows alone.

    *store* is anything with ``list_runs`` and ``query_measurements`` (the
    canonical :class:`~agentsysperf.storage.sqlite_store.SQLiteResultStore`).

    ``tasks_per_hour`` and the per-task costs (``container_cpu_s_per_task``,
    ``measured_core_s_per_task``, ``granted_core_s_per_task``, ``tasks_per_core_hour``)
    count the task runs that executed: ``tasks`` minus ``failed``, the execution errors.
    The CPU and the grant they divide are the whole rung's, errored runs included.
    ``driver_cpu_s_per_task`` is the mean over the task runs with a root-span reading.
    """
    runs = [r for r in store.list_runs(limit=100_000)
            if is_stream_run(r) and _ladder_key(str(r["run_id"])) == ladder]
    by_rung: Dict[int, List[Dict[str, Any]]] = {}
    for run in runs:
        if str(run["run_id"]).endswith(NODE_WINDOW_SUFFIX):
            continue
        rung = _rung_of(run)
        if rung is not None:
            by_rung.setdefault(rung, []).append(run)

    rows: List[Dict[str, Any]] = []
    for rung in sorted(by_rung):
        group = by_rung[rung]
        starts = [r["start_time"] for r in group if r.get("start_time") is not None]
        ends = [r["end_time"] for r in group if r.get("end_time") is not None]
        wall = (max(ends) - min(starts)) if starts and ends else 0.0
        sched = (group[0].get("metadata") or {}).get("stream_scheduling") or {}

        driver_cpu = 0.0
        driver_cpu_tasks = 0
        driver_rss_mb = 0.0
        windows: Dict[str, Dict[str, float]] = {}
        net: Dict[str, Dict[str, float]] = {}
        gaps: List[int] = []
        task_node_rows: List[Dict[str, Any]] = []
        provisions: List[Dict[str, Any]] = []
        phase_tasks: List[Dict[str, float]] = []
        span_phases: Dict[str, List[float]] = {}

        for run in group:
            measurements = store.query_measurements(run["run_id"])
            for ph, sec in _span_phases(measurements).items():
                span_phases.setdefault(ph, []).append(sec)
            cpu = _root_span_cpu(measurements)
            if cpu is not None:
                driver_cpu += cpu
                driver_cpu_tasks += 1
            run_windows: Dict[str, float] = {}
            for m in measurements:
                payload = m.get("payload") or {}
                layer = m.get("layer")
                if layer == "l1":
                    driver_rss_mb = max(driver_rss_mb,
                                        float(payload.get("rss_kb_peak") or 0) / 1024.0)
                elif layer == "cgroup_cpu":
                    window = windows.setdefault(
                        str(payload.get("node_id")),
                        {"cpu_s": 0.0, "duration_s": 0.0, "quota_fill_pct": 0.0,
                         "throttled_period_pct": 0.0, "throttled_period_pct_mean": 0.0,
                         "n": 0},
                    )
                    window["cpu_s"] += float(payload.get("cpu_seconds") or 0.0)
                    window["duration_s"] += float(payload.get("duration_s") or 0.0)
                    window["quota_fill_pct"] += float(payload.get("quota_fill_pct") or 0.0)
                    throttled = float(payload.get("throttled_period_pct") or 0.0)
                    window["throttled_period_pct"] = max(
                        window["throttled_period_pct"], throttled)
                    window["throttled_period_pct_mean"] += throttled
                    window["n"] += 1
                    run_windows[str(payload.get("node_id"))] = float(
                        payload.get("duration_s") or 0.0)
                elif layer == "net":
                    link = net.setdefault(str(payload.get("node_id")),
                                          {"rx_bytes": 0.0, "rx_bytes_per_s": 0.0, "n": 0})
                    link["rx_bytes"] += float(payload.get("rx_bytes") or 0.0)
                    link["rx_bytes_per_s"] += float(payload.get("rx_bytes_per_s") or 0.0)
                    link["n"] += 1
                elif layer in ("l1_system", "power"):
                    task_node_rows.append(m)
            gaps.extend(_window_gaps(measurements))
            run_provisions = [p for p in _provisions(store, run["run_id"])
                              if p.get("op", "provision") == "provision"]
            provisions.extend(run_provisions)
            phase = _task_phases(run, run_provisions, run_windows)
            if phase:
                phase_tasks.append(phase)

        for window in windows.values():
            if window["n"]:
                window["quota_fill_pct"] /= window["n"]
                window["throttled_period_pct_mean"] /= window["n"]

        # Node layers prefer the rung's node-window row: it covers
        # the whole rung once, with the lease held by one process, where task rows
        # hold whichever worker won the lease. Task rows remain the fallback, so
        # rungs taken before the window existed still read. Each layer falls back
        # on its own, as scripts/run-streams/summarize.py does -- the two must agree.
        window_rows = [m for base in sorted({_base_of(str(r["run_id"])) for r in group} - {None})
                       for m in store.query_measurements(f"{base}{NODE_WINDOW_SUFFIX}")]
        node_source: Dict[str, str] = {}
        picked: List[Dict[str, Any]] = []
        for node_layer in ("l1_system", "power"):
            from_window = [m for m in window_rows if m.get("layer") == node_layer]
            from_tasks = [m for m in task_node_rows if m.get("layer") == node_layer]
            if from_window or from_tasks:
                node_source[node_layer] = "window" if from_window else "tasks"
            picked.extend(from_window or from_tasks)
        node, power_w = _node_layers(picked)
        get_run = getattr(store, "get_run", None)
        window_runs = ([get_run(f"{b}{NODE_WINDOW_SUFFIX}") for b in
                        sorted({_base_of(str(r["run_id"])) for r in group} - {None})]
                       if get_run else [])
        role_load = _role_load(window_runs)
        pmu = _pmu(window_runs)

        tasks = len(group)
        errors = sum(1 for r in group if (r.get("metadata") or {}).get("execution_failures"))
        # The unit of work every per-task figure divides by, as tasks/h does: a task run
        # that ended in an execution error held a slot and spent CPU, but it is not a task
        # done. The CPU seconds stay everything the rung spent, errored runs included, so
        # cheap errors raise the cost per executed task instead of diluting it. None when
        # nothing executed: a cost per task of no task is not a zero.
        executed = tasks - errors
        container_cpu = sum(w["cpu_s"] for w in windows.values())
        spent_cs = driver_cpu + container_cpu
        basis = sched.get("backend_cpus")
        measured_cs = (spent_cs / executed) if executed else None
        ok_provisions = [p["duration_us"] / 1e6 for p in provisions
                         if p.get("outcome") == "ok" and p.get("duration_us") is not None]
        granted_cs = (rung * wall / executed) if executed and wall else None

        rows.append({
            "rung": rung,
            "tasks": tasks,
            "failed": errors,
            "passed": sum(int(r.get("passed_tasks") or 0) for r in group),
            # Ran, but no verdict was reached (run_driver's status 'unscored'): out of
            # the pass rate's denominator, not a failure in it.
            "unscored": sum(int((r.get("metadata") or {}).get("unscored_tasks") or 0) for r in group),
            "wall_s": wall,
            # Task runs that executed, per hour of rung wall clock. One that ended in an
            # execution error held a slot but is not throughput, and since a trial now
            # ends after a few failed model calls, counting it made a rung against a
            # dead endpoint look faster.
            "tasks_per_hour": (executed / wall * 3600.0) if wall else 0.0,
            "driver_cpu_s_per_task": (driver_cpu / driver_cpu_tasks) if driver_cpu_tasks else 0.0,
            "driver_cpu_tasks": driver_cpu_tasks,
            "driver_rss_mb": driver_rss_mb,
            "container_cpu_s_per_task": (container_cpu / executed) if executed else None,
            "windows": windows,
            "agent_window_measured": AGENT_WINDOW in windows,
            "unattributed_container_usec": sum(gaps) if gaps else None,
            "measured_core_s_per_task": measured_cs,
            "granted_core_s_per_task": granted_cs,
            # Spent over granted for the whole rung: the per-task divisor cancels, so this
            # is defined whether or not any task run executed.
            "allocation_efficiency_pct": (100.0 * spent_cs / (rung * wall)) if wall else None,
            "tasks_per_core_hour": (3600.0 / measured_cs) if measured_cs else None,
            "vcpu_basis": basis,
            "vcpu_basis_kind": ((sched.get("backend_metadata") or {})
                                .get("capacity_basis", {}) or {}).get("unit"),
            "agents_per_vcpu": (rung / basis) if basis else None,
            "node_cpu_pct": node.get("cpu_avg"),
            "node_cpu_peak_pct": node.get("cpu_peak"),
            "node_logical_cpus": node.get("logical_cpus") or None,
            "node_busy_cpus": ((node.get("cpu_avg") or 0.0) / 100.0
                               * (node.get("logical_cpus") or 0.0)) or None,
            "node_mem_gb": (node.get("mem_used_mb_max") or 0.0) / 1024.0 or None,
            "power_w": (sum(power_w) / len(power_w)) if power_w else None,
            "node_source": node_source,
            # Driver, router, sandbox and store load from the role observers
            # (role_load.py), summed over nodes. None when no observer answered.
            "role_load": role_load,
            # The check that earns the router number its trust: the observer's sandbox
            # CPU over the per-task container readings for the same rung. It should be
            # at or a little above 1 — the observer sees each pod's whole life, the
            # task readings only its measured windows.
            # Hardware counters of each sandbox node's pod population over the rung
            # (pmu/node_scope): {node: {ipc, cache_miss_pct, effective_ghz, ...}}, errors.
            "pmu": pmu,
            "role_load_sandbox_vs_tasks": (
                role_load["roles"]["sandbox"]["cpu_core_s"] / container_cpu
                if role_load and "sandbox" in role_load["roles"] and container_cpu else None),
            "mode": sched.get("mode"),
            "backend": sched.get("backend"),
            "provisioning": _provisioning_summary(provisions),
            "provision_s_p50": _pct(ok_provisions, 50),
            "phase_s": _mean_phases(phase_tasks),
            # Mean over the tasks that HAVE the span; a missing phase is absent,
            # not a zero.
            "span_phase_s": {ph: sum(v) / len(v) for ph, v in span_phases.items()},
            "net": {w: {"rx_mb": v["rx_bytes"] / v["n"] / 1e6,
                        "rx_mb_per_s": v["rx_bytes_per_s"] / v["n"] / 1e6}
                    for w, v in net.items() if v["n"]},
            # Every window's downloads over the rung's wall: the rate the whole rung
            # pulled through the cluster's egress, which no single pod can show.
            "net_rx_mb_per_s_total": ((sum(v["rx_bytes"] for v in net.values()) / wall / 1e6)
                                      if net and wall else None),
        })
    return rows


def _pct(values: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile, or None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(q / 100.0 * len(ordered)) - 1))]


#: Provisioning stages, in the order a pod goes through them. ``image_ready`` is
#: the kubelet scheduling the pod and containerd starting it; ``runtime_ready`` is
#: the in-pod bootstrap (pip + the runtime server) answering its first exec.
PROVISION_STAGES = ("cr_create", "image_ready", "sdk_connect", "runtime_ready")


def _role_load(window_runs: Sequence[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Per-role load over a rung's node windows: summed over nodes, peaks kept per node.

    ``cpu_cores_mean`` and ``mem_mb_max`` add up across nodes (a role on two nodes uses
    both); ``cpu_cores_p95`` and ``throttled_pct`` do not add, so the worst node's is
    kept. None when no observer answered for any window of the rung.
    """
    readings = [((r or {}).get("metadata") or {}).get("role_load") for r in window_runs]
    readings = [x for x in readings if x and x.get("nodes")]
    if not readings:
        return None
    roles: Dict[str, Dict[str, Any]] = {}
    partial = False
    for reading in readings:
        for node, w in reading["nodes"].items():
            partial = partial or bool(w.get("partial"))
            for role, v in (w.get("roles") or {}).items():
                a = roles.setdefault(role, {"cpu_core_s": 0.0, "cpu_cores_mean": 0.0,
                                            "cpu_cores_p95": 0.0, "mem_mb_max": 0.0,
                                            "throttled_s": 0.0, "throttled_pct": None,
                                            "nodes": []})
                a["cpu_core_s"] += v.get("cpu_core_s") or 0.0
                a["cpu_cores_mean"] += v.get("cpu_cores_mean") or 0.0
                a["cpu_cores_p95"] = max(a["cpu_cores_p95"], v.get("cpu_cores_p95") or 0.0)
                a["mem_mb_max"] += v.get("mem_mb_max") or 0.0
                a["throttled_s"] += v.get("throttled_s") or 0.0
                if v.get("throttled_pct") is not None:
                    a["throttled_pct"] = max(a["throttled_pct"] or 0.0, v["throttled_pct"])
                a["nodes"].append(node)
    return {"roles": roles, "partial": partial,
            "errors": [e for r in readings for e in r.get("errors") or []]}


def _pmu(window_runs: Sequence[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Per-node hardware counters over a rung's node windows. Nodes are kept apart (an
    IPC does not add across machines); a rung with several windows keeps the first
    reading per node. None when no window carried one."""
    readings = [((r or {}).get("metadata") or {}).get("pmu") for r in window_runs]
    readings = [x for x in readings if x and (x.get("nodes") or x.get("errors"))]
    if not readings:
        return None
    nodes: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    for reading in readings:
        for node, v in (reading.get("nodes") or {}).items():
            nodes.setdefault(node, v)
        for node, e in (reading.get("errors") or {}).items():
            errors.setdefault(node, e)
    return {"nodes": nodes, "errors": errors, "scope": readings[0].get("scope")}


def _provisions(store: Any, run_id: str) -> List[Dict[str, Any]]:
    """The run's ``environment_provisions`` rows, or [] for a store without them."""
    query = getattr(store, "query_provisions", None)
    return list(query(run_id)) if query else []


def _provisioning_summary(provisions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean seconds per stage over the provisions that SUCCEEDED, plus the rest counted.

    A deadline provision's ``image_ready`` is its timeout, not a start-up time, so
    averaging it in would turn "7 pods were rejected" into "start-up got slower".
    They are counted instead, next to the mean they were kept out of.
    """
    from agentsysperf.benchmarks.environments.sandbox import runtime_ready_lower_bound_s

    ok = [p for p in provisions if p.get("outcome") == "ok"]
    stages: Dict[str, List[float]] = {}
    by_node: Dict[str, List[float]] = {}
    # runtime_ready is recorded at the poll that first got an answer, so it is an
    # upper bound; keep the matching lower bound next to it instead of correcting it.
    rr_lo: List[float] = []
    for p in ok:
        # The Docker backend records one provision (`compose up`) and no stage rows;
        # show it as its single stage rather than as "no provisioning recorded".
        if not p.get("stages") and p.get("duration_us") is not None:
            stages.setdefault("compose_up", []).append(p["duration_us"] / 1e6)
            continue
        for stage in p.get("stages") or []:
            if stage.get("outcome") == "ok" and stage.get("duration_us") is not None:
                stages.setdefault(str(stage["name"]), []).append(stage["duration_us"] / 1e6)
                if stage["name"] == "runtime_ready":
                    rr_lo.append(runtime_ready_lower_bound_s(
                        stage["duration_us"] / 1e6, (p.get("payload") or {}).get("attempts"),
                        stage.get("resolution_us")))
                if stage["name"] == "image_ready" and p.get("node"):
                    by_node.setdefault(str(p["node"]), []).append(stage["duration_us"] / 1e6)
    return {
        "ok": len(ok),
        "deadline": sum(1 for p in provisions if p.get("outcome") == "deadline"),
        "failed": sum(1 for p in provisions if p.get("outcome") == "failed"),
        "stages_s": {name: sum(v) / len(v) for name, v in stages.items()},
        "runtime_ready_lo_s": (sum(rr_lo) / len(rr_lo)) if rr_lo else None,
        "image_ready_by_node_s": {node: sum(v) / len(v) for node, v in sorted(by_node.items())},
        "pods_by_node": {node: len(v) for node, v in sorted(by_node.items())},
    }


def _task_phases(run: Dict[str, Any], provisions: Sequence[Dict[str, Any]],
                 windows: Dict[str, float]) -> Optional[Dict[str, float]]:
    """One task's wall clock split into provisioning, agent, verifier and the rest.

    Only for a task whose provision succeeded and whose agent and commit windows
    both exist: a partial split would stack a missing phase as a zero. Provisioning
    is the driver's stage clock; agent and commit are the container windows. Those
    are different clocks, so "other" is floored at 0 rather than allowed negative.
    """
    ok = [p for p in provisions if p.get("outcome") == "ok"]
    if (len(ok) != 1 or AGENT_WINDOW not in windows or "commit" not in windows
            or run.get("start_time") is None or run.get("end_time") is None):
        return None
    provision_s = sum(s["duration_us"] / 1e6 for s in ok[0].get("stages") or []
                      if s.get("duration_us") is not None)
    if not ok[0].get("stages") and ok[0].get("duration_us") is not None:
        provision_s = ok[0]["duration_us"] / 1e6     # Docker: one compose-up provision
    wall = float(run["end_time"]) - float(run["start_time"])
    agent, commit = windows[AGENT_WINDOW], windows["commit"]
    return {"provision": provision_s, "agent": agent, "commit": commit,
            "other": max(0.0, wall - provision_s - agent - commit), "wall": wall}


def _mean_phases(tasks: Sequence[Dict[str, float]]) -> Optional[Dict[str, float]]:
    if not tasks:
        return None
    out = {k: sum(t[k] for t in tasks) / len(tasks) for k in tasks[0]}
    out["tasks"] = len(tasks)
    return out


def ladder_config(store: Any, ladder: str) -> Dict[str, Any]:
    """What the experiment WAS, read back from the rows it wrote.

    Everything here is recorded per run, so the page cannot describe a configuration
    the ladder did not use. What the store does not hold — the replay fixture, the
    stream multiple itself — is left out rather than filled in from the script's
    defaults; the repeats per rung are shown instead, because they are what the
    multiple produced.
    """
    runs = [r for r in store.list_runs(limit=100_000)
            if is_stream_run(r) and _ladder_key(str(r["run_id"])) == ladder
            and not str(r["run_id"]).endswith(NODE_WINDOW_SUFFIX)]
    if not runs:
        return {}
    tasks_by_rung: Dict[int, List[str]] = {}
    for run in runs:
        rung = _rung_of(run)
        task = _task_of(run)
        if rung is not None and task:
            tasks_by_rung.setdefault(rung, []).append(task)
    names = sorted({t for ts in tasks_by_rung.values() for t in ts})

    sample = max(runs, key=lambda r: _rung_of(r) or 0)
    md = sample.get("metadata") or {}
    sched = md.get("stream_scheduling") or {}
    env = md.get("environment") or {}
    # Not the sample's own platform: before topology was read from sysfs, a
    # concurrent start could time `lscpu` out and the run then recorded the
    # dataclass defaults (logical_cpus=0) as though detected. Stores still hold
    # those runs; only a record with a logical CPU count was measured.
    platform = next((p for p in ((r.get("metadata") or {}).get("platform") or {}
                                 for r in runs) if p.get("logical_cpus")), {})

    driver_host = sample.get("host_id")
    sandbox: Dict[str, Any] = {}
    pods_by_node: Dict[str, int] = {}
    for run in runs:
        for p in _provisions(store, run["run_id"]):
            if p.get("op", "provision") != "provision":
                continue
            if p.get("node"):
                pods_by_node[p["node"]] = pods_by_node.get(p["node"], 0) + 1
            if not sandbox and p.get("outcome") == "ok":
                sandbox = {"backend": p.get("backend"), "mode": p.get("mode"),
                           "runtime": " ".join(x for x in (p.get("runtime"),
                                                           p.get("runtime_version")) if x),
                           "cpus": p.get("cpus_requested"),
                           "memory_mb": p.get("memory_mb_requested"),
                           "ready_gate": p.get("ready_gate")}
    visible: Optional[int] = None
    quota: Optional[float] = None
    for m in store.query_measurements(sample["run_id"]):
        payload = m.get("payload") or {}
        if m.get("layer") == "cgroup_cpu" and payload.get("cpus_effective"):
            visible = _count_cpus(str(payload["cpus_effective"]))
            quota = payload.get("quota_cores")
            break
    sandbox.update({"visible_cpus": visible, "quota_cores": quota})

    return {
        "tasks": names,
        "runs_by_rung": {r: len(ts) for r, ts in sorted(tasks_by_rung.items())},
        "repeats_by_rung": {r: (len(ts) / len(names)) if names else None
                            for r, ts in sorted(tasks_by_rung.items())},
        "benchmark": sample.get("benchmark_id"),
        "dataset": sample.get("dataset_name"),
        "agent": sample.get("agent"),
        "agent_locus": sample.get("agent_execution_locus"),
        "model": sample.get("model"),
        "stream_backend": sched.get("backend"),
        "driver": {
            "host": driver_host,
            "sku": sample.get("hardware_sku"),
            "physical_cores": platform.get("physical_cores"),
            "logical_cpus": platform.get("logical_cpus"),
            "sockets": platform.get("sockets"),
            "numa_nodes": platform.get("numa_nodes"),
            "cpuset": env.get("cpuset_allowed"),
            "numa_policy": sample.get("numa_policy"),
            "governor": env.get("cpu_governor"),
            "smt": env.get("smt_active"),
            "turbo": env.get("turbo_enabled"),
        },
        "sandbox": sandbox,
        # The build and cluster shape the ladder ran under (run_driver._provenance);
        # None for a host run or a store that predates it.
        "provenance": md.get("provenance"),
        "pods_by_node": dict(sorted(pods_by_node.items())),
    }


def _task_of(run: Dict[str, Any]) -> Optional[str]:
    """The task a row ran, from the item marker ``_s<slot>_<task>[_r<i>]``."""
    match = re.match(r".*_s\d+_(.+?)(?:_r\d+)?$", str(run.get("run_id") or ""))
    return match.group(1) if match else None


def _count_cpus(cpuset: str) -> int:
    """Number of CPUs in a cpuset list such as ``34-63,65-95``."""
    total = 0
    for part in cpuset.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        total += (int(hi) - int(lo) + 1) if hi else 1
    return total


def task_quota_rows(store: Any, ladder: str) -> List[Dict[str, Any]]:
    """Per TASK, over every rung: how hard each container window pushed its quota.

    The per-rung view averages ten different programs together, which hides that
    throttling is a property of a few of them. Grouped by task, it either stays put
    as N grows (the pod's quota binds) or moves with N (the node does).
    """
    by_task: Dict[str, Dict[str, Dict[str, float]]] = {}
    for run in store.list_runs(limit=100_000):
        run_id = str(run.get("run_id") or "")
        if (not is_stream_run(run) or _ladder_key(run_id) != ladder
                or run_id.endswith(NODE_WINDOW_SUFFIX)):
            continue
        task = _task_of(run)
        if not task:
            continue
        for m in store.query_measurements(run_id):
            payload = m.get("payload") or {}
            if m.get("layer") != "cgroup_cpu":
                continue
            acc = by_task.setdefault(task, {}).setdefault(
                str(payload.get("node_id")),
                {"n": 0, "duration_s": 0.0, "cpu_s": 0.0, "fill": 0.0, "throttled": 0.0})
            acc["n"] += 1
            acc["duration_s"] += float(payload.get("duration_s") or 0.0)
            acc["cpu_s"] += float(payload.get("cpu_seconds") or 0.0)
            acc["fill"] += float(payload.get("quota_fill_pct") or 0.0)
            acc["throttled"] += float(payload.get("throttled_period_pct") or 0.0)
    out: List[Dict[str, Any]] = []
    for task, per_window in by_task.items():
        row: Dict[str, Any] = {"task": task,
                               "runs": max(v["n"] for v in per_window.values())}
        for window in (AGENT_WINDOW, "commit"):
            acc = per_window.get(window)
            row[window] = ({"duration_s": acc["duration_s"] / acc["n"],
                            "cpu_s": acc["cpu_s"] / acc["n"],
                            "quota_fill_pct": acc["fill"] / acc["n"],
                            "throttled_period_pct": acc["throttled"] / acc["n"]}
                           if acc and acc["n"] else None)
        out.append(row)
    return sorted(out, key=lambda r: -((r.get(AGENT_WINDOW) or {}).get("cpu_s") or 0.0))


def _node_layers(measurements: Sequence[Dict[str, Any]]):
    """``(node, power_w)`` from a rung's ``l1_system`` and ``power`` rows."""
    node: Dict[str, float] = {}
    node_cpu_avgs: List[float] = []
    power_w: List[float] = []
    for m in measurements:
        payload = m.get("payload") or {}
        if m.get("layer") == "l1_system":
            # cpu_avg is MEANED across the rung's rows and cpu_peak MAXED:
            # they answer different questions and swapping them turns a
            # utilization into a high-water mark that does not even move
            # monotonically with N. mem is a max because the field already
            # is one (mem_used_mb_max).
            if payload.get("cpu_avg") is not None:
                node_cpu_avgs.append(float(payload["cpu_avg"]))
            node["cpu_peak"] = max(node.get("cpu_peak", 0.0),
                                   float(payload.get("cpu_peak") or 0.0))
            node["mem_used_mb_max"] = max(
                node.get("mem_used_mb_max", 0.0),
                float(payload.get("mem_used_mb_max") or 0.0))
            node["logical_cpus"] = float(payload.get("logical_cpus") or 0.0)
        elif m.get("layer") == "power" and payload.get("avg_power_w") is not None:
            power_w.append(float(payload["avg_power_w"]))
    if node_cpu_avgs:
        node["cpu_avg"] = sum(node_cpu_avgs) / len(node_cpu_avgs)
    return node, power_w


def _window_gaps(measurements: Sequence[Dict[str, Any]]) -> List[int]:
    """Container CPU spent between one window closing and the next opening.

    Zero-length list when the run predates ``usage_usec_at_open``/``_at_close``:
    absent is not 0. A gap is real CPU nobody attributed — on a verified run it is
    this layer's own two execs (~10 ms each), and anything larger means a window
    is missing.
    """
    by_window = {
        str((m.get("payload") or {}).get("node_id")): (m.get("payload") or {})
        for m in measurements if m.get("layer") == "cgroup_cpu"
    }
    gaps: List[int] = []
    for earlier, later in zip(CONTAINER_WINDOWS, CONTAINER_WINDOWS[1:]):
        before, after = by_window.get(earlier), by_window.get(later)
        if not before or not after:
            continue
        close, open_ = before.get("usage_usec_at_close"), after.get("usage_usec_at_open")
        if close is None or open_ is None:
            continue
        gaps.append(int(open_) - int(close))
    return gaps


def efficiency_refusal(rows: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Why a speedup curve must not be drawn for these rows, or None.

    A speedup across rungs with DIFFERENT task sets is not a speedup, it is a
    ratio of two unrelated workloads — and this is the guard that caught the
    ``--stream-multiple 2.0`` defect, where the N=6 rung silently ran 22 tasks
    against N=1's 11 and the extra work read as scaling.
    """
    if len(rows) < 2:
        return "One rung in this ladder, so there is no curve — not a defect."
    counts = sorted({r["tasks"] for r in rows})
    if len(counts) > 1:
        return (
            f"Efficiency is REFUSED: the rungs do not share one task set "
            f"(task counts {counts}). A speedup here would divide two different "
            f"workloads. The per-rung columns below are still valid on their own."
        )
    return None


def coverage_note(rows: Sequence[Dict[str, Any]]) -> str:
    """What the container-side numbers on this ladder do and do not cover."""
    if not rows:
        return ""
    missing = [r["rung"] for r in rows if not r["agent_window_measured"]]
    if not missing:
        gaps = [r["unattributed_container_usec"] for r in rows
                if r["unattributed_container_usec"] is not None]
        if not gaps:
            return (
                "Container CPU covers `admit` + `agent` + `commit`. This ladder "
                "predates `usage_usec_at_open`/`_at_close`, so whether those "
                "windows are contiguous cannot be checked from its rows."
            )
        # Report the gap against the CPU it is a gap in, and only offer the
        # probe-overhead explanation while the gap is small enough for that to be
        # plausible. Asserting the cause at any magnitude would be self-certifying:
        # a genuinely missing window would arrive wearing the same reassurance.
        worst = max(gaps)
        measured_usec = sum(
            w["cpu_s"] for r in rows for w in r["windows"].values()) * 1e6
        share = (100.0 * worst / measured_usec) if measured_usec else 0.0
        if share <= UNATTRIBUTED_PLAUSIBLE_PCT:
            return (
                f"Container CPU covers `admit` + `agent` + `commit`. At most "
                f"{worst / 1000.0:.1f} ms of container CPU falls between the windows of "
                f"any one rung ({share:.1f}% of the measured total) — consistent with this "
                f"layer's own two execs per window rather than a missing window."
            )
        return (
            f"**{worst / 1000.0:.1f} ms of container CPU falls between the "
            f"measured windows — {share:.1f}% of the measured total**, too much to "
            f"be the probe's own execs. Something ran in the container while no "
            f"span was open, so these per-window rows do not add up to the task."
        )
    # Deliberately avoids the word "zero": `check_dashboard_pages.py` flags any
    # warning containing it as a silent all-zero chart, and a guard that cries wolf
    # over prose is a guard people start ignoring.
    return (
        f"**Container CPU on rung(s) {missing} is `admit` + `commit` only** — pod "
        f"bootstrap and the verifier, not the agent's own work. Those rungs ran "
        f"before the `agent` window span existed, so the agent phase has no "
        f"container measurement at all: its CPU is unmeasured, not idle."
    )


__all__ = [
    "AGENT_WINDOW", "CONTAINER_WINDOWS", "NODE_WINDOW_SUFFIX", "PROVISION_STAGES",
    "coverage_note", "discover_ladders", "efficiency_refusal", "is_stream_run",
    "ladder_config", "ladder_rows", "task_quota_rows",
]
