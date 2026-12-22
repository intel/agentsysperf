#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Figures for the ``run-streams`` ladder: throughput, the CPU price of a task,
and which machine paid it.

Builders take the plain rows :func:`agentsysperf.streams.summary.ladder_rows`
returns, so they carry no Streamlit or DB coupling and unit-test directly — the
same split ``scaling_views`` uses.

THE ONE RULE THIS MODULE IS ORGANISED AROUND: **never put two machines in one
bar.** The harness runs on the driver host (master1, which is also the control
plane, etcd and every router replica); the task containers run on a worker that
has no node-level measurement at all. A stack of "driver + container" cores would
be a number for no machine. So the tier figure draws two panels, labelled with the
host each one measures, and a resource with no measurement is named in the caveat
rather than drawn as zero — "measured and idle" and "not measured" are the same
pixel otherwise.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agentsysperf.storage.provenance import built_from
from agentsysperf.streams.summary import AGENT_WINDOW, CONTAINER_WINDOWS

# One-way import so the two concurrency pages cannot disagree about what colour a
# tier is: green is the pods/containers (the meter that looked idle), red the
# router, blue the driver.
from agentsysperf.dashboard.scaling_views import TIER_COLORS

#: Colour per container window. `agent` is the one this page exists to show, so it
#: gets the saturated green; provisioning and scoring are muted shades of it,
#: because they are the same machine and the same cgroup.
WINDOW_COLORS = {
    "admit": "#a5d6a7",
    AGENT_WINDOW: TIER_COLORS["pod"],
    "commit": "#66bb6a",
}

_EMPTY_NOTE = "No rungs in this ladder — nothing to plot."

#: Legend under the plot, centred. A horizontal legend placed ABOVE the plot area
#: shares the title's band and the two overprint once the entries are long; below
#: the x-axis title it has a band of its own. Pair with ``_LEGEND_MARGIN``.
_LEGEND_BELOW = {"orientation": "h", "yanchor": "top", "y": -0.22,
                 "xanchor": "center", "x": 0.5}
_LEGEND_MARGIN = {"t": 50, "b": 110}

#: Colour per provisioning stage: the pod-start queue (the one that grows with N)
#: gets the strong colour, the in-pod bootstrap a lighter one.
STAGE_COLORS = {
    "cr_create": "#cfd8dc",
    "image_ready": "#e65100",
    "sdk_connect": "#b0bec5",
    "runtime_ready": "#ffb74d",
    "compose_up": "#2a78d6",
}
STAGE_LABELS = {
    "cr_create": "cr_create (API call)",
    "image_ready": "image_ready (pod scheduled + container started)",
    "sdk_connect": "sdk_connect",
    "runtime_ready": "runtime_ready (in-pod pip + server bootstrap)",
    "compose_up": "compose up (Docker: one step, no stages)",
}


def _categories(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """Rungs as category labels. Annotations on a category axis read a numeric
    x -- even the string "192" -- as a category INDEX, so they must be placed by
    position (``enumerate``), never by the label, or N=192 lands 192 slots right."""
    return [str(r["rung"]) for r in rows]


def _empty(what: str) -> go.Figure:
    """A figure that says why it is empty, instead of an empty axis."""
    fig = go.Figure()
    fig.add_annotation(text=what, showarrow=False, x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_layout(height=260, xaxis={"visible": False}, yaxis={"visible": False})
    return fig


def throughput_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Aggregate throughput against per-slot throughput.

    Two lines with opposite slopes is the whole scaling story on one axis: total
    tasks/hour rises while each slot's own rate falls, and the gap between them is
    what an added agent costs.
    """
    if not rows:
        return _empty(_EMPTY_NOTE)
    x = [r["rung"] for r in rows]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=x, y=[r["tasks_per_hour"] for r in rows], name="Aggregate tasks/h",
               marker_color=TIER_COLORS["driver"], opacity=0.75),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=x, y=[(r["tasks_per_hour"] / r["rung"]) if r["rung"] else 0
                           for r in rows],
                   name="Per slot tasks/h", mode="lines+markers",
                   line={"color": "#d32f2f", "width": 3}),
        secondary_y=True,
    )
    fig.update_layout(height=420, margin=_LEGEND_MARGIN, legend=_LEGEND_BELOW,
                      title="Throughput: aggregate rises, per-slot falls")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="tasks / hour", secondary_y=False)
    fig.update_yaxes(title_text="tasks / hour / slot", secondary_y=True)
    return fig


def allocation_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Core-seconds a task was granted vs the core-seconds it measurably used.

    The grant is ``N x wall / executed task runs``: one CPU per pod, held for the
    rung's whole wall clock. The measured part is the harness's root span plus the
    container's windows, errored task runs' included, over the same task runs. The
    difference is capacity that was reserved and not used — which is the utilization
    question asked in resource terms rather than as a percentage of a machine nobody
    can point at. A rung in which no task run executed has no per-task figure, so it
    gets no bar rather than a zero.
    """
    if not rows:
        return _empty(_EMPTY_NOTE)
    x = _categories(rows)
    used = [r["measured_core_s_per_task"] for r in rows]
    spare = [max(0.0, r["granted_core_s_per_task"] - u)
             if u is not None and r["granted_core_s_per_task"] is not None else None
             for r, u in zip(rows, used)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=used, name="Measured (harness + container)",
                         marker_color=TIER_COLORS["pod"]))
    fig.add_trace(go.Bar(x=x, y=spare, name="Granted and unused",
                         marker_color="#cfd8dc"))
    for cat, row, u, s in zip(range(len(x)), rows, used, spare):
        if row["allocation_efficiency_pct"] is not None and u is not None and s is not None:
            fig.add_annotation(x=cat, y=u + s, yshift=12, showarrow=False,
                               text=f"{row['allocation_efficiency_pct']:.0f}%")
    fig.update_layout(barmode="stack", height=420, margin=_LEGEND_MARGIN,
                      legend=_LEGEND_BELOW,
                      title="CPU per task: granted vs measurably used")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="core-seconds per task")
    return fig


#: The four measured roles, in the page's tier palette; the store has no tier of its own.
ROLE_COLORS = {"driver": TIER_COLORS["driver"], "router": TIER_COLORS["router"],
               "sandbox": TIER_COLORS["pod"], "store": "#7b1fa2"}
_ROLE_LABELS = {"driver": "Driver pod", "router": "Router (all replicas)",
                "sandbox": "Sandboxes (task pods)", "store": "Result store"}


def role_load_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Cores each role held over each rung, read from its pods' own cgroups.

    Grouped, not stacked: the roles sit on different nodes, and a stack would read as
    one machine's load. Mean cores is the bar; the p95 interval, the CPU-throttled share
    of CFS periods and peak memory are in the hover.
    """
    rows = [r for r in rows if r.get("role_load")]
    if not rows:
        return _empty("no per-role load: no role observer answered for these rungs")
    x = [r["rung"] for r in rows]
    fig = go.Figure()
    for role in ("driver", "router", "sandbox", "store"):
        vals = [(r["role_load"]["roles"].get(role) or {}) for r in rows]
        if not any(vals):
            continue
        fig.add_trace(go.Bar(
            x=x, y=[v.get("cpu_cores_mean") for v in vals], name=_ROLE_LABELS[role],
            marker_color=ROLE_COLORS[role],
            customdata=[[v.get("cpu_cores_p95"),
                         "—" if v.get("throttled_pct") is None else f"{v['throttled_pct']:.1f}%",
                         v.get("mem_mb_max"), ", ".join(v.get("nodes") or [])] for v in vals],
            hovertemplate=("%{y:.2f} cores mean, %{customdata[0]:.2f} p95<br>"
                           "throttled periods %{customdata[1]}<br>"
                           "memory peak %{customdata[2]:.0f} MB<br>on %{customdata[3]}"
                           "<extra>%{fullData.name}</extra>")))
    fig.update_layout(barmode="group", height=380, margin={"t": 50, "b": 40},
                      legend={"orientation": "h", "y": -0.2},
                      title="Measured per role, in cores held over the rung",
                      xaxis_title="concurrent tasks (rung)", yaxis_title="cores")
    fig.update_xaxes(type="category")
    return fig


def pmu_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """What the sandbox nodes' cores did per rung: IPC per node (bars) and the frequency
    the work ran at (lines, right axis), from counters on each node's pod population.

    Per node, never summed: an IPC is a property of one machine's pipeline. Cache-miss
    rate, instructions per second and the counter running fraction are in the hover.
    """
    rows = [r for r in rows if (r.get("pmu") or {}).get("nodes")]
    if not rows:
        return _empty("no hardware counters: no sandbox-node observer counted these rungs")
    x = [r["rung"] for r in rows]
    nodes = sorted({n for r in rows for n in r["pmu"]["nodes"]})
    palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for i, node in enumerate(nodes):
        vals = [(r["pmu"]["nodes"].get(node) or {}) for r in rows]
        color = palette[i % len(palette)]
        fig.add_trace(go.Bar(
            x=x, y=[v.get("ipc") for v in vals], name=f"{node} IPC", marker_color=color,
            customdata=[[v.get("cache_miss_pct") or 0, v.get("branch_miss_pct") or 0,
                         (v.get("instructions_per_s") or 0) / 1e9, v.get("running_fraction") or 0,
                         v.get("cpu_seconds") or 0] for v in vals],
            hovertemplate=("IPC %{y:.2f}<br>cache-miss %{customdata[0]:.1f}%  "
                           "branch-miss %{customdata[1]:.2f}%<br>"
                           "%{customdata[2]:.2f} G instructions/s<br>"
                           "%{customdata[4]:.0f} CPU-s over the rung, counters running "
                           "%{customdata[3]:.3f}<extra>%{fullData.name}</extra>")), secondary_y=False)
        fig.add_trace(go.Scatter(
            x=x, y=[v.get("effective_ghz") for v in vals], name=f"{node} GHz", mode="lines+markers",
            line={"color": color, "dash": "dot"}, marker={"symbol": "diamond"},
            hovertemplate="%{y:.2f} GHz effective (cycles / CPU-s)<extra>%{fullData.name}</extra>"),
            secondary_y=True)
    fig.update_layout(barmode="group", height=380, margin={"t": 50, "b": 40},
                      legend={"orientation": "h", "y": -0.2},
                      title="Sandbox nodes' cores per rung: instructions per cycle, and the clock they ran at")
    fig.update_xaxes(type="category", title_text="concurrent tasks (rung)")
    fig.update_yaxes(title_text="IPC", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="effective GHz", secondary_y=True, rangemode="tozero")
    return fig


def pmu_note(rows: Sequence[Dict[str, Any]]) -> str:
    """How to read the counters, and which nodes did not count."""
    withp = [r for r in rows if (r.get("pmu") or {}).get("nodes")]
    if not withp:
        return ""
    errors = {n: e for r in rows for n, e in ((r.get("pmu") or {}).get("errors") or {}).items()}
    note = ("**Counted on each sandbox node's `kubepods.slice`** by its observer, in counting mode "
            "(no sampling), over exactly the rung: at density that cgroup is the sandbox population. "
            "IPC falling as N rises while the clock holds means the extra agents are contending for "
            "cache or memory, not for cores; the clock falling means the package is power- or "
            "thermal-limited. A running fraction below 1 means the PMU was shared and the counts are "
            "scaled estimates.")
    if errors:
        note += " Not counted: " + "; ".join(
            f"{n} ({e.split(':', 1)[-1].strip()[:60]})" for n, e in sorted(errors.items())) + "."
    return note


def role_load_note(rows: Sequence[Dict[str, Any]]) -> str:
    """Whether the per-role readings can be trusted, rung by rung, from the one check
    that has an independent answer: the sandboxes against the per-task readings."""
    checked = [(r["rung"], r.get("role_load_sandbox_vs_tasks")) for r in rows
               if r.get("role_load")]
    if not checked:
        return ""
    parts = [f"N={n}: {v:.2f}" if v is not None else f"N={n}: —" for n, v in checked]
    partial = [r["rung"] for r in rows if (r.get("role_load") or {}).get("partial")]
    note = ("**Self-check — observer sandbox CPU / per-task container CPU:** "
            + ", ".join(parts) + ". At or a little above 1 is right: the observer sees "
            "each task pod's whole life, the task readings only their measured windows. "
            "Well below 1 means the observer missed pods, and its router and driver "
            "numbers should not be trusted for that rung.")
    if partial:
        note += (f" Rungs {partial} started before an observer did, so their reading "
                 "covers only part of the rung.")
    return note


def tier_cpu_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Continuous cores per tier, one panel per machine.

    Left, the driver host: the harness process's own cores, and the residual up to
    what the node reported busy — control plane, etcd, router replicas and the
    dashboards, which is why the node figure must never be read as driver cost.
    Right, the worker: the task containers' cores, split by the window they were
    measured in. The router has no measurement on this path and is therefore
    absent from both panels rather than drawn at zero.
    """
    if not rows:
        return _empty(_EMPTY_NOTE)
    x = [r["rung"] for r in rows]
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=False,
        subplot_titles=("Driver host (MIXED scope)", "Worker: task containers"),
    )

    harness = [_cores(r, r["driver_cpu_s_per_task"]) for r in rows]
    fig.add_trace(go.Bar(x=x, y=harness, name="Harness process",
                         marker_color=TIER_COLORS["driver"]), row=1, col=1)
    residual = [
        max(0.0, (r["node_busy_cpus"] or 0.0) - h) if r["node_busy_cpus"] else None
        for r, h in zip(rows, harness)
    ]
    if any(v is not None for v in residual):
        fig.add_trace(
            go.Bar(x=x, y=residual, name="Rest of the driver host",
                   marker_color="#b0bec5",
                   hovertemplate="%{y:.2f} cores — control plane, etcd, "
                                 "router replicas, dashboards<extra></extra>"),
            row=1, col=1,
        )

    for window in CONTAINER_WINDOWS:
        if not any(window in r["windows"] for r in rows):
            continue
        fig.add_trace(
            go.Bar(
                x=x,
                y=[_cores(r, (r["windows"].get(window) or {}).get("cpu_s", 0.0)
                          / (r["tasks"] or 1)) for r in rows],
                name=f"Container: {window}",
                marker_color=WINDOW_COLORS.get(window, "#81c784"),
            ),
            row=1, col=2,
        )

    fig.update_layout(barmode="stack", height=420, margin={"t": 60, "b": 40},
                      legend={"orientation": "h", "y": -0.18},
                      title="Where the CPU went, in cores held continuously")
    fig.update_xaxes(title_text="Agent slots (N)", type="category", row=1, col=1)
    fig.update_xaxes(title_text="Agent slots (N)", type="category", row=1, col=2)
    fig.update_yaxes(title_text="cores", row=1, col=1)
    fig.update_yaxes(title_text="cores", row=1, col=2)
    return fig


def _cores(row: Dict[str, Any], cpu_s_per_task: float) -> float:
    """Per-task CPU-seconds as cores held continuously over the rung.

    ``cpu_s_per_task x tasks / wall`` — the same quantity the node's ``cpu_avg``
    reports, so the two are comparable inside one panel.
    """
    wall = row.get("wall_s") or 0.0
    if not wall:
        return 0.0
    return cpu_s_per_task * (row.get("tasks") or 0) / wall


def quota_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """How full each container window ran against its 1-CPU quota, and whether
    CFS froze it.

    These two belong on one axis because either alone is ambiguous: 100% fill with
    no throttling means the limit is exactly right, and the same fill with
    throttling means the limit bound the task. A pod throttled while the host is
    almost entirely idle is a placement result, not a capacity result.
    """
    present = [w for w in CONTAINER_WINDOWS
               if any(w in r["windows"] for r in rows)]
    if not rows or not present:
        return _empty("No container windows on this ladder.")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [r["rung"] for r in rows]
    for window in present:
        fig.add_trace(
            go.Bar(x=x, name=f"{window}: quota fill",
                   y=[(r["windows"].get(window) or {}).get("quota_fill_pct")
                      for r in rows],
                   marker_color=WINDOW_COLORS.get(window, "#81c784")),
            secondary_y=False,
        )
    for window in present:
        # The MEAN over tasks, when the rows carry it. The stored per-rung figure is
        # the worst single task, which on a mixed task set is one CPU-bound program
        # and reads as though every pod were throttled that hard.
        key = ("throttled_period_pct_mean"
               if all("throttled_period_pct_mean" in r["windows"][window]
                      for r in rows if window in r["windows"])
               else "throttled_period_pct")
        label = "mean over tasks" if key.endswith("_mean") else "worst task"
        fig.add_trace(
            go.Scatter(x=x, name=f"{window}: throttled periods ({label})",
                       mode="lines+markers",
                       y=[(r["windows"].get(window) or {}).get(key) for r in rows],
                       line={"dash": "dot", "width": 2}),
            secondary_y=True,
        )
    fig.update_layout(barmode="group", height=420, margin=_LEGEND_MARGIN,
                      legend=_LEGEND_BELOW,
                      title="Container: quota fill and CFS throttling per window")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="% of the 1-CPU quota", rangemode="tozero",
                     secondary_y=False)
    fig.update_yaxes(title_text="% of CFS periods throttled", rangemode="tozero",
                     secondary_y=True)
    return fig


def provisioning_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Seconds a task waits for its pod, by stage, per rung.

    Means over provisions that succeeded; a rung with deadline provisions says how
    many above its bar, because their 300 s are a timeout, not a start-up time.
    """
    have = [r for r in rows if (r.get("provisioning") or {}).get("stages_s")]
    if not have:
        return _empty("No provisioning stages recorded for this ladder.")
    x = _categories(have)
    fig = go.Figure()
    for stage in ("cr_create", "sdk_connect", "runtime_ready", "image_ready", "compose_up"):
        if not any(stage in r["provisioning"]["stages_s"] for r in have):
            continue
        y = [r["provisioning"]["stages_s"].get(stage, 0.0) for r in have]
        extra: Dict[str, Any] = {"hovertemplate": "%{y:.2f} s<extra>" + stage + "</extra>"}
        if stage == "runtime_ready":
            # Recorded at the first readiness probe that answered: an upper bound. The
            # whisker runs down to the lower bound, so the value is shown as the
            # interval it really is, not corrected: the previous poll for a polled row
            # (runtime_probe "poll", or none), and for a held probe the in-pod time
            # from the runtime serving to the probe.
            lo = [r["provisioning"].get("runtime_ready_lo_s") for r in have]
            lo = [v if v is not None else u for v, u in zip(lo, y)]
            extra = {
                "error_y": {"type": "data", "symmetric": False, "array": [0.0] * len(y),
                            "arrayminus": [max(0.0, u - v) for u, v in zip(y, lo)],
                            "color": "#52514e", "thickness": 1.5, "width": 6},
                "customdata": lo,
                "hovertemplate": ("recorded %{y:.2f} s (first readiness probe that "
                                  "answered)<br>"
                                  "true value between %{customdata:.2f} and %{y:.2f} s"
                                  "<extra>runtime_ready</extra>"),
            }
        fig.add_trace(go.Bar(
            x=x, y=y, name=STAGE_LABELS.get(stage, stage),
            marker_color=STAGE_COLORS.get(stage, "#90a4ae"), **extra))
    for cat, row in enumerate(have):
        prov = row["provisioning"]
        total = sum(prov["stages_s"].values())
        text = f"{total:.1f} s"
        rr, rr_lo = prov["stages_s"].get("runtime_ready"), prov.get("runtime_ready_lo_s")
        if rr is not None and rr_lo is not None and rr - rr_lo >= 0.5:
            text += f" (≥{total - (rr - rr_lo):.1f})"
        if prov["deadline"]:
            text += f"<br>+{prov['deadline']} timed out"
        fig.add_annotation(x=cat, y=total, yshift=14, showarrow=False, text=text)
    fig.update_layout(barmode="stack", height=440, margin=_LEGEND_MARGIN,
                      legend=_LEGEND_BELOW,
                      title="Pod start-up per task: what the task waits for before it runs")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="seconds per task (mean)")
    return fig


def image_ready_by_node_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """``image_ready`` per worker node: the pod-start queue is per node, so this is
    where a spread run shows whether one node is the slower queue."""
    have = [r for r in rows
            if (r.get("provisioning") or {}).get("image_ready_by_node_s")]
    if not have:
        if rows and all(r.get("backend") == "docker" for r in rows):
            return _empty("image_ready is a Kubernetes pod stage (pod scheduled + "
                          "container started).<br>Docker ladders have none — pick a "
                          "Kubernetes ladder in the 'Streams ladder' menu at the top "
                          "of this page.")
        return _empty("No per-node image_ready recorded for this ladder.")
    x = _categories(have)
    nodes = sorted({n for r in have for n in r["provisioning"]["image_ready_by_node_s"]})
    palette = ["#e65100", "#6d4c41", "#8e24aa", "#00897b"]
    fig = go.Figure()
    for i, node in enumerate(nodes):
        fig.add_trace(go.Bar(
            x=x, y=[r["provisioning"]["image_ready_by_node_s"].get(node) for r in have],
            name=node, marker_color=palette[i % len(palette)],
            customdata=[r["provisioning"]["pods_by_node"].get(node, 0) for r in have],
            hovertemplate="%{y:.1f} s over %{customdata} pods<extra>" + node + "</extra>"))
    fig.update_layout(barmode="group", height=440, margin=_LEGEND_MARGIN,
                      legend=_LEGEND_BELOW, title="image_ready by worker node")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="seconds (mean)")
    return fig


#: (key, label, colour) for the task-time split, in execution order.
_PHASES = (
    ("provision", "Pod start-up (all stages above)", "#e65100"),
    ("agent", "Agent loop (container window)", TIER_COLORS["pod"]),
    ("commit", "Verifier / scoring (container window)", "#66bb6a"),
    ("other", "Other (harness, teardown, gaps)", "#cfd8dc"),
)


def task_time_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """A task's wall clock, split by phase, per rung.

    The single chart that says which phase absorbs the added N: a phase whose bar
    grows while its CPU does not is WAITING, and what it waits on is the limit.
    """
    have = [r for r in rows if r.get("phase_s")]
    if not have:
        return _empty("No task has both a provision record and agent + commit windows.")
    x = _categories(have)
    fig = go.Figure()
    for key, label, colour in _PHASES:
        fig.add_trace(go.Bar(x=x, y=[r["phase_s"][key] for r in have], name=label,
                             marker_color=colour,
                             hovertemplate="%{y:.1f} s<extra>" + key + "</extra>"))
    for cat, row in enumerate(have):
        fig.add_annotation(x=cat, y=row["phase_s"]["wall"], yshift=12, showarrow=False,
                           text=f"{row['phase_s']['wall']:.0f} s")
    fig.update_layout(barmode="stack", height=440, margin=_LEGEND_MARGIN,
                      legend=_LEGEND_BELOW,
                      title="Where a task's wall-clock time goes")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="seconds per task (mean)")
    return fig


def download_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """What the pods pull from the network: the whole rung's rate, and one pod's.

    The aggregate levelling off while each pod's own rate falls is a shared link
    saturating — the same shape as the throughput figure, one layer down.
    """
    have = [r for r in rows if r.get("net") and r.get("net_rx_mb_per_s_total")]
    if not have:
        return _empty("No container network counters on this ladder.")
    x = _categories(have)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=x, y=[r["net_rx_mb_per_s_total"] for r in have],
                         name="All pods together (MB/s)", marker_color="#5c6bc0",
                         opacity=0.75), secondary_y=False)
    for window, colour in (("commit", "#2e7d32"), ("admit", "#ef6c00")):
        if not all(window in r["net"] for r in have):
            continue
        fig.add_trace(go.Scatter(
            x=x, y=[r["net"][window]["rx_mb_per_s"] for r in have],
            name=f"One pod during {window} (MB/s)", mode="lines+markers",
            line={"color": colour, "width": 3},
            customdata=[r["net"][window]["rx_mb"] for r in have],
            hovertemplate="%{y:.2f} MB/s, %{customdata:.1f} MB per task<extra></extra>"),
            secondary_y=True)
    fig.update_layout(height=440, margin=_LEGEND_MARGIN, legend=_LEGEND_BELOW,
                      title="Downloads: the shared link fills while each pod slows")
    fig.update_xaxes(title_text="Agent slots (N)", type="category")
    fig.update_yaxes(title_text="MB/s, whole rung", rangemode="tozero", secondary_y=False)
    fig.update_yaxes(title_text="MB/s, per pod", rangemode="tozero", secondary_y=True)
    return fig


def config_sections(cfg: Dict[str, Any]) -> Dict[str, List[Dict[str, str]]]:
    """The experiment configuration as three two-column tables, from stored rows.

    Absent values print as "not recorded" instead of disappearing, so a reader can
    tell a setting that was off from one this ladder never wrote down.
    """
    if not cfg:
        return {}

    def val(v: Any) -> str:
        if v is None or v == "":
            return "not recorded"
        if isinstance(v, bool):
            return "on" if v else "off"
        return str(v)

    runs = cfg.get("runs_by_rung") or {}
    reps = cfg.get("repeats_by_rung") or {}
    rep_values = sorted({round(v, 2) for v in reps.values() if v})
    workload = [
        {"Setting": "Benchmark / dataset",
         "Value": f"{val(cfg.get('benchmark'))} · {val(cfg.get('dataset'))}"},
        {"Setting": "Distinct tasks",
         "Value": f"{len(cfg.get('tasks') or [])}: " + ", ".join(cfg.get("tasks") or [])},
        {"Setting": "Task runs per rung",
         "Value": ", ".join(f"N={n}: {c}" for n, c in runs.items())},
        {"Setting": "Repeats of the task set",
         "Value": (", ".join(f"N={n}: ×{v:g}" for n, v in reps.items())
                   if len(rep_values) > 1 else val(rep_values[0] if rep_values else None))},
        {"Setting": "Agent", "Value": f"{val(cfg.get('agent'))} "
                                      f"(runs in the {val(cfg.get('agent_locus'))})"},
        {"Setting": "Model endpoint", "Value": val(cfg.get("model"))},
    ]
    d = cfg.get("driver") or {}
    harness = [
        {"Setting": "Host", "Value": val(d.get("host"))},
        {"Setting": "CPU", "Value": val(d.get("sku"))},
        {"Setting": "Cores / threads",
         "Value": f"{val(d.get('physical_cores'))} cores, {val(d.get('logical_cpus'))} "
                  f"logical CPUs, {val(d.get('sockets'))} sockets, "
                  f"{val(d.get('numa_nodes'))} NUMA nodes"},
        {"Setting": "CPUs the harness may use",
         "Value": f"{val(d.get('cpuset'))} (NUMA policy {val(d.get('numa_policy'))}) — "
                  f"not pinned, not quota-limited"},
        {"Setting": "Governor / SMT / turbo",
         "Value": f"{val(d.get('governor'))} / {val(d.get('smt'))} / {val(d.get('turbo'))}"},
    ]
    s = cfg.get("sandbox") or {}
    pods = cfg.get("pods_by_node") or {}
    sandboxes = [
        {"Setting": "Backend",
         "Value": f"{val(cfg.get('stream_backend'))} → {val(s.get('backend'))}, "
                  f"provisioning mode {val(s.get('mode'))}, {val(s.get('runtime'))}"},
        {"Setting": "Per-pod CPU",
         "Value": f"{val(s.get('cpus'))} CPU requested; CFS quota "
                  f"{val(s.get('quota_cores'))} core, over a cpuset of "
                  f"{val(s.get('visible_cpus'))} visible CPUs"},
        {"Setting": "Per-pod memory", "Value": f"{val(s.get('memory_mb'))} MB requested"},
        {"Setting": "Ready means", "Value": val(s.get("ready_gate"))},
        {"Setting": "Pods per node",
         "Value": ", ".join(f"{n}: {c}" for n, c in pods.items()) or "not recorded"},
    ]
    sections = {"Workload": workload, "Harness (driver)": harness, "Sandboxes": sandboxes}
    prov = cfg.get("provenance") or {}
    if prov:
        contract = prov.get("contract") or {}
        built = built_from(prov)
        source, image = val(built["source_ref"]), val(built["driver_image"])
        if built["contract_source_ref"]:   # the contract named another build than ran
            source += f" (the contract names {built['contract_source_ref']})"
        if built["contract_driver_image"]:
            image += f" (the contract names {built['contract_driver_image']})"
        sections["Provenance"] = [
            {"Setting": "Source", "Value": source},
            {"Setting": "Driver image", "Value": image},
            {"Setting": "Chart / release",
             "Value": f"{val(prov.get('chart'))} as {val(prov.get('release'))}"},
            {"Setting": "Cluster profile", "Value": val(prov.get("profile"))},
            {"Setting": "Driver node", "Value": val(prov.get("driver_node"))},
            {"Setting": "Task-pod nodes / gate pool",
             "Value": f"{val(contract.get('AGENTSYSPERF_SANDBOX_NODES'))} / "
                      f"{val(contract.get('AGENTSYSPERF_SANDBOX_POOL'))}"},
        ]
    return sections


def node_role_rows(cfg: Dict[str, Any],
                   cluster_roles: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    """Which machine did what. The driver host and the pod nodes come from the rows.
    No run records what else the driver host serves, so "control plane" is claimed
    only from ``cluster_roles`` — the nodes' role labels as read now — and only when
    the driver's host name is a labelled node (a driver in a pod is not)."""
    if not cfg:
        return []
    driver = (cfg.get("driver") or {}).get("host")
    out = []
    if driver:
        out.append({
            "Node": driver,
            "Role in this experiment": "Harness: run-streams parent + one worker "
                                       "process per slot, the agent loop and its "
                                       "LLM calls, all measurement collectors",
            "Also runs": ("Kubernetes control plane (the node's label as read now; "
                          "not recorded per run)"
                          if (cluster_roles or {}).get(driver) == "control-plane"
                          else "not recorded per run"),
        })
    image_mode = (cfg.get("sandbox") or {}).get("mode") == "image"
    for node, pods in (cfg.get("pods_by_node") or {}).items():
        if node == driver:
            continue
        out.append({
            "Node": node,
            "Role in this experiment": (f"Task sandboxes: {pods} pods, one per task run"
                                        + (", each started fresh from the task's image"
                                           if image_mode else "")),
            "Also runs": ("any warm-pool pods (image-mode tasks never claim them, "
                          "but they count against the node's pod limit)"
                          if image_mode else ""),
        })
    return out


def pods_by_node_note(cfg: Dict[str, Any]) -> str:
    """The caption under image_ready by node: the split the scheduler made, as
    recorded, not an assumed even spread."""
    pods = (cfg or {}).get("pods_by_node") or {}
    lead = "Same stage, split by the node the pod landed on."
    if not pods:
        return f"{lead} Pod placement was not recorded for this ladder."
    if len(pods) == 1:
        return (f"{lead} Every pod landed on {next(iter(pods))}, so there is no "
                f"second start-up queue to compare against.")
    total = sum(pods.values())
    split = ", ".join(f"{node} {n} ({100 * n / total:.0f}%)" for node, n in pods.items())
    return (f"{lead} Across the ladder the scheduler placed {split}. If one node's "
            f"bar is consistently taller while its share of pods is not larger, that "
            f"node is the slower start-up queue.")


def quota_note(sandbox: Dict[str, Any]) -> str:
    """Why a pod throttles on an idle node — told only when its cpuset is wider
    than its quota, which is the condition the explanation depends on."""
    quota, visible = sandbox.get("quota_cores"), sandbox.get("visible_cpus")
    if not quota or not visible:
        return ("The pods' CFS quota and visible CPU count were not recorded for "
                "this ladder.")
    granted = f"**{quota:g} core{'' if quota == 1 else 's'}**"
    if visible <= quota:
        return (f"Each pod gets a CFS quota of {granted} and its cpuset shows "
                f"**{visible} CPUs**, so a thread pool sized from the visible CPUs "
                f"fits the quota: throttling here is the task's own demand exceeding "
                f"it, not oversubscription.")
    return (f"Each pod gets a CFS quota of {granted} but its cpuset shows "
            f"**{visible} CPUs**. Runtimes that size their thread pools from the "
            f"visible CPU count (OpenMP, BLAS, compilers, pytest-xdist, ffmpeg) start "
            f"that many threads, burn the whole quota in the first milliseconds of "
            f"each 100 ms period and are frozen for the rest of it. That is how "
            f"throttling can appear on an idle node, why it need not grow with N, and "
            f"why `throttled time` can exceed the window's wall clock (it is summed "
            f"over the threads' run queues).")


def verifier_throttle_note(tasks: Sequence[Dict[str, Any]]) -> str:
    """How many tasks' verifier windows throttled — counted from the rows."""
    measured = [t["commit"] for t in tasks if t.get("commit")]
    if not measured:
        return "No verifier window was measured for this ladder."
    hit = sum(1 for w in measured if (w.get("throttled_period_pct") or 0) > 0)
    note = (f"The verifier column has throttled periods on **{hit} of "
            f"{len(measured)}** tasks")
    if hit:
        note += (", which is consistent with the test harness's own start-up "
                 "(pip + pytest) bursting across threads")
    return note + " — per-process CPU inside the pod is not measured."


def task_quota_rows(tasks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The per-task quota table, formatted."""
    def cell(window: Optional[Dict[str, float]], key: str, fmt: str) -> Any:
        return format(window[key], fmt) if window else "—"

    return [{
        "task": t["task"],
        "runs": t["runs"],
        "agent s": cell(t.get("agent"), "duration_s", ".1f"),
        "agent CPU-s": cell(t.get("agent"), "cpu_s", ".2f"),
        "agent quota fill %": cell(t.get("agent"), "quota_fill_pct", ".0f"),
        "agent throttled %": cell(t.get("agent"), "throttled_period_pct", ".0f"),
        "verifier s": cell(t.get("commit"), "duration_s", ".1f"),
        "verifier CPU-s": cell(t.get("commit"), "cpu_s", ".2f"),
        "verifier throttled %": cell(t.get("commit"), "throttled_period_pct", ".0f"),
    } for t in tasks]


def memory_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The memory picture, with each figure's scope on its own row.

    Three different scopes and one hole, kept apart on purpose: a single "memory
    used" number here would silently be the control-plane host's total. The task
    containers have **no** memory counter — ``cgroup_cpu`` reads ``cpu.stat`` and
    nothing else — so the per-sandbox row says so rather than showing the declared
    demand as if it had been measured.
    """
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append({
            "N": row["rung"],
            "Harness RSS peak (driver)": (f"{row['driver_rss_mb']:.0f} MB"
                                          if row["driver_rss_mb"] else "—"),
            "Driver host used (MIXED)": (f"{row['node_mem_gb']:.1f} GB"
                                         if row["node_mem_gb"] else "not measured"),
            "Per-sandbox": "no counter exists",
        })
    return out


def tier_caveat(rows: Sequence[Dict[str, Any]]) -> str:
    """What these panels could not measure, named rather than drawn as zero."""
    if not rows:
        return ""
    gaps = [
        "**Router: not measured.** Its replicas' cgroups are readable the same way "
        "the pods' are, but nothing on the `run-streams` path reads them, so the "
        "control plane's CPU is inside the driver host's residual and cannot be "
        "separated from etcd or the dashboards.",
        "**The worker has no node-level measurement.** `l1_system`, `power` and "
        "`l3` all sample the driver host, so there is no node CPU, memory or "
        "package-power figure for the machine the containers actually ran on — and "
        "therefore no perf/W for it.",
    ]
    if any(not r["agent_window_measured"] for r in rows):
        gaps.insert(0, (
            "**The agent phase has no container measurement on at least one rung** "
            "(see the coverage note above), so its container bar is provisioning "
            "and scoring only."
        ))
    return "\n\n".join(gaps)


def headline_metrics(rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The four numbers for the KPI row, taken from the TOP rung.

    None when there are no rows: a KPI tile showing 0 reads as a measurement.
    """
    if not rows:
        return None
    top = rows[-1]
    base = rows[0]
    # A single rung has no speedup. Dividing it by itself yields a confident 1.00x
    # and 100% efficiency, which is a claim about scaling made from one point.
    speedup = ((base["wall_s"] / top["wall_s"])
               if len(rows) > 1 and top["wall_s"] else None)
    # The PEAK is its own rung: past saturation the top rung is slower than one
    # below it, and a tile titled "peak" must not show the post-knee number.
    peak = max(rows, key=lambda r: r["tasks_per_hour"])
    return {
        "rung": top["rung"],
        "tasks_per_hour": top["tasks_per_hour"],
        "peak_rung": peak["rung"],
        "peak_tasks_per_hour": peak["tasks_per_hour"],
        "speedup": speedup,
        "efficiency_pct": (100.0 * speedup / (top["rung"] / base["rung"]))
                          if speedup and base["rung"] else None,
        "tasks_per_core_hour": top["tasks_per_core_hour"],
        "allocation_efficiency_pct": top["allocation_efficiency_pct"],
        "agents_per_vcpu": top["agents_per_vcpu"],
        "vcpu_basis": top["vcpu_basis"],
        "vcpu_basis_kind": top["vcpu_basis_kind"],
    }


#: Backend colours, the same two as ``scripts/run-streams/compare_backends.py``.
BACKEND_COLORS = {"docker": "#2a78d6", "k8s": "#eb6834"}

#: ``stream_scheduling.backend`` -> the name a reader knows. The Kubernetes
#: backend records itself as ``sandbox`` (Agent Sandbox pods).
BACKEND_LABELS = {"docker": "docker", "sandbox": "k8s"}


def backend_rows(rows_by_ladder: Dict[str, Sequence[Dict[str, Any]]]
                 ) -> Dict[str, List[Dict[str, Any]]]:
    """Ladder rows merged per backend, one row per rung, rung order.

    Several ladders may make up one backend's curve (a rung rerun under another
    prefix). A rung present in two of them is refused with ``ValueError`` rather
    than averaged or overwritten: which one is "the" N=64 is not this module's call.
    """
    merged: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for ladder, rows in rows_by_ladder.items():
        for r in rows:
            backend = BACKEND_LABELS.get(r.get("backend"), str(r.get("backend")))
            by_rung = merged.setdefault(backend, {})
            if r["rung"] in by_rung:
                raise ValueError(
                    f"{backend} N={r['rung']} is in both `{by_rung[r['rung']]['ladder']}` "
                    f"and `{ladder}`; pick one of them.")
            by_rung[r["rung"]] = {**r, "ladder": ladder}
    return {b: [by_rung[n] for n in sorted(by_rung)] for b, by_rung in sorted(merged.items())}


def default_backend_ladders(ladders: Sequence[Dict[str, Any]]) -> List[str]:
    """The newest ladder (by ``started``) of each backend, for the comparison's
    default pick. Not most-rungs-first: a superseded full ladder (e.g. one run
    before a fairness fix) would otherwise tie with, and could beat, its rerun."""
    newest: Dict[str, Dict[str, Any]] = {}
    for e in ladders:
        b = BACKEND_LABELS.get(e["backend"], str(e["backend"]))
        if b not in newest or (e["started"] or 0) > (newest[b]["started"] or 0):
            newest[b] = e
    return [newest[b]["ladder"] for b in sorted(newest)]


def _executed_per_hour(row: Dict[str, Any]) -> Optional[float]:
    """Task runs that executed per hour of rung wall clock. A task that died at
    admission still occupied the rung, but it is not throughput."""
    return ((row["tasks"] - row["failed"]) / row["wall_s"] * 3600.0) if row["wall_s"] else None


def _rung_axis(by_backend: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    """One category axis across every backend's rungs, in numeric order."""
    rungs = sorted({r["rung"] for rows in by_backend.values() for r in rows})
    return {"type": "category", "categoryorder": "array",
            "categoryarray": [str(n) for n in rungs], "title_text": "Agent slots (N)"}


def backend_throughput_figure(by_backend: Dict[str, Sequence[Dict[str, Any]]]) -> go.Figure:
    """Executed tasks/h against N, one line per backend."""
    if not any(by_backend.values()):
        return _empty(_EMPTY_NOTE)
    fig = go.Figure()
    for backend, rows in by_backend.items():
        fig.add_trace(go.Scatter(
            x=_categories(rows), y=[_executed_per_hour(r) for r in rows], name=backend,
            mode="lines+markers", line={"color": BACKEND_COLORS.get(backend), "width": 2},
            customdata=[r["ladder"] for r in rows],
            hovertemplate=f"{backend} N=%{{x}}: %{{y:.0f}} tasks/h<br>%{{customdata}}<extra></extra>",
        ))
    fig.update_layout(height=380, margin=_LEGEND_MARGIN, legend=_LEGEND_BELOW,
                      title="Throughput (task runs that executed)")
    fig.update_xaxes(**_rung_axis(by_backend))
    fig.update_yaxes(title_text="tasks / hour", rangemode="tozero")
    return fig


def backend_phase_figure(by_backend: Dict[str, Sequence[Dict[str, Any]]]) -> go.Figure:
    """Mean seconds per task in admit / agent / commit against N, one panel per
    phase, one line per backend. From the harness's ``l1`` spans
    (``span_phase_s``), which both backends write the same way."""
    if not any(by_backend.values()):
        return _empty(_EMPTY_NOTE)
    phases = ("admit", "agent", "commit")
    fig = make_subplots(rows=1, cols=3, subplot_titles=phases, shared_yaxes=True)
    for backend, rows in by_backend.items():
        for col, ph in enumerate(phases, start=1):
            have = [r for r in rows if ph in (r.get("span_phase_s") or {})]
            fig.add_trace(go.Scatter(
                x=_categories(have), y=[r["span_phase_s"][ph] for r in have],
                name=backend, legendgroup=backend, showlegend=col == 1,
                mode="lines+markers", line={"color": BACKEND_COLORS.get(backend), "width": 2},
                hovertemplate=f"{backend} {ph} N=%{{x}}: %{{y:.1f}} s<extra></extra>",
            ), row=1, col=col)
    fig.update_layout(height=380, margin=_LEGEND_MARGIN, legend=_LEGEND_BELOW,
                      title="Mean seconds per task, by phase")
    fig.update_xaxes(**_rung_axis(by_backend))
    fig.update_yaxes(title_text="seconds", rangemode="tozero", row=1, col=1)
    return fig


__all__ = [
    "BACKEND_COLORS", "BACKEND_LABELS", "allocation_figure",
    "backend_phase_figure", "backend_rows", "backend_throughput_figure",
    "config_sections", "default_backend_ladders", "download_figure", "headline_metrics",
    "image_ready_by_node_figure", "memory_rows", "node_role_rows",
    "provisioning_figure", "quota_figure", "task_quota_rows", "task_time_figure",
    "throughput_figure", "tier_caveat", "tier_cpu_figure",
    "ROLE_COLORS", "role_load_figure", "role_load_note",
    "multinode_throughput_figure", "multinode_image_ready_figure",
]


#: Multinode variants: categorical slots in a fixed order (never cycled).
_VARIANT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def multinode_throughput_figure(variants: Dict[str, Sequence[Dict[str, Any]]]) -> go.Figure:
    """Executed tasks/h against TOTAL slots, one line per variant (see
    :func:`agentsysperf.streams.multinode.multinode_rows`)."""
    if not any(variants.values()):
        return _empty(_EMPTY_NOTE)
    allx = sorted({r["total_n"] for rows in variants.values() for r in rows})
    fig = go.Figure()
    for i, (name, rows) in enumerate(variants.items()):
        fig.add_trace(go.Scatter(
            x=[str(r["total_n"]) for r in rows],
            y=[r["executed_tasks_per_hour"] for r in rows], name=name,
            mode="lines+markers",
            line={"color": _VARIANT_COLORS[i % len(_VARIANT_COLORS)], "width": 2},
            customdata=[[r["tasks"], r["failed"]] for r in rows],
            hovertemplate=("N=%{x}: %{y:.0f} tasks/h<br>%{customdata[0]} task runs, "
                           "%{customdata[1]} failed<extra>" + name + "</extra>")))
    fig.update_layout(height=400, margin=_LEGEND_MARGIN, legend=_LEGEND_BELOW,
                      title="Throughput by total slots (task runs that executed)")
    fig.update_xaxes(title_text="total slots N (all nodes)", type="category",
                     categoryorder="array", categoryarray=[str(x) for x in allx])
    fig.update_yaxes(title_text="tasks / hour", rangemode="tozero")
    return fig


def multinode_image_ready_figure(variants: Dict[str, Sequence[Dict[str, Any]]]) -> go.Figure:
    """Mean image_ready per pod, one bar per (variant, node) at each total N: the
    pod-start queue is per node, so spreading should shorten it."""
    if not any(variants.values()):
        return _empty(_EMPTY_NOTE)
    allx = sorted({r["total_n"] for rows in variants.values() for r in rows})
    fig = go.Figure()
    for i, (name, rows) in enumerate(variants.items()):
        nodes = sorted({n for r in rows for n in r["by_node"]})
        for j, node in enumerate(nodes):
            fig.add_trace(go.Bar(
                x=[str(r["total_n"]) for r in rows],
                y=[(r["by_node"].get(node) or {}).get("image_ready") for r in rows],
                name=f"{name} \u00b7 {node}",
                marker_color=_VARIANT_COLORS[i % len(_VARIANT_COLORS)],
                marker_pattern_shape="" if j == 0 else "/",
                customdata=[(r["by_node"].get(node) or {}).get("pods") for r in rows],
                hovertemplate=("N=%{x} " + node + ": %{y:.1f} s, %{customdata} pods"
                               "<extra>" + name + "</extra>")))
    fig.update_layout(barmode="group", height=420, margin=_LEGEND_MARGIN,
                      legend=_LEGEND_BELOW,
                      title="image_ready per node (pod scheduled + container started)")
    fig.update_xaxes(title_text="total slots N (all nodes)", type="category",
                     categoryorder="array", categoryarray=[str(x) for x in allx])
    fig.update_yaxes(title_text="seconds per pod (mean)", rangemode="tozero")
    return fig
