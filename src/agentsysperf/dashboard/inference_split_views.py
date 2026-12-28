#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Where an agent task's wall clock goes — driver-side, measured only.

This module exists to answer a question that is often asked as "what's the
CPU/GPU ratio?" — and to refuse that framing, because nothing in this project
can support it. These views read no accelerator or power telemetry: the
``vllm_serving`` layer (a vLLM server's metrics and, optionally, DCGM GPU energy)
and the ``power`` layer (host package power) exist, but these views use neither,
neither measures a remote model endpoint, and ``ResourceTier.GPU_INFERENCE`` has
never been assigned to a stored span.

What IS measured, and what these builders draw:

  * :func:`task_breakdown_rows` / :func:`wall_split_figure` — each task's own
    wall clock split into time blocked on the remote model endpoint, time blocked
    on the sandbox exec round-trip, and the pod-admit/verify residual. All three
    are WALL CLOCK, i.e. blocking time in the driver, not work done anywhere.
  * :func:`driver_cpu_rows` / :func:`driver_cpu_figure` — the driver process's
    own CPU-seconds per span kind, the measured counterpart to those bars.
  * :func:`subspan_rows` / :func:`provisioning_summary` / :func:`provisioning_figure`
    — the sandbox-provisioning cost inside ``admit``, per task. This is the only
    measured environment-lifecycle number in the store; teardown has none.
  * :func:`provision_rows` / :func:`provision_stage_figure` — the same cost read
    from migration 0013's ``environment_provisions``, where the backend, mode,
    runtime, node and *whether the number is a measurement or an expired
    deadline* are RECORDED rather than inferred from magnitude. Runs written
    before 0013 have no rows there and stay on :func:`subspan_rows`; the two
    populations produce the same row shape and must not be merged into one
    distribution, because only one of them knows what it measured.
  * :func:`remote_call_ledger` — per-task remote-call count, latency, provider
    token counts and price-table USD.
  * :func:`absence_ledger` — what this page does not measure, with citations.
    Renders unconditionally: an absence hidden when data exists reads as a claim
    that the absence was filled.

Builders take plain rows (``query_verdicts`` / ``query_measurements`` /
``query_spans`` output) so they carry no Streamlit or DB coupling.
"""
from __future__ import annotations

from math import ceil
from statistics import median
from typing import Any, Dict, List, Optional, Sequence

import plotly.graph_objects as go

# A breakdown verdict's task_id is "<benchmark>/<task>" for a task and
# "<benchmark>/<task>/<phase>[/<sub>]" for a phase pseudo-task. 168 of the 201
# stored breakdown rows are phase rows that are 100%-orchestration BY
# CONSTRUCTION (a phase span contains no llm_call child), so averaging over them
# inverts the finding. Depth is the filter — NOT ``inference_calls > 0``, which
# silently drops the tasks where the agent never called the model at all.
TASK_DEPTH = 2

# Spans one level below the task. The task span is the parent of every turn, so
# "exclude anything nested in another span" would collapse to the task total and
# lose the split entirely; and including depth 4 double-counts
# ``admit/provision`` and ``admit/stage`` inside ``admit``.
SPLIT_DEPTH = 3

KIND_LABELS = {
    "inference": "Blocked on remote model",
    "execution": "Tool execution in sandbox pod",
    "governance": "Pod admit + harbor verify",
}
KIND_COLORS = {
    "inference": "#5e35b1",
    "execution": "#00897b",
    "governance": "#f57c00",
}

# Three of ten tasks in one 10-task live-model run ran to a ~302 s cap without issuing a
# single model call. They are 100% residual, they are real, and they stay in the
# denominator: dropping them moved the headline from 59.4% to 86.6%.
NO_CALL_LABEL = "agent issued no model call — task ran to the harness cap"


# A provision that consumed most of its task did not measure provisioning — it
# timed out. Threshold chosen against the data, which has an empty band between
# 19.2% and 99.0%: any cut in 25–95% flags the same six rows. Re-check this if a
# run ever lands in that band, because then the two populations really do touch.
PROVISION_CAP_SHARE = 0.50

# The share test ALONE is not sufficient and must never be used alone. On a task
# that itself did almost nothing — the nerdctl probes, whose whole task wall is
# sub-second — a perfectly healthy 0.18 s provision is >50% of the task, and
# labelling that "timed out" inverts the finding on the fastest backend measured.
# So a row must also be slow enough that a deadline could have fired: 60 s is the
# smallest timeout SandboxEnvironmentConfig defines (sandbox_ready_timeout), so
# nothing in this code path can time out below it.
MIN_PLAUSIBLE_DEADLINE_S = 60.0

# SandboxEnvironmentConfig.image_ready_timeout, the image-mode default. Six
# stored provisions sit at 299.03 s — within a second of it, and identical across
# two runs and three tasks, which is what a deadline looks like and what a
# measurement does not. This constant is NOT read from the run: the provisioning
# config is not persisted anywhere (see :func:`provisioning_summary`), so it is a
# corroborating landmark for the share test above, never the primary test.
IMAGE_READY_TIMEOUT_DEFAULT_S = 300.0

# A pool claim measured 210 ms on a sandbox node (a pool-mode smoke run, warm_start
# observed true against a pod that had been up for weeks).
# The 84 ms in sandbox.py's module docstring is an older, faster observation; the
# larger number is the conservative one for this test, because the ratio below
# divides BY it — a too-small reference inflates every ratio and makes the
# discriminator claim "this was real construction" on provisions that a warm claim
# could account for. This is the pre-0013 fallback path only: a run with recorded
# rows reads `mode` off the row and never consults this constant.
POOL_CLAIM_REFERENCE_MS = 210.0

# How far above the pool-claim reference a provision must sit before magnitude
# alone is allowed to conclude "this was real construction". The nerdctl probes
# provisioned in 0.18 s — below a measured 0.21 s claim — so on a fast backend the
# discriminator genuinely does not discriminate, and the panel has to say so
# rather than assert the mode. This is the case that matters most for comparing
# runtimes, because the fastest configuration is the one it fails on.
POOL_DISCRIMINATION_FACTOR = 10.0

# Stage colours are positional, assigned in first-seen (ordinal) order rather than
# by name: the stage vocabulary is per-backend and open-ended, so a name→colour map
# would silently draw an unknown stage in whatever colour it defaulted to.
_STAGE_COLORS = ("#1565c0", "#00897b", "#8e24aa", "#f9a825", "#5d4037", "#546e7a")

# The stages of one provision need not sum to the parent duration (the driver does
# work between them). The shortfall is drawn under this name so the stacked bar is
# never mistaken for a complete decomposition.
UNATTRIBUTED_STAGE_LABEL = "unattributed (parent − stages)"


def _depth(task_id: Optional[str]) -> int:
    return len((task_id or "").split("/")) if task_id else 0


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile. n is 7–29 here; interpolation would invent a
    value that no provision actually took."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, ceil(q * len(ordered)) - 1))
    return ordered[idx]


def subspan_rows(verdicts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per-task sandbox-lifecycle rows, joined from task and sub-phase verdicts.

    ``admit/provision`` is the pod's creation-or-claim; ``admit/stage`` and
    ``commit/stage`` are the two file-transfer windows and are reported
    SEPARATELY, because on SWE-bench they differ by ~50x (1.36 s vs 0.03 s) and a
    single "staging" number would hide which direction is expensive.

    Only tasks that have a stored ``admit/provision`` row appear. A task without
    one is not a zero — it predates the sub-span instrumentation — and
    :func:`provisioning_summary` counts it as missing coverage.
    """
    by_id = {v.get("task_id"): (v.get("evidence") or {}) for v in verdicts}
    rows: List[Dict[str, Any]] = []
    for tid, ev in by_id.items():
        # Task rows are identified by RELATIVE structure, not by a segment count:
        # a Terminal-Bench task is "terminal-bench/fix-git" but a SWE-bench task is
        # bare ("sympy__sympy-11618"), so TASK_DEPTH would drop every SWE-bench row
        # — and SWE-bench is where provisioning differs 6x between workers.
        if not tid or any(other != tid and tid.startswith(f"{other}/")
                          for other in by_id):
            continue
        prov = by_id.get(f"{tid}/admit/provision")
        if not prov or prov.get("task_duration_s") is None:
            continue
        provision_s = float(prov["task_duration_s"])
        wall_s = ev.get("task_duration_s")
        admit_s = (by_id.get(f"{tid}/admit") or {}).get("task_duration_s")
        share_task = (provision_s / wall_s) if wall_s else None
        rows.append({
            "task_id": tid,
            "task": (tid or "").split("/")[-1],
            "provision_s": provision_s,
            "admit_s": admit_s,
            "wall_s": wall_s,
            "admit_stage_s": (by_id.get(f"{tid}/admit/stage") or {}).get("task_duration_s"),
            "commit_stage_s": (by_id.get(f"{tid}/commit/stage") or {}).get("task_duration_s"),
            "provision_share_of_admit": (provision_s / admit_s) if admit_s else None,
            "provision_share_of_task": share_task,
            "inference_calls": ev.get("inference_calls") or 0,
            "capped": bool(share_task is not None
                           and share_task >= PROVISION_CAP_SHARE
                           and provision_s >= MIN_PLAUSIBLE_DEADLINE_S),
            "at_default_timeout": abs(provision_s - IMAGE_READY_TIMEOUT_DEFAULT_S) <= 2.0,
        })
    rows.sort(key=lambda r: -r["provision_s"])
    return rows


def _provision_status_label(prov: Dict[str, Any]) -> Optional[str]:
    """The bar label for a non-``ok`` provision, naming the deadline it hit.

    "TIMED OUT" without saying *which* timeout is the ambiguity that let the six
    299 s rows be attributed to the wrong subsystem, so ``timeout_kind`` and
    ``timeout_s`` are printed even though they make the label long. ``None`` means
    the provision succeeded and the bar needs no status at all.
    """
    outcome = prov.get("outcome") or "unknown"
    if outcome == "ok":
        return None
    if outcome == "deadline":
        kind = prov.get("timeout_kind") or "unnamed deadline"
        secs = prov.get("timeout_s")
        return (f"TIMED OUT ({kind} {float(secs):g}s)" if secs is not None
                else f"TIMED OUT ({kind}, limit not recorded)")
    if outcome == "failed":
        return f"FAILED: {prov.get('error_kind') or 'unnamed error'}"
    return outcome.upper()


def _stage_list(prov: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Observable sub-steps of one provision, in recorded order.

    A stage the backend cannot observe has NO row (migration 0013's load-bearing
    property), so the length of this list is a statement about the backend and
    never about speed. ``duration_s`` is ``None`` for a stage that happened but
    was not timed — again not zero.
    """
    out: List[Dict[str, Any]] = []
    for s in prov.get("stages") or []:
        dur = s.get("duration_us")
        out.append({
            "name": s.get("name") or "(unnamed)",
            "outcome": s.get("outcome") or "unknown",
            "duration_s": None if dur is None else float(dur) / 1e6,
            "source": s.get("source"),
            "resolution_us": s.get("resolution_us"),
        })
    return out


def provision_rows(store_rows: Sequence[Dict[str, Any]],
                   verdicts: Optional[Sequence[Dict[str, Any]]] = None,
                   ) -> List[Dict[str, Any]]:
    """Provisioning rows from ``query_provisions`` output — recorded, not inferred.

    ``store_rows`` is what the backend observed: backend, mode, runtime, node,
    outcome and the deadline it hit. ``verdicts`` (the ``breakdown`` verdicts) is
    the **only** source of ``wall_s``, ``provision_share_of_task``,
    ``admit_stage_s`` and ``commit_stage_s`` — ``environment_provisions`` holds no
    task wall clock. Omit it and those keys are ``None``: absent, never ``0``.

    Emits the same keys as :func:`subspan_rows` plus the recorded ones, so
    :func:`provisioning_summary` and :func:`provisioning_figure` accept either.
    Two differences in meaning, both improvements:

      * ``capped`` is ``outcome != 'ok'`` — read off the row instead of guessed
        from a share threshold, so a fast provision on a trivial task can no
        longer be mistaken for a deadline and a 20 s failure can no longer hide
        inside the healthy distribution.
      * ``provision_s`` is ``None`` when ``duration_us`` is NULL. A caller that
        averages must skip it.

    Only ``op = 'provision'`` rows are returned; teardown lands in the same table
    later and is a different lifecycle half (it is currently never written).
    """
    by_id = {v.get("task_id"): (v.get("evidence") or {}) for v in (verdicts or [])}
    rows: List[Dict[str, Any]] = []
    for prov in store_rows:
        if (prov.get("op") or "provision") != "provision":
            continue
        tid = prov.get("task_id")
        leaf = (tid or "").split("/")[-1] or "(run-level)"
        attempt = prov.get("attempt") or 1
        dur = prov.get("duration_us")
        provision_s = None if dur is None else float(dur) / 1e6
        ev = by_id.get(tid) or {}
        wall_s = ev.get("task_duration_s")
        admit_s = (by_id.get(f"{tid}/admit") or {}).get("task_duration_s")
        runtime = prov.get("runtime")
        version = prov.get("runtime_version")
        rows.append({
            "task_id": tid,
            # A retried provision is its own row in the table and must be its own
            # bar: collapsing attempts would average a failure into a success.
            "task": leaf if attempt == 1 else f"{leaf} (attempt {attempt})",
            "attempt": attempt,
            "provision_s": provision_s,
            "admit_s": admit_s,
            "wall_s": wall_s,
            "admit_stage_s": (by_id.get(f"{tid}/admit/stage") or {}).get("task_duration_s"),
            "commit_stage_s": (by_id.get(f"{tid}/commit/stage") or {}).get("task_duration_s"),
            "provision_share_of_admit": (provision_s / admit_s
                                         if provision_s is not None and admit_s else None),
            "provision_share_of_task": (provision_s / wall_s
                                        if provision_s is not None and wall_s else None),
            "inference_calls": ev.get("inference_calls") or 0,
            "capped": (prov.get("outcome") or "unknown") != "ok",
            "mode_source": "recorded",
            "backend": prov.get("backend"),
            "mode": prov.get("mode"),
            "warm_start": prov.get("warm_start"),
            "runtime": runtime,
            "runtime_version": version,
            "runtime_label": " ".join(p for p in (runtime, version) if p) or None,
            # The nerdctl shim answers `docker --version`, so the binary path is
            # the only field that unmasks which runtime actually ran.
            "runtime_binary": prov.get("runtime_binary"),
            "node": prov.get("node"),
            "image": prov.get("image"),
            "outcome": prov.get("outcome") or "unknown",
            "timeout_kind": prov.get("timeout_kind"),
            "timeout_s": prov.get("timeout_s"),
            "error_kind": prov.get("error_kind"),
            "error_text": prov.get("error_text"),
            "ready_gate": prov.get("ready_gate"),
            "cpus_requested": prov.get("cpus_requested"),
            "status_label": _provision_status_label(prov),
            "stages": _stage_list(prov),
            "payload": prov.get("payload") or {},
        })
    # Untimed rows sort last: they have no magnitude to rank by, and treating a
    # missing duration as 0 would put them at the fast end of the chart.
    rows.sort(key=lambda r: (r["provision_s"] is None, -(r["provision_s"] or 0.0)))
    return rows


def provisioning_summary(rows: Sequence[Dict[str, Any]],
                         tasks_total: Optional[int] = None) -> Dict[str, Any]:
    """Provisioning statistics over the tasks that measured it, capped rows apart.

    ``status`` is one of ``no_subspans`` (nothing to show — the run predates the
    sub-span instrumentation), ``partial_coverage`` (some tasks measured it) or
    ``ok``, and the caller refuses in that order.

    Reports median/p90/max over the HEALTHY rows only and deliberately publishes
    **no mean**: with six timeouts in the population the mean provision is 58 s,
    a number that describes nothing that happened. The capped rows are not
    dropped either — they are listed individually, because they are the run's most
    important finding, not its outliers.

    Accepts rows from either builder. Every field the two do not share is read
    with ``.get()``: a :func:`provision_rows` row carries a recorded ``mode`` and
    no ``at_default_timeout``, and reading the latter unguarded is what would
    crash the panel on the first 0013 run. ``mode_source`` tells the caller which
    population it is looking at, so a recorded run stops being described with the
    magnitude prose and a pre-0013 run keeps it.
    """
    # Same keys in every branch: a caller that reads one of these after a refusal
    # should get None, not a KeyError three panels down.
    if not rows:
        return {"status": "no_subspans", "n": 0, "healthy": None, "capped": [],
                "tasks_total": tasks_total, "n_missing": tasks_total or 0,
                "median_share_of_admit": None, "admit_stage_median_s": None,
                "commit_stage_median_s": None, "image_mode_proven": False,
                "fastest_vs_pool_claim": None, "mode_source": None,
                "n_untimed": 0, "modes": [], "backends": [], "runtimes": [],
                "nodes": [], "images": [], "warm_start_counts": {},
                "outcomes": {}, "stage_medians": []}
    capped = [r for r in rows if r.get("capped")]
    healthy = [r for r in rows if not r.get("capped")]
    n_missing = max(0, (tasks_total or len(rows)) - len(rows))
    # An untimed row (duration_us IS NULL) is in `n` and in the ledger but in no
    # statistic: it happened, it was not measured, and 0 is not its duration.
    vals = [r["provision_s"] for r in healthy if r.get("provision_s") is not None]
    timed = [r["provision_s"] for r in rows if r.get("provision_s") is not None]
    stage_admit = [r["admit_stage_s"] for r in rows if r.get("admit_stage_s") is not None]
    stage_commit = [r["commit_stage_s"] for r in rows if r.get("commit_stage_s") is not None]
    shares = [r["provision_share_of_task"] for r in healthy
              if r.get("provision_share_of_task") is not None]
    admit_shares = [r["provision_share_of_admit"] for r in rows
                    if r.get("provision_share_of_admit") is not None]
    recorded = [r for r in rows if r.get("mode_source") == "recorded"]

    def _distinct(key: str) -> List[str]:
        return sorted({str(r[key]) for r in recorded if r.get(key)})

    warm = [r.get("warm_start") for r in recorded]
    stage_order: List[str] = []
    stage_vals: Dict[str, List[float]] = {}
    stage_shares: Dict[str, List[float]] = {}
    for r in rows:
        for s in r.get("stages") or []:
            if s["name"] not in stage_vals:
                stage_order.append(s["name"])
                stage_vals[s["name"]] = []
            if s.get("duration_s") is None:
                continue
            stage_vals[s["name"]].append(s["duration_s"])
            if r.get("provision_s"):
                stage_shares.setdefault(s["name"], []).append(
                    s["duration_s"] / r["provision_s"])
    return {
        "status": "partial_coverage" if n_missing else "ok",
        "n": len(rows),
        "tasks_total": tasks_total,
        "n_missing": n_missing,
        "n_untimed": sum(1 for r in rows if r.get("provision_s") is None),
        "capped": capped,
        "healthy": ({
            "n": len(healthy),
            "min_s": min(vals),
            "median_s": median(vals),
            "p90_s": _percentile(vals, 0.90),
            "max_s": max(vals),
            "median_share_of_task": median(shares) if shares else None,
        } if vals else None),
        "median_share_of_admit": median(admit_shares) if admit_shares else None,
        "admit_stage_median_s": median(stage_admit) if stage_admit else None,
        "commit_stage_median_s": median(stage_commit) if stage_commit else None,
        # Image mode is RECORDED when the backend wrote it down. Failing that it
        # is PROVEN — not inferred — when a provision sits at the image-mode-only
        # deadline, because pool mode never consults that timeout.
        "image_mode_proven": (any(r.get("mode") == "image" for r in recorded)
                              or any(r.get("at_default_timeout") for r in rows)),
        "fastest_vs_pool_claim": (min(timed) * 1000.0 / POOL_CLAIM_REFERENCE_MS
                                  if timed else None),
        "mode_source": "recorded" if recorded else "inferred",
        "modes": _distinct("mode"),
        "backends": _distinct("backend"),
        "runtimes": _distinct("runtime_label"),
        "nodes": _distinct("node"),
        "images": _distinct("image"),
        # Three separate counts, because "not warm" and "cannot say" are different
        # answers: RFC3339 creationTimestamp is whole-second, so a pod created
        # inside the claim's own quantisation band is honestly unknown.
        "warm_start_counts": {"warm": sum(1 for w in warm if w is True),
                              "cold": sum(1 for w in warm if w is False),
                              "unknown": sum(1 for w in warm if w is None)},
        "outcomes": {o: sum(1 for r in recorded if r.get("outcome") == o)
                     for o in sorted({str(r.get("outcome")) for r in recorded})},
        "stage_medians": [{
            "name": name,
            "n": len(stage_vals[name]),
            "median_s": median(stage_vals[name]) if stage_vals[name] else None,
            "share_of_provision": (median(stage_shares[name])
                                   if stage_shares.get(name) else None),
        } for name in stage_order],
    }


def provisioning_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Per-task sandbox provisioning seconds, timed-out rows flagged in the bar."""
    if not rows:
        return _empty_figure(
            "No `admit/provision` sub-span verdicts for this run — the sandbox "
            "provisioning cost is unavailable, not zero.")
    labels, vals, colors, texts = [], [], [], []
    for r in rows:
        if r.get("provision_s") is None:
            # It happened and was not timed. There is no bar length that says that,
            # so it is named in the title instead of drawn at zero.
            continue
        labels.append(r["task"])
        vals.append(r["provision_s"])
        colors.append("#c62828" if r["capped"] else KIND_COLORS["governance"])
        share = r["provision_share_of_task"]
        # A recorded row names its own deadline; a pre-0013 row can only say that
        # the share test tripped.
        status = r.get("status_label") or ("TIMED OUT" if r["capped"] else None)
        texts.append(f"{r['provision_s']:.2f} s"
                     + (f" · {100 * share:.0f}% of task" if share is not None else "")
                     + (f" · {status}" if status else ""))
    if not vals:
        return _empty_figure(
            f"{len(rows)} provision(s) recorded for this run, none of them timed "
            "(`duration_us IS NULL`) — they happened, and how long they took was "
            "not measured.")
    fig = go.Figure(go.Bar(
        y=labels, x=vals, orientation="h", marker_color=colors,
        text=texts, textposition="outside",
        hovertemplate="%{y}: %{x:.2f} s in admit/provision<extra></extra>",
    ))
    fig.update_layout(
        title="Sandbox provisioning per task (the `admit/provision` sub-span)",
        xaxis_title="seconds (driver-side wall clock)",
        # Outside labels run ~35 characters ("299.03 s · 99% of task · TIMED OUT"),
        # and plotly clips rather than shrinks the axis to fit them. A recorded
        # label also names the deadline it hit ("… · TIMED OUT (image_ready 300s)"),
        # which is ~15 characters longer, so the headroom grows with the text.
        xaxis=dict(range=[0, max(vals) * (1.0 + 0.013 * max(len(t) for t in texts))]),
        height=max(320, 60 + 34 * len(labels)),
        margin=dict(l=40, r=40, t=60, b=50),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    return fig


def provision_stage_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Recorded sub-stages of each provision, stacked, with the residual named.

    Only :func:`provision_rows` rows can carry stages, and only the k8s image path
    currently produces any (``cr_create`` → ``image_ready`` → ``sdk_connect`` →
    ``runtime_ready``). An absent stage draws NO segment rather than a zero-width
    one, because for the pool claim and the harbor Docker path the whole
    provision is one opaque call — a gap here means unobservable, not instant.

    The stages do not have to sum to the parent, so the shortfall is drawn as an
    explicit *unattributed* segment. Hiding it would let the stacked bar read as a
    complete decomposition when it is not.
    """
    staged = [r for r in rows if r.get("stages")]
    if not staged:
        return _empty_figure(
            "No provisioning sub-stage rows for this run. A stage with no row is "
            "one the backend CANNOT OBSERVE, not one that took 0 s: a warm-pool "
            "claim and a `docker compose up` are each a single opaque call, and "
            "pre-0013 runs recorded no stages at all.")
    order: List[str] = []
    for r in staged:
        for s in r["stages"]:
            if s["name"] not in order:
                order.append(s["name"])
    labels = [r["task"] for r in staged]
    untimed: List[str] = []
    fig = go.Figure()
    for i, name in enumerate(order):
        xs: List[Optional[float]] = []
        for r in staged:
            s = next((s for s in r["stages"] if s["name"] == name), None)
            if s is not None and s["duration_s"] is None:
                untimed.append(f"{r['task']}/{name}")
            xs.append(s["duration_s"] if s is not None else None)
        fig.add_trace(go.Bar(
            y=labels, x=xs, name=name, orientation="h",
            marker_color=_STAGE_COLORS[i % len(_STAGE_COLORS)],
            hovertemplate="%{y} · " + name + ": %{x:.3f} s<extra></extra>",
        ))
    residual = []
    for r in staged:
        accounted = sum(s["duration_s"] for s in r["stages"]
                        if s["duration_s"] is not None)
        total = r.get("provision_s")
        residual.append(max(0.0, total - accounted) if total is not None else None)
    if any(v for v in residual):
        fig.add_trace(go.Bar(
            y=labels, x=residual, name=UNATTRIBUTED_STAGE_LABEL, orientation="h",
            marker_color="#bdbdbd",
            hovertemplate="%{y} · not attributed to a stage: %{x:.3f} s<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack",
        title="Inside one provision: recorded stages (`source=driver_clock`)",
        xaxis_title="seconds (driver-side wall clock)",
        height=max(320, 90 + 40 * len(labels)),
        margin=dict(l=40, r=40, t=60, b=50),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    if untimed:
        fig.add_annotation(
            xref="paper", yref="paper", x=0, y=-0.22, showarrow=False,
            font=dict(size=11, color="#c62828"), align="left",
            text=("Recorded but not timed, so drawn nowhere: "
                  + ", ".join(sorted(set(untimed)))),
        )
    return fig


def task_breakdown_rows(verdicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Task-level rows from ``breakdown`` verdicts, plus what was dropped and why.

    Returns ``{"rows": [...], "dropped_empty": [task_id], "phase_rows": n}``.
    A row with all three shares absent is dropped AND named — never plotted as a
    zero-height stack.
    """
    rows: List[Dict[str, Any]] = []
    dropped: List[str] = []
    phase_rows = 0
    for v in verdicts:
        tid = v.get("task_id")
        if _depth(tid) != TASK_DEPTH:
            phase_rows += 1
            continue
        ev = v.get("evidence") or {}
        parts = {k: ev.get(f"{k}_pct") for k in ("inference", "execution", "orchestration")}
        if not any(parts.values()):
            dropped.append(tid)
            continue
        rows.append({
            "task_id": tid,
            "task": (tid or "").split("/")[-1],
            "wall_s": ev.get("task_duration_s"),
            "inference_pct": ev.get("inference_pct") or 0.0,
            "execution_pct": ev.get("execution_pct") or 0.0,
            "orchestration_pct": ev.get("orchestration_pct") or 0.0,
            "inference_s": ev.get("inference_s") or 0.0,
            "inference_calls": ev.get("inference_calls") or 0,
            "execution_calls": ev.get("execution_calls") or 0,
            "no_model_call": not (ev.get("inference_calls") or 0),
        })
    rows.sort(key=lambda r: -(r["inference_pct"] or 0))
    return {"rows": rows, "dropped_empty": dropped, "phase_rows": phase_rows}


def headline_share(rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Wall-weighted share of task wall clock spent blocked on the remote model.

    Wall-weighted, not a mean of percentages: the tasks differ 8x in duration.
    The per-task range travels with it, because the mean alone hides that three
    tasks are at 0%.
    """
    usable = [r for r in rows if r.get("wall_s")]
    if not usable:
        return None
    wall = sum(r["wall_s"] for r in usable)
    inf = sum(r["inference_s"] for r in usable)
    pcts = [r["inference_pct"] for r in usable]
    return {
        "pct": 100.0 * inf / wall if wall else 0.0,
        "wall_s": wall,
        "inference_s": inf,
        "n_tasks": len(usable),
        "min_pct": min(pcts),
        "max_pct": max(pcts),
        "n_no_call": sum(1 for r in usable if r["no_model_call"]),
    }


def _empty_figure(title: str) -> go.Figure:
    return go.Figure(layout=dict(title=title, height=320))


def wall_split_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    """Per-task stacked wall-clock split, as a share of that task's own duration."""
    if not rows:
        return _empty_figure(
            "No task-level breakdown verdicts for this run — the wall-clock split "
            "is unavailable, not zero.")
    labels = [f"{r['task']} ({r['wall_s']:.0f} s)" if r.get("wall_s") else r["task"]
              for r in rows]
    fig = go.Figure()
    for key, kind in (("inference", "inference"), ("execution", "execution"),
                      ("orchestration", "governance")):
        vals = [r[f"{key}_pct"] for r in rows]
        if not any(vals):
            continue
        fig.add_trace(go.Bar(
            y=labels, x=vals, orientation="h", name=KIND_LABELS[kind],
            marker_color=KIND_COLORS[kind],
            hovertemplate="%{y}<br>" + KIND_LABELS[kind] + ": %{x:.1f}% of task wall<extra></extra>",
        ))
    for i, r in enumerate(rows):
        if r["no_model_call"]:
            fig.add_annotation(x=50, y=labels[i], text=NO_CALL_LABEL,
                               showarrow=False, font=dict(size=10, color="#ffffff"))
    fig.update_layout(
        barmode="stack",
        title="Where each task's wall clock went (share of that task's own duration)",
        xaxis_title="% of task wall clock", xaxis_range=[0, 100],
        height=max(320, 60 + 42 * len(rows)),
        margin=dict(l=40, r=30, t=60, b=50),
        legend=dict(orientation="h", y=-0.18),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def driver_cpu_rows(measurements: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Driver-process CPU-seconds per span kind, leaf-disjoint below the task.

    Returns ``{"kinds": {kind: {"cpu_s", "spans"}}, "task_cpu_s", "task_wall_s",
    "hosts", "rows_without_host", "rows_total", "double_counted_cpu_s"}``.

    ``cpu_time_s`` is a process-wide psutil user+system delta over each span
    window, so kinds OVERLAP in time and must never be stacked or differenced.
    """
    l1 = [m for m in measurements if m.get("layer") == "l1"]
    kinds: Dict[str, Dict[str, float]] = {}
    task_cpu = task_wall = 0.0
    nested_cpu = 0.0
    hosts: Dict[str, int] = {}
    without_host = 0
    for m in l1:
        p = m.get("payload") or {}
        host = p.get("measured_host")
        if host:
            hosts[str(host)] = hosts.get(str(host), 0) + 1
        else:
            without_host += 1
        d = _depth(m.get("span_id"))
        cpu = p.get("cpu_time_s")
        if d == TASK_DEPTH:
            task_cpu += cpu or 0.0
            task_wall += (p.get("duration_us") or 0) / 1e6
            continue
        if d > SPLIT_DEPTH:
            nested_cpu += cpu or 0.0
            continue
        if d != SPLIT_DEPTH:
            continue
        kind = p.get("kind") or "unlabelled"
        slot = kinds.setdefault(kind, {"cpu_s": 0.0, "spans": 0, "null_cpu": 0})
        slot["spans"] += 1
        if cpu is None:
            slot["null_cpu"] += 1
        else:
            slot["cpu_s"] += float(cpu)
    return {
        "kinds": kinds,
        "task_cpu_s": task_cpu,
        "task_wall_s": task_wall,
        "hosts": hosts,
        "rows_without_host": without_host,
        "rows_total": len(l1),
        "double_counted_cpu_s": nested_cpu,
    }


def driver_cpu_figure(cpu: Dict[str, Any]) -> go.Figure:
    """Bar of driver CPU-seconds per span kind. Kinds with no reading are omitted."""
    kinds = {k: v for k, v in (cpu.get("kinds") or {}).items() if v["cpu_s"] > 0}
    if not kinds:
        return _empty_figure(
            "No driver CPU-time rows below the task span for this run — the CPU "
            "axis is unavailable, not empty.")
    order = [k for k in ("inference", "execution", "governance") if k in kinds]
    order += sorted(k for k in kinds if k not in order)
    fig = go.Figure(go.Bar(
        x=[KIND_LABELS.get(k, k.title()) for k in order],
        y=[kinds[k]["cpu_s"] for k in order],
        marker_color=[KIND_COLORS.get(k, "#607d8b") for k in order],
        text=[f"{kinds[k]['cpu_s']:.2f} CPU-s<br>{kinds[k]['spans']} spans" for k in order],
        textposition="outside",
        hovertemplate="%{x}: %{y:.2f} driver CPU-seconds<extra></extra>",
    ))
    fig.update_layout(
        title="Driver-process CPU-seconds per span kind (leaf-disjoint below the task)",
        yaxis_title="CPU-seconds (psutil user+system delta)",
        height=380, margin=dict(l=60, r=30, t=60, b=60),
    )
    return fig


def remote_call_ledger(spans: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-task remote-model call ledger from ``span_kind='llm_call'`` rows.

    Latency is the client-observed end-to-end round trip. The loop records only
    ``generation_ms`` on a non-streaming call, so there is no time-to-first-token:
    prefill cannot be separated from decode, nor network RTT from provider
    queueing, and tokens/latency is NOT a decode rate — it is deliberately absent.
    """
    calls = [s for s in spans if s.get("span_kind") == "llm_call"]
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for c in calls:
        by_task.setdefault(c.get("task_id") or "—", []).append(c)
    rows = []
    for tid, cs in sorted(by_task.items()):
        durs = [(c.get("duration_us") or 0) / 1e6 for c in cs if c.get("duration_us")]
        t_in = sum(c.get("tokens_in") or 0 for c in cs)
        t_out = sum(c.get("tokens_out") or 0 for c in cs)
        cost = sum(c.get("cost_usd") or 0.0 for c in cs)
        rows.append({
            "task": tid.split("/")[-1],
            "model_id": next((c.get("model_id") for c in cs if c.get("model_id")), "—"),
            "calls": len(cs),
            "median RTT (s)": round(median(durs), 3) if durs else None,
            "min RTT (s)": round(min(durs), 3) if durs else None,
            "max RTT (s)": round(max(durs), 3) if durs else None,
            "tokens in": t_in if t_in else "provider usage fields absent",
            "tokens out": t_out if t_out else "provider usage fields absent",
            "price-table USD": (round(cost, 4) if cost
                                else ("price lookup failed" if (t_in or t_out) else 0.0)),
            "errors": sum(1 for c in cs if c.get("error")),
            # The litellm agent stopped sending tools part-way and parsed ReACT text:
            # a different agent mode, so this task's calls are not like the others'.
            "ReACT fallback": next((x["react_fallback"] for c in cs
                                    if (x := c.get("extra") or {}).get("react_fallback")),
                                   "no"),
        })
    return {
        "rows": rows,
        "calls": len(calls),
        "models": sorted({c.get("model_id") for c in calls if c.get("model_id")}),
        "all_tokens_zero": bool(calls) and not any(
            (c.get("tokens_in") or 0) or (c.get("tokens_out") or 0) for c in calls),
    }


def absence_ledger(gpu_tier_spans: int, tier_census: Optional[Dict[str, int]] = None,
                   provisioning_recorded: bool = False) -> List[Dict[str, str]]:
    """What this page does not measure, with a file citation per row.

    ``gpu_tier_spans`` is re-queried at render time: if it is ever non-zero the
    first row flips to a warning that this page's whole framing needs revisiting.

    ``provisioning_recorded`` is per-RUN, not per-repo: it says this run has
    ``environment_provisions`` rows, which narrows the provisioning caveat from
    "mode is unknown" to "the image digest is". It defaults False so a caller that
    has not checked keeps the stronger warning.
    """
    # resource_tier is NULL on most spans, so the census keys are not all strings
    # — sorting them raw raises TypeError and takes the whole page down.
    tiers = ", ".join(f"{k or 'NULL'}={v}" for k, v in
                      sorted((tier_census or {}).items(), key=lambda kv: str(kv[0])))
    gpu_row = (
        f"⚠️ {gpu_tier_spans} span(s) now carry ResourceTier.GPU_INFERENCE — this "
        "page's framing needs revisiting before it is shown again."
        if gpu_tier_spans else
        "Nothing measures the accelerator (or any device) that served the remote "
        "model call. The vllm_serving layer reads a vLLM server's metrics "
        "(AGENTSYSPERF_VLLM_METRICS) and, with AGENTSYSPERF_DCGM_METRICS, its GPUs' "
        "DCGM counters, but not a remote endpoint's, and this page does not read it; "
        "ResourceTier.GPU_INFERENCE has never been "
        "assigned to a stored span."
        + (f" Tier census: {tiers}." if tiers else "")
    )
    return [
        {"Not measured": "Accelerator / device utilization of the model endpoint",
         "Consequence": gpu_row,
         "Where to look": "src/agentsysperf/measurements/vllm_serving/"},
        {"Not measured": "Power and energy",
         "Consequence": "No perf-per-watt and no joules-per-token here. The power "
                        "layer records host package watts (turbostat, from RAPL) "
                        "under the `power` measurement profile, but this page does "
                        "not read it, and the perfspect payloads carry no watt or "
                        "joule key.",
         "Where to look": "src/agentsysperf/measurements/power/"},
        {"Not measured": "CPU consumed inside the task pod",
         "Consequence": "The cgroup_cpu layer reads a task container's own cpu.stat, "
                        "but this page does not, so 'tool execution' above is a "
                        "network wait (an HTTP POST through the sandbox router) and "
                        "not the container's CPU time. The driver CPU chart is "
                        "therefore a FLOOR on total demand.",
         "Where to look": "src/agentsysperf/measurements/cgroup_cpu/"},
        {"Not measured": "Time to first token",
         "Consequence": "Calls are non-streaming and only generation_ms is "
                        "recorded, so prefill, decode and network RTT are "
                        "inseparable and no tokens/s rate is shown.",
         "Where to look": "src/agentsysperf/agent_loops/litellm_terminal_loop.py"},
        {"Not measured": "Top-down microarchitecture per phase",
         "Consequence": "PerfSpect needs a 30 s span floor; phase spans here are "
                        "0.03–6.2 s, so per-phase TMA is structurally impossible, "
                        "and perfspect was disabled on the multinode runs.",
         "Where to look": "plugins/intel/agentsysperf_intel/measurements/perfspect/measurement.py (MIN_SPAN_S)"},
        {"Not measured": "Per-node CPU attribution for this page",
         "Consequence": "runs.host_id is the driver and runs.hardware_sku "
                        "is the driver's part on every run; spans.node_id holds span "
                        "names. Only the l1 payload's measured_host names a node, and "
                        "it is absent on older runs.",
         "Where to look": "src/agentsysperf/runner.py (measured_host on the l1 payload)"},
        {"Not measured": "Sandbox teardown",
         "Consequence": "The pod is torn down in a `finally:` that sits OUTSIDE "
                        "every phase span and after the task's measured_s is "
                        "computed, so no span, verdict or row exists for it. It is "
                        "not free and it is not counted; the provisioning figures "
                        "above are a lifecycle HALF. A naive span would also be "
                        "wrong: the delete/terminate API call returns before the "
                        "pod is gone.",
         "Where to look": "src/agentsysperf/benchmarks/harbor_adapter.py "
                          "(finally: self._teardown_environment)"},
        {"Not measured": "Task setup commands, on tasks that declare none",
         "Consequence": "`admit/setup` has never been persisted — 0 rows in the "
                        "whole store. The span is deliberately skipped when a task "
                        "declares no setup_commands, because a ~0 s window poisons "
                        "the phase's IPC and cache-miss averages. So an absent "
                        "setup bar means 'no setup declared', never 'setup was "
                        "instant'.",
         "Where to look": "src/agentsysperf/benchmarks/harbor_adapter.py "
                          "(_run_setup_measured)"},
        # Migration 0013 retires this row for runs that recorded provisioning, and
        # only for them: the 12 earlier runs still reconstruct mode from magnitude,
        # and dropping the caveat there would read as a claim it had been filled.
        ({"Not measured": "Which image CONTENT a provisioning number ran",
          "Consequence": "`environment_provisions` records the image TAG the "
                         "request named, and no digest: nothing here resolves one, "
                         "so two runs of the same tag are not provably the same "
                         "bits. Pool-mode rows record no image at all — the warm "
                         "pool's template owns it and the claim never names it.",
          "Where to look": "docs/DESIGN_0013_PROVISIONING_TELEMETRY.md "
                           "(Deliberately out of scope: no image_digest)"}
         if provisioning_recorded else
         {"Not measured": "Which provisioning mode, backend, image or node produced a "
                          "provisioning number",
          "Consequence": "This run predates migration 0013. `runs` has no config "
                         "column and runs.metadata carries no provision/backend/"
                         "image key, while the `provision` span wraps BOTH a "
                         "warm-pool claim (~0.2 s) and image-mode creation "
                         "(seconds). Mode is recoverable only by inference from "
                         "magnitude, which does not discriminate on the fastest "
                         "backend. Do not compare it to a recorded run.",
          "Where to look": "src/agentsysperf/storage/migrations/"
                           "0013_environment_provisions.sql (0 rows for this run)"}),
        {"Not measured": "Whether a run used a live model, a fixture replay, or the "
                         "proxy's empty-response 'off' mode",
         "Consequence": "runs.metadata records no replay mode and no fixture path, "
                        "and the proxy's off mode returns instantly — indistinguishable "
                        "in the store. Never label a millisecond-scale call a model result.",
         "Where to look": "runs.metadata (no replay_mode key)"},
    ]


__all__ = [
    "TASK_DEPTH",
    "SPLIT_DEPTH",
    "KIND_LABELS",
    "KIND_COLORS",
    "NO_CALL_LABEL",
    "PROVISION_CAP_SHARE",
    "MIN_PLAUSIBLE_DEADLINE_S",
    "IMAGE_READY_TIMEOUT_DEFAULT_S",
    "POOL_CLAIM_REFERENCE_MS",
    "POOL_DISCRIMINATION_FACTOR",
    "UNATTRIBUTED_STAGE_LABEL",
    "subspan_rows",
    "provision_rows",
    "provisioning_summary",
    "provisioning_figure",
    "provision_stage_figure",
    "task_breakdown_rows",
    "headline_share",
    "wall_split_figure",
    "driver_cpu_rows",
    "driver_cpu_figure",
    "remote_call_ledger",
    "absence_ledger",
]
