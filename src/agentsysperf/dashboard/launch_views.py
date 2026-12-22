#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The "Run an experiment" page: start a run, watch it, see its rows appear (proof of concept).

**What this page has to prove.** Not that a button works — that the rows now on screen came
from the run the operator just started. So the evidence is built on a run id minted *before*
the child process exists (``agentsysperf run --run-id`` is honoured verbatim,
``run_driver._resolve_run_id``) and on **set difference against a snapshot taken at the
click**, never on "the newest row". That distinction is concrete here: the density sweep
writes runs in bulk, so "newest" can point at another operator's work.

**Two Streamlit mechanics this leans on.**

* ``@st.fragment(run_every=...)`` re-runs only the status block. Polling the whole script
  would re-execute a 7000-line module every 3 seconds.
* The dashboard opens the store read-only (``open_store(..., read_only=True)``) fresh
  inside each render with no ``cache_resource`` — so a rerun sees a concurrent writer's
  committed rows with no restart. That is why "did you restart something?" has an honest
  answer, and the page says so out loud.

**Editing this file requires restarting the :7870 Streamlit process.** Streamlit does not
reload ``agentsysperf`` modules, so a changed symbol here presents as an ImportError for
something that plainly exists.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import streamlit as st

from agentsysperf.launch import k8s_jobs as K
from agentsysperf.launch.packages import PACKAGES, Package, RUNGS, ladder_minutes, minutes_left, rung_minutes
from agentsysperf.launch import launcher as L
from agentsysperf.launch.presets import LAUNCH_PRESETS
from agentsysperf.storage.provenance import built_from
from agentsysperf.storage.task_outcomes import rung_counts, run_counts

_POLL = "3s"


def render_launch_panel() -> None:
    """Page entry point, called from ``multinode_demo.py``'s dispatch chain."""
    st.title("Run an experiment")
    if K.jobs_enabled():
        _render_experiments()
        if not L.launching_enabled():
            return
        st.divider()
        st.subheader("Run on this host")
    st.caption(
        "Proof of concept. Starts a **pre-reviewed** benchmark on the dashboard's host and shows its "
        "rows landing in the database every other page on this dashboard reads."
    )

    _render_disclosure()

    if not L.launching_enabled():
        _render_disabled()
        return

    _render_launcher()

    run_id = st.session_state.get("launch_run_id") or st.query_params.get("run")
    if run_id:
        st.divider()
        _render_run(run_id)

    _render_history()


# ── Honesty, up front ───────────────────────────────────────────────────────

def _render_disclosure() -> None:
    """State the things that would otherwise mislead.

    This dashboard has previously published fabricated pass rates taken from an agent's
    self-report, so an honest zero must be legible as an honest zero, and a POC must not
    read as a product.
    """
    with st.expander("What this is, and what it is not", expanded=False):
        st.markdown(
            f"""
- **Unauthenticated.** This page is served without any login. It is gated only by a file
  on the dashboard's host (`{L.sentinel_path()}`); delete that file and launching is refused.
  Anyone who can load this URL and finds it enabled can start a run.
- **Fixed commands only.** The browser sends a preset *name*, never a command, flags,
  task names or a timeout. The command lines live in `src/agentsysperf/launch/presets.py`
  and changing one is a code review.
- **No model credentials.** Every preset uses the `noop` agent, so no LLM is called and
  no money can be spent from this page. A reward of `0.0` is therefore the *expected,
  honest* result — the `noop` agent changes nothing, so the task's real tests correctly
  fail. What a run here demonstrates is the measurement and provisioning path, not agent
  skill.
- **One at a time**, and refused outright while a density experiment is running.
- **These runs are real rows** in the shared results database, prefixed `ui-`.
"""
        )


def _render_disabled() -> None:
    st.warning("Launching is **disabled**.", icon="🔒")
    if L.launch_pinned_off():
        # The touch/rm instructions below would be false here: the file is not consulted.
        st.markdown(f"This deployment pins it off (`{L.LAUNCH_PIN_ENV}=off`, set by the "
                    "dashboard chart unless `launchEnabled: true`).")
        return
    st.markdown("To enable it for a demo, on the dashboard's host:")
    st.code(f"touch {L.sentinel_path()}", language="bash")
    st.markdown("…and to turn it off again:")
    st.code(f"rm {L.sentinel_path()}", language="bash")
    st.caption(
        "The file is checked on every click, so no restart is needed either way. It is "
        "off by default deliberately: this page has no authentication."
    )


# ── Launching ───────────────────────────────────────────────────────────────

def _render_launcher() -> None:
    keys = list(LAUNCH_PRESETS)
    chosen = st.radio(
        "Experiment",
        keys,
        format_func=lambda k: LAUNCH_PRESETS[k].label,
        horizontal=False,
        key="launch_preset",
    )
    preset = LAUNCH_PRESETS[chosen]

    st.info(preset.expect, icon="ℹ️")
    for warning in preset.warns:
        st.caption(f"⚠️ {warning}")
    with st.expander("The exact command that will run", expanded=False):
        st.code("agentsysperf " + " ".join(preset.argv)
                + " --run-id <minted> --output <launch dir>", language="bash")
        st.caption(
            f"Hard ceiling {preset.cap_s}s via `timeout -s INT` — SIGINT, not SIGTERM, so "
            f"measurement teardown runs (`atexit` does not run on SIGTERM)."
        )

    busy = L._lock_held_by_other(L.LAUNCH_LOCK) is not None
    if busy:
        st.caption("A run is in flight — the button is disabled until it finishes.")

    if st.button("Start run", type="primary", disabled=busy, use_container_width=False):
        requester = _requester()
        clicked_at = time.time()
        got = L.spawn(chosen, requester=requester)
        if isinstance(got, L.Rejection):
            st.error(got.reason, icon="🚫")
        else:
            st.session_state["launch_run_id"] = got
            st.session_state[f"clicked_at_{got}"] = clicked_at
            # The URL becomes the deep link, so a reload — or a link pasted to a
            # colleague — lands on this run's evidence rather than a blank page.
            st.query_params["run"] = got
            st.rerun()


def _requester() -> str:
    """Best-effort attribution. Not identity — there is no authentication here."""
    try:
        headers = st.context.headers or {}
        return (headers.get("X-Forwarded-For")
                or headers.get("x-forwarded-for") or "unknown")
    except Exception:  # noqa: BLE001 — older Streamlit, or no request context
        return "unknown"


# ── Watching one run ────────────────────────────────────────────────────────

def _render_run(run_id: str) -> None:
    st.subheader(f"Run `{run_id}`")
    _status_block(run_id)


@st.fragment(run_every=_POLL)
def _status_block(run_id: str) -> None:
    """Auto-refreshing, and ONLY this block.

    A whole-script poll would re-execute every page module in the demo every few seconds.
    """
    status = L.read_status(run_id)
    if not status:
        st.info("No record for that run id.")
        return

    state = status.get("state", "unknown")
    terminal = state in L.TERMINAL or state == "vanished"

    cols = st.columns([1, 1, 2])
    cols[0].metric("State", state)
    started = status.get("started_at")
    if started:
        ended = status.get("ended_at") or time.time()
        cols[1].metric("Elapsed", f"{int(ended - started)}s")
    cap = status.get("cap_s")
    if started and cap and not terminal:
        elapsed = time.time() - started
        cols[2].progress(min(1.0, elapsed / float(cap)))
        # Explicitly NOT percent-complete: nothing here knows how long the task takes, and
        # a bar implying otherwise would be an assumed number on a measured-not-assumed
        # dashboard.
        cols[2].caption(
            f"{int(elapsed)}s of the {cap}s abort ceiling — this is elapsed-vs-budget, "
            f"**not** percent complete."
        )

    if state == "vanished":
        st.error(
            "The process is gone but never wrote a terminal status — it was killed with "
            "SIGKILL, or the machine restarted. Treat any results below as incomplete, "
            "and check the leak report.",
            icon="⚠️",
        )

    if not terminal and st.button("Cancel", key=f"cancel_{run_id}"):
        st.warning(L.cancel(run_id))

    _leak_badge(status)

    log = L.tail_log(run_id)
    if log:
        with st.expander(f"Console tail ({'live' if not terminal else 'final'})",
                         expanded=not terminal):
            st.code(log, language="log")

    if terminal:
        _evidence(run_id, status)


def _leak_badge(status: Dict[str, Any]) -> None:
    leaks = status.get("leaks") or {}
    if not leaks:
        return
    stray = (leaks.get("perf", 0), leaks.get("turbostat", 0),
             leaks.get("sandboxes_for_this_run", 0))
    if any(stray):
        st.error(
            f"Leak check: {stray[0]} `perf`, {stray[1]} `turbostat`, "
            f"{stray[2]} Sandbox CR(s) for this run still present. Reported, **not** "
            f"cleaned up — killing a `perf` this run did not start would destroy someone "
            f"else's capture.",
            icon="🧟",
        )
    else:
        st.success("Leak check: no stray perf/turbostat processes, no leftover Sandbox CRs.",
                   icon="🧹")


# ── Closing the loop ────────────────────────────────────────────────────────

def _evidence(run_id: str, status: Dict[str, Any]) -> None:
    """Show that THIS run produced the rows now in the database.

    Three independent things a sceptic can check: the row deltas across the whole
    measurement substrate, the run id being new by set difference, and the two clocks
    agreeing.
    """
    st.markdown("### Did it close the loop?")

    before = status.get("census_before") or {}
    after = L.store_census()
    counts_before = before.get("counts") or {}
    counts_after = after.get("counts") or {}

    if not counts_before:
        st.caption("No pre-launch snapshot was recorded for this run.")
    else:
        rows = []
        for table in ("runs", "task_results", "measurements",
                      "environment_provisions", "environment_provision_stages"):
            b, a = counts_before.get(table), counts_after.get(table)
            delta = (a - b) if isinstance(a, int) and isinstance(b, int) else None
            rows.append({"table": table, "before": b, "after": a,
                         "new rows": delta})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        # A run that wrote a `runs` row and zero `measurements` rows is visibly hollow
        # here, rather than looking like a success.
        st.caption(
            "Counts over the whole measurement substrate, not just `runs` — a run that "
            "produced a row but no measurements shows up as hollow instead of as a pass."
        )

    ids_before = set(before.get("run_ids") or [])
    is_new = run_id not in ids_before
    st.markdown(
        f"- Run id **`{run_id}`** was {'**not** ' if is_new else ''}present before the "
        f"click → identified as new by **set difference**, not by recency."
    )

    clicked = st.session_state.get(f"clicked_at_{run_id}") or (
        (status.get("request") or {}).get("launched_at"))
    row = _run_row(run_id)
    if clicked:
        st.markdown(f"- You pressed **Start** at `{_hhmmss(clicked)}`")
    if row and row.get("start_time"):
        st.markdown(f"- `runs.start_time` for this row is `{_hhmmss(row['start_time'])}`"
                    " — check it against your own watch")
    if row:
        st.markdown(f"- Stored row: benchmark `{row.get('benchmark_id')}`, "
                    f"agent `{row.get('agent')}`, status `{row.get('status')}`, "
                    f"tasks `{run_counts(row).summary()}`")
        if row.get("host_id"):
            st.markdown(f"- Recorded host: `{row['host_id']}`")
    elif status.get("state") == "done":
        st.warning(
            "The run exited 0 but no `runs` row exists for it. The run row is written once,"
            " at the end — so this means persistence itself failed.", icon="❓")

    db = after.get("db_path")
    st.info(
        f"These rows are in `{db}` — **the same store every other page of this dashboard "
        f"reads**. No copy, no sync, no separate store. The store handle is rebuilt on "
        f"each render, so nothing was restarted to make them visible.",
        icon="🔗",
    )
    st.caption(
        "Because this row is now the newest for its benchmark, pages that show "
        "'the latest run' will show this one until a newer run exists. That is why these "
        "ids are prefixed `ui-`."
    )


def _run_row(run_id: str) -> Optional[Dict[str, Any]]:
    try:
        from agentsysperf.home import store_dsn
        from agentsysperf.storage import open_store

        store = open_store(store_dsn(), read_only=True)
    except Exception:  # noqa: BLE001 — no store yet, or unreadable
        return None
    try:
        for r in store.list_runs(limit=200):
            row = dict(r)
            if row.get("run_id") == run_id:
                return row
    except Exception:  # noqa: BLE001
        return None
    return None


def _hhmmss(epoch: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(float(epoch)))


# ── Recent launches ─────────────────────────────────────────────────────────

def _render_history() -> None:
    launches = L.list_launches(limit=10)
    if not launches:
        return
    st.divider()
    st.markdown("### Recent launches from this page")
    rows = []
    for s in launches:
        req = s.get("request") or {}
        rows.append({
            "run_id": s.get("run_id"),
            "preset": s.get("preset") or req.get("preset"),
            "state": s.get("state"),
            "rc": s.get("rc"),
            "from": req.get("requester"),
            "started": _hhmmss(s["started_at"]) if s.get("started_at") else "",
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        f"Kept on disk under `{L.launch_dir()}` (newest {L.KEEP_LAUNCHES}). Status lives "
        f"in files, not in this browser session — a refresh or a second viewer sees the "
        f"same thing."
    )


# ── Demo runs on the cluster, as Kubernetes Jobs ─────────────────────────────

# ── Experiments on the cluster ───────────────────────────────────────────────
#
# Written for the person who will press Start in a meeting and has not read a command
# line: the question first, then one experiment, then its few choices, then where it will
# run and whether the cluster is free — and only then a button. Every number shown while
# it runs is measured (rows in the store, cgroups read by the observers), never estimated,
# except the single-run elapsed bar, which says so.

QUESTION = ("At what agent density does this cluster stop scaling, which role binds first, "
            "and is the work still correct?")
_ORDER = ("characterize", "ladder", "smoke")


def _render_experiments() -> None:
    st.markdown(f"> *{QUESTION}*")
    st.caption("Each experiment answers part of that question. It runs on the cluster as a "
               "Kubernetes Job, exactly as `helm install deploy/chart -f presets/<x>.yaml` "
               "would, and its rows land in the shared result store.")

    # 1 — which experiment
    pre = st.session_state.pop("experiment_package", None)
    keys = [k for k in _ORDER if k in PACKAGES]
    chosen = st.segmented_control(
        "Experiment", keys, format_func=lambda k: PACKAGES[k].title,
        default=pre if pre in keys else st.session_state.get("experiment_key", "ladder"),
        key="experiment_key_control") or "ladder"
    st.session_state["experiment_key"] = chosen
    pkg = PACKAGES[chosen]

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"### {pkg.title}")
        st.markdown(f"**Answers:** {pkg.answers}")
        st.caption(pkg.summary)
        for w in pkg.warns:
            st.caption(f"⚠️ {w}")
    picked: Dict[str, str] = {}
    with right:
        for c in pkg.choices:
            opt_keys = [o.key for o in c.options]
            picked[c.key] = st.radio(
                c.label, opt_keys, index=opt_keys.index(c.default),
                format_func=lambda k, c=c: c.get(k).label + (f"  ·  ~{c.get(k).minutes} min" if c.get(k).minutes else ""),
                key=f"choice_{chosen}_{c.key}")
            note = c.get(picked[c.key]).note
            if note:
                st.caption(note)
        if pkg.kind == "run-streams":
            rungs = RUNGS[picked["rungs"]]
            st.markdown(f"⏱ **About {ladder_minutes(rungs):.0f} min**")
            st.caption("Typical on this cluster, from past runs: "
                       + ", ".join(f"{r} agents ~{rung_minutes(r):g} min" for r in rungs)
                       + ", plus about a minute to start. Ballpark, not a measurement.")
        else:
            minutes = pkg.minutes(picked)
            if minutes:
                st.markdown(f"⏱ **About {minutes} min**")

    # 2 — where it will run, from the contract the Job itself will read
    st.markdown("#### Where it will run")
    try:
        contract = K.read_contract()
        pl = K.placement(contract)
    except Exception as e:  # noqa: BLE001
        st.error(f"Cannot read the cluster contract (`asp-cluster-env`): {type(e).__name__}: {e}")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Driver", _node_named(pl["driver_pinned_to"]) or "where the images are")
    c2.metric("Task pods", ", ".join(pl["sandbox_nodes"]) or "the driver's node")
    c3.metric("Gate pool", pl["sandbox_pool"] or "discovered")
    c4.metric("Cluster profile", (pl["profile"].split(" ")[0] or "—"))
    st.caption(f"{pl['profile'] or 'no profile published'} · build {pl['source_ref'] or '—'}. "
               "The same contract a shell's `helm install` reads, so this is what the Job "
               "will do, not a guess.")

    # 3 — free to start?
    why = K.unavailable(pkg, picked)
    try:
        busy = None if why else K.busy()
    except Exception as e:  # noqa: BLE001 — RBAC or API trouble: say it, do not guess
        st.error(f"Cannot read the cluster's Jobs: {type(e).__name__}: {e}")
        return
    if why:
        st.warning(f"Not available on this deployment: {why}", icon="🚫")
    elif busy:
        st.info(f"{busy[0].upper() + busy[1:]} — one experiment at a time, cluster-wide. "
                "Wait for it, or cancel it below.", icon="⏳")
    else:
        st.success("The cluster is free.", icon="✅")

    if st.button("▶  Start", type="primary", disabled=bool(busy or why), key="start_experiment"):
        try:
            got = K.launch(chosen, picked, requester=_requester())
        except Exception as e:  # noqa: BLE001
            st.error(f"Start failed: {type(e).__name__}: {e}")
            return
        if isinstance(got, K.Rejection):
            st.error(got.reason, icon="🚫")
        else:
            st.session_state["experiment_job"] = got["job"]
            st.query_params["experiment"] = got["job"]
            st.rerun()

    job = (st.session_state.get("experiment_job") or st.query_params.get("experiment")
           or (K.active_job() if busy else None))
    if job and not K.valid_job_name(job):
        job = None  # not a Job name: from the URL, so never rendered or looked up
    if job:
        st.divider()
        _experiment_status(job)
    _experiment_history()


def _node_named(selector: Dict[str, str]) -> str:
    """The node(s) a selector matches, by name, read through the dashboard's node-reader
    role; "" when it cannot be read (the metric then says what the selector means)."""
    if not selector:
        return ""
    try:
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except Exception:  # noqa: BLE001
            config.load_kube_config()
        sel = ",".join(f"{k}={v}" for k, v in selector.items())
        return ", ".join(sorted(n.metadata.name for n in client.CoreV1Api().list_node(label_selector=sel).items))
    except Exception:  # noqa: BLE001
        return ""


@st.fragment(run_every=_POLL)
def _experiment_status(job: str) -> None:
    s = K.job_status(job)
    if s["state"] == "gone":
        st.info(f"`{job}` no longer exists: finished Jobs are removed a day after they end. "
                "Its results stay in the store.")
        return
    pkg = PACKAGES.get(s.get("package") or "")
    run_id = s.get("run_id") or ""
    choices = s.get("choices") or {}
    terminal = s["state"] in ("succeeded", "failed")
    title = pkg.title if pkg else job
    chosen_labels = [pkg.choice(k).get(v).label for k, v in choices.items()
                     if pkg and pkg.choice(k) and pkg.choice(k).get(v)] if pkg else []
    st.subheader(f"{title}" + (f" — {' · '.join(chosen_labels)}" if chosen_labels else ""))
    st.caption(f"run id `{run_id}` · Job `{job}` · started by {s.get('requested_by') or 'unknown'}")

    cols = st.columns(4)
    cols[0].metric("State", s["state"])
    if s.get("started"):
        cols[1].metric("Elapsed", f"{int((s.get('ended') or time.time()) - s['started'])} s")
    cols[2].metric("Driver node", s.get("node") or "—")
    try:
        cols[3].metric("Sandboxes now", K.sandboxes_in_flight(run_id))
    except Exception:  # noqa: BLE001
        cols[3].metric("Sandboxes now", "?")

    rungs = K.RUNGS.get(choices.get("rungs", "")) if pkg and pkg.kind == "run-streams" else None
    if rungs:
        plan = K.ladder_plan(rungs)
        done = K.completed_by_rung(run_id, rungs)
        total = sum(n for _, n in plan)
        finished = sum(min(done[r], n) for r, n in plan)
        st.progress(finished / total if total else 0.0, text=f"{finished} of {total} task runs stored")
        for rung, n in plan:
            st.progress(min(1.0, done[rung] / n), text=f"{rung} agents at once: {done[rung]}/{n} task runs")
        left = minutes_left(rungs, {r: done[r] / n for r, n in plan if n})
        if not terminal:
            st.caption(f"⏱ About **{max(1, round(left))} min** left — a ballpark from past runs "
                       f"on this cluster. The bars above are measured: a task run counts when its "
                       f"row lands in the store.")
        else:
            st.caption("Counted from the result store as each task run landed: measured completion.")
    elif pkg and s.get("started"):
        typical = (pkg.minutes(choices) or 3) * 60
        elapsed = (s.get("ended") or time.time()) - s["started"]
        st.progress(1.0 if terminal else min(0.99, elapsed / typical),
                    text=f"{int(elapsed)} s of a typical ~{typical // 60} min")
        st.caption("A single run writes its rows when it ends, so this bar is elapsed time "
                   "against a typical run, **not** percent complete.")

    if not terminal:
        _live_role_load()
        if st.button("Cancel", key=f"cancel_{job}"):
            st.warning(K.cancel(job))

    if s.get("pod"):
        log = K.tail_log(s["pod"])
        if log:
            with st.expander(f"Driver log ({'final' if terminal else 'live'})", expanded=False):
                st.code(log, language="log")

    if terminal:
        _experiment_result(pkg, run_id, rungs, s)


def _live_role_load() -> None:
    """The last 30 s of driver, router, sandbox and store CPU, from the role observers."""
    try:
        from agentsysperf.streams import role_load
        now = time.time()
        got = role_load.query(now - 30, now, timeout=2.0)
    except Exception:  # noqa: BLE001
        return
    roles: Dict[str, float] = {}
    for w in (got.get("nodes") or {}).values():
        for role, v in (w.get("roles") or {}).items():
            roles[role] = roles.get(role, 0.0) + (v.get("cpu_cores_mean") or 0.0)
    if not roles:
        return
    st.markdown("**Load right now** (cores, last 30 s, read from each role's own cgroups)")
    cols = st.columns(4)
    for col, (role, label) in zip(cols, (("driver", "Driver"), ("router", "Router"),
                                         ("sandbox", "Sandboxes"), ("store", "Store"))):
        col.metric(label, f"{roles.get(role, 0.0):.2f}")


def _experiment_result(pkg: Optional[Package], run_id: str, rungs, s: Dict[str, Any]) -> None:
    if s["state"] == "failed":
        st.error("The Job failed — the driver log above says why.", icon="⚠️")
    if rungs:
        rows = _ladder_rows(run_id)
        if rows:
            st.markdown("#### Result")
            cols = st.columns(len(rows))
            for col, r in zip(cols, rows):
                col.metric(f"{r['rung']} agents", f"{r['tasks_per_hour']:,.0f} tasks/h",
                           rung_counts(r).summary(), delta_color="off")
            st.caption("Throughput beside correctness, on purpose: past the knee, throughput "
                       "can be a count of failures. A replay ladder is expected to pass 0.")
        if st.button("Open this ladder on the Streams pages", key=f"open_{run_id}"):
            st.session_state["streams_focus"] = run_id
            st.session_state.nav_page = "Agent Concurrency::Concurrency Ladder"
            st.rerun(scope="app")
        return
    row = _run_row(run_id)
    if row:
        st.markdown("#### Result")
        c1, c2, c3 = st.columns(3)
        # Of the scored tasks: one that ended in an execution error is not a wrong answer.
        counts = run_counts(row)
        c1.metric("Tasks passed", counts.passed_label(),
                  (f"{counts.errors} execution error{'' if counts.errors == 1 else 's'}"
                   if counts.errors else None), delta_color="off")
        if row.get("start_time") and row.get("end_time"):
            c2.metric("Wall clock", f"{int(row['end_time'] - row['start_time'])} s")
        c3.metric("Agent", str(row.get("agent") or "—"))
        prov = (row.get("metadata") or {}).get("provenance") or {}
        if prov:
            st.caption(f"Build {built_from(prov)['source_ref'] or '—'} · profile {prov.get('profile', '—')} · "
                       f"driver on {prov.get('driver_node', '—')}")
        if pkg and pkg.result_page:
            if st.button("Open the phase breakdown page", key=f"phases_{run_id}"):
                st.session_state.nav_page = pkg.result_page
                st.rerun(scope="app")


def _ladder_rows(run_id: str) -> list:
    try:
        from agentsysperf.home import store_dsn
        from agentsysperf.storage import open_store
        from agentsysperf.streams import summary
        store = open_store(store_dsn(), read_only=True)
        try:
            return summary.ladder_rows(store, run_id)
        finally:
            store.close()
    except Exception:  # noqa: BLE001
        return []


def _experiment_history() -> None:
    try:
        rows = K.history(limit=10)
    except Exception:  # noqa: BLE001
        return
    if not rows:
        return
    st.markdown("### Recent experiments")
    table = []
    for r in rows:
        pkg = PACKAGES.get(r.get("package") or "")
        table.append({
            "Experiment": pkg.title if pkg else (r.get("package") or "?"),
            "Choices": ", ".join(f"{k}={v}" for k, v in (r.get("choices") or {}).items()) or "—",
            "Started": _hhmmss(r["started"]) if r.get("started") else "",
            "By": r.get("requested_by") or "—",
            "State": r["state"],
            "Run id": r.get("run_id") or "",
        })
    st.dataframe(table, hide_index=True, use_container_width=True)


__all__ = ["render_launch_panel"]
