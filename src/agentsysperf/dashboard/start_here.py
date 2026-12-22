#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The landing page's opening: the question, two experiments, and the cluster's shape.

For the person who opens the dashboard in a meeting. No command lines: each card says
what its experiment answers, shows the last result from the store, and has a button that
opens the launch page with that experiment chosen. The cluster strip shows the profile
the cluster was shaped by and when it was last verified to match — the integrity check
the project asks for ("isolate, then verify the isolation"), stated rather than assumed.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import streamlit as st

from agentsysperf.launch import k8s_jobs as K
from agentsysperf.launch.packages import PACKAGES
from agentsysperf.storage.task_outcomes import rung_counts, run_counts

QUESTION = ("At what agent density does this cluster stop scaling, which role binds first, "
            "and is the work still correct?")
_CARDS = ("characterize", "ladder")


def render_start_here(store: Any) -> None:
    st.markdown(f"## {QUESTION}")
    st.caption("Two experiments answer it from this cluster. Each runs as a Kubernetes Job and "
               "records what produced it: build, profile, placement, and each role's load.")
    cols = st.columns(len(_CARDS), gap="large")
    for col, key in zip(cols, _CARDS):
        with col, st.container(border=True):
            _card(key, store)
    _cluster_strip()
    st.divider()


def _card(key: str, store: Any) -> None:
    pkg = PACKAGES[key]
    st.markdown(f"### {pkg.title}")
    st.markdown(pkg.answers)
    last = _last_ladder(store) if key == "ladder" else _last_characterize(store)
    if last:
        st.caption("Last result")
        c = st.columns(len(last["metrics"]))
        for col, (label, value, delta) in zip(c, last["metrics"]):
            col.metric(label, value, delta, delta_color="off")
        st.caption(last["when"])
    else:
        st.caption("No result in the store yet.")
    if K.jobs_enabled():
        if st.button("Run ▸", key=f"start_here_{key}", type="primary"):
            st.session_state["experiment_package"] = key
            st.session_state.nav_page = "Run an experiment"
            st.rerun(scope="app")
    else:
        st.caption("Running from the dashboard is off on this deployment "
                   "(the dashboard chart's `launch.jobs.enabled` turns it on).")


def _when(epoch: Optional[float]) -> str:
    if not epoch:
        return ""
    age = time.time() - epoch
    if age < 3600:
        return f"{int(age // 60)} min ago"
    if age < 86400:
        return f"{int(age // 3600)} h ago"
    return time.strftime("%Y-%m-%d", time.gmtime(epoch))


def _last_ladder(store: Any) -> Optional[Dict[str, Any]]:
    """The most recent ladder's top rung: throughput beside correctness, as the project asks."""
    if store is None:
        return None
    try:
        from agentsysperf.streams import summary
        runs = store.list_runs(limit=5000)
        ladders = summary.discover_ladders(runs)
        if not ladders:
            return None
        # discover_ladders orders by rung count; "last result" means the newest.
        ladder = max(ladders, key=lambda e: e.get("started") or 0)["ladder"]
        rows = summary.ladder_rows(store, ladder)
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    top = rows[-1]
    metrics = [(f"{top['rung']} agents", f"{top['tasks_per_hour']:,.0f} tasks/h",
                rung_counts(top).summary())]
    rl = (top.get("role_load") or {}).get("roles") or {}
    if rl:
        metrics.append(("Router / driver", f"{(rl.get('router') or {}).get('cpu_cores_mean', 0):.2f} / "
                        f"{(rl.get('driver') or {}).get('cpu_cores_mean', 0):.1f} cores", "measured"))
    starts = [r["start_time"] for r in runs
              if str(r.get("run_id", "")).startswith(ladder + "_n") and r.get("start_time")]
    start = min(starts) if starts else None
    return {"metrics": metrics, "when": f"ladder `{ladder}` · rungs {', '.join(str(r['rung']) for r in rows)} · {_when(start)}"}


def _last_characterize(store: Any) -> Optional[Dict[str, Any]]:
    """The most recent single Terminal-Bench run: passed, wall clock, agent."""
    if store is None:
        return None
    try:
        # A single run, not a ladder's task row: ladder rows carry stream_scheduling.
        runs = [r for r in store.list_runs(limit=500)
                if r.get("benchmark_id") == "terminal-bench" and r.get("end_time")
                and not ((r.get("metadata") or {}).get("stream_scheduling"))]
    except Exception:  # noqa: BLE001
        return None
    if not runs:
        return None
    r = runs[0]
    wall = (r["end_time"] - r["start_time"]) if r.get("start_time") else None
    # Of the scored tasks: one that ended in an execution error is not a wrong answer.
    counts = run_counts(r)
    note = str(r.get("agent") or "")
    if counts.errors:
        note += f"{' · ' if note else ''}{counts.errors} execution error" + (
            "" if counts.errors == 1 else "s")
    metrics = [("Passed", counts.passed_label(), note),
               ("Wall clock", f"{int(wall)} s" if wall else "—", "")]
    return {"metrics": metrics, "when": f"run `{r['run_id']}` · {_when(r.get('start_time'))}"}


def _cluster_strip() -> None:
    profile = os.environ.get("AGENTSYSPERF_PROFILE", "")
    source = os.environ.get("AGENTSYSPERF_SOURCE_REF", "")
    roles = _roles_by_node()
    verified = _verified()
    parts: List[str] = []
    if profile:
        parts.append(f"profile **{profile.split(' ')[0]}** ({profile.split(' sha=')[-1].split(' ')[0] if 'sha=' in profile else ''})")
    if verified:
        parts.append(verified)
    if source:
        parts.append(f"build {source}")
    st.markdown("**This cluster** · " + " · ".join(parts) if parts else "**This cluster**")
    if roles:
        st.caption("  ·  ".join(f"{node}: {' + '.join(rs)}" for node, rs in roles.items()))


def _roles_by_node() -> Dict[str, List[str]]:
    try:
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except Exception:  # noqa: BLE001
            config.load_kube_config()
        out: Dict[str, List[str]] = {}
        for n in client.CoreV1Api().list_node().items:
            rs = [k.split("/", 1)[1] for k, v in (n.metadata.labels or {}).items()
                  if k.startswith("agentsysperf.intel.com/") and v == "true" and not k.endswith("/images")]
            if rs:
                out[n.metadata.name] = sorted(rs, key=("platform", "driver", "router", "sandbox").index)
        return dict(sorted(out.items()))
    except Exception:  # noqa: BLE001
        return {}


def _verified() -> str:
    """apply.sh's last verdict, from the annotation it leaves on the contract ConfigMap."""
    try:
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except Exception:  # noqa: BLE001
            config.load_kube_config()
        # The copy in the launch namespace: that is where the dashboard's Role may read
        # it, and apply.sh annotates both copies.
        cm = client.CoreV1Api().read_namespaced_config_map("asp-cluster-env", K.namespace())
        raw = (cm.metadata.annotations or {}).get("agentsysperf.intel.com/verified", "")
    except Exception:  # noqa: BLE001
        return ""
    if not raw:
        return ""
    when, verdict = raw.split(" ")[0], raw.split(" ")[1] if " " in raw else ""
    icon = "✅" if verdict == "MATCHES" else "⚠️"
    return f"{icon} verified {when.replace('T', ' ').rstrip('Z')} UTC: {verdict.lower() if verdict else '?'}"


__all__ = ["render_start_here"]
