#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Experiments on the cluster, as Kubernetes Jobs, from the dashboard.

The same thing a user types — ``helm install <name> deploy/chart -f presets/<x>.yaml`` —
started by a button: the driver chart is rendered with ``helm template`` from the copy baked
into the dashboard image, with the toolkit contract (ConfigMap ``asp-cluster-env``) passed in
as values, and only the resulting Job is created. An experiment started here is a
chart-preset run, not a second code path that could drift from it, and it lands where a
shell's ``helm install`` would: the contract places the driver and the task pods.

**The experiment table is the security boundary** (:mod:`agentsysperf.launch.packages`).
The browser sends a package key and choice keys from closed lists, and nothing else. A
package either needs no model (the ``noop`` agent, or a replay fixture the operator
recorded and named — ``AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE``, a path inside the driver
pod, since the image ships none) or offers the cluster's own gateway model named by
the operator (``AGENTSYSPERF_LAUNCH_LIVE_MODEL``).
The deployment that enables this page puts it behind basic-auth; the dashboard's
ServiceAccount may create and delete Jobs and read pods, logs, the contract ConfigMap and
the experiment Lease in one namespace — no Secrets.

**One experiment at a time, cluster-wide.** The driver holds Lease ``asp-experiment``
while it runs (:mod:`agentsysperf.launch.lease`), so a start is refused while any driver —
started here or from a shell — holds it. A Job that exists but has not taken the lease yet
is caught by the Job check, so the two together close the window.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from agentsysperf.launch import lease
from agentsysperf.launch.packages import PACKAGES, RUNGS, Package

#: Every experiment Job carries this label; the one-at-a-time rule and the history select on it.
EXPERIMENT_LABEL = "agentsysperf.intel.com/experiment"
PACKAGE_LABEL = "agentsysperf.intel.com/package"
RUN_ID_ANNOTATION = "agentsysperf.intel.com/run-id"
CHOICES_ANNOTATION = "agentsysperf.intel.com/choices"
REQUESTER_ANNOTATION = "agentsysperf.intel.com/requested-by"
#: Jobs from before packages existed carried this; history still lists them.
_LEGACY_LABEL = "agentsysperf.intel.com/demo"

_TB2_ARGS = ("run", "-b", "terminal-bench", "--engine", "k8s-sandbox",
             "--sandbox-provision", "image", "--measurement-profile", "cluster")


# ── Configuration (set by the dashboard chart when launch.jobs.enabled) ──────────

def jobs_enabled() -> bool:
    return os.environ.get("AGENTSYSPERF_LAUNCH_JOBS", "").strip().lower() in ("1", "on", "true")


def namespace() -> str:
    return os.environ.get("AGENTSYSPERF_LAUNCH_NAMESPACE", "agent-sandbox-system")


def chart_dir() -> Path:
    return Path(os.environ.get("AGENTSYSPERF_CHART_DIR", "/opt/agentsysperf/chart"))


def live_model() -> str:
    return os.environ.get("AGENTSYSPERF_LAUNCH_LIVE_MODEL", "").strip()


def replay_fixture() -> str:
    """Path, inside the driver pod, of the recorded fixture a replay ladder serves.
    Empty hides the ladder: the chart refuses a replay preset without one."""
    return os.environ.get("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", "").strip()


def unavailable(package: Package, picked: Mapping[str, str]) -> Optional[str]:
    """None if this deployment can run *package* with *picked*, else why not."""
    try:
        chosen = package.resolve(picked)
    except ValueError as e:
        return str(e)
    if any(o.needs_live_model for o in chosen.values()) and not live_model():
        return "no gateway model is configured for a live agent (launch.jobs.liveModel)"
    if package.needs_replay_fixture and not replay_fixture():
        return ("no recorded replay fixture is configured for a replay ladder "
                "(launch.jobs.replayFixture): the image ships none, so record one, put it "
                "where the driver pod can read it, and name its path in the pod")
    return None


# ── Kubernetes ───────────────────────────────────────────────────────────────

def _apis():
    """(CoreV1Api, BatchV1Api) from the pod's ServiceAccount, else a kubeconfig."""
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    return client.CoreV1Api(), client.BatchV1Api()


def read_contract(core=None) -> Dict[str, str]:
    """The toolkit contract ConfigMap's data (``asp-cluster-env`` in :func:`namespace`).

    Raises :class:`~agentsysperf.cluster_config.ContractVersionError` for a contract
    version this release does not read, which the page shows in place of placement.
    """
    from agentsysperf.cluster_config import CONTRACT_VERSION_KEY, check_contract_version

    core = core or _apis()[0]
    name = os.environ.get("AGENTSYSPERF_CLUSTER_ENV", "asp-cluster-env")
    cm = core.read_namespaced_config_map(name, namespace())
    data = dict(cm.data or {})
    check_contract_version(data.get(CONTRACT_VERSION_KEY), f"ConfigMap {namespace()}/{name}")
    return data


def placement(contract: Mapping[str, str]) -> Dict[str, Any]:
    """Where an experiment will run, read from the contract — the same values the chart
    reads, so the page shows what the Job will do rather than what someone remembers."""
    def _json(key, default):
        try:
            return json.loads(contract.get(key) or "") or default
        except ValueError:
            return default
    selector = _json("AGENTSYSPERF_NODE_SELECTOR", {})
    return {
        "driver_pinned_to": {k: v for k, v in selector.items() if not k.endswith("/images")},
        "sandbox_nodes": _json("AGENTSYSPERF_SANDBOX_NODES", []),
        "sandbox_pool": contract.get("AGENTSYSPERF_SANDBOX_POOL") or "",
        "profile": contract.get("AGENTSYSPERF_PROFILE") or "",
        "source_ref": contract.get("AGENTSYSPERF_SOURCE_REF") or "",
        "driver_image": contract.get("AGENTSYSPERF_DRIVER_IMAGE") or "",
    }


@dataclass(frozen=True)
class Rejection:
    reason: str


#: The chart appends "-agentsysperf-driver-<revision>" to the release name and copies the
#: result into pod-template labels, which Kubernetes caps at 63 characters. A release name
#: this long leaves room for a two-digit revision.
_MAX_RELEASE_NAME = 63 - len("-agentsysperf-driver-99")


def mint(package: Package, picked: Mapping[str, str], now: Optional[float] = None) -> Tuple[str, str]:
    """(Job/release name, run id). Fixed before the Job exists, so the page can prove the
    rows it shows came from this start.

    The run id is descriptive — ``characterize_video-processing_noop_1791600000`` — and is
    what people read; the release name is short — ``exp-characterize-1791600000`` — because
    the chart's suffix and a long task name once pushed a pod-template label past 63
    characters and the API server refused the Job (422) the moment Start was pressed.
    """
    stamp = int(now if now is not None else time.time())
    chosen = package.resolve(picked)
    run_id = "_".join([package.key] + [chosen[c.key].key for c in package.choices] + [str(stamp)])
    name = f"exp-{package.key}-{stamp}"
    assert len(name) <= _MAX_RELEASE_NAME, name
    return name, run_id


def _run_args(package: Package, chosen: Mapping[str, Any]) -> List[str]:
    if package.key == "smoke":
        return ["run", "-b", "synthetic_cpu", "--agent", "noop", "--tasks", "linalg",
                "--measurement-profile", "density"]
    if package.key == "characterize":
        agent = chosen["agent"].key
        args = list(_TB2_ARGS) + ["--tasks", chosen["task"].key]
        # --max-turns is pinned, not inherited: the CLI default moved 30 -> 200
        # in 2.0, and a stored baseline must not change its turn cap because the
        # image behind it did. The pin is the 2.0 default.
        if agent == "live":
            return args + ["--agent", "litellm", "--timeout", "1800", "--max-turns", "200",
                           "--model", f"openai/{live_model()}"]
        return args + ["--agent", "noop", "--timeout", "600", "--max-turns", "200"]
    raise ValueError(f"package {package.key!r} has no run arguments")


def render_job(package: Package, picked: Mapping[str, str], name: str, run_id: str,
               contract: Mapping[str, str], requester: str = "") -> Dict[str, Any]:
    """The Job ``helm install <name> deploy/chart -f presets/<x>.yaml`` would create, plus
    the labels and annotations this page reads back, and the experiment's identity in the
    driver's env so the run records it (run_driver._provenance)."""
    chosen = package.resolve(picked)
    choices = {c.key: chosen[c.key].key for c in package.choices}
    experiment = {"package": package.key, "choices": choices, "requested_by": requester or "unknown",
                  "launched_from": "dashboard"}
    chart = chart_dir()
    helm = shutil.which("helm") or "helm"
    cmd = [helm, "template", name, str(chart), "-n", namespace(),
           "-f", str(chart / "presets" / f"{package.chart_preset}.yaml"),
           "--set-json", "toolkit.clusterEnvValues=" + json.dumps(dict(contract)),
           "--set", f"run.activeDeadlineSeconds={package.deadline_s}",
           "--set-json", "extraEnv=" + json.dumps(
               [{"name": "AGENTSYSPERF_EXPERIMENT", "value": json.dumps(experiment)}]),
           "--show-only", "templates/job.yaml"]
    if package.kind == "run":
        # The whole argv, model included where the experiment calls one: the preset's
        # fallback model (run.defaultModel) must not be added to a noop agent's.
        cmd += ["--set-json", "run.args=" + json.dumps(_run_args(package, chosen) + ["--run-id", run_id]),
                "--set", "run.defaultModel="]
    else:
        cmd += ["--set-json", "streams.rungs=" + json.dumps(list(RUNGS[chosen["rungs"].key])),
                "--set", f"streams.runIdPrefix={run_id}",
                "--set", f"streams.replay={replay_fixture()}"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"helm template failed: {out.stderr.strip()[:500]}")
    (job,) = [d for d in yaml.safe_load_all(out.stdout) if d and d.get("kind") == "Job"]
    labels = {EXPERIMENT_LABEL: "true", PACKAGE_LABEL: package.key}
    annotations = {RUN_ID_ANNOTATION: run_id, CHOICES_ANNOTATION: json.dumps(choices),
                   REQUESTER_ANNOTATION: requester or "unknown"}
    job["metadata"].setdefault("labels", {}).update(labels)
    job["metadata"].setdefault("annotations", {}).update(annotations)
    job["spec"]["template"]["metadata"].setdefault("labels", {}).update(labels)
    return job


def _experiment_jobs(batch) -> list:
    items = batch.list_namespaced_job(namespace(), label_selector=f"{EXPERIMENT_LABEL}=true").items
    try:
        items += batch.list_namespaced_job(namespace(), label_selector=f"{_LEGACY_LABEL}=true").items
    except Exception:  # noqa: BLE001 — legacy-labelled Jobs are optional  # nosec B110
        pass
    return items


def active_job(batch=None) -> Optional[str]:
    """The name of an experiment Job that has not finished, if any."""
    batch = batch or _apis()[1]
    for job in _experiment_jobs(batch):
        st = job.status
        if not (st.succeeded or st.failed) and job.metadata.deletion_timestamp is None:
            return job.metadata.name
    return None


def busy(batch=None) -> Optional[str]:
    """Why a start would be refused right now, or None: a live experiment Lease (held by any
    driver, started anywhere) or an unfinished experiment Job (one that has not taken the
    lease yet)."""
    try:
        live = lease.current()
    except Exception:  # noqa: BLE001 — no grant to read leases: the Job check still applies
        live = None
    if live and not live["expired"]:
        since = f" since {live['since']:%H:%M:%S} UTC" if live.get("since") else ""
        return f"an experiment is running: {live['holder']}{since}"
    job = active_job(batch)
    return f"an experiment Job is in flight: {job}" if job else None


def launch(key: str, picked: Optional[Mapping[str, str]] = None, requester: str = "",
           apis=None) -> Any:
    """Start package *key* with *picked* choices: ``{"job", "run_id", "package", "choices"}``
    or a :class:`Rejection`."""
    package = PACKAGES.get(key)
    if package is None:
        return Rejection(f"unknown experiment {key!r}")
    picked = dict(picked or {})
    why = unavailable(package, picked)
    if why:
        return Rejection(why)
    core, batch = apis or _apis()
    reason = busy(batch)
    if reason:
        return Rejection(reason + " — one at a time, cluster-wide")
    name, run_id = mint(package, picked)
    job = render_job(package, picked, name, run_id, read_contract(core), requester)
    batch.create_namespaced_job(namespace(), job)
    return {"job": job["metadata"]["name"], "run_id": run_id, "package": key,
            "choices": {c.key: package.resolve(picked)[c.key].key for c in package.choices}}


#: A Kubernetes object name (RFC 1123 label). A Job name from the page's URL is used
#: only if it is one.
_JOB_NAME = re.compile(r"[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?")


def valid_job_name(name: Optional[str]) -> bool:
    """Whether *name* can be a Job's name at all."""
    return bool(name) and bool(_JOB_NAME.fullmatch(name))


def is_experiment(job: Any) -> bool:
    """Whether *job* is one this page started: it carries the experiment label."""
    labels = (getattr(job, "metadata", None) and job.metadata.labels) or {}
    return labels.get(EXPERIMENT_LABEL) == "true" or labels.get(_LEGACY_LABEL) == "true"


def cancel(job_name: str, batch=None) -> str:
    """Delete the Job and its pod. The driver turns the SIGTERM into a sweep of its
    Sandboxes and releases the lease; each Sandbox is owned by the pod, so nothing is
    left behind. Only a Job this page started: the name can come from the URL, and the
    page's role may delete any Job in the namespace."""
    from kubernetes import client
    from kubernetes.client.exceptions import ApiException

    batch = batch or _apis()[1]
    refused = f"{job_name!r} is not an experiment this page started; nothing was cancelled."
    if not valid_job_name(job_name):
        return refused
    try:
        if not is_experiment(batch.read_namespaced_job(job_name, namespace())):
            return refused
    except ApiException as e:
        if e.status == 404:
            return f"{job_name} no longer exists; nothing to cancel."
        raise
    batch.delete_namespaced_job(job_name, namespace(),
                                body=client.V1DeleteOptions(propagation_policy="Background"))
    return f"Cancelled {job_name}: its pod gets SIGTERM, sweeps its sandboxes and frees the cluster."


# ── Progress ────────────────────────────────────────────────────────────────

def _chart_streams_defaults() -> Dict[str, Any]:
    values = yaml.safe_load((chart_dir() / "values.yaml").read_text())
    return values.get("streams") or {}


def ladder_plan(rungs: Tuple[int, ...]) -> List[Tuple[int, int]]:
    """``[(rung, task runs it will execute), ...]`` — the orchestrator's own arithmetic:
    ``repeats = max(1, ceil(stream_multiple × slots / tasks))``, each repeat every task."""
    d = _chart_streams_defaults()
    tasks = len(d.get("tasks") or [])
    multiple = float(d.get("streamMultiple") or 1.0)
    return [(n, max(1, math.ceil(multiple * n / tasks)) * tasks) for n in rungs]


def completed_by_rung(run_id: str, rungs: Tuple[int, ...], store=None) -> Dict[int, int]:
    """Task runs already stored per rung (``<run_id>_n<N>_…`` rows with an end time)."""
    if store is None:
        from agentsysperf.home import store_dsn
        from agentsysperf.storage import open_store

        store = open_store(store_dsn(), read_only=True)
    done = {n: 0 for n in rungs}
    for row in store.list_runs(limit=100_000):
        rid = str(row.get("run_id") or "")
        if not rid.startswith(run_id + "_n") or not row.get("end_time"):
            continue
        rung = rid[len(run_id) + 2:].split("_", 1)[0]
        if rung.isdigit() and int(rung) in done:
            done[int(rung)] += 1
    return done


def job_status(job_name: str, apis=None) -> Dict[str, Any]:
    """Job and pod state, for the status block. Missing Job -> ``{"state": "gone"}``.

    So is any Job this page did not start: the name can come from the URL, and this
    returns the Job's pod, whose log the page shows and whose Job it offers to cancel.
    """
    from kubernetes.client.exceptions import ApiException

    if not valid_job_name(job_name):
        return {"state": "gone"}
    core, batch = apis or _apis()
    try:
        job = batch.read_namespaced_job(job_name, namespace())
    except ApiException as e:
        if e.status == 404:
            return {"state": "gone"}
        raise
    if not is_experiment(job):
        return {"state": "gone"}
    st = job.status
    state = ("succeeded" if st.succeeded else "failed" if st.failed
             else "running" if st.active else "starting")
    pods = core.list_namespaced_pod(namespace(), label_selector=f"job-name={job_name}").items
    pod = pods[0] if pods else None
    ann = job.metadata.annotations or {}
    try:
        choices = json.loads(ann.get(CHOICES_ANNOTATION) or "{}")
    except ValueError:
        choices = {}
    return {
        "state": state,
        "started": st.start_time.timestamp() if st.start_time else None,
        "ended": st.completion_time.timestamp() if st.completion_time else (
            time.time() if st.failed else None),
        "node": pod.spec.node_name if pod else None,
        "pod": pod.metadata.name if pod else None,
        "pod_phase": pod.status.phase if pod else None,
        "run_id": ann.get(RUN_ID_ANNOTATION),
        "package": (job.metadata.labels or {}).get(PACKAGE_LABEL),
        "choices": choices,
        "requested_by": ann.get(REQUESTER_ANNOTATION),
    }


def sandboxes_in_flight(run_id: str, core=None) -> int:
    """Sandboxes of this run that exist right now. Every Sandbox the driver creates is
    labelled with its task run's id, which for a ladder starts with the ladder's id."""
    from kubernetes import client

    from agentsysperf.benchmarks.environments.pool import _CORE_GROUP, _SANDBOX_VERSION
    from agentsysperf.benchmarks.environments.sandbox import RUN_ID_LABEL, _dns_label

    core = core or _apis()[0]
    objs = client.CustomObjectsApi(core.api_client).list_namespaced_custom_object(
        _CORE_GROUP, _SANDBOX_VERSION, namespace(), "sandboxes", label_selector=RUN_ID_LABEL)
    prefix = _dns_label(run_id, limit=63)
    return sum(1 for o in objs.get("items", [])
               if (o["metadata"].get("labels") or {}).get(RUN_ID_LABEL, "").startswith(prefix))


def tail_log(pod: str, lines: int = 40, core=None) -> str:
    core = core or _apis()[0]
    try:
        return core.read_namespaced_pod_log(pod, namespace(), tail_lines=lines)
    except Exception:  # noqa: BLE001 — pod not started or already gone
        return ""


def history(limit: int = 10, batch=None) -> List[Dict[str, Any]]:
    batch = batch or _apis()[1]
    jobs = _experiment_jobs(batch)
    jobs.sort(key=lambda j: j.metadata.creation_timestamp, reverse=True)
    out = []
    for j in jobs[:limit]:
        st = j.status
        ann = j.metadata.annotations or {}
        labels = j.metadata.labels or {}
        try:
            choices = json.loads(ann.get(CHOICES_ANNOTATION) or "{}")
        except ValueError:
            choices = {}
        out.append({
            "job": j.metadata.name,
            "package": labels.get(PACKAGE_LABEL) or labels.get("agentsysperf.intel.com/demo-preset"),
            "choices": choices,
            "run_id": ann.get(RUN_ID_ANNOTATION),
            "requested_by": ann.get(REQUESTER_ANNOTATION),
            "state": "succeeded" if st.succeeded else "failed" if st.failed else "running",
            "started": st.start_time.timestamp() if st.start_time else None,
        })
    return out


__all__ = ["PACKAGES", "Rejection", "jobs_enabled", "launch", "cancel", "busy", "placement",
           "read_contract", "job_status", "ladder_plan", "completed_by_rung",
           "sandboxes_in_flight", "history", "unavailable", "live_model", "replay_fixture"]
