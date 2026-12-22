#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Per-role load on each node, read from the pods' own cgroups by a node-local observer.

    python -m agentsysperf.streams.role_load        # the observer (one per node, a DaemonSet)

WHAT IT ANSWERS
---------------
How much CPU and memory the **driver**, the **router**, the **sandboxes** and the
**store** used during a rung — separately, so a ladder's bend can be pinned on one of
them. Before this the Streams pages had the driver's own process CPU and each task
container's CPU, and lumped everything else on the driver's node into one "rest of the
host" bar: control plane, etcd, router replicas and dashboards together. The router had
no measurement on this path at all.

HOW
---
One observer per node reads ``cpu.stat``, ``memory.current`` for every pod on its node
from the host's ``/sys/fs/cgroup`` (read-only), once a second, and keeps the readings in
memory. A pod's role comes from its containers' names — the same names the NRI
balloons match on — so a role is measured exactly where its balloon puts it. Nothing
here execs into a measured pod (a sampler that execs puts its own work inside the
thing it measures).

At the end of a rung the driver asks every observer for that window (:func:`query`) and
the result is stored on the rung's ``__nodewindow`` row as ``role_load``.

COUNTERS ACROSS A CHANGING POD SET
----------------------------------
Task pods live 10-60 s, so summing cumulative ``usage_usec`` over "the pods present now"
would go negative every time one exits. Each interval's CPU is therefore the sum of
per-pod *deltas*: a pod seen before contributes ``now - before``; a pod seen for the
first time contributes all its usage (it started within the listing interval); a pod
that vanished contributes nothing for its last fraction of a second. That loss is at
most one sampling interval per pod, and it is why the sandbox total is checked against
the per-task cgroup readings before the router number is believed.
"""
from __future__ import annotations

import bisect
import collections
import json
import logging
import os
import resource
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from agentsysperf.benchmarks.environments.base import parse_cgroup_cpu_stat
from agentsysperf.multinode.host_facts import probe_root
from agentsysperf.pmu.sets import DEFAULT_IDLE_SECONDS, NODE_SCOPE_CGROUP, Busy, Forbidden, PmuSets

logger = logging.getLogger(__name__)

PORT = 9105
#: Listen address. All interfaces by default because the observer exists to be read
#: from OTHER pods (the driver's windows, the dashboard's facts) on the pod network;
#: a loopback default would make it inert for its purpose. ``OBSERVER_BIND`` narrows
#: it (e.g. the pod IP) where the network policy wants that. What it serves: cgroup
#: load samples, node facts and PMU control, no credentials; ``cgroup=`` requests are
#: confined to the cgroup root (:mod:`agentsysperf.pmu.sets`).
BIND_ALL = "0.0.0.0"  # nosec B104
#: The headless Service in front of the observers; resolving it returns every ready one.
SERVICE = "asp-role-observer.agent-sysperf.svc.cluster.local"
#: One reading a second for four hours: enough for any rung, bounded memory.
RING_SECONDS = 4 * 3600

# Container name -> role. The names the workloads actually use, which are also what the
# NRI balloons match on (deploy/cluster/profile.py ROLE_CONTAINERS). The router's container
# is "router" in agent-sandbox v0.5.x and "sandbox-router" in v1.x.
_ROLE_BY_CONTAINER = {"driver": "driver", "router": "router", "sandbox-router": "router",
                      "runtime": "sandbox"}
_STORE_NAMESPACE = "pgvector"
ROLES = ("driver", "router", "sandbox", "store")


def classify(pod: Mapping[str, Any]) -> Optional[str]:
    """The role a pod plays, or None for everything else on the node."""
    meta = pod.get("metadata") or {}
    if meta.get("namespace") == _STORE_NAMESPACE:
        return "store"
    for c in (pod.get("spec") or {}).get("containers") or []:
        role = _ROLE_BY_CONTAINER.get(c.get("name"))
        if role:
            return role
    return None


def pod_cgroup(pod: Mapping[str, Any], root: Path) -> Path:
    """The pod's cgroup directory under the systemd driver's layout.

    ``kubepods.slice/kubepods-<qos>.slice/kubepods-<qos>-pod<uid>.slice`` for Burstable
    and BestEffort; Guaranteed pods sit one level up, without the QoS slice. The uid's
    dashes become underscores, because systemd reserves ``-`` as its slice separator.
    """
    uid = str((pod.get("metadata") or {}).get("uid", "")).replace("-", "_")
    qos = str((pod.get("status") or {}).get("qosClass", "")).lower()
    base = root / "kubepods.slice"
    if qos == "guaranteed":
        return base / f"kubepods-pod{uid}.slice"
    return base / f"kubepods-{qos}.slice" / f"kubepods-{qos}-pod{uid}.slice"


def read_counters(cg: Path) -> Optional[Dict[str, int]]:
    """One pod's cumulative CPU counters and current memory, or None if it is gone."""
    try:
        stats = parse_cgroup_cpu_stat((cg / "cpu.stat").read_text())
        mem = int((cg / "memory.current").read_text().strip())
    except (OSError, ValueError):
        return None
    if stats is None:
        return None
    return {"usage_usec": stats.usage_usec, "nr_periods": stats.nr_periods,
            "nr_throttled": stats.nr_throttled, "throttled_usec": stats.throttled_usec,
            "mem_bytes": mem}


class Sampler:
    """Turns successive per-pod readings into per-interval, per-role deltas."""

    #: How long a pod's last reading is kept after it was last read. A pod missing from
    #: one round (cgroup briefly unreadable, a listing that lagged) must not come back as
    #: "first seen", or its whole lifetime's CPU would land in one interval.
    FORGET_AFTER_S = 30.0

    def __init__(self, ring_seconds: float = RING_SECONDS, interval: float = 1.0) -> None:
        self._prev: Dict[str, Tuple[Dict[str, int], float]] = {}
        self._last_t: Optional[float] = None
        self.samples: collections.deque = collections.deque(
            maxlen=max(1, int(ring_seconds / interval)))
        self.started = time.time()
        self._lock = threading.Lock()

    def add(self, t: float, readings: Mapping[str, Tuple[str, Dict[str, int]]]) -> None:
        """Fold one reading of every pod (``{pod uid: (role, counters)}``) in."""
        roles: Dict[str, Dict[str, int]] = {}
        for uid, (role, now) in readings.items():
            before = (self._prev.get(uid) or (None, 0.0))[0]
            r = roles.setdefault(role, {"cpu_usec": 0, "throttled_usec": 0,
                                        "nr_periods": 0, "nr_throttled": 0,
                                        "mem_bytes": 0, "pods": 0})
            for k in ("usage_usec", "throttled_usec", "nr_periods", "nr_throttled"):
                # A counter never goes backwards for one cgroup; if it does, the uid was
                # reused by a new cgroup, so count it as first seen.
                d = now[k] - before[k] if before and now[k] >= before[k] else now[k]
                r["cpu_usec" if k == "usage_usec" else k] += d
            r["mem_bytes"] += now["mem_bytes"]
            r["pods"] += 1
        with self._lock:
            if self._last_t is not None:   # the first reading only sets the baseline
                self.samples.append({"t": t, "dt": t - self._last_t, "roles": roles})
            self._last_t = t
            self._prev.update({uid: (now, t) for uid, (_, now) in readings.items()})
            self._prev = {uid: v for uid, v in self._prev.items()
                          if t - v[1] <= self.FORGET_AFTER_S}

    def window(self, start: float, end: float) -> Dict[str, Any]:
        """Per-role statistics over the intervals that ended within ``[start, end]``."""
        with self._lock:
            times = [s["t"] for s in self.samples]
            lo, hi = bisect.bisect_right(times, start), bisect.bisect_right(times, end)
            picked = list(self.samples)[lo:hi]
        covered = sum(s["dt"] for s in picked)
        out: Dict[str, Any] = {}
        for role in ROLES:
            cores = [s["roles"][role]["cpu_usec"] / 1e6 / s["dt"]
                     for s in picked if role in s["roles"] and s["dt"] > 0]
            if not cores:
                continue
            rs = [s["roles"][role] for s in picked if role in s["roles"]]
            cpu_s = sum(r["cpu_usec"] for r in rs) / 1e6
            periods = sum(r["nr_periods"] for r in rs)
            ordered = sorted(cores)
            out[role] = {
                "cpu_core_s": cpu_s,
                "cpu_cores_mean": cpu_s / covered if covered else None,
                "cpu_cores_p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
                "cpu_cores_max": ordered[-1],
                # None, not 0, without a CFS quota: no periods means nothing could throttle.
                "throttled_pct": (100.0 * sum(r["nr_throttled"] for r in rs) / periods)
                                 if periods else None,
                "throttled_s": sum(r["throttled_usec"] for r in rs) / 1e6,
                "mem_mb_max": max(r["mem_bytes"] for r in rs) / 2**20,
                "pods_max": max(r["pods"] for r in rs),
            }
        return {"start": start, "end": end, "samples": len(picked), "covered_s": covered,
                "partial": self.started > start, "roles": out}


# ── the observer process ─────────────────────────────────────────────────────

_SA = Path("/var/run/secrets/kubernetes.io/serviceaccount")


def _no_proxy_opener(context: Optional[ssl.SSLContext] = None) -> urllib.request.OpenerDirector:
    # Explicitly no proxy: a pod-IP or API-server request through a corporate proxy
    # fails, and the driver's environment carries one from the contract.
    handlers: List[Any] = [urllib.request.ProxyHandler({})]
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    return urllib.request.build_opener(*handlers)


def _list_pods(node: str) -> List[Dict[str, Any]]:
    host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
    port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
    query = urllib.parse.urlencode({"fieldSelector": f"spec.nodeName={node}"})
    req = urllib.request.Request(f"https://{host}:{port}/api/v1/pods?{query}",
                                 headers={"Authorization": f"Bearer {(_SA / 'token').read_text()}"})
    ctx = ssl.create_default_context(cafile=str(_SA / "ca.crt"))
    with _no_proxy_opener(ctx).open(req, timeout=10) as r:
        return json.load(r).get("items") or []


def window_bounds(q: Mapping[str, List[str]], now: float) -> Tuple[float, float]:
    """``[start, end]`` on THIS node's clock, from bounds given as seconds before now.

    Relative, not absolute: an absolute window is read on the asker's clock, and on
    one measured cluster a worker's clock ran 506 s ahead of the others (its NTP never
    synced), so an absolute window selected the wrong eight minutes on that node.
    """
    return now - float(q["ago_start"][0]), now - float(q["ago_end"][0])


def _run_sampler(sampler: Sampler, node: str, root: Path, interval: float,
                 by_name: Optional[Dict[str, str]] = None, pmu: Optional[PmuSets] = None) -> None:
    pods: Dict[str, Tuple[str, Path]] = {}
    listed = 0.0
    while True:
        t = time.time()
        if t - listed >= 5.0:   # pods change on a seconds scale; the API need not be hit faster
            try:
                pods = {}
                names: Dict[str, str] = {}
                for p in _list_pods(node):
                    cg = pod_cgroup(p, root)
                    # every pod by name, for /pmu/start?pod=: the driver names its task pod
                    names[p["metadata"]["name"]] = str(cg.relative_to(root))
                    role = classify(p)
                    if role:
                        pods[p["metadata"]["uid"]] = (role, cg)
                if by_name is not None:
                    by_name.clear()
                    by_name.update(names)
                listed = t
            except Exception:  # noqa: BLE001
                logger.warning("pod listing failed; keeping the previous set", exc_info=True)
        if pmu is not None:
            for k in pmu.reap(t):
                logger.warning("PMU set %s closed: no mark for %.0f s", k, pmu.idle_seconds)
        readings = {}
        for uid, (role, cg) in pods.items():
            c = read_counters(cg)
            if c is not None:
                readings[uid] = (role, c)
        sampler.add(t, readings)
        time.sleep(max(0.0, interval - (time.time() - t)))


def handle_pmu(method: str, path: str, q: Mapping[str, List[str]], pmu: Optional[PmuSets],
               by_name: Mapping[str, str]) -> Tuple[int, Dict[str, Any]]:
    """The ``/pmu`` endpoints as a function of their inputs: ``(status, body)``.

    ``POST /pmu/start?key=K&pod=NAME`` opens counters on that pod's cgroup (pods are known by
    name from the node's own listing); ``&scope=node`` opens them on ``kubepods.slice``;
    ``&cgroup=REL`` names one directly. ``GET /pmu/mark?key=K`` returns cumulative counts.
    ``POST /pmu/stop?key=K`` closes. ``GET /pmu`` is the status. Refusals carry their reason.
    """
    if pmu is None:
        return 503, {"error": "PMU counting is off on this observer (no host root or PMU_MAX_SETS=0)"}
    key = (q.get("key") or [""])[0]
    try:
        if path == "/pmu" and method == "GET":
            return 200, pmu.status()
        if not key:
            return 400, {"error": "key is required"}
        if path == "/pmu/start" and method == "POST":
            if q.get("pod"):
                name = q["pod"][0]
                if name not in by_name:
                    return 404, {"error": f"no pod {name!r} on this node (known: {len(by_name)})"}
                cgroup = by_name[name]
            elif (q.get("scope") or [""])[0] == "node":
                cgroup = NODE_SCOPE_CGROUP
            elif q.get("cgroup"):
                cgroup = q["cgroup"][0].strip("/")
                # Unauthenticated port: a relative path under the cgroup root, nothing else.
                if not cgroup or any(part in ("", ".", "..") for part in cgroup.split("/")):
                    return 400, {"error": "cgroup= must be a path relative to the cgroup root, "
                                          "without empty, '.' or '..' segments"}
            else:
                return 400, {"error": "one of pod=, scope=node or cgroup= is required"}
            return 200, pmu.start(key, cgroup)
        if path == "/pmu/mark" and method == "GET":
            return 200, pmu.mark(key)
        if path == "/pmu/stop" and method == "POST":
            return 200, pmu.stop(key)
    except KeyError:
        return 404, {"error": f"no open set {key!r}"}
    except Busy as e:
        return 429, {"error": str(e)}
    except Forbidden as e:
        return 403, {"error": str(e)}
    except FileNotFoundError as e:
        return 404, {"error": str(e)}
    except OSError as e:
        return 500, {"error": f"perf_event_open failed: {e}"}
    return 404, {"error": f"no such endpoint {method} {path}"}


def serve(node: str, root: Path = Path("/host/sys/fs/cgroup"), interval: float = 1.0,
          port: int = PORT, host_root: Optional[Path] = None, perfspect: str = "",
          pmu_max_sets: int = 4, pmu_idle_seconds: float = DEFAULT_IDLE_SECONDS,
          bind: str = BIND_ALL) -> None:
    """*host_root* is the node's filesystem mounted read-only (``/host``: its ``/proc``,
    ``/sys``, ``/usr``); ``GET /facts`` answers the Pre-flight probe from it, so a dashboard
    in a pod can report the nodes without ssh, and the ``/pmu`` endpoints count hardware
    events per cgroup (:mod:`agentsysperf.pmu`). None disables both.

    *bind* is the listen address (:data:`BIND_ALL` by default, see there)."""
    sampler = Sampler(interval=interval)
    by_name: Dict[str, str] = {}
    pmu = (PmuSets(root, host_root=host_root, max_sets=pmu_max_sets, idle_seconds=pmu_idle_seconds)
           if host_root is not None and pmu_max_sets > 0 else None)
    threading.Thread(target=_run_sampler, args=(sampler, node, root, interval, by_name, pmu),
                     daemon=True, name="sampler").start()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: Dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            if url.path.startswith("/pmu"):
                status, body = handle_pmu("POST", url.path, urllib.parse.parse_qs(url.query), pmu, by_name)
                self._send(status, {"node": node, **body})
            else:
                self.send_error(404)

        def do_GET(self) -> None:  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            if url.path.startswith("/pmu"):
                status, body = handle_pmu("GET", url.path, urllib.parse.parse_qs(url.query), pmu, by_name)
                self._send(status, {"node": node, **body})
                return
            if url.path == "/healthz":
                body = {"node": node, "samples": len(sampler.samples),
                        "pmu": pmu is not None and (pmu.paranoid() or 0) <= 0}
            elif url.path == "/facts" and host_root is not None:
                body = {"node": node, "captured_at": int(time.time()),
                        "facts": probe_root(host_root, hostname=node, perfspect=perfspect)}
            elif url.path == "/window":
                now = time.time()
                try:
                    start, end = window_bounds(urllib.parse.parse_qs(url.query), now)
                except (KeyError, ValueError):
                    self.send_error(400, "ago_start and ago_end (seconds before now) are required")
                    return
                body = {"node": node, "interval_s": interval, "observer_now": now,
                        **sampler.window(start, end)}
            else:
                self.send_error(404)
                return
            self._send(200, body)

        def log_message(self, *args: Any) -> None:  # one line per request is noise here
            pass

    logger.info("role observer on %s: %s every %.1fs, %s:%d, PMU sets cap %s", node, root,
                interval, bind, port, pmu_max_sets if pmu is not None else "off")
    ThreadingHTTPServer((bind, port), Handler).serve_forever()


# ── the driver's side ────────────────────────────────────────────────────────

def _observer_ips(service: str, port: int) -> List[str]:
    """The observers' IPs: the Service's DNS name, or — where cluster DNS does not
    resolve, i.e. a driver running on a node's host rather than in a pod — the Service's
    Endpoints read through the Kubernetes API. Raises ``OSError`` when neither answers,
    which every caller already treats as "no observer"."""
    try:
        return sorted({ai[4][0] for ai in socket.getaddrinfo(service, port, type=socket.SOCK_STREAM)})
    except OSError as dns_exc:
        name, _, rest = service.partition(".")
        namespace = rest.split(".", 1)[0] if rest else ""
        if not namespace:
            raise
        try:
            from k8s_agent_sandbox.k8s_helper import K8sHelper

            ep = K8sHelper().core_v1_api.read_namespaced_endpoints(name, namespace)
            ips = sorted({a.ip for sub in (ep.subsets or []) for a in (sub.addresses or [])})
        except Exception as exc:  # noqa: BLE001 — no SDK, no kubeconfig, RBAC, 404
            raise OSError(f"{dns_exc}; endpoints lookup failed too: {exc}") from exc
        if not ips:
            raise OSError(f"{dns_exc}; {namespace}/{name} has no ready endpoints") from dns_exc
        return ips


def query(start: float, end: float, *, service: str = SERVICE, port: int = PORT,
          timeout: float = 5.0) -> Dict[str, Any]:
    """Every observer's reading of ``[start, end]``: ``{"nodes": {node: window}, "errors"}``.

    Never raises — a missing observer is a missing reading, recorded as such, not a
    failed run.
    """
    try:
        ips = _observer_ips(service, port)
    except OSError as exc:
        return {"nodes": {}, "errors": [f"{service}: {exc}"], "source": service}
    nodes: Dict[str, Any] = {}
    errors: List[str] = []
    opener = _no_proxy_opener()
    for ip in ips:
        sent = time.time()
        url = f"http://{ip}:{port}/window?ago_start={sent - start}&ago_end={sent - end}"
        try:
            with opener.open(url, timeout=timeout) as r:
                w = json.load(r)
            got = time.time()
            # The observer's clock minus ours, to within the round trip: recorded on
            # every rung, so a node whose time drifted is visible in the data.
            w["clock_skew_s"] = round(w.get("observer_now", got) - (sent + got) / 2, 3)
            w["rtt_s"] = round(got - sent, 4)
            nodes[w.pop("node")] = w
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{ip}: {exc}")
    return {"start": start, "end": end, "nodes": nodes, "errors": errors, "source": service}


def facts(*, service: str = SERVICE, port: int = PORT, timeout: float = 5.0) -> Dict[str, Any]:
    """Every observer's node facts: ``{"nodes": {node: {"facts", "captured_at"}}, "errors"}``.

    Never raises; a node without a ready observer is simply not in ``nodes``, and the
    Pre-flight page then shows its tool and sysctl rows as not probed.
    """
    try:
        ips = _observer_ips(service, port)
    except OSError as exc:
        return {"nodes": {}, "errors": [f"{service}: {exc}"], "source": service}
    nodes: Dict[str, Any] = {}
    errors: List[str] = []
    opener = _no_proxy_opener()
    for ip in ips:
        try:
            with opener.open(f"http://{ip}:{port}/facts", timeout=timeout) as r:
                body = json.load(r)
            nodes[body.pop("node")] = body
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{ip}: {exc}")
    return {"nodes": nodes, "errors": errors, "source": service}


def observers(*, service: str = SERVICE, port: int = PORT, timeout: float = 3.0) -> Dict[str, str]:
    """``{node: ip}`` of every ready observer, from ``/healthz``."""
    try:
        ips = _observer_ips(service, port)
    except OSError:
        return {}
    opener = _no_proxy_opener()
    out: Dict[str, str] = {}
    for ip in ips:
        try:
            with opener.open(f"http://{ip}:{port}/healthz", timeout=timeout) as r:
                out[json.load(r)["node"]] = ip
        except Exception as e:  # noqa: BLE001 — not answering means not ready
            logger.debug("observer %s:%d not ready: %s", ip, port, e)
            continue
    return out


class ObserverError(RuntimeError):
    """An observer refused or failed a PMU request; ``status`` and the body's reason."""

    def __init__(self, status: int, body: Mapping[str, Any]) -> None:
        super().__init__(f"{status}: {body.get('error') or body}")
        self.status, self.body = status, dict(body)


def pmu_call(ip: str, method: str, path: str, *, port: int = PORT, timeout: float = 10.0,
             **params: str) -> Dict[str, Any]:
    """One ``/pmu`` request to the observer at ``ip``: ``start``/``stop`` are POST, ``mark`` GET."""
    url = f"http://{ip}:{port}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with _no_proxy_opener().open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode() or "{}")
        except ValueError:
            body = {"error": str(e)}
        raise ObserverError(e.code, body) from None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    node = os.environ.get("NODE_NAME", "")
    if not node:
        raise SystemExit("NODE_NAME is required (set it from spec.nodeName)")
    host_root = os.environ.get("HOST_ROOT", "")
    # One counter set is 9 events x every CPU in file descriptors (3,456 on a 384-CPU node);
    # the container's soft limit is 1024 and its hard limit is what the runtime allows.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard > soft:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    serve(node, Path(os.environ.get("CGROUP_ROOT", "/host/sys/fs/cgroup")),
          float(os.environ.get("SAMPLE_INTERVAL", "1.0")),
          host_root=Path(host_root) if host_root else None,
          perfspect=os.environ.get("PERFSPECT_PATH", ""),
          pmu_max_sets=int(os.environ.get("PMU_MAX_SETS", "4")),
          pmu_idle_seconds=float(os.environ.get("PMU_IDLE_SECONDS", str(DEFAULT_IDLE_SECONDS))),
          bind=os.environ.get("OBSERVER_BIND", BIND_ALL))


if __name__ == "__main__":
    main()
