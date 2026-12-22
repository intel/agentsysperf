#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Node-scope counters for a ladder rung: one set per sandbox node, over the whole rung.

Per-pod sets at N=192 would be 192 x 9 events per CPU of context-switch work, which is the
overhead this project refuses to add to the thing it measures. One set per node on
``kubepods.slice`` is nine events per CPU, and at density that cgroup *is* the sandbox
population. The result per node and rung: IPC, miss rates, instructions per second, the
population's CPU seconds and from it the effective frequency, which across rungs says
whether turbo held as agents were added.

Every observer is asked; one that refuses (master1 at paranoid 4, by design) is a named
absence in ``errors``, never a failed rung.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from agentsysperf.pmu import perf_event as P

logger = logging.getLogger(__name__)


class _Client:
    def observers(self) -> Dict[str, str]:
        from agentsysperf.streams import role_load
        return role_load.observers()

    def call(self, ip: str, method: str, path: str, **params: str) -> Dict[str, Any]:
        from agentsysperf.streams import role_load
        return role_load.pmu_call(ip, method, path, **params)


def start(run_id: str, *, client: Optional[Any] = None) -> Dict[str, Any]:
    """Open a node-scope set on every observer that will; take a baseline mark on each."""
    client = client or _Client()
    handle: Dict[str, Any] = {"key": f"{run_id}:node"[-120:], "sets": {}, "errors": {}, "client": client}
    try:
        nodes = client.observers()
    except Exception as e:  # noqa: BLE001
        handle["errors"]["*"] = f"observers unreachable: {e}"
        return handle
    for node, ip in sorted(nodes.items()):
        try:
            got = client.call(ip, "POST", "/pmu/start", key=handle["key"], scope="node")
            base = client.call(ip, "GET", "/pmu/mark", key=handle["key"])
            handle["sets"][node] = {"ip": ip, "cgroup": got.get("cgroup"), "fds": got.get("fds"),
                                    "open_seconds": got.get("open_seconds"), "baseline": base}
        except Exception as e:  # noqa: BLE001
            handle["errors"][node] = str(e)
    return handle


def stop(handle: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Final mark and close on every open set; the rung's reading per node."""
    if not handle:
        return {"nodes": {}, "errors": {"*": "not started"}}
    client = handle["client"]
    out: Dict[str, Any] = {"nodes": {}, "errors": dict(handle["errors"]), "scope": "kubepods.slice",
                           "events": list(P.DEFAULT_EVENTS)}
    for node, s in handle["sets"].items():
        try:
            end = client.call(s["ip"], "GET", "/pmu/mark", key=handle["key"])
            b = s["baseline"]
            d = P.delta(_reading(b), _reading(end))
            seconds = max(0.0, float(end["at"]) - float(b["at"]))
            cpu_s = None
            if end.get("cpu_usage_usec") is not None and b.get("cpu_usage_usec") is not None:
                cpu_s = (end["cpu_usage_usec"] - b["cpu_usage_usec"]) / 1e6
            out["nodes"][node] = {**P.derive(d, seconds=seconds, cpu_seconds=cpu_s if cpu_s else None),
                                  "cgroup": s.get("cgroup"), "fds": s.get("fds"),
                                  "open_seconds": s.get("open_seconds"), "cpus": end.get("cpus")}
        except Exception as e:  # noqa: BLE001
            out["errors"][node] = f"read failed: {e}"
        finally:
            try:
                client.call(s["ip"], "POST", "/pmu/stop", key=handle["key"])
            except Exception as e:  # noqa: BLE001
                logger.warning("node pmu: could not stop the set on %s: %s (the observer reaps it)", node, e)
    return out


def _reading(m: Dict[str, Any]) -> P.Reading:
    return P.Reading(at=float(m["at"]), counts=dict(m["counts"]), time_enabled_ns=int(m["time_enabled_ns"]),
                     time_running_ns=int(m["time_running_ns"]), cpus=int(m.get("cpus") or 0))


__all__ = ["start", "stop"]
