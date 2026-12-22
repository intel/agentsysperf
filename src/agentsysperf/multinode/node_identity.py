#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Node identity + config provenance for multi-node sweeps.

A cross-node knee comparison is only defensible if the nodes are characterized.
:func:`detect_platform` already captures *hardware* (cores, NUMA, cache, BW);
this module adds the *software/config* axes that silently confound a SKU
comparison — kernel, microcode, CPU governor, THP, and perf paranoia.

The failure this prevents: node A shows a knee at density 1.5 and node B at 2.5,
the write-up concludes "SKU matters" — when actually node A was on the
``powersave`` governor. Config drift looks exactly like a hardware difference in
a throughput curve.

Everything here is read-only (/proc, /sys, uname) and degrades to ``None`` rather
than raising: a missing sysfs path on a container must not abort a sweep. But
:func:`compare_nodes` is deliberately loud — it reports drift as findings the
caller is expected to surface, per the project's measured-not-assumed rule.
"""
from __future__ import annotations

import json
import logging
import platform as _platform
import socket
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

# Axes that MUST match across nodes for a SKU comparison to be interpretable.
# Hardware differences are the thing under study; these are not.
CONFOUNDING_AXES = ("kernel", "microcode", "governor", "thp")


def _read(path: str) -> Optional[str]:
    """Read a sysfs/procfs scalar; None if absent or unreadable."""
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return None


def _read_governor() -> Optional[str]:
    """CPU frequency governor. Returns a single value, or 'mixed:a,b' if CPUs
    disagree — mixed governors are themselves a measurement hazard worth naming.
    """
    base = Path("/sys/devices/system/cpu")
    try:
        govs = {
            p.read_text().strip()
            for p in base.glob("cpu[0-9]*/cpufreq/scaling_governor")
        }
    except OSError:
        return None
    if not govs:
        return None
    if len(govs) == 1:
        return govs.pop()
    return "mixed:" + ",".join(sorted(govs))


def _read_thp() -> Optional[str]:
    """Transparent hugepage setting, unwrapped from its [bracket] notation."""
    raw = _read("/sys/kernel/mm/transparent_hugepage/enabled")
    if not raw:
        return None
    for token in raw.split():
        if token.startswith("[") and token.endswith("]"):
            return token[1:-1]
    return raw


def _read_microcode() -> Optional[str]:
    """Microcode revision from /proc/cpuinfo (first occurrence)."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("microcode"):
                return line.split(":", 1)[1].strip()
    except (OSError, IndexError):
        return None
    return None


def _read_cpu_model() -> Optional[str]:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, IndexError):
        return None
    return None


def _read_mem_total_mb() -> Optional[int]:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except (OSError, IndexError, ValueError):
        return None
    return None


def _read_numa_nodes() -> Optional[int]:
    try:
        nodes = list(Path("/sys/devices/system/node").glob("node[0-9]*"))
        return len(nodes) or None
    except OSError:
        return None


@dataclass
class NodeIdentity:
    """One node's hardware + config fingerprint at sweep time."""

    host_id: str
    captured_at: int

    # Hardware (from PlatformInfo where available, else /proc fallback)
    cpu_model: Optional[str] = None
    physical_cores: int = 0
    logical_cpus: int = 0
    numa_nodes: int = 0
    mem_total_mb: Optional[int] = None

    # Config — the confounders
    kernel: Optional[str] = None
    microcode: Optional[str] = None
    governor: Optional[str] = None
    thp: Optional[str] = None
    perf_event_paranoid: Optional[str] = None

    # Full PlatformInfo snapshot, for anything not promoted to a column
    platform: Dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> Dict[str, Any]:
        """Flatten to the sweep_group_nodes column shape."""
        return {
            "host_id": self.host_id,
            "platform_json": json.dumps(self.platform),
            "cpu_model": self.cpu_model,
            "physical_cores": self.physical_cores,
            "logical_cpus": self.logical_cpus,
            "numa_nodes": self.numa_nodes,
            "mem_total_mb": self.mem_total_mb,
            "kernel": self.kernel,
            "microcode": self.microcode,
            "governor": self.governor,
            "thp": self.thp,
            "captured_at": self.captured_at,
            "metadata": json.dumps({"perf_event_paranoid": self.perf_event_paranoid}),
        }


def identity_from_facts(facts: Any) -> Optional[NodeIdentity]:
    """Build a :class:`NodeIdentity` from a REMOTE probe result.

    Exists because :func:`capture_node_identity` reads **this** machine's
    ``/proc`` and ``/sys`` and takes ``host_id`` as a label only. Calling it while
    labelling the row with another node's name would write the driver's hardware
    under the worker's name — a fabricated provenance row, and the precise class
    of mislabelling that ``sweep_group_nodes`` exists to prevent (its migration:
    "an apparent SKU difference ... may actually be a config difference").

    ``agentsysperf.multinode.remote_facts.probe_node`` really reads the target
    node — the same probe text, run over ssh — and supplies every field this
    dataclass has.

    Returns ``None`` for an unreachable node. **Not** a partially-filled identity:
    a group whose nodes are unattributed cannot support the comparison it exists
    for, so the caller must refuse rather than store a guess.
    """
    if not getattr(facts, "reachable", False):
        return None
    return NodeIdentity(
        host_id=facts.get("hostname") or getattr(facts, "host", "") or "unknown",
        captured_at=int(getattr(facts, "captured_at", 0) or int(time.time())),
        cpu_model=facts.get("cpu_model") or None,
        physical_cores=facts.int_("physical_cores") or 0,
        logical_cpus=facts.int_("logical_cpus") or 0,
        numa_nodes=facts.int_("numa_nodes") or 0,
        mem_total_mb=facts.int_("mem_total_mb"),
        kernel=facts.get("kernel") or None,
        microcode=facts.get("microcode") or None,
        governor=facts.get("governor") or None,
        thp=facts.get("thp") or None,
        perf_event_paranoid=facts.get("perf_event_paranoid") or None,
        # The probe's full key/value set, so anything not promoted to a column
        # (ISA flags, tool availability, l3_size) still travels with the row.
        platform=dict(getattr(facts, "facts", {}) or {}),
    )


def capture_node_identity(*, host_id: Optional[str] = None) -> NodeIdentity:
    """Snapshot this node's hardware + config provenance.

    Hardware comes from :func:`detect_platform` when it is importable (it
    carries cache/BW/NUMA detail the /proc fallback lacks); config always comes
    from sysfs. Never raises — an unreadable path yields ``None`` so a sweep on a
    restricted container still records what it could see.
    """
    plat: Dict[str, Any] = {}
    physical = logical = numa = 0
    model = None
    try:
        from agentsysperf.platform.detect import detect_platform

        info = detect_platform()
        plat = asdict(info)
        physical = getattr(info, "physical_cores", 0) or 0
        logical = getattr(info, "logical_cpus", 0) or 0
        numa = getattr(info, "numa_nodes", 0) or 0
        model = getattr(info, "model_name", None) or getattr(info, "cpu_model", None)
    except Exception:  # noqa: BLE001 — provenance must never abort a sweep
        logger.warning("detect_platform() unavailable; using /proc fallback", exc_info=True)

    # /proc fallback for anything PlatformInfo didn't supply.
    model = model or _read_cpu_model()
    numa = numa or (_read_numa_nodes() or 0)
    if not logical:
        try:
            import os

            logical = os.cpu_count() or 0
        except Exception:  # noqa: BLE001
            logical = 0

    return NodeIdentity(
        host_id=host_id or socket.gethostname(),
        captured_at=int(time.time()),
        cpu_model=model,
        physical_cores=physical,
        logical_cpus=logical,
        numa_nodes=numa,
        mem_total_mb=_read_mem_total_mb(),
        kernel=_platform.release(),
        microcode=_read_microcode(),
        governor=_read_governor(),
        thp=_read_thp(),
        perf_event_paranoid=_read("/proc/sys/kernel/perf_event_paranoid"),
        platform=plat,
    )


def compare_nodes(nodes: Sequence[NodeIdentity]) -> Dict[str, Any]:
    """Check whether a set of nodes is comparable; report drift explicitly.

    Returns ``{"comparable": bool, "hardware_differs": [...],
    "config_drift": {axis: {value: [hosts]}}, "findings": [str]}``.

    ``comparable`` is False when any *config* axis drifts — that is the
    confounder. Hardware differences are reported too but do NOT set
    ``comparable=False``: comparing SKUs may be the entire point of the
    experiment. The caller decides; this function only refuses to hide it.
    """
    if len(nodes) < 2:
        return {
            "comparable": True,
            "hardware_differs": [],
            "config_drift": {},
            "findings": ["Single node — nothing to compare."],
        }

    findings: List[str] = []

    config_drift: Dict[str, Dict[str, List[str]]] = {}
    for axis in CONFOUNDING_AXES:
        buckets: Dict[str, List[str]] = {}
        for n in nodes:
            buckets.setdefault(str(getattr(n, axis)), []).append(n.host_id)
        if len(buckets) > 1:
            config_drift[axis] = buckets
            detail = "; ".join(f"{v!r}: {', '.join(h)}" for v, h in sorted(buckets.items()))
            findings.append(
                f"CONFOUNDED — {axis} differs across nodes ({detail}). "
                f"A knee difference cannot be attributed to SKU until this matches."
            )

    hardware_differs: List[str] = []
    for axis in ("cpu_model", "physical_cores", "logical_cpus", "numa_nodes"):
        values = {str(getattr(n, axis)) for n in nodes}
        if len(values) > 1:
            hardware_differs.append(axis)
    if hardware_differs:
        findings.append(
            f"Hardware differs across nodes ({', '.join(hardware_differs)}) — "
            f"this is a SKU-scaling experiment, not a reproducibility experiment."
        )
    else:
        findings.append(
            "Hardware identical across nodes — this measures reproducibility, "
            "not SKU scaling."
        )

    # A mixed governor on a SINGLE node is its own hazard, independent of drift.
    for n in nodes:
        if n.governor and n.governor.startswith("mixed:"):
            findings.append(
                f"{n.host_id}: CPUs report different frequency governors "
                f"({n.governor}) — frequency behavior is not uniform within the node."
            )

    return {
        "comparable": not config_drift,
        "hardware_differs": hardware_differs,
        "config_drift": config_drift,
        "findings": findings,
    }


__all__ = [
    "NodeIdentity",
    "capture_node_identity",
    "identity_from_facts",
    "compare_nodes",
    "CONFOUNDING_AXES",
]
