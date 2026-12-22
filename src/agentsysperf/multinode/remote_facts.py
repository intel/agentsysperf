#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Uniform node fact collection for side-by-side multi-node views.

``preflight.SystemCheck`` and ``multinode.node_identity.capture_node_identity``
both read the *running* box's /proc and /sys directly. That is correct for a
single-node run and useless for a two-node comparison: there is no way to ask
either of them about ``worker1``.

The naive fix — run ``SystemCheck`` locally and shell out to a handful of ad-hoc
``ssh worker1 cat …`` commands for the remote column — produces a table whose two
halves were computed by different code. Any difference between the columns is
then ambiguous: it could be the nodes, or it could be the two implementations.
For a side-by-side panel that ambiguity is the whole failure mode.

So this module defines the probe **once**, as a shell program (:data:`PROBE_SH`),
and runs that same text locally and over ssh. Both columns are therefore produced
by identical logic, and a difference means the nodes differ. Evaluation
(:func:`evaluate`) is likewise a single table applied to both.

Scope, stated rather than implied:

* Everything here is read-only (``/proc``, ``/sys``, ``command -v``) and never
  needs sudo, so it works on a worker that has no repo, no venv, and no
  AgentSysPerf install. ``worker1`` runs Python 3.10 and cannot import this
  package at all — which is exactly why the probe is shell, not Python.
* It does **not** replace ``SystemCheck``. That check has 11 checks including
  microarchitecture inference and kernel headers; this has the subset that is
  cheaply observable over ssh. The dashboard shows both, labelled.
* A node that cannot be reached yields ``reachable=False`` with the ssh error,
  never an exception and never a silently-empty column.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: ssh options for every remote probe: never prompt (a password prompt would
#: hang a dashboard render), fail fast rather than stall.
_SSH_OPTS = (
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
    "-o", "ConnectTimeout=8",
)

#: The single probe, run verbatim on every node. Emits ``key=value`` lines; a
#: fact that cannot be read is emitted as an empty value rather than omitted, so
#: "unreadable" and "not probed" stay distinguishable downstream.
#:
#: Written for ``sh``, not bash — a worker's default shell is not our business.
PROBE_SH = r"""
emit() { printf '%s=%s\n' "$1" "$2"; }
r() { [ -r "$1" ] && tr -d '\n' < "$1" || printf ''; }

emit hostname "$(hostname)"
emit cpu_model "$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)"
emit vendor "$(awk -F': ' '/^vendor_id/{print $2; exit}' /proc/cpuinfo)"
emit microcode "$(awk -F': ' '/^microcode/{print $2; exit}' /proc/cpuinfo)"
emit logical_cpus "$(getconf _NPROCESSORS_ONLN 2>/dev/null)"
# /proc/cpuinfo's 'cpu cores' is PER SOCKET. Reporting it as the node's physical
# core count understates a 2-socket box by 2x, so multiply it out here.
_cps="$(awk -F': ' '/^cpu cores/{print $2; exit}' /proc/cpuinfo)"
_sox="$(awk -F': ' '/^physical id/{print $2}' /proc/cpuinfo | sort -u | wc -l)"
emit cores_per_socket "$_cps"
emit sockets "$_sox"
emit physical_cores "$( [ -n "$_cps" ] && [ "$_sox" -gt 0 ] 2>/dev/null && echo $((_cps * _sox)) || printf '' )"
emit numa_nodes "$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l)"

# ISA capability, per node. detect_platform() reports these too, but only for the
# box it runs on — and "both nodes are the same SKU so the flags must match" is
# an inference, not a measurement. Read them on each node instead.
_flags=" $(awk -F': ' '/^flags/{print $2; exit}' /proc/cpuinfo) "
for _f in amx_tile amx_bf16 amx_int8 avx512f avx512_bf16; do
  case "$_flags" in *" $_f "*) emit "isa_$_f" yes ;; *) emit "isa_$_f" no ;; esac
done
# Find L3 by its declared level rather than assuming it is index3 — the index
# numbering is not guaranteed across microarchitectures.
_l3=""
for _c in /sys/devices/system/cpu/cpu0/cache/index[0-9]*; do
  [ -r "$_c/level" ] || continue
  [ "$(cat "$_c/level")" = "3" ] || continue
  _l3="$(cat "$_c/size" 2>/dev/null)"
  break
done
emit l3_size "$_l3"
emit mem_total_mb "$(awk '/^MemTotal:/{printf "%d", $2/1024}' /proc/meminfo)"
emit kernel "$(uname -r)"
emit os "$(awk -F'"' '/^PRETTY_NAME/{print $2}' /etc/os-release 2>/dev/null)"
emit uptime_s "$(awk '{printf "%d", $1}' /proc/uptime)"
emit loadavg "$(awk '{print $1}' /proc/loadavg)"

# Governor: report the SET of values, so a node whose CPUs disagree is visible
# as 'mixed:...' rather than collapsing to whichever CPU we happened to read.
_g="$(cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor 2>/dev/null | sort -u | tr '\n' ',' | sed 's/,$//')"
case "$_g" in
  *,*) emit governor "mixed:$_g" ;;
  *)   emit governor "$_g" ;;
esac
emit governor_cpus "$(ls -d /sys/devices/system/cpu/cpu[0-9]*/cpufreq 2>/dev/null | wc -l)"

emit thp "$(sed -n 's/.*\[\([a-z]*\)\].*/\1/p' /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
emit perf_event_paranoid "$(r /proc/sys/kernel/perf_event_paranoid)"
emit nmi_watchdog "$(r /proc/sys/kernel/nmi_watchdog)"
emit smt_control "$(r /sys/devices/system/cpu/smt/control)"
emit no_turbo "$(r /sys/devices/system/cpu/intel_pstate/no_turbo)"
emit msr_module "$(lsmod 2>/dev/null | awk '$1=="msr"{print "loaded"; exit}')"

for t in perf numactl cpupower docker kubelet containerd; do
  p="$(command -v $t 2>/dev/null)"
  emit "tool_$t" "$p"
done
emit tool_perfspect "$( [ -x "$HOME/perfspect/perfspect" ] && echo "$HOME/perfspect/perfspect" || command -v perfspect 2>/dev/null )"
emit tool_emon "$(command -v emon 2>/dev/null)"
emit sep_driver "$(lsmod 2>/dev/null | awk '$1=="sep5"||$1=="sep"{print "loaded"; exit}')"
"""


@dataclass
class NodeFacts:
    """One node's probe result. ``reachable=False`` carries the reason."""

    host: str
    reachable: bool = True
    error: str = ""
    probe_ms: float = 0.0
    captured_at: int = 0
    facts: Dict[str, str] = field(default_factory=dict)

    def get(self, key: str, default: str = "") -> str:
        return self.facts.get(key, default) or default

    def int_(self, key: str) -> Optional[int]:
        try:
            return int(self.facts.get(key, "") or "")
        except (TypeError, ValueError):
            return None


def _parse(stdout: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


def probe_node(host: str = "", *, timeout: float = 25.0) -> NodeFacts:
    """Run :data:`PROBE_SH` on ``host`` (empty string = this box).

    Never raises. A node that is down, unroutable, or missing key-based ssh comes
    back as ``reachable=False`` with the stderr text, because a dashboard that
    renders an empty column for an unreachable node is indistinguishable from one
    rendering a node with no findings.
    """
    label = host or "local"
    started = time.time()
    if host:
        cmd = ["ssh", *_SSH_OPTS, host, "sh -s"]
    else:
        cmd = ["sh", "-s"]
    try:
        proc = subprocess.run(
            cmd, input=PROBE_SH, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError) as e:
        return NodeFacts(host=label, reachable=False, error=str(e),
                         probe_ms=(time.time() - started) * 1000,
                         captured_at=int(started))
    elapsed = (time.time() - started) * 1000
    facts = _parse(proc.stdout)
    if proc.returncode != 0 and not facts:
        return NodeFacts(host=label, reachable=False,
                         error=(proc.stderr or "").strip()[:400] or f"exit {proc.returncode}",
                         probe_ms=elapsed, captured_at=int(started))
    # Prefer the probe's own view of its hostname over the ssh alias we used to
    # reach it — 'worker1' the alias and 'worker1' the host need not agree.
    return NodeFacts(host=facts.get("hostname") or label, reachable=True,
                     probe_ms=elapsed, captured_at=int(started), facts=facts)


def probe_nodes(hosts: Sequence[str], *, timeout: float = 25.0) -> List[NodeFacts]:
    """Probe several nodes. ``""`` in ``hosts`` means this box.

    Sequential on purpose: two nodes at ~200 ms of ssh each is not worth a thread
    pool, and a serial loop keeps the failure attribution obvious.
    """
    return [probe_node(h, timeout=timeout) for h in hosts]


# ─── Evaluation ──────────────────────────────────────────────────────────
#
# One rule table applied to every node. Statuses reuse
# ``preflight.CheckStatus`` values so the two panels read the same way:
# OK / WARNING / MISCONFIGURED / MISSING / SKIPPED.

def _eval_governor(v: str) -> tuple:
    if not v:
        return "SKIPPED", "cpufreq not exposed"
    if v.startswith("mixed:"):
        return "MISCONFIGURED", "CPUs disagree — frequency behaviour is not uniform"
    if v == "performance":
        return "OK", ""
    return "MISCONFIGURED", f"{v!r} lets frequency float; latency numbers are confounded"


def _eval_paranoid(v: str) -> tuple:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return "SKIPPED", "unreadable"
    return ("OK", "") if n <= 1 else ("MISCONFIGURED", "perf counters need <= 1")


def _eval_thp(v: str) -> tuple:
    if not v:
        return "SKIPPED", "unreadable"
    if v == "always":
        return "WARNING", "'always' adds allocation-time variance"
    return "OK", ""


def _eval_nmi(v: str) -> tuple:
    if v == "":
        return "SKIPPED", "unreadable"
    return ("OK", "") if v == "0" else ("WARNING", "watchdog consumes a PMU counter")


#: ``(label, fact_key, expected_text, evaluator)``. An evaluator returns
#: ``(status, note)``; ``None`` means "presence of the fact is the check".
CHECKS = (
    ("CPU vendor", "vendor", "GenuineIntel",
     lambda v: ("OK", "") if v == "GenuineIntel" else ("MISCONFIGURED", "Intel-only tooling")),
    ("CPU governor", "governor", "performance", _eval_governor),
    ("perf_event_paranoid", "perf_event_paranoid", "<= 1", _eval_paranoid),
    ("NMI watchdog", "nmi_watchdog", "0", _eval_nmi),
    ("Transparent hugepages", "thp", "madvise or never", _eval_thp),
    ("MSR module", "msr_module", "loaded",
     lambda v: ("OK", "") if v == "loaded" else ("WARNING", "some tools need /dev/cpu/*/msr")),
    ("perf tool", "tool_perf", "present",
     lambda v: ("OK", "") if v else ("MISSING", "L3 measurement layer needs it")),
    ("numactl", "tool_numactl", "present",
     lambda v: ("OK", "") if v else ("MISSING", "NUMA pinning unavailable")),
    ("PerfSpect", "tool_perfspect", "present",
     lambda v: ("OK", "") if v else ("WARNING", "optional: TMA breakdown unavailable")),
    ("emon", "tool_emon", "present (optional)",
     lambda v: ("OK", "") if v else ("MISSING", "not installed; needs the SEP driver")),
)


def evaluate(node: NodeFacts) -> List[Dict[str, Any]]:
    """Apply :data:`CHECKS` to one node's facts.

    An unreachable node returns one SKIPPED row per check rather than an empty
    list, so the side-by-side table keeps its rows aligned.
    """
    rows: List[Dict[str, Any]] = []
    for label, key, expected, rule in CHECKS:
        if not node.reachable:
            rows.append({"name": label, "current": "—", "expected": expected,
                         "status": "SKIPPED", "note": "node unreachable"})
            continue
        if key not in node.facts:
            # Absent is "nobody read this", not "it is not there": a dashboard in a pod
            # gets some facts from the Node object and the rest from the node's
            # observer, and before the observer answers (or without one) the tool and
            # sysctl facts are simply not probed. Scoring that MISSING once put
            # "0/10 OK" on three nodes that all had perf and numactl installed.
            rows.append({"name": label, "current": "—", "expected": expected,
                         "status": "SKIPPED", "note": "not probed from here"})
            continue
        raw = node.get(key)
        status, note = rule(raw)
        rows.append({
            "name": label,
            # Tool checks store a path; show presence, not the path, so the
            # column stays narrow and comparable.
            "current": (("yes" if raw else "no") if key.startswith("tool_") or key == "msr_module"
                        else (raw or "—")),
            "expected": expected,
            "status": status,
            "note": note,
        })
    return rows


def compare_facts(nodes: Sequence[NodeFacts],
                  axes: Sequence[str] = ("kernel", "microcode", "governor", "thp",
                                         "perf_event_paranoid", "smt_control")) -> Dict[str, Any]:
    """Report drift across nodes on the axes that confound a SKU comparison.

    Mirrors ``node_identity.compare_nodes`` but operates on probe facts, so it
    covers the remote node too. Hardware differences are reported without setting
    ``comparable=False`` — comparing SKUs may be the point of the experiment.
    """
    live = [n for n in nodes if n.reachable]
    if len(live) < 2:
        return {"comparable": True, "config_drift": {}, "hardware_differs": [],
                "findings": [f"Only {len(live)} node(s) reachable — nothing to compare."]}

    findings: List[str] = []
    drift: Dict[str, Dict[str, List[str]]] = {}
    for axis in axes:
        buckets: Dict[str, List[str]] = {}
        for n in live:
            buckets.setdefault(n.get(axis, "—"), []).append(n.host)
        if len(buckets) > 1:
            drift[axis] = buckets
            detail = "; ".join(f"{v!r}: {', '.join(h)}" for v, h in sorted(buckets.items()))
            findings.append(f"CONFOUNDED — {axis} differs across nodes ({detail}). "
                            "A performance difference cannot be attributed to the node until this matches.")

    hw: List[str] = []
    for axis in ("cpu_model", "physical_cores", "logical_cpus", "numa_nodes", "mem_total_mb"):
        if len({n.get(axis, "—") for n in live}) > 1:
            hw.append(axis)
    if hw:
        findings.append(f"Hardware differs across nodes ({', '.join(hw)}) — "
                        "this is a SKU comparison, not a reproducibility check.")
    else:
        findings.append("Hardware identical across nodes — differences here measure "
                        "reproducibility and placement, not SKU.")

    for n in live:
        if n.get("governor").startswith("mixed:"):
            findings.append(f"{n.host}: mixed governors within the node ({n.get('governor')}).")

    return {"comparable": not drift, "config_drift": drift,
            "hardware_differs": hw, "findings": findings}


def ssh_available() -> bool:
    """Whether an ssh client exists at all — the precondition for remote probes."""
    return shutil.which("ssh") is not None


__all__ = [
    "PROBE_SH",
    "NodeFacts",
    "probe_node",
    "probe_nodes",
    "CHECKS",
    "evaluate",
    "compare_facts",
    "ssh_available",
]
