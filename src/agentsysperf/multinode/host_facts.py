#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The node probe, run on the node itself by the role observer.

:mod:`agentsysperf.multinode.remote_facts` probes a node over ssh with a shell script. A
dashboard in a pod has no ssh to the nodes, and the Kubernetes Node objects it can read
state nothing about installed tools or sysctls, so inside a pod the Pre-flight page used
to render "not stated" as MISSING on every node. The role observer already runs on every
node of the profile; with the host's ``/proc``, ``/sys`` and ``/usr`` mounted read-only
under one root it can answer the same probe, key for key, without ssh and without
privileges — every file read here is world-readable.

:func:`probe_root` emits the same keys as ``PROBE_SH`` with the same convention: a fact
that cannot be read is an **empty** value, a fact this probe does not cover is **absent**,
so "unreadable" and "not probed" stay distinguishable downstream (``remote_facts.evaluate``).
"""
from __future__ import annotations

import os
import re
import socket
from pathlib import Path
from typing import Dict, Iterable, Optional

#: Where ``command -v`` looks on the node, in order, as paths under the mounted root.
PATH_DIRS = ("usr/local/sbin", "usr/local/bin", "usr/sbin", "usr/bin", "sbin", "bin")
TOOLS = ("perf", "numactl", "cpupower", "docker", "kubelet", "containerd")
ISA_FLAGS = ("amx_tile", "amx_bf16", "amx_int8", "avx512f", "avx512_bf16")


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _cpuinfo_field(cpuinfo: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}\s*:\s*(.*)$", cpuinfo, re.M)
    return m.group(1).strip() if m else ""


def _which(root: Path, tool: str, dirs: Iterable[str] = PATH_DIRS) -> str:
    for d in dirs:
        p = root / d / tool
        if p.is_file() and os.access(p, os.X_OK):
            return "/" + str(p.relative_to(root))
    return ""


def _modules(root: Path) -> set:
    return {line.split()[0] for line in _read(root / "proc/modules").splitlines() if line.split()}


def probe_root(root: Path, *, hostname: str = "", perfspect: str = "") -> Dict[str, str]:
    """``PROBE_SH``'s facts, read from a node's filesystem mounted read-only at *root*.

    *perfspect* is the node path of a PerfSpect binary outside ``$PATH`` (the profile
    names it, e.g. ``~/perfspect/perfspect``), looked up under *root* too.
    """
    f: Dict[str, str] = {}
    cpuinfo = _read(root / "proc/cpuinfo")
    f["hostname"] = hostname or _read(root / "proc/sys/kernel/hostname") or socket.gethostname()
    f["cpu_model"] = _cpuinfo_field(cpuinfo, "model name")
    f["vendor"] = _cpuinfo_field(cpuinfo, "vendor_id")
    f["microcode"] = _cpuinfo_field(cpuinfo, "microcode")
    f["logical_cpus"] = str(len(re.findall(r"^processor\s*:", cpuinfo, re.M)) or "")
    cps = _cpuinfo_field(cpuinfo, "cpu cores")
    sockets = len(set(re.findall(r"^physical id\s*:\s*(\d+)", cpuinfo, re.M)))
    f["cores_per_socket"] = cps
    f["sockets"] = str(sockets)
    f["physical_cores"] = str(int(cps) * sockets) if cps.isdigit() and sockets else ""
    f["numa_nodes"] = str(len(list((root / "sys/devices/system/node").glob("node[0-9]*"))))
    flags = set(_cpuinfo_field(cpuinfo, "flags").split())
    for flag in ISA_FLAGS:
        f[f"isa_{flag}"] = "yes" if flag in flags else "no"
    l3 = ""
    for idx in sorted((root / "sys/devices/system/cpu/cpu0/cache").glob("index[0-9]*")):
        if _read(idx / "level") == "3":
            l3 = _read(idx / "size")
            break
    f["l3_size"] = l3
    mem = re.search(r"^MemTotal:\s*(\d+)", _read(root / "proc/meminfo"), re.M)
    f["mem_total_mb"] = str(int(mem.group(1)) // 1024) if mem else ""
    f["kernel"] = _read(root / "proc/sys/kernel/osrelease")
    pretty = re.search(r'^PRETTY_NAME="?([^"\n]*)', _read(root / "usr/lib/os-release") or
                       _read(root / "etc/os-release"), re.M)
    f["os"] = pretty.group(1) if pretty else ""
    up = _read(root / "proc/uptime").split()
    f["uptime_s"] = str(int(float(up[0]))) if up else ""
    load = _read(root / "proc/loadavg").split()
    f["loadavg"] = load[0] if load else ""
    govs = sorted({_read(p) for p in (root / "sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")} - {""})
    f["governor"] = ("mixed:" + ",".join(govs)) if len(govs) > 1 else (govs[0] if govs else "")
    f["governor_cpus"] = str(len(list((root / "sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq"))))
    thp = re.search(r"\[([a-z]+)\]", _read(root / "sys/kernel/mm/transparent_hugepage/enabled"))
    f["thp"] = thp.group(1) if thp else ""
    f["perf_event_paranoid"] = _read(root / "proc/sys/kernel/perf_event_paranoid")
    f["nmi_watchdog"] = _read(root / "proc/sys/kernel/nmi_watchdog")
    f["smt_control"] = _read(root / "sys/devices/system/cpu/smt/control")
    f["no_turbo"] = _read(root / "sys/devices/system/cpu/intel_pstate/no_turbo")
    mods = _modules(root)
    f["msr_module"] = "loaded" if "msr" in mods else ""
    for tool in TOOLS:
        f[f"tool_{tool}"] = _which(root, tool)
    ps = ""
    if perfspect:
        cand = root / perfspect.lstrip("/")
        if cand.is_file() and os.access(cand, os.X_OK):
            ps = perfspect
    f["tool_perfspect"] = ps or _which(root, "perfspect")
    f["tool_emon"] = _which(root, "emon")
    f["sep_driver"] = "loaded" if mods & {"sep5", "sep"} else ""
    return f


__all__ = ["PATH_DIRS", "TOOLS", "probe_root"]
