#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The observer's node probe reads the same facts PROBE_SH does, from a mounted root."""
from __future__ import annotations

import os
import re

from agentsysperf.multinode import remote_facts
from agentsysperf.multinode.host_facts import probe_root


def _node(root, *, perf=True, paranoid="0", governors=("performance", "performance")):
    (root / "proc/sys/kernel").mkdir(parents=True)
    (root / "proc/sys/kernel/hostname").write_text("worker9\n")
    (root / "proc/sys/kernel/perf_event_paranoid").write_text(f"{paranoid}\n")
    (root / "proc/sys/kernel/nmi_watchdog").write_text("0\n")
    (root / "proc/sys/kernel/osrelease").write_text("6.8.0-138-generic\n")
    (root / "proc/cpuinfo").write_text("".join(
        f"processor\t: {i}\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) 6972P\n"
        f"microcode\t: 0x1\nphysical id\t: {i // 2}\ncpu cores\t: 2\n"
        f"flags\t\t: fpu avx512f amx_tile\n\n" for i in range(4)))
    (root / "proc/meminfo").write_text("MemTotal:       2048000 kB\n")
    (root / "proc/uptime").write_text("12345.67 99.0\n")
    (root / "proc/loadavg").write_text("1.50 1.00 0.50 1/100 10\n")
    (root / "proc/modules").write_text("msr 12288 0 - Live 0x0\n")
    for i, g in enumerate(governors):
        d = root / f"sys/devices/system/cpu/cpu{i}/cpufreq"; d.mkdir(parents=True)
        (d / "scaling_governor").write_text(g + "\n")
    (root / "sys/devices/system/cpu/smt").mkdir(parents=True)
    (root / "sys/devices/system/cpu/smt/control").write_text("on\n")
    for lvl, size in (("1", "48K"), ("3", "320M")):
        d = root / f"sys/devices/system/cpu/cpu0/cache/index{lvl}"; d.mkdir(parents=True)
        (d / "level").write_text(lvl + "\n"); (d / "size").write_text(size + "\n")
    (root / "sys/devices/system/node/node0").mkdir(parents=True)
    (root / "sys/devices/system/node/node1").mkdir()
    (root / "sys/kernel/mm/transparent_hugepage").mkdir(parents=True)
    (root / "sys/kernel/mm/transparent_hugepage/enabled").write_text("always [madvise] never\n")
    (root / "usr/lib").mkdir(parents=True)
    (root / "usr/lib/os-release").write_text('NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\n')
    (root / "usr/bin").mkdir()
    for tool in (["perf"] if perf else []) + ["numactl", "containerd"]:
        p = root / "usr/bin" / tool; p.write_text("#!/bin/sh\n"); os.chmod(p, 0o755)
    (root / "home/user/perfspect").mkdir(parents=True)
    p = root / "home/user/perfspect/perfspect"; p.write_text("ELF"); os.chmod(p, 0o755)
    return root


def test_the_probe_emits_every_key_the_shell_probe_emits(tmp_path):
    shell_keys = set(re.findall(r'^emit (\w+) ', remote_facts.PROBE_SH, re.M))
    shell_keys |= {f"tool_{t}" for t in ("perf", "numactl", "cpupower", "docker", "kubelet", "containerd")}
    shell_keys |= {f"isa_{f}" for f in ("amx_tile", "amx_bf16", "amx_int8", "avx512f", "avx512_bf16")}
    shell_keys -= {"tool_$t", "isa_$_f"} | {k for k in shell_keys if k.startswith('"')}
    facts = probe_root(_node(tmp_path), perfspect="/home/user/perfspect/perfspect")
    assert shell_keys <= set(facts), shell_keys - set(facts)


def test_facts_are_read_from_the_mounted_root_not_the_observers_own_box(tmp_path):
    facts = probe_root(_node(tmp_path), perfspect="/home/user/perfspect/perfspect")
    assert facts["hostname"] == "worker9"
    assert facts["tool_perf"] == "/usr/bin/perf" and facts["tool_numactl"] == "/usr/bin/numactl"
    assert facts["tool_perfspect"] == "/home/user/perfspect/perfspect"
    assert facts["tool_emon"] == "" and facts["sep_driver"] == ""        # unreadable/absent: empty, not missing
    assert facts["perf_event_paranoid"] == "0" and facts["msr_module"] == "loaded"
    assert facts["governor"] == "performance" and facts["governor_cpus"] == "2"
    assert facts["logical_cpus"] == "4" and facts["sockets"] == "2" and facts["physical_cores"] == "4"
    assert facts["l3_size"] == "320M" and facts["numa_nodes"] == "2" and facts["thp"] == "madvise"
    assert facts["mem_total_mb"] == "2000" and facts["os"] == "Ubuntu 24.04.3 LTS"
    assert facts["isa_avx512f"] == "yes" and facts["isa_amx_bf16"] == "no"


def test_a_node_whose_cpus_disagree_reads_mixed_and_a_missing_tool_reads_empty(tmp_path):
    facts = probe_root(_node(tmp_path, perf=False, governors=("performance", "powersave")))
    assert facts["governor"] == "mixed:performance,powersave"
    assert facts["tool_perf"] == ""


def test_the_evaluator_scores_these_facts_like_the_shell_probes(tmp_path):
    node = remote_facts.NodeFacts(host="worker9", reachable=True,
                                  facts=probe_root(_node(tmp_path, paranoid="4")))
    by_name = {r["name"]: r for r in remote_facts.evaluate(node)}
    assert by_name["perf tool"]["status"] == "OK"
    assert by_name["numactl"]["status"] == "OK"
    assert by_name["perf_event_paranoid"]["status"] == "MISCONFIGURED"
    assert by_name["emon"]["status"] in ("MISSING", "WARNING")
