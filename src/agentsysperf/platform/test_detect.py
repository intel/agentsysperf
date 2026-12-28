#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for platform detection — the module that manufactures the numbers
analyzers divide by.

Focus is on the failure modes that are silent in production: a wrong
microarchitecture, a fabricated bandwidth peak, and a parser that launders an
arbitrary number into a field labelled "measured". Each of those produces a
confident wrong verdict rather than an error, so they are pinned here.

CPUID values are from the kernel's authoritative table,
arch/x86/include/asm/intel-family.h.
"""

from __future__ import annotations

from agentsysperf.platform.detect import (
    PlatformInfo,
    _estimate_bandwidth,
    _identify_microarch,
    _parse_cache_size,
    _parse_lscpu_cache,
    _parse_mlc_bandwidth_file,
    _safe_int,
)


# ─── Microarchitecture identification ────────────────────────────────────

def test_cpuid_identifies_clearwater_forest():
    """A model name carrying no marketing SKU must not defeat identification.

    This is the case that motivated CPUID matching: family 6 / model 0xDD
    (INTEL_ATOM_DARKMONT_X) on a host whose model_name matches no entry in
    the SKU table. SKU-string matching cannot resolve this, and previously returned "Intel (unknown)",
    which then fabricated a bandwidth peak ~3x too low.
    """
    uarch, source = _identify_microarch(
        "GenuineIntel", "Intel(R) Processor", family=6, model=0xDD
    )
    assert uarch == "Clearwater Forest (CWF)"
    assert source == "cpuid"


def test_cpuid_table_matches_kernel_intel_family_h():
    """Pin the (family, model) -> uarch mapping against intel-family.h."""
    expected = {
        (6, 0x6A): "Ice Lake (ICX)",
        (6, 0x8F): "Sapphire Rapids (SPR)",
        (6, 0xCF): "Emerald Rapids (EMR)",
        (6, 0xAD): "Granite Rapids (GNR)",
        (6, 0xAF): "Sierra Forest (SRF)",
        (6, 0xDD): "Clearwater Forest (CWF)",
    }
    for (family, model), uarch in expected.items():
        got, source = _identify_microarch("GenuineIntel", "whatever", family=family, model=model)
        assert got == uarch, f"family {family} model {model:#x}"
        assert source == "cpuid"


def test_cpuid_wins_over_stale_sku_string():
    """CPUID is authoritative when both could match.

    A relabelled part can carry a model string from a
    different generation; the silicon ID is the one that is not marketing.
    """
    uarch, source = _identify_microarch(
        "GenuineIntel", "Intel(R) Xeon(R) Platinum 8592+", family=6, model=0xAD
    )
    assert uarch == "Granite Rapids (GNR)"
    assert source == "cpuid"


def test_sku_string_fallback_when_cpuid_unknown():
    """An unlisted CPUID still resolves via the marketing name."""
    uarch, source = _identify_microarch(
        "GenuineIntel", "Intel(R) Xeon(R) Platinum 8592+", family=6, model=0x99
    )
    assert uarch == "Emerald Rapids (EMR)"
    assert source == "sku_string"


def test_unknown_intel_reports_source_none():
    """An unrecognized part must be labelled unresolved, not guessed at.

    ``uarch_is_known`` exists because the returned string is "Intel (unknown)",
    which is deceptively != "unknown" — the bug that made preflight report OK
    on exactly the hosts where detection had failed.
    """
    uarch, source = _identify_microarch("GenuineIntel", "Intel(R) Processor", family=6, model=0x01)
    assert source == "none"
    assert not PlatformInfo(microarchitecture=uarch, uarch_source=source).uarch_is_known


def test_default_uarch_source_is_the_unresolved_sentinel():
    """A directly-constructed PlatformInfo must not claim a source it lacks.

    The default has to be one of the three documented values, or reports render
    "via unknown" and callers face a fourth state the predicate never anticipated.
    """
    info = PlatformInfo()
    assert info.uarch_source == "none"
    assert not info.uarch_is_known


def test_amd_and_arm_string_fallback():
    """Without CPUID/MIDR identity, the SKU / lscpu name path still resolves."""
    uarch, source = _identify_microarch("AuthenticAMD", "AMD EPYC 9654 96-Core Processor")
    assert uarch == "Zen 4 (Genoa)"
    assert source == "sku_string"

    uarch, source = _identify_microarch("ARM", "Neoverse-V2")
    assert uarch == "Neoverse V2"
    assert source == "sku_string"


def test_uarch_format_stays_parenthesized_abbreviation():
    """Downstream code substring-matches this string; the shape is load-bearing.

    ``_estimate_bandwidth`` and the separate agentsysperf-emon plugin both test
    for lowercase fragments like "granite" / "gnr", so a format change here breaks
    bandwidth estimation and EDP metric-file selection silently.
    """
    uarch, _ = _identify_microarch("GenuineIntel", "x", family=6, model=0xAD)
    assert uarch.endswith(")") and "(" in uarch
    lowered = uarch.lower()
    assert "granite" in lowered and "gnr" in lowered


# ─── Bandwidth estimation ────────────────────────────────────────────────

def test_unknown_platform_has_no_fabricated_bandwidth():
    """The core integrity property: no invented denominator.

    Previously an unrecognized Intel part returned 200.0 GB/s/socket. On a
    1-socket SNC3 host that became 66.7 GB/s/node against a real ~205, so
    utilization read ~3x high and the analyzer emitted false
    "bandwidth_saturation". The error is one-directional, hence only false
    positives — which is why None is required rather than a safer constant.
    """
    info = PlatformInfo(vendor="GenuineIntel", microarchitecture="Intel (unknown)", sockets=1)
    assert _estimate_bandwidth(info) is None

    info = PlatformInfo(vendor="AuthenticAMD", microarchitecture="AMD (unknown)", sockets=1)
    assert _estimate_bandwidth(info) is None

    info = PlatformInfo(vendor="Unknown", microarchitecture="unknown", sockets=1)
    assert _estimate_bandwidth(info) is None


def test_known_platform_bandwidth_scales_with_sockets():
    one = PlatformInfo(vendor="GenuineIntel", microarchitecture="Granite Rapids (GNR)", sockets=1)
    two = PlatformInfo(vendor="GenuineIntel", microarchitecture="Granite Rapids (GNR)", sockets=2)
    assert _estimate_bandwidth(two) == 2 * _estimate_bandwidth(one)


def test_clearwater_forest_bandwidth_is_plausible():
    """CWF: 12 channels x DDR5-6400. Derived from the 12 uncore_imc PMUs and a
    measured uncore_imc_0/clockticks of 798.1MHz (x8 = 6385 MT/s)."""
    info = PlatformInfo(
        vendor="GenuineIntel", microarchitecture="Clearwater Forest (CWF)", sockets=1
    )
    bw = _estimate_bandwidth(info)
    assert 550.0 <= bw <= 700.0


def test_bandwidth_source_distinguishes_estimate_from_measurement():
    """An estimate must never be reported as measured."""
    assert not PlatformInfo(dram_bw_source="estimated").dram_bw_is_measured
    assert not PlatformInfo(dram_bw_source="unknown").dram_bw_is_measured
    assert PlatformInfo(dram_bw_source="mlc").dram_bw_is_measured
    assert PlatformInfo(dram_bw_source="stream").dram_bw_is_measured


# ─── MLC parsing ─────────────────────────────────────────────────────────

def test_mlc_parser_rejects_unrelated_lines(tmp_path):
    """Regression: the old parser matched any line containing "all".

    "Installed memory" contains "all", so on a 288-core host it returned 288.0
    (the core count) stamped dram_bw_source="mlc" — a fabricated number wearing
    a measured label.
    """
    f = tmp_path / "bandwidth.txt"
    f.write_text(
        "Intel(R) Memory Latency Checker\n"
        "Installed memory: 288 GB\n"
        "Measuring idle latencies...\n"
    )
    assert _parse_mlc_bandwidth_file(f) is None


def test_mlc_parser_reads_peak_and_converts_units(tmp_path):
    """MLC reports MB/s; the field is GB/s."""
    f = tmp_path / "bandwidth.txt"
    f.write_text(
        "Measuring Peak Injection Memory Bandwidths\n"
        "ALL Reads        :      230450.5\n"
    )
    bw = _parse_mlc_bandwidth_file(f)
    assert bw is not None
    assert abs(bw - 230.45) < 0.01


def test_mlc_parser_rejects_implausible_values(tmp_path):
    """Out-of-band values mean the wrong field matched or units are off."""
    f = tmp_path / "bandwidth.txt"
    f.write_text("ALL Reads        :      12.0\n")   # 0.012 GB/s
    assert _parse_mlc_bandwidth_file(f) is None


def test_mlc_parser_survives_missing_and_binary_files(tmp_path):
    assert _parse_mlc_bandwidth_file(tmp_path / "nope.txt") is None
    binary = tmp_path / "bandwidth.bin"
    binary.write_bytes(b"\x80\x81\xfe\xff")
    assert _parse_mlc_bandwidth_file(binary) is None


# ─── Small parsers ───────────────────────────────────────────────────────

def test_safe_int_tolerates_garbage():
    """/proc/cpuinfo values feed straight into int(); garbage must not raise.

    Notably guards the "model" vs "model name" trap: a substring key match
    would hand a SKU string to this function.
    """
    assert _safe_int("221") == 221
    assert _safe_int("Intel(R) Processor") == 0
    assert _safe_int("") == 0


def test_parse_cache_size_units():
    assert _parse_cache_size("48K") == 48 * 1024
    assert _parse_cache_size("2048K") == 2048 * 1024
    assert _parse_cache_size("108M") == 108 * 1024 * 1024


def test_parse_lscpu_cache_strips_instance_count():
    assert _parse_lscpu_cache("L3 cache: 108 MiB (3 instances)") == 108 * 1024 * 1024
    assert _parse_lscpu_cache("L1d cache: 48 KiB") == 48 * 1024


# ─── Live host smoke test ────────────────────────────────────────────────

def test_detect_platform_is_self_consistent():
    """Runs against whatever host executes the suite; asserts invariants only."""
    from agentsysperf.platform.detect import detect_platform

    info = detect_platform(force_refresh=True)

    assert info.physical_cores > 0
    assert info.numa_nodes >= 1
    assert info.sockets >= 1

    # Provenance must be one of the declared values, and must agree with the
    # convenience predicates the rest of the codebase gates on.
    assert info.uarch_source in ("cpuid", "sku_string", "none")
    assert info.dram_bw_source in ("mlc", "stream", "estimated", "unknown")
    assert info.uarch_is_known == (info.uarch_source in ("cpuid", "sku_string"))

    # An unknown peak must be 0.0, never a leftover fabricated value.
    if info.dram_bw_source == "unknown":
        assert info.dram_bw_total_gbs == 0.0
        assert info.dram_bw_per_node_gbs == 0.0
    else:
        assert info.dram_bw_total_gbs > 0.0
        # Per-node is the total divided across nodes.
        assert abs(
            info.dram_bw_per_node_gbs - info.dram_bw_total_gbs / info.numa_nodes
        ) < 0.01



# ─── Topology: sysfs first, lscpu only without it ────────────────────────

def _fake_sysfs(root, *, packages=2, cores=2, threads=2, nodes=2):
    """A sysfs tree shaped like /sys/devices/system: packages x cores x threads."""
    cpu = 0
    for pkg in range(packages):
        for core in range(cores):
            for _ in range(threads):
                topo = root / "cpu" / f"cpu{cpu}" / "topology"
                topo.mkdir(parents=True)
                (topo / "physical_package_id").write_text(f"{pkg}\n")
                (topo / "core_id").write_text(f"{core}\n")
                cpu += 1
    (root / "cpu" / "cpufreq").mkdir()  # a non-cpuN sibling, as on real hosts
    for n in range(nodes):
        (root / "node" / f"node{n}").mkdir(parents=True)


def test_topology_comes_from_sysfs_without_running_lscpu(tmp_path, monkeypatch):
    """run-streams starts one worker process per slot at once; their concurrent
    lscpu calls timed out and left logical_cpus=0, sockets=1, numa_nodes=1 — the
    dataclass defaults — in a record that read as detected. The fallback then
    counted distinct ``core id`` values, which restart on every socket."""
    import subprocess

    from agentsysperf.platform import detect

    def timeout(*a, **k):
        raise subprocess.TimeoutExpired(cmd="lscpu", timeout=5)

    _fake_sysfs(tmp_path)
    monkeypatch.setattr(detect, "_SYSFS_SYSTEM", tmp_path)
    monkeypatch.setattr(detect.subprocess, "run", timeout)

    info = PlatformInfo()
    detect._detect_topology(info)

    assert info.logical_cpus == 8
    assert info.sockets == 2
    assert info.physical_cores == 4
    assert info.numa_nodes == 2
    assert info.cores_per_numa_node == 2
    assert info.has_numa


def test_topology_falls_back_to_lscpu_without_sysfs(tmp_path, monkeypatch):
    import subprocess

    from agentsysperf.platform import detect

    lscpu = ("CPU(s):  16\nCore(s) per socket:  4\nSocket(s):  2\n"
             "NUMA node(s):  2\n")
    monkeypatch.setattr(detect, "_SYSFS_SYSTEM", tmp_path)
    monkeypatch.setattr(detect.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, stdout=lscpu, stderr=""))

    info = PlatformInfo()
    detect._detect_topology(info)

    assert (info.logical_cpus, info.physical_cores, info.sockets, info.numa_nodes) == (16, 8, 2, 2)


def test_sysfs_topology_agrees_with_lscpu_on_this_host(tmp_path, monkeypatch):
    """sysfs must report what lscpu reports, or the switch changed the numbers
    rather than only how they are read."""
    import shutil

    import pytest

    from agentsysperf.platform import detect

    if not shutil.which("lscpu"):
        pytest.skip("no lscpu on this host")
    from_sysfs, from_lscpu = PlatformInfo(), PlatformInfo()
    assert detect._detect_topology_from_sysfs(from_sysfs)
    monkeypatch.setattr(detect, "_SYSFS_SYSTEM", tmp_path)  # no topology: lscpu path
    detect._detect_topology(from_lscpu)

    fields = ("logical_cpus", "physical_cores", "sockets", "numa_nodes",
              "cores_per_numa_node", "has_numa")
    assert ({f: getattr(from_sysfs, f) for f in fields}
            == {f: getattr(from_lscpu, f) for f in fields})


# ─── AMD: CPUID identity, SKU fixes, L3 instance counting ───────────────

def test_amd_cpuid_identifies_turin_from_real_host_values():
    """EPYC 9755 lscpu: CPU family 26, Model 2."""
    uarch, source = _identify_microarch(
        "AuthenticAMD", "AMD EPYC 9755 128-Core Processor", family=26, model=2)
    assert (uarch, source) == ("Zen 5 (Turin)", "cpuid")


def test_9b14_is_genoa_not_turin():
    uarch, _ = _identify_microarch("AuthenticAMD", "AMD EPYC 9B14")
    assert uarch == "Zen 4 (Genoa)"


def test_turin_bandwidth_is_ddr5_6000_not_4800():
    p = PlatformInfo(vendor="AuthenticAMD", microarchitecture="Zen 5 (Turin)", sockets=2)
    assert _estimate_bandwidth(p) == 2 * 576.0
    p = PlatformInfo(vendor="AuthenticAMD", microarchitecture="Zen 4 (Genoa)", sockets=1)
    assert _estimate_bandwidth(p) == 461.0


def test_bergamo_siena_ambiguity_yields_no_estimate():
    p = PlatformInfo(vendor="AuthenticAMD", microarchitecture="Zen 4c (Bergamo/Siena)")
    assert _estimate_bandwidth(p) is None


def _fake_cpu_tree(root, groups, size="32768K"):
    """groups: list of CPU-id lists that share one L3 instance."""
    for cpus in groups:
        shared = f"{cpus[0]}-{cpus[-1]}"
        for c in cpus:
            d = root / f"cpu{c}" / "cache" / "index3"
            d.mkdir(parents=True)
            (d / "shared_cpu_list").write_text(shared + "\n")
            (d / "size").write_text(size)


def test_l3_counts_every_ccx_on_epyc(tmp_path):
    """One socket, 16 CCX x 8 cores: 16 instances, not 1 (the old bug)."""
    from agentsysperf.platform.detect import _count_cache_instances

    _fake_cpu_tree(tmp_path, [list(range(i * 8, i * 8 + 8)) for i in range(16)])
    assert _count_cache_instances("index3", tmp_path) == 16


def test_l3_counts_one_per_socket_on_xeon(tmp_path):
    from agentsysperf.platform.detect import _count_cache_instances

    _fake_cpu_tree(tmp_path, [list(range(0, 4)), list(range(4, 8))])
    assert _count_cache_instances("index3", tmp_path) == 2


# ─── Arm: MIDR identity from /proc/cpuinfo ───────────────────────────────

_NEOVERSE_V2_CPUINFO = """processor\t: 0
BogoMIPS\t: 2000.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm dit uscat ilrcpc flagm ssbs sb paca pacg dcpodp sve2 sveaes svepmull svebitperm svesha3 svesm4 flagm2 frint svei8mm svebf16 i8mm bf16 dgh bti
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x0
CPU part\t: 0xd4f
CPU revision\t: 1
"""


def _detect_with_cpuinfo(monkeypatch, text):
    import builtins
    import io

    from agentsysperf.platform import detect

    real_open = builtins.open

    def fake_open(path, *a, **k):
        if str(path) == "/proc/cpuinfo":
            return io.StringIO(text)
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    info = PlatformInfo()
    detect._detect_cpu(info)
    detect._detect_capabilities(info)
    return info


def test_arm_identified_from_midr(monkeypatch):
    info = _detect_with_cpuinfo(monkeypatch, _NEOVERSE_V2_CPUINFO)
    assert info.vendor == "ARM"
    assert info.is_arm and not info.is_intel and not info.is_amd
    assert (info.cpu_implementer, info.cpu_part) == (0x41, 0xD4F)
    assert info.microarchitecture == "Neoverse V2"
    assert info.uarch_source == "cpuid"
    assert info.uarch_is_known


def test_arm_features_line_sets_sve_not_x86_flags(monkeypatch):
    info = _detect_with_cpuinfo(monkeypatch, _NEOVERSE_V2_CPUINFO)
    assert info.has_sve and info.has_sve2 and not info.has_sme
    assert not info.has_avx2 and not info.has_avx512 and not info.has_amx


def test_unknown_arm_part_is_reported_unknown(monkeypatch):
    text = _NEOVERSE_V2_CPUINFO.replace("0xd4f", "0xfff")
    info = _detect_with_cpuinfo(monkeypatch, text)
    assert info.is_arm
    assert info.uarch_source == "none"
    assert "unknown" in info.microarchitecture.lower()


def test_arm_has_no_fabricated_bandwidth():
    p = PlatformInfo(vendor="ARM", microarchitecture="Neoverse V2")
    assert _estimate_bandwidth(p) is None
