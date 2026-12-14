#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Read-only snapshot of the host tuning knobs that change measured numbers.

Vendor-neutral: every knob is read from Linux procfs/sysfs paths that exist on
Intel, AMD and Arm hosts alike (a knob the kernel does not expose reads as
absent, never as a guessed default). Used two ways:

- recorded with every run, so base and tuned runs can be told apart later;
- checked against a profile's declared ``host_state`` before a run, so a run
  labelled with a profile was actually taken under that profile's settings.

This module never changes the host. Applying settings needs root and is the
operator's call; ``fix_command()`` says what to run.
"""
from __future__ import annotations

import glob
from typing import Callable, Dict, List, Mapping, Optional

_Reader = Callable[[str], Optional[str]]


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _bracketed(value: Optional[str]) -> Optional[str]:
    """``"always [madvise] never"`` -> ``"madvise"``."""
    if value is None:
        return None
    for tok in value.split():
        if tok.startswith("[") and tok.endswith("]"):
            return tok[1:-1]
    return value


def _governors(read: _Reader, cpu_glob: Callable[[], List[str]]) -> Optional[str]:
    """The governor if every CPU agrees, ``"mixed"`` if not, None if absent."""
    seen = set()
    for path in cpu_glob():
        g = read(path)
        if g:
            seen.add(g)
    if not seen:
        return None
    return seen.pop() if len(seen) == 1 else "mixed"


def read_host_state(
    read: _Reader = _read,
    cpu_glob: Optional[Callable[[], List[str]]] = None,
) -> Dict[str, str]:
    """Current values of the controlled knobs; absent knobs are omitted."""
    cpu_glob = cpu_glob or (lambda: sorted(glob.glob(
        "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")))
    state: Dict[str, Optional[str]] = {
        "cpu_governor": _governors(read, cpu_glob),
        "thp_enabled": _bracketed(read("/sys/kernel/mm/transparent_hugepage/enabled")),
        "numa_balancing": read("/proc/sys/kernel/numa_balancing"),
        "hugepages_2m": read("/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages"),
        "hugepages_1g": read("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"),
        "smt_active": read("/sys/devices/system/cpu/smt/active"),
    }
    # Frequency boost: acpi-cpufreq / amd-pstate / cppc expose cpufreq/boost
    # (1 = on); intel_pstate exposes no_turbo (0 = on). Normalise to one key.
    boost = read("/sys/devices/system/cpu/cpufreq/boost")
    if boost is None:
        no_turbo = read("/sys/devices/system/cpu/intel_pstate/no_turbo")
        if no_turbo is not None:
            boost = "0" if no_turbo == "1" else "1"
    state["boost"] = boost
    return {k: v for k, v in state.items() if v is not None}


_FIX = {
    "cpu_governor": "sudo cpupower frequency-set -g {want}",
    "thp_enabled": "echo {want} | sudo tee /sys/kernel/mm/transparent_hugepage/enabled",
    "numa_balancing": "sudo sysctl -w kernel.numa_balancing={want}",
    "hugepages_2m": "echo {want} | sudo tee /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages",
    "hugepages_1g": "echo {want} | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages",
    "smt_active": "echo {onoff} | sudo tee /sys/devices/system/cpu/smt/control",
    "boost": "(platform-specific: cpufreq/boost or intel_pstate/no_turbo)",
}


def fix_command(knob: str, want: str) -> str:
    want_plain = want.lstrip(">=")
    return _FIX.get(knob, "(no known command)").format(
        want=want_plain, onoff="on" if want_plain == "1" else "off")


def check_host_state(
    expected: Mapping[str, str], actual: Mapping[str, str],
) -> List[str]:
    """Failures for each expected knob that the host does not satisfy.

    ``expected`` values are exact strings, or ``">=N"`` for a numeric floor
    (hugepage reservations). A knob the host does not expose is a failure:
    the claim cannot be verified, so it is not honoured.
    """
    failures = []
    for knob, want in expected.items():
        have = actual.get(knob)
        if have is None:
            failures.append(f"{knob}: not exposed by this kernel/host, cannot verify {want!r}")
            continue
        if want.startswith(">="):
            try:
                ok = int(have) >= int(want[2:])
            except ValueError:
                ok = False
        else:
            ok = have == want
        if not ok:
            failures.append(
                f"{knob}={have!r}, profile requires {want!r} "
                f"(fix: {fix_command(knob, want)})"
            )
    return failures


__all__ = ["read_host_state", "check_host_state", "fix_command"]


if __name__ == "__main__":  # pragma: no cover
    import json
    print(json.dumps(read_host_state(), indent=2))
