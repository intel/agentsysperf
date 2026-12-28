#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The ISA capability gate is core machinery; vendor profiles only use it.

A profile that requires an ISA the host lacks must refuse to apply, not run
the fallback path under its own label. Pinned here with a local test profile
so the core does not depend on any vendor plugin (the AMX profiles are tested
in plugins/intel).
"""

from __future__ import annotations

import pytest

from agentsysperf.optimization_profiles._base import (
    BaseProfileImpl,
    ProfileSpec,
    UnsupportedProfileError,
)
from agentsysperf.platform.detect import PlatformInfo
from agentsysperf.protocols import discover_optimization_profiles


class _NeedsSve(BaseProfileImpl):
    SPEC = ProfileSpec(name="needs_sve", is_baseline=False, requires=("sve",),
                       axes={"isa": "sve"}, verify_counters={})


WITH = PlatformInfo(vendor="ARM", has_sve=True)
WITHOUT = PlatformInfo(vendor="AuthenticAMD", has_sve=False)


def test_core_ships_only_vendor_neutral_profiles():
    for name, prof in discover_optimization_profiles().items():
        if name in ("base", "tuned_host"):
            assert prof.vendor is None and prof.requires == ()


def test_baseline_profile_is_portable():
    base = discover_optimization_profiles()["base"]
    assert base.unsupported_on(WITHOUT) == []
    assert base.apply(sut_config={})["profile"] == "base"


def test_missing_isa_is_reported():
    assert _NeedsSve().unsupported_on(WITHOUT) == ["sve"]
    assert _NeedsSve().unsupported_on(WITH) == []


def test_apply_refuses_rather_than_degrading(monkeypatch):
    import agentsysperf.platform as platform_mod

    monkeypatch.setattr(platform_mod, "detect_platform", lambda **kw: WITHOUT)
    with pytest.raises(UnsupportedProfileError, match="needs_sve.*sve"):
        _NeedsSve().apply(sut_config={})


def test_apply_succeeds_on_capable_host(monkeypatch):
    import agentsysperf.platform as platform_mod

    monkeypatch.setattr(platform_mod, "detect_platform", lambda **kw: WITH)
    assert _NeedsSve().apply(sut_config={})["profile"] == "needs_sve"
