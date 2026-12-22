#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A run-streams task run registers no node-wide or PMU-owning layer.

Concurrent slots share one node. A node-wide collector started in every slot, or
a PMU layer in every slot, would multiplex the same counters and report numbers
that look valid but are not. The trunk keeps them out by default rather than by
a per-run switch: a slot's task runs use ``STREAM_TASK_PROFILE`` unless the caller
names a profile, the node-scoped layers are measured once by the parent's
``_NodeWindow``, and separate ``agentsysperf run`` processes are arbitrated by
the node lease. Nothing pinned that default until now, so a layer added to the
profile, or a probe newly flagged ``node_scoped``, would have gone unnoticed.
"""

from __future__ import annotations

from agentsysperf import profiles
from agentsysperf.protocols import discover_measurements
from agentsysperf.streams.orchestrator import STREAM_TASK_PROFILE


def test_stream_task_profile_registers_no_node_scoped_or_pmu_exclusive_layer(
    monkeypatch, tmp_path
):
    # The built-in profile, not one a profiles file on this host might redefine.
    monkeypatch.delenv(profiles.CONFIG_ENV, raising=False)
    monkeypatch.delenv("AGENTSYSPERF_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    profile = profiles.resolve(STREAM_TASK_PROFILE)
    # The same selection run_benchmark applies to a slot's task run.
    registered, missing = profiles.select(discover_measurements(), profile)

    # Every layer the profile names is installed, so the check below is not
    # vacuous: a renamed layer would otherwise drop out and pass silently.
    assert missing == []
    assert len(registered) == len(profile.measurements) > 0
    offenders = {
        name: (bool(getattr(m, "node_scoped", False)), bool(getattr(m, "pmu_exclusive", False)))
        for name, m in zip(profile.measurements, registered)
        if getattr(m, "node_scoped", False) or getattr(m, "pmu_exclusive", False)
    }
    assert offenders == {}, (
        f"profile {STREAM_TASK_PROFILE!r} registers node-wide or PMU layers in every "
        f"concurrent slot: {offenders} (name: (node_scoped, pmu_exclusive))"
    )
