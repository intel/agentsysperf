#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``AGENTSYSPERF_REPLAY_INJECT_LATENCY``: replay think time is opt-in and spelled exactly.

``run_driver.replay_inject_latency()`` decides whether the replay proxy waits out
each recorded response's model latency, and the run metadata records the answer.
Only ``true`` turns it on; unset or ``false`` leaves it off; anything else is
refused rather than guessed, so a stored run never claims a setting nobody made.
"""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("raw,want", [(None, False), ("", False), ("false", False), (" TRUE ", True)])
def test_replay_latency_injection_is_opt_in_and_exact(monkeypatch, raw, want):
    from agentsysperf.run_driver import replay_inject_latency
    if raw is None:
        monkeypatch.delenv("AGENTSYSPERF_REPLAY_INJECT_LATENCY", raising=False)
    else:
        monkeypatch.setenv("AGENTSYSPERF_REPLAY_INJECT_LATENCY", raw)
    assert replay_inject_latency() is want


@pytest.mark.parametrize("raw", ["1", "yes", "on"])
def test_replay_latency_injection_refuses_a_guess(monkeypatch, raw):
    from agentsysperf.run_driver import replay_inject_latency
    monkeypatch.setenv("AGENTSYSPERF_REPLAY_INJECT_LATENCY", raw)
    with pytest.raises(ValueError):
        replay_inject_latency()
