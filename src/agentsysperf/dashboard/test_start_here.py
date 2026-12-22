#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The landing page's opening renders the question, both experiments with their last
result, and the cluster's verified shape — from a fake store, no cluster."""
from __future__ import annotations

import textwrap

from streamlit.testing.v1 import AppTest

_HARNESS = textwrap.dedent(
    """
    import os

    def _ladder_run(rid, start, end):
        return {"run_id": rid, "start_time": start, "end_time": end, "passed_tasks": 0, "total_tasks": 1,
                "benchmark_id": "terminal-bench", "model": "openai/proxy", "metadata": {"stream_scheduling": {
                    "requested_slots": 4, "backend_cpus": 288, "backend": "sandbox", "mode": "unpinned",
                    "backend_metadata": {"capacity_basis": {"unit": "logical_cpus"}}}}}

    class Store:
        def list_runs(self, limit=50, **kw):
            return [
                _ladder_run("ladder_quick_9_n4_s0_fix-git", 1000, 1100),
                _ladder_run("ladder_quick_9_n4_s1_regex-chess", 1000, 1120),
                {"run_id": "characterize_fix_git_noop_8", "start_time": 900, "end_time": 971,
                 "passed_tasks": 0, "total_tasks": 1, "agent": "noop", "benchmark_id": "terminal-bench",
                 "metadata": {}},
            ][:limit]
        def query_measurements(self, run_id, layer=None): return []
        def query_provisions(self, run_id): return []
        def get_run(self, run_id): return None
        def query_sweeps(self): return []

    from agentsysperf.dashboard import start_here as S
    S.render_start_here(Store())
    """
)


def _texts(at):
    return "\n".join(str(getattr(e, "value", "")) for kind in ("markdown", "caption", "subheader", "header")
                     for e in getattr(at, kind))


def test_start_here_shows_the_question_both_experiments_and_the_cluster(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path))
    # Scoped, not set in the script: the AppTest script runs in this process, and an env
    # var set there outlives the test and flips every later test's gate.
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_JOBS", "on")
    monkeypatch.setenv("AGENTSYSPERF_PROFILE", "example-cluster sha=f558b2fc commit=db7f3e0e")
    monkeypatch.setenv("AGENTSYSPERF_SOURCE_REF", "v2.0.0rc1-3-g0123abcd")
    from agentsysperf.dashboard import start_here as S
    monkeypatch.setattr(S, "_roles_by_node", lambda: {
        "master1": ["platform", "driver", "router"], "worker1": ["sandbox"], "worker2": ["sandbox"]})
    monkeypatch.setattr(S, "_verified", lambda: "✅ verified 2026-10-10 01:16:51 UTC: matches")
    at = AppTest.from_string(_HARNESS).run(timeout=60)
    body = _texts(at)
    assert "which role binds first" in body
    assert "Characterize a task" in body and "Concurrency ladder" in body
    labels = {m.label: (m.value, m.delta) for m in at.metric}
    assert labels["4 agents"][0].endswith("tasks/h") and labels["4 agents"][1] == "0/2 passed"
    assert labels["Passed"] == ("0/1", "noop") and labels["Wall clock"][0] == "71 s"
    assert "master1: platform + driver + router" in body and "worker2: sandbox" in body
    assert "verified 2026-10-10" in body and "example-cluster" in body
    assert len([b for b in at.button if "Run" in b.label]) == 2
