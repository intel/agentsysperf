#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The launch page renders, and renders the *safe* thing when the gate is shut.

Rendered with ``streamlit.testing.v1.AppTest`` against a tiny harness script rather than
against ``multinode_demo.py``: the real app is 7000+ lines that probe a live cluster, so
driving it here would test the cluster, not this page. What needs pinning is narrow —

* with the sentinel absent (the default) the page shows the **disabled** state and no
  Start button, so an unauthenticated visitor cannot launch anything;
* the page names the exact command to enable it, so an operator never has to read source;
* the disclosure about there being no authentication is always present, not behind a flag.

A render test is worth having because these are Streamlit control-flow properties: a
refactor that moved the gate check below the button would still pass every unit test in
``src/agentsysperf/launch/test_launcher.py`` while shipping a live button on a public page.
"""

from __future__ import annotations

import textwrap

import pytest
from streamlit.testing.v1 import AppTest

_HARNESS = textwrap.dedent(
    """
    from agentsysperf.dashboard.launch_views import render_launch_panel
    render_launch_panel()
    """
)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.agentsysperf, nor the node's launch locks, while rendering.

    The page probes the launch lock (open with O_CREAT, then flock), a fixed path every
    launch on the node shares: probing the real one could see a real launch as busy, and
    make a launch that starts meanwhile refuse.
    """
    from agentsysperf.launch import launcher

    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path))
    monkeypatch.setattr(launcher, "LAUNCH_LOCK", str(tmp_path / "launch.lock"))
    monkeypatch.setattr(launcher, "DENSITY_LOCK", str(tmp_path / "density.lock"))
    return tmp_path


def test_the_page_renders_disabled_with_no_start_button_by_default(isolated_home):
    """Default-off must be visible AND enforced in the rendered tree."""
    at = AppTest.from_string(_HARNESS, default_timeout=60).run()

    assert not at.exception, at.exception
    warnings = " ".join(w.value for w in at.warning)
    assert "disabled" in warnings.lower()
    labels = [b.label for b in at.button]
    assert "Start run" not in labels, (
        f"a Start button rendered while launching is disabled: {labels}")


def test_the_disabled_page_names_the_command_to_enable_it(isolated_home):
    at = AppTest.from_string(_HARNESS, default_timeout=60).run()

    code = " ".join(c.value for c in at.code)
    assert "touch" in code and "launch_enabled" in code
    assert "rm " in code, "it must also say how to turn it back off"


def test_the_no_authentication_disclosure_is_always_rendered(isolated_home):
    """This page is reachable without a login. That fact must not be conditional."""
    at = AppTest.from_string(_HARNESS, default_timeout=60).run()

    body = " ".join(m.value for m in at.markdown)
    assert "Unauthenticated" in body or "unauthenticated" in body


def test_enabling_the_sentinel_reveals_the_launcher(isolated_home):
    """The other half: the gate opens, and the presets and their expectations appear."""
    (isolated_home / "launch_enabled").touch()

    at = AppTest.from_string(_HARNESS, default_timeout=60).run()

    assert not at.exception, at.exception
    assert "Start run" in [b.label for b in at.button]
    # Every preset is offered, by label, so the operator chooses a reviewed command.
    from agentsysperf.launch.presets import LAUNCH_PRESETS

    assert len(at.radio[0].options) == len(LAUNCH_PRESETS)
    # And the honest expectation is stated before the click, not after.
    info = " ".join(i.value for i in at.info)
    assert "reward 0.0" in info or "database" in info


def test_the_expected_zero_reward_is_stated_before_launching(isolated_home):
    """A 0.0 from a noop agent is the honest result; the page must say so up front or a
    viewer will read it as a broken harness. This dashboard has previously published
    fabricated pass rates, so the direction of that error matters."""
    (isolated_home / "launch_enabled").touch()

    at = AppTest.from_string(_HARNESS, default_timeout=60).run()
    at.radio[0].set_value("scored").run()

    info = " ".join(i.value for i in at.info)
    assert "0.0" in info
    assert "noop" in info


_EXPERIMENTS_HARNESS = textwrap.dedent(
    """
    from agentsysperf.dashboard.launch_views import render_launch_panel
    render_launch_panel()
    """
)

_CONTRACT = {
    "AGENTSYSPERF_SANDBOX_NODES": '["worker1", "worker2"]',
    "AGENTSYSPERF_SANDBOX_POOL": "python-pool-worker1",
    "AGENTSYSPERF_NODE_SELECTOR": '{"agentsysperf.intel.com/driver": "true"}',
    "AGENTSYSPERF_PROFILE": "example-cluster sha=f558b2fc commit=db7f3e0e",
    "AGENTSYSPERF_SOURCE_REF": "v2.0.0rc1-3-g0123abcd",
}


def _stub_cluster(monkeypatch, busy=None):
    """The AppTest script runs in this process, so stubs go through monkeypatch — an
    assignment inside the script would outlive the test and break every later one."""
    from agentsysperf.launch import k8s_jobs as K
    from agentsysperf.dashboard import launch_views as V
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_JOBS", "on")
    monkeypatch.setenv("AGENTSYSPERF_LAUNCH_REPLAY_FIXTURE", "/work/results/fixture.jsonl")
    monkeypatch.setattr(K, "read_contract", lambda core=None: dict(_CONTRACT))
    monkeypatch.setattr(K, "busy", lambda batch=None: busy)
    monkeypatch.setattr(K, "active_job", lambda batch=None: None)
    monkeypatch.setattr(K, "history", lambda limit=10: [])
    monkeypatch.setattr(V, "_node_named", lambda selector: "master1")


def _texts(at):
    return "\n".join(str(getattr(e, "value", "")) for kind in ("markdown", "caption", "subheader", "title", "info", "success", "warning")
                     for e in getattr(at, kind))


def test_the_experiments_page_leads_with_the_question_and_where_it_will_run(monkeypatch):
    _stub_cluster(monkeypatch)
    at = AppTest.from_string(_EXPERIMENTS_HARNESS).run(timeout=60)
    body = _texts(at)
    assert "which role binds first" in body
    assert "Concurrency ladder" in body and "Where it will run" in body
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Driver"] == "master1" and metrics["Task pods"] == "worker1, worker2"
    assert metrics["Cluster profile"] == "example-cluster"
    assert "The cluster is free" in body
    (start,) = [b for b in at.button if "Start" in b.label]
    assert start.disabled is False


def test_a_busy_cluster_disables_start_and_says_who_holds_it(monkeypatch):
    _stub_cluster(monkeypatch, busy="an experiment is running: ladder_full_1791600000")
    at = AppTest.from_string(_EXPERIMENTS_HARNESS).run(timeout=60)
    assert "ladder_full_1791600000" in _texts(at)
    (start,) = [b for b in at.button if "Start" in b.label]
    assert start.disabled is True
