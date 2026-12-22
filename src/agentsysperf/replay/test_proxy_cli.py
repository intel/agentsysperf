#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The proxy refuses record mode without a fixture path, at startup.

Record mode appends each captured turn to ``--fixture``. Without the guard the
proxy started, forwarded the first request upstream, and then failed on
``_FIXTURE_PATH.parent`` (None), so the cost was a wasted upstream call and an
AttributeError mid-run instead of a usage error before anything began.
"""
from __future__ import annotations

import logging

import pytest

from agentsysperf.replay import proxy


@pytest.fixture(autouse=True)
def _no_server_and_restored_globals(monkeypatch):
    """main() sets module globals and would start uvicorn; contain both."""
    for name in ("_MODE", "_UPSTREAM_URL", "_FIXTURE_PATH", "_STRICT_MISS",
                 "_INJECT_LATENCY", "_REPLAY_TRIAL"):
        monkeypatch.setattr(proxy, name, getattr(proxy, name))
    started = []
    monkeypatch.setattr(proxy.uvicorn, "run", lambda *a, **kw: started.append(kw))
    return started


def test_record_mode_without_a_fixture_is_a_usage_error(capsys, _no_server_and_restored_globals):
    with pytest.raises(SystemExit) as ei:
        proxy.main(["--mode", "record"])

    assert ei.value.code == 2
    assert "--fixture is required when --mode record" in capsys.readouterr().err
    assert _no_server_and_restored_globals == [], "the server must not start"


def test_record_mode_with_a_fixture_starts(tmp_path, _no_server_and_restored_globals):
    proxy.main(["--mode", "record", "--fixture", str(tmp_path / "run.jsonl"),
                "--host", "127.0.0.1", "--port", "0"])

    assert len(_no_server_and_restored_globals) == 1
    assert proxy._FIXTURE_PATH == tmp_path / "run.jsonl"


def test_record_mode_refuses_a_bind_other_than_loopback(tmp_path, capsys,
                                                         _no_server_and_restored_globals):
    """Record mode signs every forwarded request with the upstream key: on any other
    address, whoever can reach the port spends that key."""
    with pytest.raises(SystemExit) as ei:
        proxy.main(["--mode", "record", "--fixture", str(tmp_path / "run.jsonl"),
                    "--host", "0.0.0.0", "--port", "0"])

    assert ei.value.code == 2
    assert "binds loopback only" in capsys.readouterr().err
    assert _no_server_and_restored_globals == [], "the server must not start"


def test_modes_without_the_key_may_still_bind_every_interface(_no_server_and_restored_globals):
    """Containerized agents reach a replaying proxy over the docker bridge."""
    proxy.main(["--mode", "off", "--port", "0"])

    assert _no_server_and_restored_globals[0]["host"] == "0.0.0.0"


@pytest.mark.parametrize("host, loopback", [
    ("127.0.0.1", True), ("127.0.0.5", True), ("::1", True), ("localhost", True),
    ("0.0.0.0", False), ("10.0.0.1", False), ("::", False), ("proxy.example", False),
])
def test_what_counts_as_loopback(host, loopback):
    assert proxy.is_loopback(host) is loopback


def test_off_mode_still_needs_no_fixture(_no_server_and_restored_globals):
    proxy.main(["--mode", "off", "--port", "0"])

    assert len(_no_server_and_restored_globals) == 1


# A missing fixture means opposite things in the two modes: replay has nothing to
# serve, record starts a new one. Record mode used to log replay's warning.

def test_record_mode_to_a_new_fixture_says_it_records_to_it(
        tmp_path, caplog, _no_server_and_restored_globals):
    path = tmp_path / "new.jsonl"
    with caplog.at_level(logging.INFO, logger=proxy.log.name):
        proxy.main(["--mode", "record", "--fixture", str(path), "--host", "127.0.0.1",
                    "--port", "0"])

    assert f"Recording to a new fixture {path}." in caplog.messages
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_replay_mode_without_its_fixture_warns_that_every_call_will_miss(
        tmp_path, caplog, _no_server_and_restored_globals):
    path = tmp_path / "gone.jsonl"
    with caplog.at_level(logging.INFO, logger=proxy.log.name):
        proxy.main(["--mode", "replay", "--fixture", str(path), "--port", "0"])

    warned = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.getMessage() for r in warned] == [
        f"Fixture {path} not found; replay will miss on every call."]
    assert not [m for m in caplog.messages if m.startswith("Recording to")]
