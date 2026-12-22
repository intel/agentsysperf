#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
"""How a run extends ``NO_PROXY`` so litellm reaches the local replay/record proxy
directly while the proxy's own upstream calls still use the HTTP proxy.

Run: pytest src/agentsysperf/test_no_proxy_merge.py -q
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from agentsysperf import run_driver as rd
from agentsysperf.run_driver import RunConfig, _merge_no_proxy, run_benchmark


@pytest.fixture(autouse=True)
def _clean_no_proxy(monkeypatch):
    # setenv-then-delenv registers both keys for restore, so a run that writes
    # os.environ directly cannot leak into later tests.
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


def test_hosts_are_appended_and_existing_entries_kept(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "corp.example,.svc")
    assert _merge_no_proxy(["127.0.0.1", "localhost"]) == "corp.example,.svc,127.0.0.1,localhost"


def test_a_host_is_listed_once(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost")
    assert _merge_no_proxy(["localhost", "127.0.0.1", "127.0.0.1"]) == "localhost,127.0.0.1"


def test_entries_are_compared_whole_not_as_substrings(monkeypatch):
    # A substring test sees "127.0.0.1" inside "127.0.0.10" and skips it, so the
    # loopback call would go through the HTTP proxy.
    monkeypatch.setenv("NO_PROXY", "127.0.0.10")
    assert _merge_no_proxy(["127.0.0.1"]) == "127.0.0.10,127.0.0.1"


def test_a_list_set_only_in_lowercase_no_proxy_is_kept(monkeypatch):
    monkeypatch.setenv("no_proxy", "corp.example")
    assert _merge_no_proxy(["127.0.0.1"]) == "corp.example,127.0.0.1"


def test_entries_in_either_spelling_are_both_kept(monkeypatch):
    # Tools disagree on which spelling they read; the run writes both, so neither
    # list may be dropped.
    monkeypatch.setenv("NO_PROXY", "a.example")
    monkeypatch.setenv("no_proxy", "a.example,b.example")
    assert _merge_no_proxy(["127.0.0.1"]) == "a.example,b.example,127.0.0.1"


def test_blank_entries_and_spaces_are_dropped(monkeypatch):
    monkeypatch.setenv("NO_PROXY", " corp.example , ,localhost")
    assert _merge_no_proxy(["localhost", ""]) == "corp.example,localhost"


def test_the_order_is_the_order_given(monkeypatch):
    # The old code built a set, so the appended order changed from run to run.
    assert _merge_no_proxy(["127.0.0.1", "localhost", "proxy.local"]) == (
        "127.0.0.1,localhost,proxy.local")


@pytest.mark.parametrize("key, value", [
    ("NO_PROXY", "*"), ("no_proxy", "*"), ("NO_PROXY", "corp.example, * ")])
def test_a_wildcard_entry_stays_the_whole_value(monkeypatch, key, value):
    # urllib and requests bypass every host only when the value is exactly "*";
    # "*,127.0.0.1,localhost" would send every unlisted host through the proxy.
    monkeypatch.setenv(key, value)
    assert _merge_no_proxy(["127.0.0.1", "localhost"]) == "*"


@pytest.mark.parametrize("wild, listed", [("NO_PROXY", "no_proxy"), ("no_proxy", "NO_PROXY")])
def test_a_wildcard_in_one_spelling_replaces_a_list_in_the_other(monkeypatch, wild, listed):
    # Both spellings get the result, so a client that reads the listed spelling
    # first now goes direct for every host too.
    monkeypatch.setenv(wild, "*")
    monkeypatch.setenv(listed, "corp.example")
    assert _merge_no_proxy(["127.0.0.1", "localhost"]) == "*"


def test_a_partial_wildcard_is_an_ordinary_entry(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*.example.com")
    assert _merge_no_proxy(["127.0.0.1", "localhost"]) == "*.example.com,127.0.0.1,localhost"


@pytest.mark.parametrize("env, expected", [
    ({"NO_PROXY": "127.0.0.10", "no_proxy": "127.0.0.10,corp.example"},
     "127.0.0.10,corp.example,127.0.0.1,localhost"),
    ({"NO_PROXY": "*"}, "*")])
def test_a_replay_run_bypasses_the_proxy_for_loopback_and_keeps_the_list(
        monkeypatch, store, env, expected):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    seen = {}

    @contextlib.contextmanager
    def fake_proxy(cfg, *, log_path=None):
        yield SimpleNamespace(env={}, host="127.0.0.1")
        import os
        seen["NO_PROXY"] = os.environ.get("NO_PROXY")
        seen["no_proxy"] = os.environ.get("no_proxy")

    monkeypatch.setattr(rd, "_maybe_proxy", fake_proxy)
    run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="noproxy"),
                  store=store, stamp=1)
    assert seen == {"NO_PROXY": expected, "no_proxy": expected}
