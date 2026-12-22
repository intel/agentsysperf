#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A metrics scrape goes straight to its endpoint unless the operator asks for the proxy.

With ``http_proxy`` set and a ``no_proxy`` that did not name the endpoint exactly (a CIDR
form such as ``127.0.0.0/8`` does not count for Python's ``urllib``), every scrape went to
the host-wide proxy, which cannot reach an in-cluster or local endpoint and answered 403.
"""
from __future__ import annotations

import pytest

from agentsysperf.measurements.vllm_serving.conftest import MetricsServer, fixture_text
from agentsysperf.measurements.vllm_serving.scrape import (
    PROXY_ENV, ScrapeError, Snapshot, fetch, serving_window,
)

BODY = "vllm:num_requests_running 0\n"


@pytest.fixture
def endpoint_and_proxy(monkeypatch):
    """A metrics endpoint, and a 'proxy' that serves nothing, named by the environment."""
    with MetricsServer() as endpoint, MetricsServer() as proxy:
        endpoint.bodies["/metrics"] = BODY
        for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
            monkeypatch.setenv(name, proxy.url(""))
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.setenv(name, "")
        monkeypatch.delenv(PROXY_ENV, raising=False)
        yield endpoint, proxy


def test_a_scrape_goes_direct_even_with_a_proxy_in_the_environment(endpoint_and_proxy):
    endpoint, proxy = endpoint_and_proxy
    assert fetch(endpoint.url("/metrics")) == BODY
    assert endpoint.methods == ["GET"] and proxy.methods == []


def test_the_env_mode_sends_the_scrape_through_the_environments_proxy(endpoint_and_proxy,
                                                                       monkeypatch):
    endpoint, proxy = endpoint_and_proxy
    monkeypatch.setenv(PROXY_ENV, "env")
    with pytest.raises(ScrapeError):
        fetch(endpoint.url("/metrics"))
    assert proxy.methods == ["GET"] and endpoint.methods == []


def test_an_unknown_mode_is_refused_naming_the_variable(endpoint_and_proxy, monkeypatch):
    endpoint, _ = endpoint_and_proxy
    monkeypatch.setenv(PROXY_ENV, "corporate")
    with pytest.raises(ScrapeError, match=PROXY_ENV):
        fetch(endpoint.url("/metrics"))


@pytest.mark.parametrize("mode, route", [(None, "direct"), ("direct", "direct"), ("env", "env")])
def test_the_window_records_how_the_endpoint_was_reached(mode, route, monkeypatch):
    if mode is None:
        monkeypatch.delenv(PROXY_ENV, raising=False)
    else:
        monkeypatch.setenv(PROXY_ENV, mode)
    after = Snapshot.from_text(fixture_text("vllm_gpu_synthetic.metrics.txt"),
                               url="http://10.1.2.3:8000/metrics", t_unix=100.0)
    assert serving_window(None, after)["endpoint"]["scrape_route"] == route
