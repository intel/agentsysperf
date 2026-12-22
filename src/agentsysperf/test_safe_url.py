#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The scheme gate in front of every urlopen: http(s) passes, everything else raises.

Run: pytest src/agentsysperf/test_safe_url.py
"""
from __future__ import annotations

import urllib.request

import pytest

from agentsysperf.safe_url import require_http_url


@pytest.mark.parametrize("url", ["http://localhost:9091/metrics/job/x", "HTTPS://host/v1/completions"])
def test_http_and_https_pass_through_unchanged(url):
    assert require_http_url(url) is url


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://host/x", "data:text/plain,hi", "/etc/passwd", ""])
def test_anything_else_is_refused_by_name(url):
    with pytest.raises(ValueError, match="refusing to open non-HTTP URL"):
        require_http_url(url)


def test_a_request_object_is_gated_on_its_full_url():
    req = urllib.request.Request("http://localhost:8000/health")
    assert require_http_url(req) is req
    with pytest.raises(ValueError, match="scheme 'file'"):
        require_http_url(urllib.request.Request("file:///etc/hosts"))
