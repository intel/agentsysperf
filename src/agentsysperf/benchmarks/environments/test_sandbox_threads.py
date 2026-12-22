#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Thread-pool sizing in the image-mode task pod.

Offline. A 1-CPU pod sees its 13-CPU cpuset, so torch/BLAS start 13 threads
under a 1-CPU quota: pytorch-model-recovery's solve took 37.5 s that way and
4.3 s at 2 threads. These tests pin that the pod's thread pools follow
``limits.cpu``, that no limit means no env, and that the proxy env still lands.
"""

from __future__ import annotations

import pytest

from agentsysperf.benchmarks.environments import sandbox as sb


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch):
    for name in sb._PROXY_VARS:
        monkeypatch.delenv(name, raising=False)


def _container(**overrides) -> dict:
    cfg = sb.SandboxEnvironmentConfig(router_url="http://router.invalid:8080", provision="image",
                                      image="task/img:1", **overrides)
    env = sb.SandboxPodEnvironment.__new__(sb.SandboxPodEnvironment)
    env.config = cfg
    return env._image_pod_template()["spec"]["containers"][0]


def _env_of(container: dict) -> dict:
    return {e["name"]: e["value"] for e in container.get("env", [])}


@pytest.mark.parametrize("cpus, n", [(1, "1"), (1.0, "1"), (0.5, "1"), (2, "2"), (2.5, "3")])
def test_thread_pools_follow_the_cpu_limit(cpus, n):
    c = _container(cpus=cpus)
    assert c["resources"]["limits"]["cpu"] == str(cpus)
    assert _env_of(c) == {v: n for v in sb._THREAD_VARS}


def test_no_cpu_limit_means_no_thread_env():
    assert sb._thread_env(None) == [] and sb._thread_env(0) == []
    assert "env" not in _container()


def test_proxy_and_threads_both_land(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    env = _env_of(_container(cpus=1, propagate_proxy=True))
    assert env["https_proxy"] == "http://proxy.example:912"
    assert env["OMP_NUM_THREADS"] == "1"
