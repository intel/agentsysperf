#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
Kubernetes sandbox pod execution environment for agentic benchmarks.

Implements the EnvironmentBackend protocol by routing commands through the
agent-sandbox-system's sandbox-router. This is the A2 measurement path: same
agent loop and LLM as A1, but tool commands execute in Kubernetes pods instead
of local Docker — the difference is the platform tax.

The flow matches production:

1. SDK creates a ``SandboxClaim`` CR via the Kubernetes API.
2. The controller assigns a warm-pool pod to the claim.
3. All exec requests go through the **sandbox-router** (which holds the
   NetworkPolicy ingress allowance to reach the pod).
4. On terminate, the claim is deleted and the pod returns to the pool.

The router requires ``Authorization: Bearer <token>`` — the SDK (v0.5.0) does
not inject this header, so we handle the execute calls ourselves while using
the SDK for the claim lifecycle (create/terminate/status) and for file
transfer. For file transfer the token is installed once on the ``requests``
session the SDK's connector owns, which is why ``sandbox.files.*`` works here
without patching the SDK.

Two provisioning modes
----------------------

``pool`` (default)
    Claim a pod from a warm pool. Fast — claims measured 84 ms and 210 ms on
    two occasions, the latter recorded by migration 0013 — but every pod
    runs the generic ``python-runtime-sandbox`` image as uid 1000 with no task
    tooling, and ``/`` is read-only to it.

``image``
    Create a ``Sandbox`` CR whose podTemplate runs **the benchmark's own task
    image**, with the upstream sandbox runtime injected into it. The task's
    environment, its tooling, and root are all present, so absolute paths like
    ``/tests`` and ``/testbed`` work and tasks are actually scorable. Measured
    ready in ~6 s for ``alexgshaw/fix-git:20251031``.

Which mode a benchmark needs is a property of the benchmark, not of this class:
Terminal-Bench and SWE-bench ship per-task images and need ``image``; a
benchmark whose payload is data plus Python can run in ``pool``.

Measured constraints behind the staging design (probed on this cluster, pool
image ``python-runtime-sandbox:v0.5.0``):

* ``POST /upload`` is jailed server-side to ``/app`` (``get_safe_path``) and
  writes with a plain ``open()``, so it does **not** create parent
  directories — a nested destination returns 500. Uploads therefore go to one
  flat archive under ``/app`` and are unpacked by the shell.
* ``POST /execute`` runs every command with ``cwd="/app"``, hardcoded. A task's
  ``WORKDIR`` has to be re-applied per command, which is what
  ``StagingPlan.workdir`` is for.
* In pool mode ``/`` is not writable (uid 1000) and ``apt-get`` cannot run, so
  ``/tests``, ``/logs`` and ``/testbed`` cannot be created there at all.
"""

from __future__ import annotations

import asyncio
import functools
import ipaddress
import logging
import math
import os
import re
import shlex
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import httpx

from agentsysperf.benchmarks.span_sink import SpanSink, span_step
from agentsysperf.benchmarks.staging import (
    StagingPlan,
    build_tar,
)
from agentsysperf.benchmarks.environments import exec_client
from agentsysperf.benchmarks.environments.base import (
    CGROUP_CPU_READ_CMD,
    CgroupCpuStats,
    EnvironmentResult,
    NetCounters,
    ProvisionFacts,
    ProvisionStage,
    TaskCancelled,
    environment_cancelled,
    parse_cgroup_cpu_stat,
    parse_proc_net_dev,
)

logger = logging.getLogger(__name__)

#: Upstream image that ships the sandbox runtime API server (``main.py``).
#: In ``image`` mode an initContainer copies that server out of this image and
#: the task image serves it, so the measured serving path stays the real
#: product's, not a reimplementation of it.
DEFAULT_RUNTIME_IMAGE = "registry.k8s.io/agent-sandbox/python-runtime-sandbox:v0.5.0"

#: Where the injected runtime lands inside the task container.
_RUNTIME_MOUNT = "/opt/asp-runtime"

#: What image mode pip-installs into the task container to serve the injected runtime.
#: Unpinned, every pod resolves the newest releases at boot, so a release can break all
#: pods mid-experiment: opentelemetry-api 1.46.0 changed ``get_logger()`` under fastapi
#: 0.165's built-in telemetry, and every request then failed with a TypeError, so pods
#: reported ready but their runtime never answered. And two runs a release apart serve
#: their tasks from different code. So the pins are the whole set the list below
#: resolved to in December 2026, dependencies included, leaving pip nothing to choose.
#: They install on Python 3.11 to 3.15: fastapi 0.166 and uvicorn 0.56 need 3.11, and
#: pydantic-core 2.50.5 has wheels up to 3.15.
_RUNTIME_PINS = (
    "fastapi==0.166.0", "starlette==1.10.0", "pydantic==2.14.4", "pydantic-core==2.50.5",
    "uvicorn==0.56.0", "python-multipart==0.0.34", "opentelemetry-api==1.45.3",
    "anyio==4.16.0", "idna==3.21", "typing-extensions==4.16.0", "typing-inspection==0.4.5",
    "annotated-types==0.8.0", "annotated-doc==0.0.7", "click==8.5.1", "h11==0.16.0",
)
_PINNED_PYTHONS = 'python_version >= "3.11" and python_version < "3.16"'
#: Any other Python gets the unpinned list, with the cap that keeps the pair that works.
#: Both go to one pip invocation, each behind a marker that holds where the other's
#: does not, so the task image's own interpreter picks its set at no extra cost.
#: ``AGENTSYSPERF_RUNTIME_DEPS`` (space-separated pip requirements) replaces both.
_RUNTIME_DEPS = ("fastapi", "uvicorn", "python-multipart", "opentelemetry-api<1.46")
_UNPINNED_PYTHONS = 'python_version < "3.11" or python_version >= "3.16"'


def _runtime_deps() -> list:
    raw = os.environ.get("AGENTSYSPERF_RUNTIME_DEPS", "").split()
    return raw or ([f"{r}; {_PINNED_PYTHONS}" for r in _RUNTIME_PINS]
                   + [f"{r}; {_UNPINNED_PYTHONS}" for r in _RUNTIME_DEPS])

#: Labels that carry run identity onto a Sandbox. The object *name* cannot:
#: it is a 63-char DNS-1123 label already spent on a task hint plus a uniqueness
#: suffix, which is why ``cleanup()``'s name-prefix lookup matched nothing.
#: Selecting on these at the apiserver replaces a 925 KB namespace-wide LIST,
#: done twice per task inside a global lock.
RUN_ID_LABEL = "agentsysperf.intel.com/run-id"
RUN_GROUP_LABEL = "agentsysperf.intel.com/run-group"

#: Labels on the task POD (the controller copies podTemplate labels to it; the run
#: labels above are on the Sandbox CR). ``istio.io/dataplane-mode: none`` keeps it out
#: of an Istio ambient mesh, which the Agent Toolkit enrols this namespace in, as the
#: toolkit does for its own sandboxes: in the mesh ztunnel answers the pod's DNS itself
#: and forwards what it does not know from inside the pod, so the mesh lifts no
#: NetworkPolicy, ignores a resolver the pod names, and sits on every connection a
#: task makes. ``managed-by`` is what the driver chart's ``sandboxEgress`` policy
#: selects. Without Istio, and without that policy, neither label changes anything.
TASK_POD_LABELS = {"istio.io/dataplane-mode": "none",
                   "app.kubernetes.io/managed-by": "agentsysperf"}

#: Flat archive name for staging payloads. Flat because ``/upload`` will not
#: create parent directories; under ``/app`` because it is jailed there.
_STAGE_ARCHIVE = "asp_stage.tgz"

#: Proxy variables propagated from the driver into the task pod, both spellings
#: because the tools that read them disagree: pip/requests prefer the lowercase
#: pair, curl reads either, and some Debian package tooling only looks at the
#: uppercase pair.
_PROXY_VARS = (
    "http_proxy", "https_proxy", "no_proxy",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
)

#: Always bypassed, whatever the operator's ``no_proxy`` says. The runtime binds
#: 0.0.0.0 and the task's own commands talk to it and to each other over
#: loopback; sending that through a proxy turns a working pod into one that
#: reports a connection error from inside itself.
_PROXY_NEVER = ("localhost", "127.0.0.1", "::1")


@functools.lru_cache(maxsize=None)
def _resolve_proxy_host(host: str) -> str:
    """The proxy host's IPv4 address as resolved by the DRIVER, or ``host`` unchanged.

    A new pod's first DNS query is dropped and retried after the resolver's 5 s
    timeout (measured on one driver host: first lookup 5.02 s, the next 59 at
    0.09 s, whatever the name). In-pod pip resolves the proxy hostname first, so
    image-mode bootstrap was bimodal, ~4 s or ~9 s. With the IP in the proxy URL
    nothing in the pod needs DNS to reach the proxy (the proxy resolves upstream
    hosts itself). Cached per process: every task of a run gets the same address.
    """
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    try:
        return socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    except OSError as exc:
        logger.warning("could not resolve proxy host %s (%s); passing the name", host, exc)
        return host


def _proxy_url_with_ip(value: str) -> str:
    """``value`` with its host replaced by :func:`_resolve_proxy_host`'s address."""
    parts = urlsplit(value if "://" in value else f"http://{value}")
    if not parts.hostname:
        return value
    ip = _resolve_proxy_host(parts.hostname)
    if ip == parts.hostname:
        return value
    netloc = ip if parts.port is None else f"{ip}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


#: ``_await_runtime``'s default backoff. One definition, read by the poll loop and by
#: :func:`runtime_ready_lower_bound_s`, so a stored runtime_ready can always be
#: turned back into the interval it was really observed in.
_RUNTIME_POLL_FIRST_S = 0.5
#: What the runtime-ready poll executes. Besides answering, it prints the container's
#: CPU and memory-node affinity, in the round trip the poll already makes: which CPUs
#: a task could run on is a node property (containerd's own affinity, an NRI pool)
#: that the pod spec does not show, and it moves every container-side number.
#: Bash builtins only — an image without grep must still answer, or its runtime
#: would read as never ready. In image mode it also lists the server packages pip
#: installed at boot (their ``.dist-info`` names), so the row says which code served
#: the task without a request of its own.
_RUNTIME_PROBE = (
    'while IFS= read -r l; do case "$l" in Cpus_allowed_list:*|Mems_allowed_list:*) '
    'printf "%s\\n" "$l";; esac; done < /proc/self/status; '
    f'set -- {_RUNTIME_MOUNT}/pydeps/*.dist-info; [ -e "$1" ] && printf "pydep:%s\\n" "$@"; true'
)
#: The held probe (see :func:`_runtime_probe_mode`): the same, plus the pod's serve
#: stamp and the probe's own time, both read from /proc/uptime with shell builtins (one
#: node clock, 10 ms ticks, no process spawned), so the answer says how late it came.
_RUNTIME_PROBE_HELD = _RUNTIME_PROBE[: -len("; true")] + (
    f'; {{ read s _ < {_RUNTIME_MOUNT}/serve-uptime; read u _ < /proc/uptime; '
    'printf "asp-serve-uptime:%s\\nasp-probe-uptime:%s\\n" "$s" "$u"; } 2>/dev/null; true'
)
#: /proc/uptime's tick, the finest lag :func:`_held_lag_us` can tell.
_UPTIME_TICK_US = 10_000


def _held_lag_us(stdout: Optional[str]) -> Optional[int]:
    """In-pod time from the serve stamp to the held probe running, or None.

    At least one /proc/uptime tick, so a lag under it does not read as unrecorded.
    """
    got = {}
    for line in (stdout or "").splitlines():
        key, _, value = line.partition(":")
        if key in ("asp-serve-uptime", "asp-probe-uptime"):
            try:
                got[key] = float(value)
            except ValueError:
                return None
    if len(got) != 2:
        return None
    lag = round((got["asp-probe-uptime"] - got["asp-serve-uptime"]) * 1_000_000)
    return max(_UPTIME_TICK_US, lag)


_RUNTIME_POLL_FACTOR = 1.5
_RUNTIME_POLL_MAX_S = 5.0
#: How often a failing runtime wait reads the pod, to see whether its container has
#: exited: a dead runtime is noticed within about this, the kubelet's status update and
#: one probe interval of its exit, not at the 180 s budget. Also the time into the wait
#: before the first read, so a boot that answers within it (a held probe, the poll's
#: first five refusals) costs no request.
_RUNTIME_LOOK_S = 5.0


def _runtime_probe_mode() -> str:
    """How image mode waits for its runtime: ``"held"`` (the default) or ``"poll"``.

    Held: the pod binds the runtime port before its pip install, in the process that
    later serves it, so a readiness probe sent during the install waits in the pod's
    accept queue and is answered as soon as uvicorn serves: one probe per pod, answered
    within about one exec of the runtime coming up. ``AGENTSYSPERF_RUNTIME_HELD_PROBE=0``
    (or ``false``, ``no``, ``off``) restores ``poll``, rc4's backoff, for an A/B.
    """
    off = os.environ.get("AGENTSYSPERF_RUNTIME_HELD_PROBE", "").strip().lower() in (
        "0", "false", "no", "off")
    return "poll" if off else "held"


def _held_probe_max_s() -> float:
    """The longest one held probe waits, its request included.

    25 s unless ``AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S`` says otherwise: under the Go
    sandbox router's 30 s response-header timeout (agent-sandbox v1.x, as Toolkit
    Manager v2.0.0 deploys it) as well as the Python router's ``PROXY_TIMEOUT_SECONDS``
    (180 s), so the driver ends a hold before any router does. A boot longer than this
    costs one more probe per hold, and the runtime answers each cut one's request
    before the live one.
    """
    try:
        value = float(os.environ.get("AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S") or 25.0)
    except ValueError:
        return 25.0
    return value if value > 0 else 25.0


def runtime_poll_sleep_s(failed_polls: int) -> float:
    """Default-schedule sleep after the ``failed_polls``-th failed readiness poll."""
    return min(_RUNTIME_POLL_FIRST_S * _RUNTIME_POLL_FACTOR ** (failed_polls - 1),
               _RUNTIME_POLL_MAX_S)


def runtime_ready_lower_bound_s(duration_s: float, attempts: Optional[int],
                                resolution_us: Optional[int] = None) -> float:
    """Earliest the runtime could have come up, given a recorded runtime_ready.

    The recorded value is the poll that first got an answer, so it is an UPPER
    bound; the runtime came up after the previous poll. New rows store that gap
    as ``resolution_us``. Rows recorded before it was stored (``resolution_us`` 1)
    used the default backoff, so the gap is the sleep before the successful poll,
    recovered from the stored attempt count -- e.g. answered on poll 7 at 11.5 s
    means up after ~6.6 s. Poll round-trip time (~tens of ms) is ignored. A held
    probe's row (payload ``runtime_probe`` = ``held``) stores the in-pod time from the
    runtime's serve stamp to the probe instead, so its bound sits that far below it.
    """
    if resolution_us is not None and resolution_us > 1:
        return max(0.0, duration_s - resolution_us / 1e6)
    if not attempts or attempts <= 1:
        return 0.0
    return max(0.0, duration_s - runtime_poll_sleep_s(attempts - 1))


def _proxy_env() -> list:
    """Proxy env for the task pod, taken from the driver's own environment.

    Image-mode provisioning installs the runtime's three server dependencies
    with ``pip`` *inside the task container* (see :meth:`_image_pod_template`),
    and a scored Terminal-Bench task's ``tests/test.sh`` typically reaches the
    network again — ``apt-get install``, then ``uv``/``uvx`` to pin pytest. On a
    cluster whose nodes reach the internet only through a proxy, a pod with no
    proxy env therefore never answers (``_RuntimeNeverAnswered`` after
    ``runtime_ready_timeout``), and a pod that does answer still scores
    ``UNSCORED`` because the verifier could not install its own tools.

    Propagated rather than configured: the operator has already had to set these
    in the driver's shell for harbor's dataset resolution to work at all, so
    reading them back is one source of truth instead of two. Only consulted when
    ``SandboxEnvironmentConfig.propagate_proxy`` is on; returns ``[]`` when the
    driver has no proxy configured.

    A proxy URL carrying credentials (``http://user:pass@host``) is refused, not
    copied and not stripped. Copied, it is readable by every command the task
    runs — and so by the agent's model, which sees their output. Stripped, the
    proxy answers 407, pip hangs, and the task fails as the very
    ``_RuntimeNeverAnswered`` this exists to prevent, with nothing saying why.

    ``no_proxy`` is *extended*, never replaced: loopback is appended so the
    runtime can be reached from inside its own pod. A ``*`` entry is the one
    exception: it already bypasses every host, so the pod gets ``*`` alone (pip,
    requests, urllib, aiohttp and curl read any longer value as a host list and
    send every unlisted host to the proxy). In-cluster destinations are
    the operator's responsibility to list, and must be listed **literally** —
    urllib and httpx both ignore CIDR entries, so a ``no_proxy`` of
    ``10.0.0.0/8`` does not exempt ``10.233.0.1``.
    """
    env = []
    for name in _PROXY_VARS:
        value = os.environ.get(name)
        if not value:
            continue
        if name.lower() != "no_proxy":
            parts = urlsplit(value if "://" in value else f"http://{value}")
            if parts.username or parts.password:
                raise RuntimeError(
                    f"${name} carries credentials, so it will not be copied into a "
                    "task pod: every command the task runs could read it, and so "
                    "could the agent's model. Use an unauthenticated proxy for the "
                    "task pods, or leave AGENTSYSPERF_SANDBOX_PROXY_ENV unset."
                )
            # Opt-in: pass the proxy as an IP so the pod needs no DNS to reach it
            # (see _resolve_proxy_host for the 5 s first-query loss it avoids).
            if os.environ.get("AGENTSYSPERF_PROXY_AS_IP", "").strip().lower() in (
                    "1", "true", "yes"):
                value = _proxy_url_with_ip(value)
        if name.lower() == "no_proxy":
            have = {p.strip() for p in value.split(",") if p.strip()}
            if "*" in have:
                # "*" bypasses every host for pip, requests, urllib, aiohttp and
                # curl, but only as the whole value; with loopback appended they
                # read it as a host list. The cost: uv matches "*" against host
                # names only, so it sends an IP-literal host, 127.0.0.1 included,
                # to the proxy (host names, the package index's too, go direct).
                value = "*"
            else:
                extra = [h for h in _PROXY_NEVER if h not in have]
                if extra:
                    value = ",".join([value, *extra])
        env.append({"name": name, "value": value})
    if not env:
        return env
    # Loopback must be exempt even when the driver set no proxy-bypass list at
    # all, or the first in-pod call to the runtime goes to the proxy.
    if not any(e["name"].lower() == "no_proxy" for e in env):
        bypass = ",".join(_PROXY_NEVER)
        env.append({"name": "no_proxy", "value": bypass})
        env.append({"name": "NO_PROXY", "value": bypass})
    return env



#: Thread-pool sizes that OpenMP, OpenBLAS, MKL and numexpr read at import.
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _thread_env(cpus: Optional[float]) -> list:
    """Size the task's thread pools to its CPU limit, not to its cpuset.

    ``limits.cpu`` is a CFS quota, but ``nproc`` and ``os.cpu_count()`` inside
    the pod report its cpuset, which on one measured node is 13 CPUs for a
    1-CPU task. So torch and the BLAS libraries start 13 threads, and the quota
    throttles every one of them. Measured there with pytorch-model-recovery's oracle
    ``solve.sh`` in a 1-CPU pod: 37.5 s at the default 13 threads, 4.3 s with
    ``OMP_NUM_THREADS=2``, with 248 s throttled. In another run the same solve took
    811 s on the pod and ~9 s under gVisor, whose ``--cpu-num-from-quota``
    shows the sandbox 2 CPUs. That made the pod look like the slow backend
    because of a thread count.

    The Docker path does not need this: it runs with no CPU quota
    (``cpu_enforcement_policy=IGNORE``), so its cpuset is the limit and
    ``nproc`` tells the truth.

    This does not reach ``nproc`` itself. ``make -j$(nproc)`` (four TB2
    solutions) and ``os.cpu_count()`` still see the cpuset; only a cpuset sized
    to the quota would fix those, and kubelet's CPU Manager is ``none`` here.
    No TB2 task image sets these variables itself, so none is overridden.
    """
    if not cpus:
        return []
    n = str(max(1, math.ceil(cpus)))
    return [{"name": v, "value": n} for v in _THREAD_VARS]

class SandboxPodRejected(RuntimeError):
    """The kubelet refused the task pod, so the Sandbox can never become ready.

    An image-mode pod carries ``spec.nodeName``, so the scheduler never sees it and the
    kubelet admits it itself; past ``maxPods`` it marks the pod ``Failed`` with reason
    ``OutOfpods``. Nothing then updates the Sandbox, and a plain wait for its Ready
    condition runs the whole image-ready timeout (300 s, measured, 5 times in one rung)
    on a pod that was dead in the first second. Raised instead, with the kubelet's
    reason, as soon as the pod is seen ``Failed``.
    """


class SandboxRuntimeExited(RuntimeError):
    """The task pod's container exited before its runtime answered, so it never will.

    A failed install or a runtime that crashes ends the container (``restartPolicy:
    Never``), but the readiness probes only see a port that refuses, as they do while
    the install runs, so the wait used to run its whole ``runtime_ready_timeout``
    (180 s, measured, against a pod in ``Error`` at 63 s). Raised instead, with the
    container's exit code and the end of its log, once the pod's status shows it.
    A failure, not a deadline: no timer expired.
    """


class _RuntimeNeverAnswered(RuntimeError):
    """The pod reported Running but its injected runtime never answered an exec.

    A dedicated class purely so a failed provision can be *classified*. The SDK's
    ``SandboxError`` is itself a ``RuntimeError`` subclass and
    :meth:`SandboxPodEnvironment._await_runtime` calls ``exec`` in its poll loop,
    so a plain ``RuntimeError`` raised here is indistinguishable from an HTTP
    error out of the SDK — and recording "the runtime never came up" when the
    truth was "the router rejected our token" points optimization work at the
    wrong subsystem. Still a ``RuntimeError``, so no existing ``except`` changes.
    """


#: The provisioning boundaries at which a timeout is a *deadline*, and the config
#: field holding that deadline. A boundary NOT in this map can only ever produce
#: ``outcome='failed'``: nothing there has a timer to expire, so reporting one
#: would be an invention. See :meth:`SandboxPodEnvironment._classify`.
_DEADLINE_BOUNDARIES: dict[str, Tuple[str, str]] = {
    "image_ready": ("image_ready", "image_ready_timeout"),
    "runtime_ready": ("runtime_ready", "runtime_ready_timeout"),
    "claim": ("sandbox_ready", "sandbox_ready_timeout"),
}

#: node name -> containerRuntimeVersion, memoized for the process. The node's
#: runtime does not change under us, and this is off every measured path, but a
#: per-task ``kubectl get node`` on an 89-task run is 89 pointless round trips.
_NODE_RUNTIME_CACHE: dict[str, Optional[str]] = {}


#: Cached ``CoreV1Api``, or the sentinel below once a lookup has been shown to be
#: impossible. Lazy on purpose — see :func:`_core_v1`.
_CORE_V1: Any = None
_CORE_V1_UNAVAILABLE = object()


def _core_v1() -> Any:
    """A ``CoreV1Api``, or ``None`` when this process cannot reach Kubernetes.

    Resolution order is the SDK's (``k8s_agent_sandbox.k8s_helper.K8sHelper``):
    ``load_incluster_config()`` first, falling back to ``load_kube_config()``. That
    ordering is what lets one code path serve both deployments — **in a pod** it
    uses the mounted ServiceAccount token, and **on a bare-metal driver** it uses
    the operator's kubeconfig. Reused rather than reimplemented because
    :meth:`SandboxPodEnvironment._delete_owned_sandbox` already goes through the
    same helper, so this finishes a pattern instead of adding one.

    Replaces three ``kubectl`` binary shellouts. The motivation is deployment, not
    style: a driver pod has no kubeconfig and need not carry a `kubectl` binary,
    while the ServiceAccount route is narrower and auditable (a Role naming exactly
    ``get`` on nodes/services/pods) where a shelled `kubectl` inherits whatever the
    invoking user can do.

    **Lazy and cached, both load-bearing.** The module has to stay importable on a
    host with no cluster at all — :func:`_discover_router_url`'s contract is that
    nothing touches the cluster unless a caller asked for the cluster default — so
    config resolution cannot happen at import time. A failure is cached as
    unavailable so a clusterless host pays one failed attempt, not one per call.
    """
    global _CORE_V1
    if _CORE_V1 is _CORE_V1_UNAVAILABLE:
        return None
    if _CORE_V1 is not None:
        return _CORE_V1
    try:
        from k8s_agent_sandbox.k8s_helper import K8sHelper

        _CORE_V1 = K8sHelper().core_v1_api
    except Exception:  # noqa: BLE001 — no cluster, no config, SDK absent
        logger.debug("Kubernetes client unavailable", exc_info=True)
        _CORE_V1 = _CORE_V1_UNAVAILABLE
        return None
    return _CORE_V1


def _node_runtime(node: str) -> Tuple[Optional[str], Optional[str]]:
    """The node's container runtime and version, as ``("containerd", "1.7.24")``.

    Asked of Kubernetes rather than assumed. It is the axis a RuntimeClass
    comparison (runc vs Kata vs gVisor) turns on, so a provisioning number
    without it is silently "runc provisioning time" — and the whole point of
    recording provisioning is to compare configurations.

    Returns ``(None, None)`` when the lookup fails; a guess would be worse.
    """
    if not node:
        return (None, None)
    if node not in _NODE_RUNTIME_CACHE:
        raw: Optional[str] = None
        api = _core_v1()
        if api is not None:
            try:
                raw = (api.read_node(node).status.node_info
                       .container_runtime_version or "").strip() or None
            except Exception:  # noqa: BLE001 — RBAC, 404, transport
                logger.debug("node runtime lookup for %s raised", node, exc_info=True)
        _NODE_RUNTIME_CACHE[node] = raw
    raw = _NODE_RUNTIME_CACHE[node]
    if not raw:
        return (None, None)
    name, _, version = raw.partition("://")
    return (name or None, version or None)


def _parse_rfc3339(text: str) -> Optional[float]:
    """A Kubernetes ``creationTimestamp`` as a Unix timestamp, or None.

    ``metadata.creationTimestamp`` is RFC3339 with **whole-second** resolution
    (``2026-09-04T11:22:33Z``) — the reason :meth:`SandboxPodEnvironment.
    _observe_warm_start` bands its verdict instead of comparing exactly.
    """
    if not text:
        return None
    try:
        return (
            datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
    except ValueError:
        logger.debug("unparseable creationTimestamp %r", text)
        return None


@dataclass
class SandboxEnvironmentConfig:
    """Configuration for the sandbox pod environment."""

    router_url: str = ""
    router_token: str = ""
    warmpool: str = "python-pool"
    namespace: str = "agent-sandbox-system"
    pod_port: int = 8888
    sandbox_ready_timeout: int = 60
    #: Which HTTP library carries ``/execute``. ``httpx`` is the default so every
    #: existing caller (Terminal-Bench, streams) is on exactly today's path;
    #: ``aiohttp`` is opt-in for the density driver, where one POST costs 73 µs of
    #: driver CPU instead of 744 µs (see ``exec_client.py``). The request
    #: bytes are identical either way — that is what keeps a density curve
    #: comparable with a scored TB2 run.
    transport: str = "httpx"

    # --- image-mode provisioning -------------------------------------------
    #: ``pool`` claims from ``warmpool``; ``image`` creates a Sandbox CR
    #: running ``image`` with the runtime injected.
    provision: str = "pool"
    #: Task image to run in ``image`` mode (e.g. ``alexgshaw/fix-git:...``).
    image: str = ""
    runtime_image: str = DEFAULT_RUNTIME_IMAGE
    #: Pin the pod to a node. Placement must be deterministic for the numbers
    #: to be comparable between runs.
    node: str = ""
    cpus: Optional[float] = None
    memory_mb: Optional[int] = None
    #: Prefix for generated Sandbox names (DNS-1123 label).
    name_prefix: str = "asp"
    #: Free text folded into the Sandbox name so ``kubectl get sandboxes``
    #: says which task a pod belongs to. Usually the task id.
    name_hint: str = ""
    #: The run this pod belongs to, stamped as a label so cleanup can find it.
    #: The Sandbox *name* is ``asp-<task>-<uuid8>`` and carries no run id at
    #: all, which is why ``cleanup()``'s name-prefix lookup matched nothing and
    #: reported ``verified_zero=True`` **by construction**. Empty means unlabelled,
    #: i.e. exactly today's behaviour.
    run_id: str = ""
    #: The *group* of runs this pod belongs to — for ``run-streams`` the base run
    #: id shared by every task of one ladder point, since each task gets its own
    #: ``run_id``. Lets a final sweep find a whole point's leaks without a
    #: per-task fan-out, and without matching another point's live pods.
    run_group: str = ""
    #: Seconds to wait for an image-mode pod (image pull + runtime bootstrap),
    #: which is necessarily slower than adopting an already-warm pod.
    image_ready_timeout: int = 300
    #: Seconds to wait, *after* the pod reports Running, for its injected
    #: runtime to start answering. See :meth:`_await_runtime`.
    runtime_ready_timeout: int = 180
    #: Copy the driver's proxy env into image-mode task pods (see
    #: :func:`_proxy_env`). Off unless ``AGENTSYSPERF_SANDBOX_PROXY_ENV`` says
    #: otherwise, because it changes the *task's* environment, not just the
    #: harness's: a verifier that could not reach the network now can, so turning
    #: it on implicitly — and every Intel shell exports a proxy — would move pass
    #: rates between runs that differ in nothing a reader can see. Recorded on the
    #: provision row either way.
    propagate_proxy: Optional[bool] = None
    #: Resolvers an image-mode task pod uses instead of the cluster's (``dnsPolicy:
    #: None``), from ``AGENTSYSPERF_SANDBOX_NAMESERVERS`` (comma-separated addresses, at
    #: most three, the pod limit) when not given. For a cluster whose sandbox egress
    #: policy blocks the cluster resolver but allows public addresses, as the Agent
    #: Toolkit's does, where the driver chart's ``sandboxEgress`` allow is not wanted.
    #: Works only where the site lets DNS out to them, and only outside a mesh, whose DNS
    #: capture ignores it (``TASK_POD_LABELS`` keeps the pod out). Empty: the cluster's
    #: DNS, as before. Recorded on the provision row when set.
    nameservers: Optional[Tuple[str, ...]] = None

    def __post_init__(self):
        # No default router address, deliberately. This used to fall back to a
        # literal cluster IP, which is valid only for the cluster that issued it
        # — so the default outlived its cluster and the next box inherited a
        # plausible address pointing at nothing, surfacing as a connect timeout
        # mid-run instead of a config error up front. Discovery is available,
        # but opt-in: cluster_config.discover_router() behind the `auto`
        # sentinel. Doing it here instead made every construction of this
        # dataclass shell out to kubectl and raise on a box with no cluster.
        # Unset is caught in start(); see config/cluster.example.yaml.
        if not self.router_url:
            self.router_url = os.environ.get("SANDBOX_ROUTER_URL", "")
        if not self.router_token:
            self.router_token = os.environ.get("SANDBOX_ROUTER_TOKEN", "")
        if self.propagate_proxy is None:
            self.propagate_proxy = os.environ.get(
                "AGENTSYSPERF_SANDBOX_PROXY_ENV", "").strip().lower() in ("1", "true", "yes")
        if self.nameservers is None:
            raw = os.environ.get("AGENTSYSPERF_SANDBOX_NAMESERVERS", "")
            self.nameservers = tuple(a.strip() for a in raw.split(",") if a.strip())
        self.nameservers = tuple(self.nameservers)
        for address in self.nameservers:
            try:
                ipaddress.ip_address(address)
            except ValueError:
                raise ValueError(f"nameservers: {address!r} is not an IP address "
                                 "(AGENTSYSPERF_SANDBOX_NAMESERVERS takes addresses, "
                                 "comma-separated)") from None
        if len(self.nameservers) > 3:
            raise ValueError(f"nameservers: {len(self.nameservers)} given; a pod takes "
                             "at most 3")
        if self.provision not in ("pool", "image"):
            raise ValueError(
                f"provision must be 'pool' or 'image', got {self.provision!r}"
            )
        if self.provision == "image" and not self.image:
            raise ValueError("provision='image' requires an image")


#: Where the router Service lives. Namespace and name are stable across
#: redeploys; the ClusterIP is not, which is the whole point of looking it up.
_ROUTER_NS = "agent-sandbox-system"
_ROUTER_SVC = "sandbox-router-svc"


def resolve_router_url(router_url: str) -> str:
    """*router_url*, or the cluster's when it is unset or the ``auto`` sentinel.

    Unset is discovered through the Kubernetes client: a driver pod has its
    ServiceAccount but no kubectl, so the kubectl-based
    ``cluster_config.discover_router()`` comes back empty in-cluster, and every
    task used to fail on "no sandbox router URL". Not done at config construction,
    so a config built on a host with no cluster still touches nothing; the
    benchmark factory calls this right after building one, which keeps the lookup
    out of the task's admit phase, where it was before it moved.
    """
    if router_url not in ("", "auto"):
        return router_url
    try:
        return _discover_router_url()
    except ValueError as exc:
        raise RuntimeError(
            "no sandbox router URL, and discovering one failed "
            f"({exc}). Set one of:\n"
            "  agentsysperf run --sandbox-router http://<ip>:8080\n"
            "  export SANDBOX_ROUTER_URL=http://<ip>:8080\n"
            "  config/cluster.yaml -> sandbox.router_url (see "
            "config/cluster.example.yaml)"
        ) from None


def _discover_router_url() -> str:
    """Read the sandbox router's ClusterIP from the cluster, every run.

    This replaces a hardcoded ClusterIP default. A ClusterIP
    is assigned at Service creation and changes whenever the Service is
    recreated, so a literal baked into the source is wrong the first time
    anything is redeployed — and it had already gone stale. The failure it
    produced was the worst kind: connections to a dead address time out, so a
    stale default looked exactly like "the cluster is down".

    Raises rather than falling back. There is no address that is a safe guess
    here, and a wrong one costs a whole run before it says so. The two ways to
    satisfy this without a cluster (an explicit ``router_url``, or
    ``$SANDBOX_ROUTER_URL``) are both checked before we get here and are named in
    the error, which is also what makes this importable on a host with no
    kubectl: nothing calls it unless a caller asked for the cluster default.
    """
    api = _core_v1()
    if api is None:
        raise ValueError(
            "sandbox router URL is unset and could not be discovered: no Kubernetes "
            "client is available (neither an in-cluster ServiceAccount nor a "
            "kubeconfig). Pass router_url=..., or set $SANDBOX_ROUTER_URL."
        )
    try:
        ip = (api.read_namespaced_service(
            _ROUTER_SVC, _ROUTER_NS).spec.cluster_ip or "").strip()
    except Exception as exc:  # noqa: BLE001 — RBAC, 404, transport
        raise ValueError(
            "sandbox router URL is unset and could not be discovered: reading "
            f"svc/{_ROUTER_SVC} in {_ROUTER_NS} failed ({exc}). In a pod this is "
            "usually missing RBAC — the ServiceAccount needs `get` on services in "
            "that namespace. Pass router_url=..., or set $SANDBOX_ROUTER_URL."
        ) from exc
    if not ip:
        raise ValueError(
            f"svc/{_ROUTER_SVC} in namespace {_ROUTER_NS} reported no clusterIP. "
            "Pass router_url=..., or set $SANDBOX_ROUTER_URL."
        )
    return f"http://{ip}:8080"


def _cpu_list_len(cpus: str) -> Optional[int]:
    """How many CPUs a kernel cpu list (``40-42,83-85``) names; None if unparseable."""
    try:
        return sum(int(b) - int(a) + 1 for a, _, b in
                   (part.partition("-") if "-" in part else (part, "", part)
                    for part in cpus.split(",") if part))
    except ValueError:
        return None


def _parse_affinity(stdout: str) -> Dict[str, Any]:
    """``_RUNTIME_PROBE``'s output as provision payload keys ({} if it printed none)."""
    fields: Dict[str, Any] = {}
    deps: Dict[str, str] = {}
    for line in (stdout or "").splitlines():
        key, _, value = line.partition(":")
        if key in ("Cpus_allowed_list", "Mems_allowed_list") and value.strip():
            fields[key.lower()] = value.strip()
        elif key == "pydep" and value.endswith(".dist-info"):
            # A wheel's <name>-<version>.dist-info, with '-' in the name written '_'.
            name, _, version = value.rpartition("/")[2][:-len(".dist-info")].rpartition("-")
            if name and version:
                deps[name.replace("_", "-").lower()] = version
    if "cpus_allowed_list" in fields:
        fields["cpus_allowed"] = _cpu_list_len(fields["cpus_allowed_list"])
    if deps:
        fields["runtime_deps"] = deps
    return fields


def _dns_label(text: str, limit: int = 40) -> str:
    """Reduce arbitrary text to a DNS-1123 label fragment.

    Task ids carry ``/`` and ``_`` (``terminal-bench/fix-git``), neither of
    which is legal in a Kubernetes object name.
    """
    cleaned = re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")
    return cleaned[:limit].strip("-") or "task"


def _owner_references(namespace: str) -> List[Dict[str, Any]]:
    """The driver Pod as owner of the Sandboxes it creates, when it runs in one.

    Deleting a driver Job, or a pod killed past its grace period, skips every
    ``finally`` sweep; with the driver Pod as owner, the garbage collector deletes
    the Sandboxes instead. Owner references cannot cross namespaces, so this is
    empty unless the pod is in ``namespace``. ``blockOwnerDeletion`` stays unset,
    which needs no extra RBAC.
    """
    name = os.environ.get("AGENTSYSPERF_OWNER_POD_NAME", "").strip()
    uid = os.environ.get("AGENTSYSPERF_OWNER_POD_UID", "").strip()
    if not (name and uid) or os.environ.get("POD_NAMESPACE", "").strip() != namespace:
        return []
    return [{"apiVersion": "v1", "kind": "Pod", "name": name, "uid": uid}]


class SandboxPodEnvironment:
    """Execute commands in a Kubernetes sandbox pod via the sandbox-router.

    Conforms to :class:`~agentsysperf.benchmarks.environments.base.EnvironmentBackend`,
    plus ``SupportsStaging`` so any benchmark can put its files in the pod
    without knowing how, and ``SupportsSpanSink`` so provisioning and staging
    are separately attributable in a phase breakdown.
    """

    #: Guards every instance's polled execs in flight and the release :meth:`stop`
    #: hands them (see :meth:`_exec_polled`); only ever held for a few assignments.
    _polled_lock = threading.Lock()

    def __init__(
        self,
        config: Optional[SandboxEnvironmentConfig] = None,
        plan: Optional[StagingPlan] = None,
    ) -> None:
        self.config = config or SandboxEnvironmentConfig()
        self._plan = plan
        self._sandbox = None
        #: Set by a completed :meth:`start`. Makes ``start()`` idempotent so a
        #: pod provisioned ahead of time by a prefetch lookahead is not provisioned
        #: twice, and records (``_prestarted``) that this task's pod came from
        #: off the critical path — otherwise an ``admit`` of ~0 ms would read as
        #: free provisioning rather than overlapped provisioning.
        self._started = False
        self._prestarted = False
        self._sandbox_id: Optional[str] = None
        #: Event loop -> the client built on it: ``httpx.AsyncClient``, or an
        #: ``aiohttp.ClientSession`` when ``config.transport == "aiohttp"``. See
        #: :meth:`_http`.
        self._clients: Dict[asyncio.AbstractEventLoop, Any] = {}
        self._claim_latency_ms: float = 0.0
        self._stage_latency_ms: float = 0.0
        #: Applied to every exec, because the runtime server pins cwd to /app.
        self._workdir: Optional[str] = plan.workdir if plan else None
        #: Set only in image mode; the Sandbox CR we own and must delete.
        self._owned_sandbox: Optional[str] = None
        #: Memoized :meth:`_pod_node`. ``None`` = not looked up yet, ``""`` =
        #: looked up and unknown; the two are different and only the first retries.
        self._pod_node_cache: Optional[str] = None
        #: Installed by the adapter to time provisioning and staging separately.
        self._span_sink: Optional[SpanSink] = None
        #: Filled by :meth:`start` on BOTH the success and the failure path; read
        #: by :meth:`provision_facts`. See :class:`SupportsProvisionFacts`.
        self._provision: Optional[ProvisionFacts] = None
        self._container_affinity: Dict[str, Any] = {}
        self._provision_stages: List[ProvisionStage] = []
        #: Which provisioning boundary is in flight. Combined with the exception
        #: *type* to classify a failure — neither alone suffices, because the
        #: boundaries share exception types and the types span boundaries.
        self._boundary: Optional[str] = None
        #: Memoized :meth:`_probe_pod`.
        self._pod_facts: Optional[dict] = None
        self._pod_facts_lock = threading.Lock()
        #: ``_await_runtime``'s poll count, for the runtime_ready stage.
        self._runtime_attempts: int = 0
        #: Gap between the last failed poll and the answer: runtime_ready's resolution.
        self._runtime_resolution_us: Optional[int] = None
        #: ``_runtime_probe_mode()`` as of the pod this object last built: its boot
        #: script and ``_await_runtime``'s probe have to agree.
        self._runtime_probe: str = _runtime_probe_mode()
        #: (loop, task) of a held probe in flight, so :meth:`stop` can end it.
        self._held_wait: Optional[Tuple[asyncio.AbstractEventLoop, "asyncio.Future"]] = None
        #: State-file prefixes of finished polled execs, removed by a later request.
        self._polled_leftovers: List[str] = []
        #: The pod whose polled start found no writable ``_POLLED_ROOT``: its later
        #: commands go straight to the blocking path.
        self._polled_nostart: Optional[str] = None
        #: Called once the pod is up on its node; see :meth:`set_pod_hook`.
        self._pod_hook: Optional[Callable[[], None]] = None
        #: Polled execs in flight: prefix -> [their loop, their task, whether stop()
        #: has cut it, 1 while a request is in flight and 2 once _cut_window has
        #: cancelled the task there].
        self._polled_live: Dict[str, list] = {}
        #: A pool pod's release that stop() left to the polled execs in flight:
        #: [sandbox id, sandbox, leftover prefixes], done by the last one to end.
        self._polled_handoff: Optional[list] = None

    def set_span_sink(self, sink: Optional[SpanSink]) -> None:
        """See :class:`SupportsSpanSink`."""
        self._span_sink = sink

    def set_pod_hook(self, hook: Optional[Callable[[], None]]) -> None:
        """Install (or clear) a callable to run once the pod is up on its node.

        For the layers that need :meth:`pod_identity` before the first measured span
        (``l3_cgroup`` opens the pod's counter set from it, ~0.85 s on a 384-CPU node). In
        image mode it runs right after ``image_ready``, so that work overlaps the runtime's
        boot (``runtime_ready``) instead of waiting between ``admit`` and the agent; in pool
        mode when the claim returns. It runs on the provisioning thread inside the
        ``provision`` span, so it must hand its work to a thread; one that raises is logged
        and never fails the provision.
        """
        self._pod_hook = hook

    def _pod_up(self) -> None:
        hook = self._pod_hook
        if hook is None:
            return
        try:
            hook()
        except Exception:  # noqa: BLE001 — telemetry must not fail a provision
            logger.warning("SandboxPodEnvironment: pod hook failed", exc_info=True)

    # ------------------------------------------------------ provisioning facts

    def provision_facts(self) -> Optional[ProvisionFacts]:
        """See :class:`SupportsProvisionFacts`. None until :meth:`start` ran."""
        return self._provision

    @contextmanager
    def _timed_stage(self, name: str) -> Iterator[None]:
        """Time one provisioning sub-step, recording it raise or no raise.

        Marks *name* as the boundary in flight, so a failure inside can be
        classified by boundary *and* exception type rather than by either alone.
        """
        self._boundary = name
        t0 = time.monotonic()
        try:
            yield
        except BaseException as exc:
            outcome, _, _ = self._classify(exc, name)
            self._add_stage(name, outcome, t0)
            raise
        self._add_stage(name, "ok", t0)

    def _add_stage(self, name: str, outcome: str, t0: float, **attrs: Any) -> None:
        """Record one observed sub-step. ``resolution_us=1``: monotonic clock --
        except ``runtime_ready``, which is only known to the gap between the last
        two polls, so that gap is its resolution (a held probe's: the in-pod time
        from the serve stamp to the probe)."""
        resolution_us = 1
        if name == "runtime_ready" and outcome == "ok" and self._runtime_resolution_us:
            resolution_us = self._runtime_resolution_us
        self._provision_stages.append(
            ProvisionStage(
                name=name,
                outcome=outcome,
                source="driver_clock",
                resolution_us=resolution_us,
                duration_us=int((time.monotonic() - t0) * 1_000_000),
                attributes=attrs or None,
            )
        )

    def _classify(
        self, exc: Optional[BaseException], boundary: Optional[str]
    ) -> Tuple[str, Optional[str], Optional[float]]:
        """``(outcome, timeout_kind, timeout_s)`` for an exception at *boundary*.

        One rule: **only a real timeout is a deadline.** ``outcome='deadline'`` is
        never inferred from *where* the exception came from, because every
        wait-for-ready helper here raises more than one thing —
        ``wait_for_sandbox_ready`` raises ``TimeoutError`` on expiry but also
        ``SandboxNotFoundError`` when the CR is deleted first, and any
        ``ApiException`` the watch stream produces. Classifying by call site
        alone would record a stale router token as a 300-second
        image-readiness deadline and send someone tuning image pulls.

        Type alone is equally insufficient, hence the pair: the SDK's
        ``SandboxError`` *is* a ``RuntimeError``, so a plain ``RuntimeError``
        could not be attributed either — which is why the runtime poll raises
        :class:`_RuntimeNeverAnswered`.
        """
        if exc is None:
            return ("ok", None, None)
        timed_out = isinstance(exc, (TimeoutError, _RuntimeNeverAnswered))
        if timed_out and boundary in _DEADLINE_BOUNDARIES:
            kind, attr = _DEADLINE_BOUNDARIES[boundary]
            return ("deadline", kind, float(getattr(self.config, attr)))
        return ("failed", None, None)

    def _record_provision(
        self, t0_wall: float, error: Optional[BaseException] = None
    ) -> None:
        """Build the :class:`ProvisionFacts` for this start attempt.

        Called from ``start()``'s ``finally``, so it runs on the failure path too
        — the timed-out and failed provisions are the rows this record exists
        for. Must not raise: losing telemetry cannot be allowed to turn a working
        run into a crashed one, and on the failure path an exception here would
        *replace* the real one.
        """
        try:
            outcome, timeout_kind, timeout_s = self._classify(error, self._boundary)
            node = self._pod_node() or None
            runtime, runtime_version = _node_runtime(node or "")
            payload = {
                "namespace": self.config.namespace,
                "provision_requested": self.config.provision,
                "sandbox_name": self._sandbox_id,
                "claim_started_at": t0_wall,
            }
            # The deadlines go in on the `ok` rows too: a duration is only
            # readable against the budget it was racing, and "6 s of a 300 s
            # timeout" and "6 s of an 8 s timeout" are different findings.
            if self.config.provision == "pool":
                payload["warmpool"] = self.config.warmpool
                payload["sandbox_ready_timeout"] = self.config.sandbox_ready_timeout
            else:
                payload["image_ready_timeout"] = self.config.image_ready_timeout
                payload["runtime_ready_timeout"] = self.config.runtime_ready_timeout
                # held or poll: what runtime_ready's value and resolution mean (rc4
                # rows have no key and polled).
                payload["runtime_probe"] = self._runtime_probe
                # Names only. The task ran with network it would not otherwise have
                # had, which a reader comparing two runs' pass rates needs to know.
                payload["proxy_env"] = (
                    [e["name"] for e in _proxy_env()] if self.config.propagate_proxy else []
                )
                # The task's thread pools were sized for it, which changes its CPU
                # time against a run without them (see _thread_env).
                threads = _thread_env(self.config.cpus)
                payload["thread_env"] = int(threads[0]["value"]) if threads else None
                # Another resolver than the cluster's: names resolve differently.
                if self.config.nameservers:
                    payload["nameservers"] = list(self.config.nameservers)
            if self._runtime_attempts:
                payload["attempts"] = self._runtime_attempts
            payload.update(self._container_affinity)
            if self.config.node:
                payload["node_requested"] = self.config.node
            runtime_class = (self._probe_pod() or {}).get("runtime_class")
            if runtime_class:
                payload["runtime_class"] = runtime_class
            created = (self._probe_pod() or {}).get("created_at")
            if created is not None:
                payload["creation_timestamp"] = created
            self._provision = ProvisionFacts(
                backend="k8s_sandbox",
                outcome=outcome,
                mode=self.config.provision,
                warm_start=self._observe_warm_start(t0_wall),
                runtime=runtime,
                runtime_version=runtime_version,
                duration_us=int(self._claim_latency_ms * 1000),
                timeout_kind=timeout_kind,
                timeout_s=timeout_s,
                error_kind=type(error).__name__ if error is not None else None,
                error_text=str(error)[:2000] if error is not None else None,
                ready_gate=(
                    "runtime answers exec" if self.config.provision == "image"
                    else "SDK reports sandbox ready"
                ),
                node=node,
                image=self.config.image or None,
                cpus_requested=self.config.cpus,
                memory_mb_requested=self.config.memory_mb,
                stages=tuple(self._provision_stages),
                payload=payload,
            )
        except Exception:
            logger.debug("provisioning facts unavailable", exc_info=True)

    def _observe_warm_start(self, t0_wall: float) -> Optional[bool]:
        """Whether the execution context already existed, **observed**.

        Not ``mode == 'pool'``. That is the request, and the request is wrong
        exactly when it matters: when the warm pool is short, ``create_sandbox``
        waits for the controller to create a brand-new pod and for it to become
        Ready, and calling that "warm" hides the very cost being measured.

        So compare the pod we were actually given against when we asked. A pod
        that predates the claim was reused; one created inside our window was
        built for us. Race-free by construction — it describes the pod we got,
        unlike a pre-claim ``readyReplicas`` probe, which another claimer can
        invalidate between the read and the claim.

        ``creationTimestamp`` is RFC3339 whole seconds, so the verdict is banded
        and the ambiguous band returns None — the honest "cannot say", not a
        coin flip dressed as a measurement.

        Image mode is a flat False: this class created the Sandbox CR itself.
        """
        if self.config.provision == "image":
            return False
        created = (self._probe_pod() or {}).get("created_at")
        if created is None:
            return None
        age = t0_wall - created
        if age >= 2.0:
            return True
        if age <= 0.0:
            return False
        return None

    def _probe_pod(self) -> Optional[dict]:
        """One ``kubectl get pod`` for node, creation time and RuntimeClass.

        Memoized, and one call for all three because :meth:`_pod_node` reads its
        answer from here: that method's first caller is the ``net`` probe at the
        close of the ``admit`` span — i.e. on a measured path — and a second
        ~40 ms round trip for a field this call already returned would land
        inside a stored number. This call runs after the provision span has
        closed, so nothing it costs is attributed to provisioning either.

        One read at a time: when a pool claim returns, ``l3_cgroup``'s pod thread
        (:meth:`set_pod_hook`) and the task's thread both ask, and the second waits
        for the first's answer rather than sending the API server a second read.
        """
        if self._pod_facts is not None:
            return self._pod_facts
        with self._pod_facts_lock:
            if self._pod_facts is not None:
                return self._pod_facts
            if self._sandbox_id is None:
                return None
            facts: dict = {"node": "", "created_at": None, "runtime_class": None}
            api = _core_v1()
            if api is not None:
                try:
                    pod = api.read_namespaced_pod(
                        self._sandbox_id, self.config.namespace)
                    facts["node"] = (pod.spec.node_name or "").strip()
                    # The client returns an aware datetime, so no RFC3339 parsing is
                    # needed here — _parse_rfc3339 stays for callers that still hold a
                    # raw string.
                    created = pod.metadata.creation_timestamp
                    facts["created_at"] = created.timestamp() if created else None
                    facts["runtime_class"] = (pod.spec.runtime_class_name or "").strip() or None
                except Exception:  # noqa: BLE001 — RBAC, 404, transport
                    logger.debug(
                        "pod probe for %s raised", self._sandbox_id, exc_info=True)
            self._pod_facts = facts
            return facts

    # ------------------------------------------------------------------ start

    async def start(self) -> None:
        """Provision a sandbox pod, then stage this environment's plan.

        Staging happens here, not on first exec, so a task that cannot be
        staged fails before any measurement is attributed to it.

        The provisioning clock is stamped in a ``finally``, and the
        :class:`ProvisionFacts` record is built on both paths. Both are
        deliberate: the assignment used to sit *after* the ``with`` block, so any
        exception skipped it and left ``_claim_latency_ms`` at its ``__init__``
        zero — and a timed-out provision reporting 0 ms reads as a free one,
        which is the opposite of what a 300-second deadline should tell a reader.

        The window is closed here rather than measured around ``start()`` by the
        collector, because ``stage()`` runs below: a caller-timed window would
        silently redefine provisioning to include staging (1.36 s on SWE-bench).
        """
        # Both checks precede any timing or SDK import, so a misconfigured run
        # fails on the config rather than on a missing optional dependency —
        # and neither failure is recorded as a provisioning attempt.
        #
        # The benchmark path resolves the router in its factory, before admit
        # opens (see resolve_router_url). A caller that built its own config gets
        # it here, as its own sub-span: the lookup builds the Kubernetes client
        # and imports the SDK on the way, ~0.24 s that otherwise lands in admit's
        # unattributed gap.
        if self.config.router_url in ("", "auto"):
            with span_step(self._span_sink, "router_discovery"):
                self.config.router_url = resolve_router_url(self.config.router_url)
        with span_step(self._span_sink, "sdk_import"):
            # Its own sub-span, not unattributed admit time. The first import of
            # the SDK in a process costs ~0.3 s; it used to fall inside the
            # provision timer, then moved out of it (so a missing SDK is not
            # recorded as a provisioning attempt) and landed in admit's
            # unattributed gap — which made provisioning read ~10x faster than
            # the same pods measured before. Old admit/provision ≈ new
            # admit/sdk_import + admit/provision.
            try:
                import k8s_agent_sandbox  # noqa: F401
            except ModuleNotFoundError as e:
                # Named here rather than at the four deep import sites, so the
                # missing-SDK case reads as a setup step instead of a stack trace.
                raise RuntimeError(
                    "the sandbox backend needs the Agent Sandbox SDK, which is an "
                    "optional dependency: pip install -e '.[sandbox]'"
                ) from e
        if self.config.provision == "image" and self.config.propagate_proxy:
            _proxy_env()  # raises before any pod exists if a proxy carries credentials

        # Prefetch: a prefetched environment was already provisioned by a lookahead
        # thread while the previous task was still running. Return without
        # re-provisioning — and, critically, **without resetting
        # ``_provision_stages``**, so the ``image_ready`` / ``runtime_ready`` rows
        # the prefetch produced are still recorded. The work happened; it just
        # happened off the critical path, and a stage list wiped here would make
        # it vanish from the metric instead.
        if self._started:
            self._prestarted = True
            logger.info(
                "SandboxPodEnvironment: %s was pre-provisioned (prefetch); skipping "
                "start() and keeping its %d provision stage(s)",
                self._sandbox_id, len(self._provision_stages),
            )
            return

        # Per-attempt, not per-object: this environment can be started again
        # after a stop(), and stages carried over from the previous pod would be
        # read as sub-steps of this one.
        self._provision_stages = []
        self._boundary = None
        self._runtime_attempts = 0
        self._runtime_resolution_us = None
        self._container_affinity: Dict[str, Any] = {}
        t0 = time.monotonic()
        t0_wall = time.time()
        error: Optional[BaseException] = None
        try:
            with span_step(self._span_sink, "provision"):
                if self.config.provision == "image":
                    # _start_image marks its own boundaries and stages.
                    await asyncio.to_thread(self._start_image)
                    # The pod is running on its node: what needs it starts now, while the
                    # runtime boots.
                    self._pod_up()
                    with self._timed_stage("runtime_ready"):
                        await self._await_runtime()
                else:
                    # One opaque SDK call, so one boundary and no stages: a stage
                    # row restating the parent's duration is not an observation,
                    # and a consumer summing stages would count it twice.
                    self._boundary = "claim"
                    await asyncio.to_thread(self._start_pool)
                    self._pod_up()
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._claim_latency_ms = (time.monotonic() - t0) * 1000
            self._record_provision(t0_wall, error)

        logger.info(
            "SandboxPodEnvironment: %s %s ready (%.0fms)",
            self.config.provision,
            self._sandbox_id,
            self._claim_latency_ms,
        )

        if self._plan:
            await self.stage(self._plan)
        self._started = True

    def _sdk_connect(self, sandbox_id: str) -> Any:
        """Build an SDK Sandbox handle that can talk through the router."""
        from k8s_agent_sandbox.models import SandboxDirectConnectionConfig
        from k8s_agent_sandbox.sandbox import Sandbox

        return self._through_router(Sandbox(
            claim_name="",
            sandbox_id=sandbox_id,
            namespace=self.config.namespace,
            connection_config=SandboxDirectConnectionConfig(
                api_url=self.config.router_url,
                server_port=self.config.pod_port,
            ),
        ))

    def _through_router(self, sandbox: Any) -> Any:
        """Set up an SDK Sandbox handle's session for the router; for both provision modes.

        The SDK never sends ``Authorization``, and its filesystem/command
        helpers take no header argument. They do all share the ``requests``
        session on the connector, so installing the bearer token there once
        makes ``sandbox.files.write`` work unmodified.

        The router is in-cluster: as for exec (exec_client.py), a proxy picked up
        from the environment must not reroute the SDK's file transfers. With it,
        the verifier's tests/ upload left the cluster and came back 403, so every
        image-mode task run was stored unscored.
        """
        session = sandbox.connector.session
        if self.config.router_token:
            session.headers["Authorization"] = f"Bearer {self.config.router_token}"
        session.trust_env = False
        return sandbox

    def _run_labels(self) -> Dict[str, str]:
        """The labels run-streams' cleanup selects on, for a Sandbox or a claim."""
        labels = {"app.kubernetes.io/managed-by": "agentsysperf"}
        if self.config.run_id:
            labels[RUN_ID_LABEL] = _dns_label(self.config.run_id, limit=63)
        if self.config.run_group:
            labels[RUN_GROUP_LABEL] = _dns_label(self.config.run_group, limit=63)
        return labels

    def _start_pool(self) -> None:
        """Claim a warm-pool pod (fast path, generic image)."""
        from k8s_agent_sandbox import SandboxClient
        from k8s_agent_sandbox.models import SandboxDirectConnectionConfig

        sdk_client = SandboxClient(
            connection_config=SandboxDirectConnectionConfig(
                api_url=self.config.router_url,
            )
        )
        self._sandbox = self._through_router(sdk_client.create_sandbox(
            warmpool=self.config.warmpool,
            namespace=self.config.namespace,
            sandbox_ready_timeout=self.config.sandbox_ready_timeout,
            # On the claim, which is what a pool run can leak (the Sandbox belongs
            # to the warm pool). Unlabelled, run-streams' cleanup barrier could
            # not find a leaked claim and reported zero regardless.
            labels=self._run_labels(),
        ))
        self._sandbox_id = self._sandbox.sandbox_id

    def _start_image(self) -> None:
        """Create a Sandbox CR running the task image with the runtime injected.

        A ``Sandbox`` takes a full podTemplate, so this needs no per-task
        SandboxTemplate or warm pool — which matters at 89 Terminal-Bench task
        images.
        """
        from k8s_agent_sandbox.constants import (
            SANDBOX_API_GROUP,
            SANDBOX_API_VERSION,
            SANDBOX_PLURAL_NAME,
        )
        from k8s_agent_sandbox.k8s_helper import K8sHelper

        helper = K8sHelper()
        # Names must be DNS-1123 labels (63 chars). The hint is for humans
        # reading `kubectl get sandboxes`; the suffix is what makes it unique.
        parts = [self.config.name_prefix]
        if self.config.name_hint:
            parts.append(_dns_label(self.config.name_hint, limit=40))
        parts.append(uuid.uuid4().hex[:8])
        name = "-".join(parts)

        # Stamp the run identity as labels so cleanup can select on it at the
        # apiserver instead of listing the namespace and filtering in Python. The
        # name cannot carry this — it is a 63-char DNS-1123 label already spending
        # its budget on the task hint and a uniqueness suffix.
        labels = self._run_labels()

        body = {
            "apiVersion": f"{SANDBOX_API_GROUP}/{SANDBOX_API_VERSION}",
            "kind": "Sandbox",
            "metadata": {
                "name": name,
                "namespace": self.config.namespace,
                "labels": labels,
            },
            "spec": {
                "service": True,
                "podTemplate": self._image_pod_template(),
            },
        }
        owners = _owner_references(self.config.namespace)
        if owners:
            body["metadata"]["ownerReferences"] = owners
        with self._timed_stage("cr_create"):
            helper.custom_objects_api.create_namespaced_custom_object(
                group=SANDBOX_API_GROUP,
                version=SANDBOX_API_VERSION,
                namespace=self.config.namespace,
                plural=SANDBOX_PLURAL_NAME,
                body=body,
            )
            self._owned_sandbox = name
            self._sandbox_id = name

        try:
            with self._timed_stage("image_ready"):
                self._wait_image_ready(helper, name)
        except Exception:
            # Ask which node it failed on *before* deleting the CR: after the
            # delete there is no pod left to ask, and "the image never pulled"
            # is only actionable with a node attached to it.
            self._probe_pod()
            # A pod that never came up is unusable, and leaving the CR behind
            # would hold its node resources for the rest of the run.
            self._delete_owned_sandbox()
            raise
        with self._timed_stage("sdk_connect"):
            self._sandbox = self._sdk_connect(name)

    #: How long one SDK wait runs before the pod itself is looked at. The bound on how
    #: late a kubelet rejection is noticed; small against the 300 s it replaces.
    _IMAGE_READY_STEP_S = 10

    def _wait_image_ready(self, helper: Any, name: str) -> None:
        """The SDK's Sandbox-Ready wait, in steps, with the pod checked between them.

        The SDK watch sees only the Sandbox CR. A pod the kubelet rejected never
        changes that CR, so the watch would run to its deadline. Each step re-enters
        the same wait (it is stateless) for at most ``_IMAGE_READY_STEP_S``; on expiry
        the pod is read, and ``Failed`` ends the wait with the kubelet's reason.
        """
        deadline = time.monotonic() + self.config.image_ready_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Sandbox {name} did not become ready within "
                    f"{self.config.image_ready_timeout} seconds.")
            step = max(1, int(min(self._IMAGE_READY_STEP_S, remaining)))
            t_step = time.monotonic()
            try:
                helper.wait_for_sandbox_ready(name, self.config.namespace, step)
                return
            except TimeoutError:
                rejected = self._pod_rejection(name)
                if rejected:
                    raise SandboxPodRejected(rejected) from None
                # The SDK's wait consumes its step before raising; a wait that returns
                # early must not turn this into a hot loop against the API server.
                time.sleep(max(0.0, step - (time.monotonic() - t_step)))

    def _pod_rejection(self, name: str, timeout: Optional[float] = None) -> Optional[str]:
        """``"<reason>: <message>"`` if the task pod is ``Failed`` or its container has
        exited, else None.

        A kubelet rejection carries its reason on the pod. A container that exited
        carries it on its own status: the exit code and, with the template's
        ``FallbackToLogsOnError``, the end of its log (pip's error, a traceback).
        Unreadable (no API, RBAC, 404 while the controller is still creating it, a read
        past *timeout*) is None too: the wait then simply continues to its deadline, as
        before.
        """
        try:
            api = _core_v1()
            if api is None:
                return None
            status = api.read_namespaced_pod(name, self.config.namespace, **(
                {} if timeout is None else {"_request_timeout": timeout})).status
        except Exception:  # noqa: BLE001 — no client, RBAC, 404, transport
            return None
        exited = next((c.state.terminated for c in getattr(status, "container_statuses", None) or ()
                       if c.state is not None and c.state.terminated is not None), None)
        if (status.phase or "") != "Failed" and exited is None:
            return None
        why = [status.reason or status.phase or "Failed", (status.message or "").strip()]
        if exited is not None:
            why += [f"the container exited with code {exited.exit_code} ({exited.reason})",
                    (exited.message or "").strip()[-600:]]
        return ": ".join(part for part in why if part)

    async def _await_runtime(self) -> None:
        """Block until the pod's runtime answers an exec, or raise.

        ``wait_for_sandbox_ready`` returns when the *pod* is Running, which in
        image mode is several seconds before anything is listening: the container
        first pip-installs the three server dependencies and then starts uvicorn,
        and the pod template carries no readinessProbe to represent that. The
        first exec therefore arrived at a port with no listener, the router
        answered 502, and staging aborted a pod that was seconds from working
        (measured on ``swebench/sweb.eval…astropy-7606``: pod Running at 23 s,
        server up later).

        Polling here rather than sleeping a fixed amount keeps the wait honest —
        and it lands inside the ``provision`` span, which is where the cost
        belongs.

        Held (the default, :func:`_runtime_probe_mode`): the pod bound its port before
        the install, so a probe that connects is answered when the runtime starts
        serving, and this loop runs once. Probes follow the poll's schedule counted from
        each probe's start, so a probe refused before the bind waits as a poll would, a
        hold cut unanswered after the schedule's interval (at most 5 s) is sent again at
        once, and none starts sooner than a poll would. No hold runs past the deadline,
        so a pod that never answers fails no later than it did.

        Either way a container that has exited (a failed install, a runtime that
        crashed) ends the wait when the pod says so, with
        :class:`SandboxRuntimeExited`. The pod is read only after a failed probe, at
        most once per ``_RUNTIME_LOOK_S`` from the wait's start, and waited for only in
        the sleep that follows, so it never moves a probe or the deadline (after a cut
        hold, sent again at once, it runs during the next hold).
        """
        deadline = time.monotonic() + self.config.runtime_ready_timeout
        delay = _RUNTIME_POLL_FIRST_S
        # The backoff quantises runtime_ready to the poll times (~4.1, 6.6, 11.5 s):
        # a pod ready just after the 6.6 s poll is recorded at 11.5 s, so a
        # sub-second boot difference read as a 6 s one (live vs replay, 2026-10-01).
        # AGENTSYSPERF_RUNTIME_POLL_S polls at a fixed interval for the first 20 s
        # instead. Opt-in: at N=192 a fixed 0.25 s poll is ~770 execs/s on the router.
        fine = float(os.environ.get("AGENTSYSPERF_RUNTIME_POLL_S") or 0) or None
        held = self._runtime_probe == "held"
        hold_max = _held_probe_max_s() if held else 0.0
        started = time.monotonic()
        looked = started
        look: Optional[asyncio.Future] = None  # the pod read in flight, if any
        attempts = 0
        last = ""
        prev_poll = None
        while time.monotonic() < deadline:
            attempts += 1
            # Published either way: how many polls a *successful* wait took is
            # what says whether the timeout is generous or nearly binding.
            self._runtime_attempts = attempts
            poll_t = time.monotonic()
            if held:
                res = await self._held_probe(min(hold_max, deadline - poll_t))
            else:
                res = await self.exec(_RUNTIME_PROBE, timeout_sec=30.0, cwd="/", polled=False)
            if res.return_code == 0:
                self._container_affinity = _parse_affinity(res.stdout)
                # The runtime came up between the previous poll's start and this
                # one's answer: that interval is the stage's resolution. A held
                # probe's wait is not; it reads how late it ran instead, the in-pod
                # time from the serve stamp to the probe, and falls back to the
                # interval only when the stamp could not be read.
                lag = _held_lag_us(res.stdout) if held else None
                self._runtime_resolution_us = lag if lag is not None else int(
                    (time.monotonic() - (prev_poll if prev_poll is not None else started))
                    * 1_000_000)
                logger.info(
                    "SandboxPodEnvironment: runtime in %s answered after %d attempt(s)",
                    self._sandbox_id, attempts,
                )
                return
            last = (res.stderr or res.stdout or "")[:300]
            prev_poll = poll_t
            # A refused or cut probe looks the same whether the install is still running
            # or the container has exited; only the pod can tell them apart. stop() has
            # cleared the id when the failure is its own, and the next exec says so.
            failed_t = time.monotonic()
            fine_now = bool(fine) and failed_t - started < 20.0
            # The read is waited for only until the next probe is due, or the deadline,
            # so it moves neither: after a hold cut unanswered, which is sent again at
            # once, it runs during the next one. One still out then (an API server under
            # load; the client may retry it) is the only one until it answers, and what
            # it says is used then.
            next_t = (failed_t + fine) if fine_now else (poll_t if held else failed_t) + delay
            exited = None
            if look is not None and look.done():
                exited, look = look.result(), None
            if not exited and look is None and self._sandbox_id is not None \
                    and failed_t - looked >= _RUNTIME_LOOK_S and failed_t < deadline:
                looked = failed_t
                look = asyncio.ensure_future(asyncio.to_thread(
                    self._pod_rejection, self._sandbox_id, _RUNTIME_LOOK_S))
            if not exited and look is not None:
                await asyncio.wait({look}, timeout=max(
                    0.0, min(next_t, deadline) - time.monotonic()))
                if look.done():
                    exited, look = look.result(), None
            if exited and self._sandbox_id is not None:
                raise SandboxRuntimeExited(
                    f"sandbox {self._sandbox_id}'s container exited before its runtime "
                    f"answered ({attempts} attempts, {failed_t - started:.0f}s): "
                    f"{exited}. In image mode the task image serves the injected "
                    "runtime with its own python3, after pip-installing the server's "
                    "dependencies from PyPI.")
            # Held keeps the poll's schedule after a refused probe (the port is not
            # bound yet): the next probe, 0.5 s later, is held, and no install is
            # that short, so the sleep gives back no lag. But no hold or sleep runs
            # past the deadline: a boot that dies after a hold fails at the budget,
            # where the poll's last sleep can overrun it by up to 5 s.
            if held and time.monotonic() >= deadline:
                break
            if fine_now:
                await asyncio.sleep(max(0.0, next_t - time.monotonic()))
                continue
            if held:
                # Held counts the schedule from the probe's start, not its end: a hold
                # cut unanswered (the cap, a router or proxy timeout) has already waited
                # out the sleep, so it is sent again at once while the install runs,
                # and no probe starts sooner than the poll's would.
                await asyncio.sleep(max(0.0, min(next_t, deadline) - time.monotonic()))
            else:
                await asyncio.sleep(max(0.0, next_t - time.monotonic()))
            delay = min(delay * _RUNTIME_POLL_FACTOR, _RUNTIME_POLL_MAX_S)
        raise _RuntimeNeverAnswered(
            f"sandbox {self._sandbox_id} reported ready but its runtime never "
            f"answered within {self.config.runtime_ready_timeout}s "
            f"({attempts} attempts, last: {last}). In image mode the task image "
            "serves the injected runtime with its own python3 — check that the "
            f"image has one on PATH and can reach PyPI to install the server's "
            "dependencies."
        )

    async def _held_probe(self, hold_s: float) -> EnvironmentResult:
        """One held readiness probe, given up after *hold_s* (rc 124).

        :meth:`stop` from another thread (a cancelled task's teardown) ends the wait,
        as it would end a poll's: the probe comes back failed and the next exec finds
        no pod. Left alone, it would wait for the deleted pod's process to die.
        """
        # One blocking request, whatever the hold: a polled exec needs a serving runtime
        # to start its command, which is what this waits for.
        probe = asyncio.ensure_future(
            self.exec(_RUNTIME_PROBE_HELD, timeout_sec=hold_s, cwd="/", polled=False))
        self._held_wait = (asyncio.get_running_loop(), probe)
        try:
            return await asyncio.wait_for(probe, hold_s)
        except TimeoutError:
            return EnvironmentResult(
                stderr=f"the held probe was not answered in {hold_s:.1f}s", return_code=124)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return EnvironmentResult(stderr="stopped while the probe was held", return_code=1)
        finally:
            self._held_wait = None

    def _image_pod_template(self) -> dict:
        """Pod spec: task image serving the upstream runtime from an emptyDir.

        Injection notes, both learned the hard way on this cluster:

        * Copying the runtime image's whole ``/usr/local`` (interpreter
          included) fails at exec time — the runtime image is GLIBC 2.38 and
          the task images are bookworm/2.36, so its ``python3.11`` will not
          start there. Only ``main.py`` is portable, so the task image's own
          interpreter serves it and the three server dependencies are
          installed at pod start, before any measured window.
        * The runtime hardcodes ``/app`` for uploads, so ``/app`` must exist
          even in an image that has no such directory.
        * The server's own dependencies must be reachable **without**
          ``PYTHONPATH``. Exporting it put ``pydeps`` in the environment of every
          command the pod later ran, so the *task's* interpreter imported the
          server's packages: the SWE-bench astropy image (python 3.6 in its
          ``testbed`` env) loaded our python 3.11 ``anyio``, pytest refused to
          start, and the oracle scored a correct solution 0. Injecting the path
          in-process keeps it inside the server. Not a venv, because
          ``python3 -m venv`` needs ``ensurepip`` and the Debian/Ubuntu base
          images most Terminal-Bench tasks use do not ship it.
        """
        resources: dict[str, dict[str, str]] = {
            "requests": {"cpu": "250m", "memory": "256Mi"},
        }
        limits: dict[str, str] = {}
        if self.config.cpus:
            limits["cpu"] = str(self.config.cpus)
        if self.config.memory_mb:
            limits["memory"] = f"{self.config.memory_mb}Mi"
        if limits:
            resources["limits"] = limits

        # sys.path is set inside the server process rather than through
        # PYTHONPATH (see the docstring) and covers what --app-dir used to: the
        # server's module path stays separate from the container's cwd, so the
        # task image's WORKDIR survives and exec'd commands start where the task
        # expects.
        launch = (
            "import sys; sys.path[:0] = ["
            f"'{_RUNTIME_MOUNT}/pydeps', '{_RUNTIME_MOUNT}/app']; "
            "import uvicorn, main; "
            "uvicorn.run(main.app, host='0.0.0.0', "
            f"port={self.config.pod_port}, log_level='warning')"
        )
        # AGENTSYSPERF_RUNTIME_BOOT_TRACE=1 stamps the bootstrap's own steps into the
        # pod log (pip is --quiet and uvicorn logs warnings only, so the log is
        # otherwise empty). Read with `kubectl logs --timestamps`; the driver can
        # only see when the runtime first answered, not where the time went.
        trace = os.environ.get("AGENTSYSPERF_RUNTIME_BOOT_TRACE", "").strip().lower() in (
            "1", "true", "yes")
        stamp = (lambda tag: f'echo "asp-boot {tag} $(date +%s.%N)"\n') if trace else (
            lambda tag: "")
        deps = " ".join(shlex.quote(d) for d in _runtime_deps())
        serve = (
            "set -e\n"
            + stamp("start")
            + "mkdir -p /app\n"
            f"python3 -m pip install --quiet --no-warn-script-location "
            f"--target {_RUNTIME_MOUNT}/pydeps {deps}\n"
            + stamp("pip_done")
            + f'exec python3 -c "{launch}"\n'
        )
        self._runtime_probe = _runtime_probe_mode()
        if self._runtime_probe == "held":
            # The runtime port is bound BEFORE the install, by the process that later
            # serves it (uvicorn takes the socket over and listens with its own
            # backlog), so a readiness probe sent during the install waits in the
            # kernel's accept queue and is answered the moment uvicorn serves. The
            # requirements are arguments, quoted as above: their markers hold double
            # quotes. A failed install exits with pip's status, as above (128 plus the
            # signal for a killed pip, as sh reports it), and the socket closes with
            # the process, so a waiting probe fails at once. The socket names
            # IPPROTO_TCP, as the one uvicorn makes for itself does: asyncio sets
            # TCP_NODELAY only on connections accepted from such a socket, and with
            # socket.socket()'s protocol 0 a response's second write waited for the
            # client's delayed ACK (about 40 ms on a small /execute answer).
            say = (lambda tag: f"print('asp-boot {tag}', repr(time.time()), flush=True)\n"
                   ) if trace else (lambda tag: "")
            boot = (
                "import socket, subprocess, sys, time\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)\n"
                "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                f"s.bind(('0.0.0.0', {self.config.pod_port}))\n"
                "s.listen(128)\n"
                + say("listen")
                + "rc = subprocess.call([sys.executable, '-m', 'pip', 'install', '--quiet', "
                f"'--no-warn-script-location', '--target', '{_RUNTIME_MOUNT}/pydeps'] "
                "+ sys.argv[1:])\n"
                "if rc:\n"
                "    sys.exit(rc if rc > 0 else 128 - rc)\n"
                + say("pip_done")
                + f"sys.path[:0] = ['{_RUNTIME_MOUNT}/pydeps', '{_RUNTIME_MOUNT}/app']\n"
                "import uvicorn, main\n"
                + say("serve")
                # The stamp _RUNTIME_PROBE_HELD reads; a pod that cannot write it
                # still serves, and its row falls back to the interval.
                + "try:\n"
                f"    open('{_RUNTIME_MOUNT}/serve-uptime', 'w')"
                ".write(open('/proc/uptime').read().split()[0])\n"
                "except OSError:\n"
                "    pass\n"
                "uvicorn.Server(uvicorn.Config(main.app, log_level='warning'))"
                ".run(sockets=[s])\n"
            )
            serve = ("set -e\n" + stamp("start") + "mkdir -p /app\n"
                     + f'exec python3 -c "{boot}" {deps}\n')

        spec: dict[str, Any] = {
            "restartPolicy": "Never",
            # The runtime and the task's commands never call the Kubernetes API, so the pod
            # gets no ServiceAccount token: an agent's code inside it has nothing to use.
            "automountServiceAccountToken": False,
            # No Service addresses in the task's environment: it can reach none of them.
            "enableServiceLinks": False,
            # The container runtime's default seccomp profile, as Docker applies to these
            # images: among other things it denies perf_event_open without CAP_PERFMON,
            # which the task does not have, while sandbox nodes keep perf_event_paranoid
            # low for the observer's counters.
            "securityContext": {"seccompProfile": {"type": "RuntimeDefault"}},
            "volumes": [{"name": "asp-runtime", "emptyDir": {}}],
            "initContainers": [
                {
                    "name": "runtime-inject",
                    "image": self.config.runtime_image,
                    "imagePullPolicy": "IfNotPresent",
                    "command": [
                        "sh", "-c",
                        "mkdir -p /inject/app && cp -a /app/main.py /inject/app/",
                    ],
                    "volumeMounts": [
                        {"name": "asp-runtime", "mountPath": "/inject"}
                    ],
                    "securityContext": {"allowPrivilegeEscalation": False},
                }
            ],
            "containers": [
                {
                    "name": "runtime",
                    "image": self.config.image,
                    "imagePullPolicy": "IfNotPresent",
                    "command": ["sh", "-c", serve],
                    "ports": [
                        {
                            "containerPort": self.config.pod_port,
                            "name": "api",
                            "protocol": "TCP",
                        }
                    ],
                    "volumeMounts": [
                        {"name": "asp-runtime", "mountPath": _RUNTIME_MOUNT}
                    ],
                    "resources": resources,
                    # The task runs as its image's user (root, for TB2's images), and
                    # needs nothing setuid to do its work: no gaining privileges.
                    "securityContext": {"allowPrivilegeEscalation": False},
                    # A boot that fails leaves the end of its log (pip's error, the
                    # runtime's traceback) in the pod's status, where the runtime wait
                    # reads it (_pod_rejection) before the pod is deleted.
                    "terminationMessagePolicy": "FallbackToLogsOnError",
                }
            ],
        }
        # Proxy only, only when opted in, and only when the driver has one: the `serve` script above
        # pip-installs from PyPI, and a scored task's verifier reaches the network
        # again. Unlike PYTHONPATH (see the docstring) this is deliberately
        # visible to the task's own commands, because `apt-get` and `uv` inside
        # tests/test.sh need it too.
        proxy = _proxy_env() if self.config.propagate_proxy else []
        env = proxy + _thread_env(self.config.cpus)
        if env:
            spec["containers"][0]["env"] = env
        if self.config.node:
            spec["nodeName"] = self.config.node
        if self.config.nameservers:
            spec["dnsPolicy"] = "None"
            spec["dnsConfig"] = {"nameservers": list(self.config.nameservers)}
        return {"metadata": {"labels": dict(TASK_POD_LABELS)}, "spec": spec}

    # ---------------------------------------------------------------- staging

    async def stage(self, plan: StagingPlan) -> None:
        """Make *plan* true in this pod, or raise with the reason.

        Order matters: the capability probe runs first, so an image that cannot
        host the task fails before any bytes move and before setup produces a
        confusing secondary error. Then files, then directories, then setup.
        """
        if self._sandbox_id is None:
            raise RuntimeError("SandboxPodEnvironment not started")
        if not plan:
            return
        with span_step(self._span_sink, "stage"):
            await self._stage(plan)

    async def _stage(self, plan: StagingPlan) -> None:
        """The staging work itself; :meth:`stage` owns the span around it."""
        t0 = time.monotonic()
        self._workdir = plan.workdir or self._workdir

        if plan.requires:
            missing = await self._missing_binaries(plan.requires)
            if missing:
                raise RuntimeError(
                    f"sandbox image {(self.config.image or self.config.warmpool)!r} "
                    f"is missing required tooling: {', '.join(missing)}. "
                    "Staging files cannot supply a system binary; run this "
                    "benchmark with provision='image' against an image that "
                    "has them."
                )

        if plan.uploads or plan.writes:
            payload = build_tar(plan.uploads, plan.writes)
            await asyncio.to_thread(
                self._sandbox.files.write, _STAGE_ARCHIVE, payload
            )
            archive = f"/app/{_STAGE_ARCHIVE}"
            res = await self.exec(f"tar xzf {archive} -C / && rm -f {archive}", cwd="/")
            if res.return_code != 0:
                raise RuntimeError(
                    f"staging extract failed in {self._sandbox_id} "
                    f"(rc={res.return_code}): {(res.stderr or res.stdout)[:400]}\n"
                    "In pool mode this is expected for absolute destinations: "
                    "the generic runtime image runs as uid 1000 and / is not "
                    "writable. Use provision='image' with the task's own image."
                )
            logger.info(
                "staged %d byte archive into %s", len(payload), self._sandbox_id
            )

        if plan.mkdirs:
            dirs = " ".join(plan.mkdirs)
            res = await self.exec(f"mkdir -p {dirs}", cwd="/")
            if res.return_code != 0:
                raise RuntimeError(
                    f"staging mkdir failed ({dirs}): "
                    f"{(res.stderr or res.stdout)[:300]}"
                )

        for cmd in plan.commands:
            res = await self.exec(cmd, timeout_sec=600.0, polled=True)
            if res.return_code != 0:
                raise RuntimeError(
                    f"staging setup command failed: {cmd!r} exited "
                    f"{res.return_code}\n{(res.stderr or res.stdout)[:500]}"
                )

        # Accumulated, not assigned: staging happens at least twice per task now
        # (the environment before the agent, the oracle at verify time), and the
        # second call must not erase the first one's cost.
        elapsed_ms = (time.monotonic() - t0) * 1000
        self._stage_latency_ms += elapsed_ms
        logger.info(
            "SandboxPodEnvironment: staged %s (%.0fms)", plan.describe(), elapsed_ms
        )

    async def _missing_binaries(self, names: tuple[str, ...]) -> list[str]:
        """Return which of *names* are not on PATH in the pod.

        The probe's own exit code is always 0 (``|| echo`` succeeds), so a
        non-zero one means the *exec* failed — a router 502, a dead pod. Reading
        that as an empty stdout would report "nothing missing" for a pod we never
        reached, and the run would fail later somewhere less obvious.
        """
        probe = "; ".join(
            f"command -v {n} >/dev/null 2>&1 || echo {n}" for n in names
        )
        res = await self.exec(probe, timeout_sec=60.0)
        if res.return_code != 0:
            raise RuntimeError(
                f"could not probe tooling in {self._sandbox_id} "
                f"(rc={res.return_code}): {(res.stderr or res.stdout)[:300]}"
            )
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    # ------------------------------------------------------------------- exec

    def _http(self) -> httpx.AsyncClient:
        """The HTTP client belonging to the *current* event loop.

        An ``httpx.AsyncClient`` is bound to the loop that created it: its pooled
        connection holds that loop's transport, so a client handed to a second
        loop raises "Event loop is closed" the moment it reuses that connection.
        Measured on the first SWE-bench control run: ``start()`` talked to the
        pod, and staging the solution script from the next loop died with
        exactly that. So each loop gets its own client, kept while the loop
        lives. Sync callers all come through one long-lived loop per environment
        (``SyncEnvironmentWrapper``), so the agent's commands and the probe reads
        share one client and its connection; ``start()``, the verifier and
        Terminus-2 each run their own loop and build their own.

        A client whose loop has closed is dropped rather than closed: its loop is
        already gone, so there is nothing left to await on. Built by
        ``exec_client.httpx_client``: the process's one SSL context, because httpx
        otherwise loads the CA bundle for every client (37 ms here, for a router
        URL that is plain http), and a keep-alive expiry shorter than the
        router's, so a reused connection is never one the router is closing.
        """
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None:
            self._forget_closed_loops()
            client = self._clients[loop] = exec_client.httpx_client(300.0)
        return client

    async def _session(self) -> Any:
        """The client :meth:`exec` posts with, per ``config.transport``.

        The httpx case is :meth:`_http` verbatim — that method is what two
        existing tests call *synchronously* and compare by identity
        (``test_sandbox_lifecycle.py:101-109``), so its signature stays sync and
        this async wrapper is where the aiohttp branch lives. Both branches share
        ``_clients``, so the one-client-per-loop rule documented on :meth:`_http`
        applies identically to aiohttp — whose ``ClientSession`` is bound to the
        loop that constructed it for the same reason httpx's is.
        """
        if self.config.transport != "aiohttp":
            return self._http()
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None:
            self._forget_closed_loops()
            client = self._clients[loop] = await exec_client.open_session(
                "aiohttp", 300.0)
        return client

    def _forget_closed_loops(self) -> None:
        for loop in list(self._clients):
            if loop.is_closed():
                self._clients.pop(loop, None)

    #: Per-exec wall-clock default. Used whenever a caller supplies none — see
    #: the ``timeout_sec is None`` coalesce in :meth:`exec`.
    DEFAULT_EXEC_TIMEOUT_SEC = 120.0

    async def exec(
        self,
        command: str,
        timeout_sec: Optional[float] = None,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        polled: bool = False,
    ) -> EnvironmentResult:
        """Execute a command in the sandbox pod via the router.

        ``polled=True`` runs a command whose timeout is above
        :func:`_polled_exec_above_s` detached and waits on it in requests that each
        answer before the router's response-header timeout; see :meth:`_exec_polled`.
        The command paths pass it: the verifier's and the agents' (Terminus-2, the
        LiteLLM agent, the oracle), Harbor's setup and hand-rolled oracle, and a
        staging plan's commands. A command at or below the threshold, or with no
        timeout of its own, stays one blocking request; so do the probes and the
        file transfers, which pass no ``polled``.

        ``env`` has to travel *inside* the command: the runtime's ``/execute``
        API accepts a single ``command`` field and nothing else (no env, no cwd,
        no stdin — read from the running image's own ``main.py``), and it
        ``shlex.split``s that with no shell, which is why every command goes as
        ``bash -c``. So the assignments are prepended as ``export``s.

        The consequence is worth stating plainly: while the command runs, the
        values are visible in that pod's process arguments (``/proc/*/cmdline``).
        Harbor's Docker path passes them out of band via ``docker exec -e`` and
        is the better place to run an LLM-judged task with a real API key. Here
        the verifier runs in the agent's pod, where processes the agent started
        may still be running (a task can need them: a server its tests call), and
        they run as root. So anything exported to the verifier is readable by the
        agent's code. That is why a task's env templates resolve only variables
        the operator lists in ``AGENTSYSPERF_TASK_ENV_ALLOW``
        (:mod:`agentsysperf.benchmarks.task_env`), and never the driver's own
        credentials: listing a key shares it with the task's code.
        """
        if self._sandbox_id is None:
            raise RuntimeError("SandboxPodEnvironment not started")

        # The runtime server pins cwd to /app for every command, so a task's
        # WORKDIR has to be re-applied here or the agent starts in the wrong
        # directory and every relative path it uses is wrong.
        target = cwd or self._workdir
        shell_cmd = f"cd {target} && {command}" if target else command
        if env:
            exports = " ".join(
                f"export {key}={_shell_quote(str(value))};"
                for key, value in env.items()
            )
            shell_cmd = f"{exports} {shell_cmd}"

        # None means "no caller preference", NOT zero and not a crash. A default
        # in the signature is not enough: callers that compute a timeout and pass
        # the result EXPLICITLY as None (Harbor's agents do, via the facade, when
        # neither the task nor the caller set one) override the default and then
        # `timeout_sec + 5` below raised `TypeError: NoneType + int`. Harbor
        # reported that as "Sandbox exec error: TypeError ...", which reads as the
        # pod having failed — so a bug on this side was attributed to the cluster.
        # Found by driving Harbor's real Terminus-2 through this path.
        if timeout_sec is None:
            timeout_sec = self.DEFAULT_EXEC_TIMEOUT_SEC
        elif (polled and timeout_sec > _polled_exec_above_s()
              and self._polled_nostart != self._sandbox_id):
            return await self._exec_polled(shell_cmd, timeout_sec)

        # One request builder for both transports (``exec_client`` owns the
        # ``bash -c`` wrap, the header set, the ``timeout_sec + 5`` pad and the
        # 124/1 return-code mapping this method used to spell out inline). It has
        # to be one builder: if choosing a transport also changed the body bytes
        # or the headers, the pod would execute a different string and a density
        # curve would not be comparable with a scored TB2 run.
        result = await exec_client.exec_once(
            await self._session(),
            self.config.transport,
            self.config.router_url,
            self.config.router_token,
            self._sandbox_id,
            self.config.namespace,
            self.config.pod_port,
            _detached(shell_cmd, timeout_sec),
            timeout_sec,
        )
        return EnvironmentResult(
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.return_code,
        )

    async def _exec_raw(self, shell_cmd: str, timeout_sec: float, detached: bool = True,
                        sandbox_id: Optional[str] = None) -> Any:
        """One ``/execute`` round trip of *shell_cmd*, as :meth:`exec` sends it.

        ``detached=False`` sends the text without the :func:`_detached` wrapper, for a
        script that bounds itself and leaves nothing holding the runtime's pipes.
        *sandbox_id* names a pod :meth:`stop` has already let go of but not released.
        """
        return await exec_client.exec_once(
            await self._session(), self.config.transport, self.config.router_url,
            self.config.router_token, sandbox_id or self._sandbox_id, self.config.namespace,
            self.config.pod_port,
            _detached(shell_cmd, timeout_sec) if detached else shell_cmd, timeout_sec,
        )

    async def _exec_polled(self, shell_cmd: str, timeout_sec: float) -> EnvironmentResult:
        """A long command started detached in the pod and waited on there.

        The runtime's ``/execute`` answers only when the command ends, and each hop
        in front of it limits how long a request may wait for that answer: the Go
        sandbox router (``sandbox-router-go``, the Toolkit Manager v2.0.0's) answers
        502 once its ``--response-header-timeout`` (30 s by default) has passed, and
        the Python router 504 after ``PROXY_TIMEOUT_SECONDS`` (180 s on the Agent
        Toolkit's deployment). The runtime keeps running a command the router has
        given up on, on its only event loop. A verifier that needed longer
        (``mteb-retrieve`` installs mteb and torch with ``uvx`` first: past 180 s at
        344 agents) therefore got a 504, and the next request, the download of
        ``/logs/verifier``, queued behind the still-running test and got one too, so
        the run was stored unscored. Behind the Go router any command past 30 s does.

        So the command runs detached, with its output and exit status in files, and
        the request that starts it also waits for it: the pod blocks on EOF of a fifo
        whose only writer is the command's runner, for at most ``_POLL_WAIT_S``, and
        answers with the status and the output as soon as the runner exits. The
        driver does not sleep on this path. A command shorter than the window costs
        one request, as the blocking path does, and a longer one a request per
        window, the last one cut short at the deadline. Without ``mkfifo`` the pod
        waits in a 0.2 s sleep loop, bounded by ``$SECONDS``; without a writable
        ``_POLLED_ROOT`` the command takes the blocking path, and so do that pod's
        later commands. So does one whose first request the runtime could not run at
        all (its text, about 900 bytes longer than the blocking path's, past the
        kernel's 128 KiB limit on one argument): nothing ran, and the blocking path
        gives the caller its own answer.

        This sits inside measured phases (an agent's ``act``, the verifier's
        ``commit``), so the request does no work the blocking path does not: shell
        builtins where they will do, no script file, no ``mkdir``, no ``cat`` of an
        empty output, and no :func:`_detached` wrapper, which the script does not
        need (it is bounded by its own wait and leaves nothing holding the runtime's
        pipes). The runner is a subshell in a process group of its own (``set -m``),
        so neither the end of the request nor a kill of its group reaches it, and it
        starts with SIGINT and SIGQUIT at their defaults, which a plain ``&`` would
        ignore. It runs the command in its foreground with job control off and with
        :func:`_detached`'s command line, word for word, so the caller gets what the
        blocking path returns: the same stdout, the stderr in the same order, the
        exit status (124 when ``timeout`` ended the command), the cwd and the
        exported env (both in *shell_cmd*), stdin at EOF, a stopped command waited
        for until it exits, and, for a command killed by a signal, the shell's notice
        (``Killed``, ``Segmentation fault``, ``Terminated``), which quotes that line.

        The state travels at the end of stderr behind a per-command token, because
        ``exec_client`` reports a router error as rc 1 as well; stdout reaches the
        runtime byte for byte as on the blocking path, so output the runtime cannot
        decode gets its own error, at the same byte position, and that answer is
        final. A router's 4xx is final too, as on the blocking path. Other failures
        (a 5xx, a reset, a timeout: a dead pod or router) are retried, and end as rc 1
        with the router's error, not as a timeout at the deadline, once they have
        lasted ``_POLL_FAIL_S``, counted from the end of the first failure, or
        ``_POLL_START_FAIL_S`` before any request has answered with the command's
        state. Until one has, each request carries the start again, and the start runs
        the command only where its output file does not exist yet (created under
        ``noclobber``, so atomically): a start lost on its way is sent again, and one
        whose answer was lost is not run twice. The request after a failed one waits
        1 s in the pod: the v0.5.0 runtime serves one request at a time and may still
        be running the failed one's wait, which may itself have queued behind another
        window (a 502 at the router's header timeout means it did), so the retry
        queues behind it and still answers within the window of its send. The exit
        status is the command's, 124 if it outlived *timeout_sec*. A command still
        running past the deadline is killed with its runner, by SIGKILL, which a
        stopped process does not hold back as it does SIGTERM.

        A task cancelled from another thread (``cancel_task``: the environment is
        marked, then :meth:`stop` deletes the pod or hands it back) ends in
        :class:`TaskCancelled`, not in an error result, which the verifier would read
        as the test's own and follow with a download from a pod being let go.
        :meth:`stop` cuts the request in flight: it cancels this exec's task while a
        request is in flight (:func:`_cut_window`), and the exec takes that cancel
        back. An image-mode pod is deleted with its Sandbox, the command with it, so
        nothing more is sent. A pool pod outlives the task, so :meth:`stop` leaves its
        release to the polled execs in flight: each kills its command and removes its
        state in one request, and the last releases the claim. A cancelled caller (an
        ``asyncio`` cancel, such as Harbor's verifier timeout) returns at once from an
        image-mode pod, and from a pool pod after the same kill. Either kill can wait
        up to a window: the v0.5.0 runtime serves one request at a time, so it queues
        behind the wait still open in the pod, which ends when the command does (at
        once when ``timeout`` has just ended it) or when the window does. A runtime
        that serves requests concurrently answers it at once. A cut's kill waits no
        longer than that window has left, plus exec_client's 5 s margin, so a pod or
        router that answers nothing still lets the task end inside the driver's
        cancel grace, and the claim is released all the same.

        The state files outlive the result, because a wait whose answer was lost is
        retried and must still find them. They are removed in a request that is
        sent anyway, so no ``rm`` round trip lands in the measured phase: the next
        polled command's start, or :meth:`fetch_dir`'s cleanup, which follows the
        verifier's test. Until then the last polled command's state, its output
        included, is in ``_POLLED_ROOT`` where the agent's next commands and the
        verifier can see it (the blocking path removes its files before it answers).
        Whatever is left at :meth:`stop` goes with the pod in image mode and gets one
        ``rm`` in pool mode, whose pod the next claim inherits.
        """
        # A path prefix: the state is d.o, d.e, d.n, d.rc, d.pid and the fifo d.f.
        d = f"{_POLLED_ROOT}/.asp-polled-{uuid.uuid4().hex[:12]}"
        tok = "__asp_" + d[-12:]
        q = _shell_quote(shell_cmd)
        secs = max(1, math.ceil(timeout_sec))
        w = _POLL_WAIT_S
        # Fd 9 is the fifo's write end, and only the runner may hold it: if the
        # command, or anything it leaves running, did, EOF would never come. The
        # status is written in one line without a rename: a reader of the fifo sees
        # it after the runner has exited, and the sleep loop waits for a whole line.
        # The shell's notice of a command killed by a signal goes to d.n.
        # Each request names the prefix and the token once: the runtime shlex-splits a
        # request's text in Python before it runs it, at a cost that grows with the
        # text, and that cost is on the caller's clock.
        names = f'd={d}; k={tok}; '
        runner = (
            f'set +m; echo $BASHPID >$d.pid; {{ read t0 _ </proc/uptime; }} 2>/dev/null; '
            f'o=$d.o; e=$d.e; t=; command -v timeout >/dev/null 2>&1 && t="timeout -k 5 {secs}"; '
            f'{{ $t bash -c {q} >"$o" 2>"$e" </dev/null; }} 9>&- 2>$d.n; '
            f'rc=$?; {{ read t1 _ </proc/uptime; }} 2>/dev/null; echo "$rc $t0 $t1" >$d.rc'
        )
        # Earlier commands' state goes in this request, after the runner has
        # started, so its removal costs neither a request nor the command's start.
        prev, self._polled_leftovers = self._polled_leftovers, []
        start = (
            f'set -C; if {{ : >$d.o; }} 2>/dev/null; then set +C; '
            f'{{ mkfifo $d.f && exec 9<>$d.f; }} 2>/dev/null; '
            f'set -m; ( {runner} ) >/dev/null 2>&1 </dev/null & set +m; exec 9>&-; '
            f'elif [ ! -e $d.o ]; then echo "$k nostart" >&2; exit 0; fi; set +C; '
            + (f'rm -f {_polled_globs(prev)}; ' if prev else '')
        )

        def wait(win: int) -> str:
            # EOF wakes every reader, so a stale waiter left by a lost request cannot
            # take the wake-up from a fresh one. Under bash (exec_client sends bash -c)
            # read -t returns 1 on EOF and more than 128 when the window ends. No state
            # at all is answered at once. The state is the last line of stderr, and
            # the script exits 0 only once it has printed it.
            return (
                f'r=0; if [ -p $d.f ]; then exec 3<>$d.f 4<$d.f 3>&-; read -t {win} _ <&4; r=$?; '
                f'elif [ -e $d.o ]; then n=$SECONDS; until {{ read l <$d.rc; }} 2>/dev/null || '
                f'[ $((SECONDS-n)) -ge {win} ]; do sleep 0.2 || break; done; fi; '
                f'if {{ read l <$d.rc; }} 2>/dev/null; then {{ read u _ </proc/uptime; }} 2>/dev/null; '
                f'[ -s $d.o ] && cat $d.o; [ -s $d.n ] && cat $d.n >&2; '
                f'[ -s $d.e ] && cat $d.e >&2; echo "$k done $l $u" >&2; '
                f'elif [ ! -e $d.o ]; then echo "$k gone" >&2; '
                f'elif [ $r = 1 ]; then echo "$k died" >&2; else echo "$k running" >&2; fi'
            )
        # The runner stopped first, so it records no status once its command dies;
        # then every process whose stdout is d.o, each with its process group (timeout
        # makes its own; without timeout the command is in the runner's), which finds
        # them whether or not the runner still runs; then the runner's group. SIGKILL
        # ends a stopped process, where SIGTERM would wait for a SIGCONT.
        kill = (f'{{ p=; read p <{d}.pid && {{ kill -STOP -- -$p || kill -STOP $p; }}; '
                f'for f in /proc/[0-9]*/fd/1; do [ "$f" -ef {d}.o ] && {{ c=${{f#/proc/}}; '
                f'c=${{c%/fd/1}}; kill -9 -- -$c || kill -9 $c; }}; done; '
                f'[ -n "$p" ] && {{ kill -9 -- -$p || kill -9 $p; }}; }} 2>/dev/null; ')
        pod = self._sandbox_id

        def released() -> bool:
            # cancel_task marks the environment, then stop() releases the pod: no
            # later answer is wanted, and a deleted pod would only be retried.
            return self._sandbox_id != pod or environment_cancelled(self)

        t0 = time.monotonic()  # when the last request was sent
        deadline = t0 + timeout_sec + _POLL_GRACE_S
        win = w        # the next request's wait in the pod
        started = False  # a request has answered with the command's state
        rc: Optional[int] = None
        stdout = stderr = ""
        fallback = removed = abandoned = False
        failing_since: Optional[float] = None
        task = asyncio.current_task()
        cancels = task.cancelling()  # the caller's own, already there
        live: list = [asyncio.get_running_loop(), task, False, 0]
        # No lock: one dict store, which stop() reads whole under its lock. The lock
        # would order the two no better, and it costs the measured path.
        self._polled_live[d] = live
        try:
            while time.monotonic() < deadline:
                if live[2]:  # stop() came between two requests
                    rc, stderr, abandoned = 1, "polled exec: the task was cancelled", True
                    break
                t0 = time.monotonic()
                win = max(1, min(win, math.ceil(deadline - t0)))  # an overrun is seen at once
                live[3] = 1
                try:
                    res = await self._exec_raw(
                        names + (wait(win) if started else start + wait(win)),
                        w + 30.0, detached=False)
                except asyncio.CancelledError:
                    # stop()'s cut is taken back; any other cancel is the caller's own.
                    if live[3] != 2 or task.uncancel() > cancels:
                        raise
                    rc, stderr, abandoned = 1, "polled exec: the task was cancelled", True
                    break
                finally:
                    live[3] = 0
                body, sep, tail = (res.stderr or "").rpartition(tok + " ")
                state = tail.split("\n", 1)[0].split() if sep and res.return_code == 0 else []
                if not state and _undecodable(res):
                    # The command has ended, and its output is not text: the answer
                    # the blocking path gets.
                    started, prev = True, []
                    rc, stderr = res.return_code, res.stderr
                    break
                if not state and not started and failing_since is None and _not_run(res):
                    # The runtime could not run the first request at all (its text
                    # past the kernel's 128 KiB argument limit, a fork that failed),
                    # so nothing ran: the blocking path, whose shorter text may fit,
                    # gives the answer the caller would have got without this one.
                    fallback = True
                    break
                if not state:
                    # The request failed (router error, reset), not the command.
                    failing_since = failing_since or time.monotonic()
                    abandoned = released()  # the command may still run: kill it as below
                    if (abandoned or _router_refused(res) or time.monotonic() - failing_since
                            > (_POLL_FAIL_S if started else _POLL_START_FAIL_S)):
                        rc, stderr = 1, res.stderr or ""
                        break
                    await asyncio.sleep(1.0)
                    # The failed request's wait may still run in the pod, and it may
                    # have queued there behind another window first (a 502 at the
                    # header timeout means it did): the next one, queued behind it,
                    # waits 1 s, so it answers within the window of its send too.
                    win = 1
                    continue
                failing_since = None
                win = w
                if state[0] == "nostart":
                    # No writable directory: the blocking path, for this pod's later
                    # commands too.
                    self._polled_nostart = pod
                    fallback = True
                    break
                started, prev = True, []  # the start ran, and its rm with it
                if state[0] == "done":
                    try:
                        rc = int(state[1])
                    except (IndexError, ValueError):
                        rc = 1
                    stdout, stderr = res.stdout or "", body
                    try:
                        logger.debug(
                            "polled exec: in_pod_s=%.2f detect_lag_s=%.2f",
                            float(state[3]) - float(state[2]),
                            float(state[4]) - float(state[3]))
                    except (IndexError, ValueError):
                        pass
                    break
                if state[0] in ("died", "gone"):
                    rc = 137 if state[0] == "died" else 1
                    stderr = f"polled exec: runner {state[0]} without an exit status"
                    break
                if released():
                    rc, stderr, abandoned = 1, "polled exec: the task was cancelled", True
                    break
                if time.monotonic() - t0 < 1.0:
                    await asyncio.sleep(1.0)  # a wait that returned at once must not spin
            else:
                if failing_since is not None:
                    rc, stderr = 1, res.stderr or ""
                else:
                    # Outlived its own timeout plus margin: stop it, and report a
                    # timeout with what it printed.
                    res = await self._exec_raw(
                        f'{kill}cat {d}.o 2>/dev/null; cat {d}.e >&2 2>/dev/null; rm -f {d}.*', 60.0)
                    stdout, stderr, rc = res.stdout or "", res.stderr or "", 124
                    removed = res.return_code == 0
        finally:
            with self._polled_lock:
                # Not ours once stop() has cut it: the pod is being let go.
                cut = live[2]
                ours = not cut and self._sandbox_id == pod
                if ours:  # a released pod's state is not ours to remove
                    self._polled_leftovers[:0] = prev
                    if not removed:
                        self._polled_leftovers.append(d)
                left: List[str] = []
                if self._polled_handoff is not None and len(self._polled_live) == 1:
                    left, self._polled_handoff[2] = self._polled_handoff[2], []
            running = abandoned or (rc is None and not fallback)
            try:
                if self.config.provision == "pool" and (cut or (ours and running)):
                    # Cancelled, or the loop raised: the command must not outlive its
                    # caller in a pod the next claim inherits, and a pod stop() let go
                    # of is released only once its commands and their state are gone.
                    # The timeout covers a wait this kill queues behind; an image-mode
                    # pod goes with its Sandbox. A cut's kill waits for what is left of
                    # the window open in the pod, and no longer: one that cannot be
                    # answered by then never will be, and the driver's cancel grace is
                    # running.
                    gone = [d] if ours else [d] + prev + left
                    res = await self._exec_raw(
                        f'{kill if running else ""}rm -f {_polled_globs(gone)}',
                        max(1.0, t0 + w - time.monotonic()) if cut else w + 30.0,
                        sandbox_id=pod)
                    if ours and res.return_code == 0 and d in self._polled_leftovers:
                        self._polled_leftovers.remove(d)
            finally:
                # Registered until here, so that a stop() during that kill waits for it.
                with self._polled_lock:
                    del self._polled_live[d]
                    handoff = None if self._polled_live else self._polled_handoff
                    if handoff is not None:
                        self._polled_handoff = None
                if handoff is not None:
                    try:
                        if handoff[2]:  # stop() came while this kill was on its way
                            await self._exec_raw(
                                f'rm -f {_polled_globs(handoff[2])}', 10.0, sandbox_id=handoff[0])
                    finally:
                        self._terminate(handoff[1], handoff[0])
        if abandoned and environment_cancelled(self):
            raise TaskCancelled(f"{type(self).__name__}: task cancelled")
        if fallback:
            return await self._exec_raw_result(shell_cmd, timeout_sec)
        return EnvironmentResult(stdout=stdout, stderr=stderr, return_code=rc)

    async def _exec_raw_result(self, shell_cmd: str, timeout_sec: float) -> EnvironmentResult:
        r = await self._exec_raw(shell_cmd, timeout_sec)
        return EnvironmentResult(stdout=r.stdout, stderr=r.stderr, return_code=r.return_code)

    async def net_counters(self) -> Optional[NetCounters]:
        """Interface counters from inside the pod. See SupportsNetCounters.

        The pod has its own network namespace, so these are the task's bytes and
        not the node's. Two caveats specific to this backend: in pool mode the
        pod is reused, so its counters do not start at zero for our first
        reading (which is why the consumer diffs two readings and refuses a
        negative delta), and the CNI's own veth is the only interface — traffic
        the router proxies to us on behalf of ``exec`` is counted too, including
        this very read's response.
        """
        if self._sandbox_id is None:
            return None
        try:
            res = await self.exec("cat /proc/net/dev", timeout_sec=15.0)
        except Exception:
            logger.debug("net_counters: exec failed", exc_info=True)
            return None
        if res.return_code != 0:
            return None
        return parse_proc_net_dev(res.stdout, host=self._pod_node())

    async def cgroup_cpu_stats(self) -> Optional[CgroupCpuStats]:
        """This pod's own CPU accounting. See SupportsCgroupCpuStats.

        The only CPU number in this codebase whose scope is one task: ``l1``
        samples the driver process (blocked on the model for most of a task), and
        ``l1_system``/``l3_perf`` sample a whole node.

        One exec, not two, because the read is on the task's clock (just outside
        the span it measures) and this backend's execs cross the sandbox router — a capped serialization
        point (2 replicas at ``limits.cpu: 1000m``). ``CGROUP_CPU_READ_CMD`` is
        shared verbatim with the Docker backend so the two are comparable.

        Two caveats specific to this backend. **Pool pods are reused**, so the
        first reading of a task is not zero and the consumer must diff two
        readings — :meth:`CgroupCpuStats.since` refuses a negative delta, which is
        what catches a pod handed to a different task mid-window. And every
        sandbox here runs under ``cpu.max = 100000 100000`` (exactly one CPU) on a
        cpuset shared by every pod (``97-104,289-296``), so ``usage_usec`` is
        capped at one core's worth per pod and ``nr_throttled`` is the field that
        says whether that cap — rather than the machine — is what bounded the run.
        """
        if self._sandbox_id is None:
            return None
        try:
            res = await self.exec(CGROUP_CPU_READ_CMD, timeout_sec=15.0)
        except Exception:
            logger.debug("cgroup_cpu_stats: exec failed", exc_info=True)
            return None
        # Deliberately no return_code gate — see the harbor backend's note: each
        # cat in the read command swallows its own error, so a non-zero status can
        # still carry a usable cpu.stat and the parser is the authority.
        return parse_cgroup_cpu_stat(res.stdout, host=self._pod_node())

    def _pod_node(self) -> str:
        """The node this pod runs on, resolved once and cached (``""`` if unknown).

        Asked of Kubernetes rather than assumed, for the same reason the sweep
        script asks: in ``pool`` mode nothing here chooses the node — the pool was
        scheduled whenever it scaled, ``--sandbox-node`` is a no-op on that path,
        and an untainted control-plane node is eligible too, so a pod can be
        anywhere. ``config.node`` is
        authoritative only when it was actually set (image mode pins
        ``spec.nodeName``).

        Cached because this is the only lookup on the measured path: the ``net``
        probe's first successful reading lands at the close of the ``admit`` span,
        so an uncached call would add its cost to every phase of every task. One
        ``kubectl get pod -o jsonpath`` measures ~40 ms on this cluster, paid once
        per environment. A failure caches ``""`` too — retrying per reading would
        turn a broken lookup into a per-phase stall.
        """
        if self._pod_node_cache is not None:
            return self._pod_node_cache
        if self.config.provision == "image" and self.config.node:
            # The mode test is load-bearing. ``cli.py`` puts ``node=`` into the
            # config for *both* modes, but only image mode acts on it
            # (``_image_pod_template`` sets ``spec.nodeName``); on the pool path
            # ``--sandbox-node`` is a documented no-op. Without the guard,
            # ``--sandbox-node worker1 --sandbox-provision pool`` stamped
            # "worker1" onto ``net`` records for a pod the scheduler may well
            # have placed on another node — a mislabelling in stored data, which
            # is worse than a missing label because it still reads as a fact.
            self._pod_node_cache = self.config.node
            return self._pod_node_cache
        self._pod_node_cache = (self._probe_pod() or {}).get("node") or ""
        return self._pod_node_cache

    # ------------------------------------------------------------------ fetch

    async def fetch_dir(self, remote_dir: str) -> bytes:
        """Return *remote_dir*'s contents as a gzipped tar. Inverse of :meth:`stage`.

        The download side of the runtime's file API is jailed to ``/app`` exactly
        like the upload side (``get_safe_path`` normalizes the requested path
        relative to ``/app`` and rejects ``..``), so a tree at ``/logs/verifier``
        cannot be named directly. The pod tars it into ``/app`` first, we read
        that one file, then it is removed — the same shape as
        :meth:`stage` reversed, and the same reason: one round trip, and tar
        preserves modes, symlinks and empty directories.

        The temporary archive is removed even when the read fails, because a pod
        in ``pool`` mode is handed to the next claim with whatever we left in
        ``/app``.
        """
        if self._sandbox_id is None:
            raise RuntimeError("SandboxPodEnvironment not started")
        name = f"asp_fetch_{uuid.uuid4().hex[:12]}.tgz"
        archive = f"/app/{name}"
        try:
            res = await self.exec(
                f"tar -czf {archive} -C {_shell_quote(remote_dir)} .",
                cwd="/",
                timeout_sec=300.0,
            )
            if res.return_code != 0:
                raise RuntimeError(
                    f"fetch_dir({remote_dir}) failed in {self._sandbox_id} "
                    f"(rc={res.return_code}): {(res.stderr or res.stdout)[:400]}"
                )
            return await asyncio.to_thread(self._sandbox.files.read, name)
        finally:
            # The verifier's download follows its test, so this request also takes
            # what polled execs left (see _exec_polled) instead of one of its own.
            left, self._polled_leftovers = self._polled_leftovers, []
            res = await self.exec(
                f"rm -f {archive} {_polled_globs(left)}".rstrip(), cwd="/", timeout_sec=60.0)
            if res.return_code != 0:
                self._polled_leftovers[:0] = left

    async def fetch_file(self, remote_path: str) -> bytes:
        """Return one file's bytes from the pod.

        Copied into ``/app`` for the same jail reason as :meth:`fetch_dir`.
        """
        if self._sandbox_id is None:
            raise RuntimeError("SandboxPodEnvironment not started")
        name = f"asp_fetch_{uuid.uuid4().hex[:12]}.bin"
        staged = f"/app/{name}"
        try:
            res = await self.exec(
                f"cp {_shell_quote(remote_path)} {staged}", cwd="/", timeout_sec=120.0
            )
            if res.return_code != 0:
                raise RuntimeError(
                    f"fetch_file({remote_path}) failed in {self._sandbox_id} "
                    f"(rc={res.return_code}): {(res.stderr or res.stdout)[:400]}"
                )
            return await asyncio.to_thread(self._sandbox.files.read, name)
        finally:
            await self.exec(f"rm -f {staged}", cwd="/", timeout_sec=60.0)

    # ------------------------------------------------------- harbor delegation

    def harbor_verifier_target(
        self,
        *,
        task: Any,
        trial_dir: Path,
        session_id: str,
        timeout_sec: Optional[float] = None,
        polled_exec: bool = False,
    ) -> Any:
        """Expose this pod to ``harbor.verifier.Verifier``.

        See :class:`~agentsysperf.benchmarks.harbor_verifier.SupportsHarborVerifier`
        for the seam and
        :class:`~agentsysperf.benchmarks.environments.agent_sandbox.AgentSandboxEnvironment`
        for what Harbor sees. The facade borrows this pod: one pod per task, one
        measured exec path, and its ``start``/``stop`` are no-ops.

        ``trial_dir`` is where the verifier's downloaded artifacts land on the
        host. Harbor requires the agent/verifier/artifacts subdirs to exist
        before anything writes into them.

        ``polled_exec`` lets the facade's commands take the detached path
        (:meth:`_exec_polled`) when their timeout is above
        ``AGENTSYSPERF_EXEC_POLL_ABOVE_S``. The verifier and Terminus-2, which uses
        this seam too, both set it.
        """
        from harbor.models.trial.paths import TrialPaths

        from agentsysperf.benchmarks.environments.agent_sandbox import (
            AgentSandboxEnvironment,
        )
        from agentsysperf.benchmarks.harbor_verifier import HarborVerifierTarget

        if self._sandbox_id is None:
            raise RuntimeError("SandboxPodEnvironment not started")
        trial_paths = TrialPaths(Path(trial_dir))
        trial_paths.mkdir()
        return HarborVerifierTarget(
            environment=AgentSandboxEnvironment.attach(
                self,
                task=task,
                trial_paths=trial_paths,
                session_id=session_id,
                exec_timeout_sec=timeout_sec,
                polled_exec=polled_exec,
            ),
            trial_paths=trial_paths,
        )

    # ------------------------------------------------------------------- stop

    async def stop(self) -> None:
        """Release the pod: delete our Sandbox CR, or return the claim to the pool.

        A polled exec still in flight (a cancelled task's verifier) has its request
        cut. In pool mode it also gets the release: the claim is let go only once its
        command is killed, and that kill can wait out the window still open in the pod
        (see :meth:`_exec_polled`), which ``cancel_task`` must not do.
        """
        with self._polled_lock:
            left, self._polled_leftovers = self._polled_leftovers, []
            cuts = list(self._polled_live.values())
            for live in cuts:
                live[2] = True
            handoff = (bool(cuts) and self.config.provision == "pool"
                       and self._sandbox is not None)
            if handoff:
                self._polled_handoff = [self._sandbox_id, self._sandbox, left]
        for live in cuts:
            try:
                live[0].call_soon_threadsafe(_cut_window, live)
            except RuntimeError:  # its loop has closed, and the request with it
                pass
        if (left and not handoff and self.config.provision == "pool"
                and self._sandbox_id is not None):
            # The next claim gets this pod as we leave it; an image-mode pod is
            # deleted with its Sandbox, so it needs no rm.
            try:
                await self.exec(f"rm -f {_polled_globs(left)}", cwd="/", timeout_sec=10.0)
            except Exception:  # noqa: BLE001 - teardown must not fail on it
                logger.debug("SandboxPodEnvironment: polled-exec cleanup failed", exc_info=True)
        if self._owned_sandbox is not None:
            await asyncio.to_thread(self._delete_owned_sandbox)
        elif self._sandbox is not None and not handoff:
            self._terminate(self._sandbox, self._sandbox_id)

        self._sandbox = None
        self._sandbox_id = None
        # A held probe still waiting is start()'s, on its own loop (a cancelled task is
        # torn down from another thread): end it, so start() finds no pod as soon as it
        # would after a poll. Only after the id is cleared, or its next probe is held.
        held, self._held_wait = self._held_wait, None
        if held is not None:
            try:
                held[0].call_soon_threadsafe(held[1].cancel)
            except RuntimeError:  # its loop has closed: nothing is waiting on it
                pass
        # Without this, the next start() takes the prefetch early return and "uses" the
        # pod just released: no provisioning, no sandbox id, and a task that fails
        # on its first exec.
        self._started = False
        self._prestarted = False
        # Cleared with the pod, not kept: this object can be started again and
        # claim a different pool pod, which in a two-worker cluster can be on a
        # different node. A carried-over node name would mislabel every net record
        # of the next task, and mislabelled is worse than untagged.
        self._pod_node_cache = None
        # Same reasoning, and one more: `created_at` is the evidence behind the
        # next start's warm_start verdict, so a stale one would answer "was this
        # pod already there?" about a pod that has since been handed back.
        self._pod_facts = None

        # Only the owning loop can close a client; from any other loop its
        # transport is unusable and aclose() would raise. The adapter runs this
        # on the loop the sync calls used (run_on_environment_loop), so the client
        # that carried the agent's commands is the one closed here.
        clients, self._clients = self._clients, {}
        client = clients.get(asyncio.get_running_loop())
        if client is not None:
            try:
                # Via exec_client so an aiohttp session is closed too: its
                # closer is ``close``, not ``aclose``, and an unclosed
                # ClientSession leaks the connector. Identical call for httpx.
                await exec_client.close_session(client)
            except Exception:  # noqa: BLE001
                logger.debug("SandboxPodEnvironment: client close failed", exc_info=True)

    @staticmethod
    def _terminate(sandbox: Any, sandbox_id: Optional[str]) -> None:
        """Return a claimed pod: the SDK deletes the claim."""
        try:
            sandbox.terminate()
            logger.info("SandboxPodEnvironment: terminated %s", sandbox_id)
        except Exception as e:
            logger.warning("SandboxPodEnvironment: terminate failed: %s", e)

    def _delete_owned_sandbox(self) -> None:
        """Delete the Sandbox CR created in image mode (idempotent)."""
        name, self._owned_sandbox = self._owned_sandbox, None
        if name is None:
            return
        from kubernetes import client as k8s_client
        from k8s_agent_sandbox.constants import (
            SANDBOX_API_GROUP,
            SANDBOX_API_VERSION,
            SANDBOX_PLURAL_NAME,
        )
        from k8s_agent_sandbox.k8s_helper import K8sHelper

        try:
            K8sHelper().custom_objects_api.delete_namespaced_custom_object(
                group=SANDBOX_API_GROUP,
                version=SANDBOX_API_VERSION,
                namespace=self.config.namespace,
                plural=SANDBOX_PLURAL_NAME,
                name=name,
            )
            logger.info("SandboxPodEnvironment: deleted Sandbox %s", name)
        except k8s_client.ApiException as e:
            if e.status != 404:
                logger.warning("SandboxPodEnvironment: delete %s failed: %s", name, e)

    # ------------------------------------------------------------- properties

    @property
    def claim_latency_ms(self) -> float:
        """Time spent provisioning the pod (ms): claim, or CR create + ready."""
        return self._claim_latency_ms

    @property
    def stage_latency_ms(self) -> float:
        """Total time spent making staging plans true (ms), across all calls."""
        return self._stage_latency_ms

    @property
    def sandbox_id(self) -> Optional[str]:
        """Name of the claimed sandbox pod."""
        return self._sandbox_id

    def pod_identity(self) -> Optional[Dict[str, str]]:
        """``{"pod", "node"}`` of the claimed pod, or None before one exists.

        For the layers that ask the node-local observer about this pod's own counters
        (``l3_cgroup``): the pod name is what the observer resolves to a cgroup, the node is
        which observer to ask. ``_pod_node`` is memoized, so this costs nothing on a
        measured path after its first call: ``l3_cgroup``'s, on its own thread once the pod
        is up (:meth:`set_pod_hook`), or else the ``net`` probe's first reading at the close
        of ``admit``.
        """
        if not self._sandbox_id:
            return None
        return {"pod": self._sandbox_id, "node": self._pod_node()}

    @property
    def workdir(self) -> Optional[str]:
        """Directory prepended to every exec (the task's WORKDIR)."""
        return self._workdir

    @property
    def staging_plan(self) -> Optional[StagingPlan]:
        """The plan this environment stages on ``start()``, if any."""
        return self._plan


def _shell_quote(s: str) -> str:
    """Quote a string for bash -c '...' wrapping."""
    return "'" + s.replace("'", "'\\''") + "'"


#: How long one request of a polled exec waits in the pod. It has to stay below every
#: hop's limit on the wait for a response's headers, or idle time, because the pod
#: sends nothing until the window ends: the Go sandbox router's 30 s
#: --response-header-timeout (sandbox-router-go v1.0.12's default, set by that flag
#: or the same key in the router's config file; the Toolkit Manager v2.0.0 deploys it
#: unchanged) is the tightest, and 25 s leaves 5 s for the answer itself (the output's
#: cat, the network) and for a short request the v0.5.0 runtime may still be serving
#: when it arrives. A request queued behind another window still open in the pod (a
#: cancelled exec's) can be cut; the retry after it waits 1 s. It is also under
#: nginx-ingress's 60 s proxy-read-timeout and the driver's 60 s cancel grace
#: (TASK_CANCEL_GRACE_S), because a cancel can wait out the window in flight: a
#: cancelled task's kill gives up 5 s after that window ends, 30 s after the cancel at
#: most (see _exec_polled). The client allows a request 30 s more (60 s with
#: exec_client's own margin), so a hop that cuts the request is what ends it.
_POLL_WAIT_S = 25
#: Requests of a polled exec failing for this long, from the end of the first failure:
#: the pod or the router is gone.
_POLL_FAIL_S = 60.0
#: The same before any request has answered with the command's state. A start lost
#: on its way (a router's keep-alive race, a reset) needs one retry, and a pod or
#: router that is gone then fails the command this soon, not a minute later; the
#: blocking path fails it at once.
_POLL_START_FAIL_S = 5.0
#: How long past its timeout a polled command may take to report before it is killed.
_POLL_GRACE_S = 30.0
#: Where a polled exec keeps its state in the pod; tests point it elsewhere. The task
#: pod's /tmp, reached through the router; this host's TMPDIR says nothing about it.
_POLLED_ROOT = "/tmp"  # nosec B108


def _cut_window(live: list) -> None:
    """On a polled exec's own loop: cancel its task if a request is in flight.

    *live* is its entry in ``_polled_live``. Run there, not from :meth:`stop`'s
    thread, so the exec cannot have moved on from that request in between; the exec
    takes the cancel back (see :meth:`SandboxPodEnvironment._exec_polled`).
    """
    if live[3] == 1:
        live[3] = 2
        live[1].cancel()


def _polled_globs(prefixes: List[str]) -> str:
    """``rm`` arguments for polled-exec state (:meth:`SandboxPodEnvironment._exec_polled`)."""
    return " ".join(f"{p}.*" for p in prefixes)


def _polled_exec_above_s() -> float:
    """Commands with a longer timeout run detached and polled (:meth:`_exec_polled`).

    20 s by default, 5 s under the window: a blocking command that ignores the SIGTERM
    ``timeout`` sends is killed 5 s after its timeout, so by 25 s, and still answers
    before the Go sandbox router fails a request whose answer has not started after
    30 s. ``AGENTSYSPERF_EXEC_POLL_ABOVE_S`` changes it: where every hop allows a
    longer wait (a Go router whose response-header timeout is raised, by its flag or
    its config file, or the Python router's 180 s), about 10 s under that limit sends
    commands whose timeout is at most that back to one blocking request each, and
    longer ones keep the in-pod wait; ``0`` polls every command that asks.
    Only ``exec(polled=True)`` asks.
    """
    try:
        return float(os.environ.get("AGENTSYSPERF_EXEC_POLL_ABOVE_S") or 20.0)
    except ValueError:
        return 20.0


def _not_run(res: Any) -> bool:
    """Whether *res* is the runtime's own answer that it could not run the request.

    The runtime answers rc 1 with ``Failed to execute command: <error>`` when its
    ``shlex.split`` or ``subprocess.run`` raises: before the shell starts (``E2BIG``
    for a text past the kernel's 128 KiB limit on one argument, a fork that failed),
    or after it, when the output is not text (:func:`_undecodable`, checked first).
    """
    return (res.return_code == 1 and not res.stdout
            and (res.stderr or "").startswith("Failed to execute command: "))


def _router_refused(res: Any) -> bool:
    """Whether *res* is a router's 4xx (sandbox not found, a token refused), which a
    retry does not change, so a polled exec returns it at once as the blocking path
    does. A 5xx, a reset or a timeout may be the request's alone and is retried."""
    return res.return_code == 1 and (res.stderr or "").startswith("Sandbox router error: 4")


def _undecodable(res: Any) -> bool:
    """Whether *res* is the runtime's own answer that a command's output is not text.

    The v0.5.0 runtime decodes the output (``subprocess.run(text=True)``) and answers
    rc 1 with ``Failed to execute command: <the UnicodeDecodeError>`` when it cannot,
    which is what the blocking path returns for that command. Only a finished
    command's answer carries its output, so this one is final.
    """
    err = res.stderr or ""
    return (res.return_code == 1 and not res.stdout
            and err.startswith("Failed to execute command: ") and "codec can't decode" in err)


def _detached(command: str, timeout_sec: float) -> str:
    """``command`` rewritten so a background process it starts cannot wedge the pod.

    The runtime's ``/execute`` (``python-runtime-sandbox`` ``main.py``) is an ``async``
    handler that calls ``subprocess.run(args, capture_output=True)`` with no timeout.
    ``capture_output`` waits for EOF on the pipes, and a child started with ``&``
    inherits them, so EOF never comes. The call never returns, it blocks the server's
    only event loop, and every later ``/execute`` (``echo ok`` included) hangs until
    the client gives up. Seen on 2026-10-15: hf-model-inference started its Flask app
    in the background and the next 30 minutes of commands all timed out.

    So the command's stdout/stderr go to files, which a background child may keep open
    harmlessly; the wrapper prints them once the command exits, and ``timeout`` bounds
    the command so the server is always released. Background children survive, as a
    service the task asked for must. Exit status is the command's, 124 on timeout.
    ``timeout`` is used only where the image has it.
    """
    secs = max(1, math.ceil(timeout_sec))
    return (
        'o="${TMPDIR:-/tmp}/.asp.$$.o"; e="${TMPDIR:-/tmp}/.asp.$$.e"; '
        f'if command -v timeout >/dev/null 2>&1; then t="timeout -k 5 {secs}"; else t=; fi; '
        f'$t bash -c {_shell_quote(command)} >"$o" 2>"$e" </dev/null; rc=$?; '
        'cat "$o"; cat "$e" >&2; rm -f "$o" "$e"; exit $rc'
    )
