#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
The environment contract every benchmark and agent loop codes against.

Key abstractions:

- :class:`EnvironmentResult`: outcome of an ``exec()`` call.
- :class:`EnvironmentBackend`: the Protocol the concrete backends satisfy
  (:mod:`~agentsysperf.benchmarks.environments.harbor` for a Docker container,
  :mod:`~agentsysperf.benchmarks.environments.sandbox` for a Kubernetes pod).
- :class:`StandaloneEnvironment`: local subprocess execution, for development
  and for tests that need a real shell but no container.
- :class:`SyncEnvironmentWrapper`: lets the synchronous agent loops drive an
  async backend without owning an event loop.
- :class:`NetCounters` + :class:`SupportsNetCounters`: cumulative interface
  counters for the environment, which
  :mod:`agentsysperf.measurements.net` turns into a per-phase network profile.
- :class:`ProvisionFacts` + :class:`SupportsProvisionFacts`: how the backend
  built this environment (mode, runtime, node, and whether a duration is a
  measurement or an expired deadline), which the store persists to
  ``environment_provisions``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import logging
import os
import socket
import subprocess
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Coroutine,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# RESULT TYPE
# ═══════════════════════════════════════════════════════════════════


@dataclass
class EnvironmentResult:
    """Outcome of a command execution in an environment."""

    stdout: str = ""
    stderr: str = ""
    return_code: int = 0

    @property
    def output(self) -> str:
        """Combined stdout + stderr (separated by newline if both non-empty)."""
        parts = [p for p in (self.stdout.strip(), self.stderr.strip()) if p]
        return "\n".join(parts)

    @property
    def success(self) -> bool:
        return self.return_code == 0


# ═══════════════════════════════════════════════════════════════════
# NETWORK COUNTERS
# ═══════════════════════════════════════════════════════════════════

#: Interfaces excluded from the totals. Loopback traffic is a task talking to
#: itself (a test suite against a local server); counting it as network would
#: report bytes that never reached a NIC.
_SKIP_INTERFACES = ("lo",)

#: The counters :meth:`NetCounters.since` diffs. Kept explicit rather than
#: derived from the dataclass fields so ``interfaces`` cannot accidentally join.
_COUNTER_FIELDS = (
    "rx_bytes", "tx_bytes", "rx_packets", "tx_packets",
    "rx_errors", "tx_errors", "rx_dropped", "tx_dropped",
)


@dataclass(frozen=True)
class NetCounters:
    """Cumulative network counters for one environment, summed over interfaces.

    Cumulative since the interface appeared — a container's network namespace is
    created with the container, so for a fresh container these count from zero.
    Consumers want a *window*, so they take two readings and call
    :meth:`since`.
    """

    rx_bytes: int = 0
    tx_bytes: int = 0
    rx_packets: int = 0
    tx_packets: int = 0
    rx_errors: int = 0
    tx_errors: int = 0
    rx_dropped: int = 0
    tx_dropped: int = 0
    #: Which interfaces were summed, so a reader knows what the totals cover.
    interfaces: Tuple[str, ...] = ()
    #: The machine whose namespace these came from — a node name for a pod
    #: backend, this box for the host/Docker ones, ``""`` when the backend cannot
    #: say. Travels with the reading rather than being looked up by the consumer:
    #: on a multi-node cluster the pod's node is knowable only by the backend that
    #: owns the pod, and a ``net`` record without it cannot be attributed at all.
    #: Metadata, not a counter — see :data:`_COUNTER_FIELDS`.
    host: str = ""

    def since(self, baseline: "NetCounters") -> Optional[Dict[str, int]]:
        """Deltas against *baseline*, or None if any counter went backwards.

        A counter cannot decrease within one environment's lifetime, so a
        negative delta means the two readings came from different namespaces (a
        recreated container, a reused pool pod) and the window is not a window.
        Refusing is the point: a negative or wrapped byte count reported as a
        measurement is worse than no measurement.
        """
        out: Dict[str, int] = {}
        for name in _COUNTER_FIELDS:
            delta = getattr(self, name) - getattr(baseline, name)
            if delta < 0:
                return None
            out[name] = delta
        return out


def parse_proc_net_dev(text: str, *, host: str = "") -> Optional[NetCounters]:
    """Sum a ``/proc/net/dev`` dump into :class:`NetCounters`.

    *host* names the machine the dump came from and is carried through onto the
    result; callers that know it should pass it, because nothing downstream can
    recover it from the bytes.

    Returns None when *text* contains no usable interface line — an empty
    stdout, an error message, or a truncated read. The alternative (an
    all-zero :class:`NetCounters`) is indistinguishable from a real idle
    window, so it would turn a failed read into a measurement.

    The format is two header lines and then ``iface: <16 numbers>``, receive
    columns first (bytes packets errs drop …) and transmit at offset 8.
    """
    totals = dict.fromkeys(_COUNTER_FIELDS, 0)
    names = []
    for line in text.splitlines():
        name, sep, rest = line.partition(":")
        if not sep:
            continue  # header lines carry no colon
        name = name.strip()
        if not name or name in _SKIP_INTERFACES:
            continue
        cols = rest.split()
        if len(cols) < 12:
            continue
        try:
            values = [int(c) for c in cols[:12]]
        except ValueError:
            continue
        names.append(name)
        totals["rx_bytes"] += values[0]
        totals["rx_packets"] += values[1]
        totals["rx_errors"] += values[2]
        totals["rx_dropped"] += values[3]
        totals["tx_bytes"] += values[8]
        totals["tx_packets"] += values[9]
        totals["tx_errors"] += values[10]
        totals["tx_dropped"] += values[11]

    if not names:
        return None
    return NetCounters(interfaces=tuple(sorted(names)), host=host, **totals)


def read_host_net_counters() -> Optional[NetCounters]:
    """Read this host's ``/proc/net/dev``, or None where there is no procfs.

    Tagged with this box's hostname: for the host-scoped backends the box *is*
    the environment, so the machine is known and there is no reason to store a
    record that cannot be attributed.
    """
    try:
        with open("/proc/net/dev") as f:
            return parse_proc_net_dev(f.read(), host=socket.gethostname())
    except OSError:
        return None


#: A synchronous reader of one environment's counters, as handed to a
#: measurement. Returns None whenever the environment cannot be read (not
#: started yet, already torn down, no procfs in the image) — a measurement that
#: gets None emits no record rather than a zero.
NetCounterSource = Callable[[], Optional[NetCounters]]


@runtime_checkable
class SupportsNetCounters(Protocol):
    """Environment backends that can report their own interface counters.

    A separate Protocol from :class:`EnvironmentBackend` for the same reason
    :class:`~agentsysperf.benchmarks.span_sink.SupportsSpanSink` is: the
    capability is detectable with ``isinstance``, and a backend that cannot
    report counters stays a perfectly valid environment — the run just gets no
    ``net`` records.

    **Scope, stated plainly.** These are the counters of the *environment's*
    interfaces, so they measure what the task pulled: pip/apt in setup, the
    agent's own ``curl``/``git clone``, the verifier's reinstall. They do NOT
    include the LLM/gateway traffic of an agentic run — the agent loop runs in
    the AgentSysPerf process on the host, not inside the task's container — and
    they do not include the image pull, which happens in the container runtime
    before the namespace exists. A network profile from this source is the
    task's network, not the run's.
    """

    async def net_counters(self) -> Optional[NetCounters]: ...


# ═══════════════════════════════════════════════════════════════════
# CGROUP CPU COUNTERS
# ═══════════════════════════════════════════════════════════════════

#: The command that reads one environment's CPU accounting, as ONE shell
#: invocation. Every backend uses this same string, which is what makes the
#: reading comparable across them.
#:
#: No cgroup path is constructed, on purpose. cgroup paths are not portable
#: (``system.slice/docker-<id>.scope`` on a Docker host vs
#: ``kubepods.slice/…/cri-containerd-<id>.scope`` under kubelet), and picking one
#: is how this layer would break silently on the other backend. Read from
#: *inside* the environment instead: in a private cgroup namespace
#: ``/proc/self/cgroup`` is ``0::/`` and ``/sys/fs/cgroup`` **is** this
#: container's own cgroup, so the same command is correct on both. Verified on a
#: live pool pod (``cgroup2fs``, ``0::/``).
#:
#: ``cpu.max`` and ``cpuset.cpus.effective`` are re-emitted with a key prefix
#: because their raw contents are bare values with no field name; the parser
#: would otherwise have to guess which line it was looking at.
CGROUP_CPU_READ_CMD = (
    "cat /sys/fs/cgroup/cpu.stat 2>/dev/null; "
    'echo "cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"; '
    'echo "cpuset.cpus.effective '
    '$(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null)"'
)

#: The monotonic fields :meth:`CgroupCpuStats.since` diffs. Quota, period and
#: cpuset are configuration, not counters, and are excluded for the same reason
#: ``interfaces`` is excluded from :data:`_COUNTER_FIELDS`.
_CGROUP_CPU_FIELDS = (
    "usage_usec", "user_usec", "system_usec",
    "nr_periods", "nr_throttled", "throttled_usec",
)


@dataclass(frozen=True)
class CgroupCpuStats:
    """One environment's own CPU accounting, straight from its cgroup.

    **Why this layer exists.** It is the only CPU number in this codebase whose
    scope is the unit of work. ``l1`` samples the harness process (which in a
    cluster run is a driver blocked on HTTPS at ~2% of a core), and ``l1_system``
    and ``l3_perf`` sample a whole 384-thread node. The kernel is already
    maintaining these counters for exactly the container we want to talk about;
    nothing was reading them.

    Cumulative since the cgroup was created, so consumers take two readings and
    call :meth:`since`. That is *better* than sampling, not merely cheaper: the
    counters are integrals, so a start/end pair is the exact total over the
    window with no sampling error — which is why this needs two reads per span
    rather than the 1-second polling loop a percentage-based source like
    ``docker stats`` forces on you.

    ``throttled_usec``/``nr_throttled`` are the fields with no substitute
    anywhere else in the harness. They separate "the CPU was busy" from "the CFS
    quota froze me", which are opposite conclusions — one says the machine is
    saturated, the other says a limit is misconfigured. Every sandbox here runs
    under ``cpu.max = 100000 100000`` (exactly one CPU), and harbor task images
    set ``cpus = 1`` of their own, so this is a live risk and not a theoretical
    one. A percentage-based source cannot express it at all.
    """

    usage_usec: int = 0
    user_usec: int = 0
    system_usec: int = 0
    #: CFS bandwidth accounting. Present only when the cpu controller is
    #: enabled for this cgroup; absent readings leave these 0, which for
    #: *counters* read correctly as "nothing happened" only because
    #: :meth:`since` diffs them — see the ``fields_present`` note below.
    #:
    #: Two traps, both measured on this cluster (4 spinners against a 1-CPU
    #: quota: usage 5.068 CPU-s, 50/52 periods throttled, 11.82 s frozen over a
    #: 5 s window):
    #:
    #: * ``nr_periods`` is **not** ``duration / period``. It advances only in
    #:   periods where the cgroup was runnable — an idle pod showed 8 periods
    #:   across 3 s of 100 ms periods, not 30. So the throttling *rate* is
    #:   ``nr_throttled / nr_periods`` and never ``nr_throttled`` over elapsed
    #:   time.
    #: * ``throttled_usec`` is **summed across threads**, so it can exceed the
    #:   window's wall clock (11.82 s of freeze in a 5 s window above). Dividing
    #:   it by duration yields a percentage over 100 that looks like a bug in the
    #:   probe rather than a property of the counter.
    nr_periods: int = 0
    nr_throttled: int = 0
    throttled_usec: int = 0
    #: From ``cpu.max``. ``quota_usec is None`` means the literal ``max``, i.e.
    #: no bandwidth limit — distinct from "not recorded", which is also None but
    #: comes with ``period_usec`` None too.
    quota_usec: Optional[int] = None
    period_usec: Optional[int] = None
    #: From ``cpuset.cpus.effective`` — the CPUs this cgroup may run on, which is
    #: the denominator that makes a core count interpretable. On this cluster it
    #: is the NRI balloon (``97-104,289-296``) and is shared by every pod, so it
    #: is emphatically not this task's private allocation.
    cpus_effective: str = ""
    #: Which ``cpu.stat`` keys the reading actually contained. A kernel that does
    #: not report throttling gives no ``nr_periods`` line, and a 0 delta is then
    #: indistinguishable from "never throttled" — which is the exact
    #: zero-for-unknown confusion this project treats as a defect. Consumers that
    #: want to say "not throttled" must check this first.
    fields_present: Tuple[str, ...] = ()
    #: The machine this cgroup lives on, when the backend can name it. Travels
    #: with the reading for the same reason :attr:`NetCounters.host` does.
    host: str = ""

    def since(self, baseline: "CgroupCpuStats") -> Optional[Dict[str, int]]:
        """Deltas against *baseline*, or None if any counter went backwards.

        A cgroup's counters cannot decrease while it exists, so a negative delta
        means the two readings came from different cgroups — a recreated
        container, or a **reused warm-pool pod handed to another task**, which is
        the normal case on this cluster rather than an exotic one. Refusing is
        the point: a negative CPU time reported as a measurement is worse than
        no measurement.
        """
        out: Dict[str, int] = {}
        for name in _CGROUP_CPU_FIELDS:
            delta = getattr(self, name) - getattr(baseline, name)
            if delta < 0:
                return None
            out[name] = delta
        return out


def parse_cgroup_cpu_stat(text: str, *, host: str = "") -> Optional[CgroupCpuStats]:
    """Parse the output of :data:`CGROUP_CPU_READ_CMD` into :class:`CgroupCpuStats`.

    Returns None when the text carries no ``usage_usec`` — an empty stdout, a
    cgroup-v1 host (whose ``cpu.stat`` has no such key), or a container without
    ``/sys/fs/cgroup`` mounted. The alternative, an all-zero
    :class:`CgroupCpuStats`, is indistinguishable from a container that ran
    nothing, so it would turn a failed read into a measurement of idleness.

    The format is ``key value`` lines from ``cpu.stat``, plus the two
    re-keyed lines the read command appends::

        usage_usec 1316394052
        nr_throttled 0
        cpu.max 100000 100000
        cpuset.cpus.effective 97-104,289-296
    """
    values: Dict[str, int] = {}
    present: list[str] = []
    quota: Optional[int] = None
    period: Optional[int] = None
    cpus_effective = ""

    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0]
        if key == "cpu.max":
            # "100000 100000", or "max 100000" for no limit. A bare "max" with no
            # period is a truncated read, so both tokens are required.
            if len(parts) >= 3:
                period = _as_int(parts[2])
                quota = None if parts[1] == "max" else _as_int(parts[1])
            continue
        if key == "cpuset.cpus.effective":
            cpus_effective = parts[1]
            continue
        if key in _CGROUP_CPU_FIELDS:
            v = _as_int(parts[1])
            if v is not None:
                values[key] = v
                present.append(key)

    if "usage_usec" not in values:
        return None
    return CgroupCpuStats(
        quota_usec=quota,
        period_usec=period,
        cpus_effective=cpus_effective,
        fields_present=tuple(present),
        host=host,
        **values,
    )


def _as_int(text: str) -> Optional[int]:
    try:
        return int(text)
    except ValueError:
        return None


#: A synchronous reader of one environment's CPU accounting, as handed to a
#: measurement. None whenever the environment cannot be read — see
#: :data:`NetCounterSource`, which this mirrors exactly.
CgroupCpuSource = Callable[[], Optional[CgroupCpuStats]]


@runtime_checkable
class SupportsCgroupCpuStats(Protocol):
    """Environment backends that can report their own cgroup CPU accounting.

    Separate from :class:`EnvironmentBackend` for the reason
    :class:`SupportsNetCounters` is: the capability is ``isinstance``-detectable,
    and a backend that cannot report it stays a perfectly valid environment — the
    run just gets no ``cgroup_cpu`` records.

    **Scope, stated plainly.** This is the *environment's* CPU, so unlike ``l1``
    it is the task's own work and not the driver's, and unlike ``l1_system`` /
    ``l3_perf`` it is not the whole node's. What it still does NOT include: the
    LLM round trips (those burn someone else's CPU), the image pull and the
    container runtime's own work (both outside this cgroup), and anything the
    harness does on the driver. It is also not a *core allocation* — every pod
    here shares one cpuset, so a core count derived from it is "cores' worth of
    CPU consumed", never "cores this task owned".

    Implementations should run :data:`CGROUP_CPU_READ_CMD` unchanged. A backend
    that rewrites the command is no longer comparable with the others, which is
    the whole reason the command is a shared constant.
    """

    async def cgroup_cpu_stats(self) -> Optional[CgroupCpuStats]: ...


# ═══════════════════════════════════════════════════════════════════
# PROVISIONING FACTS
# ═══════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ProvisionStage:
    """One sub-step of provisioning that the backend could actually observe.

    A stage the backend cannot observe is **not reported** — it does not appear
    as a stage with ``duration_us=0``. That is the whole discipline: "we cannot
    see this step" and "this step took no time" must not collapse into the same
    number, because an aggregate will then average the first in as the second.

    ``source`` and ``resolution_us`` are mandatory because a 1-second-quantised
    Kubernetes pod condition and a monotonic driver clock are not comparable
    magnitudes, and a reader who cannot tell them apart will compare them anyway.
    A pod condition is ``resolution_us=1_000_000`` — coarser than an 84 ms pool
    claim, which is why everything measured today is ``"driver_clock"``.
    """

    #: Stage id, unique within one provision: ``"claim"``, ``"cr_create"``,
    #: ``"image_ready"``, ``"runtime_ready"`` …
    name: str
    #: ``"ok"`` | ``"deadline"`` | ``"failed"``.
    outcome: str
    #: Which clock produced it: ``"driver_clock"`` | ``"k8s_condition"`` |
    #: ``"containerd_event"`` | ``"runtime_api"``.
    source: str
    #: That clock's granularity in microseconds.
    resolution_us: int
    #: None means "it happened, it was not timed" — never zero-for-unknown.
    duration_us: Optional[int] = None
    attributes: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class ProvisionFacts:
    """What a backend knew about building one environment, and normally discards.

    Carries no ``run_id`` or ``task_id`` on purpose: a backend does not reliably
    know either (a pooled sandbox outlives the task that claimed it), so the
    collector that already holds the run context stamps them. A backend that
    invented them would be guessing at the identity of its own caller.

    Two fields carry rules strong enough to state here, because a writer that
    gets either wrong produces a plausible number that is wrong:

    ``duration_us`` — None when the wall clock was not captured. **Never 0.** The
    failed and timed-out provisions are the rows this record exists for, and a 0
    there reads as a free provision. Backends therefore stamp their clock in a
    ``finally``, not after the call that can raise.

    ``warm_start`` — an *observation*, not the request flag. 1 means the
    execution context demonstrably already existed; 0 means it was created for
    this task; None means the backend genuinely cannot say. Setting it from
    ``mode == "pool"`` is the bug this field exists to prevent: when a warm pool
    is short, a claim waits for a brand-new pod, and calling that warm hides
    exactly the cost the measurement is for. A cached *image* that still yields a
    fresh container is ``warm_start=0`` — that story belongs to ``mode``.

    ``outcome="deadline"`` means a real timeout expired, and is never inferred
    from which call raised: an auth failure out of a wait-for-ready helper is
    ``"failed"``, with ``timeout_kind``/``timeout_s`` left None.
    """

    #: ``"k8s_sandbox"`` | ``"harbor"`` | …
    backend: str
    #: ``"ok"`` | ``"deadline"`` | ``"failed"``.
    outcome: str
    #: ``"provision"`` | ``"teardown"``. Teardown is unimplemented; the shape
    #: holds it so it lands as data rather than as another migration.
    op: str = "provision"
    attempt: int = 1

    #: ``"pool"`` | ``"image"`` | ``"build"`` | ``"prebuilt"``.
    mode: Optional[str] = None
    warm_start: Optional[bool] = None
    runtime: Optional[str] = None
    runtime_version: Optional[str] = None
    #: Resolved path of the runtime binary — what unmasks a ``nerdctl`` shim
    #: installed as ``docker``.
    runtime_binary: Optional[str] = None

    duration_us: Optional[int] = None
    #: ``"image_ready"`` | ``"runtime_ready"`` | ``"sandbox_ready"`` — the
    #: deadline that expired. Set only alongside ``outcome="deadline"``.
    timeout_kind: Optional[str] = None
    timeout_s: Optional[float] = None
    error_kind: Optional[str] = None
    error_text: Optional[str] = None
    #: What "ready" meant for this backend, so two backends' numbers can be
    #: compared knowing they gated on different things.
    ready_gate: Optional[str] = None

    #: The node that actually ran it, as observed. None when unknown — never a
    #: requested node echoed back as an observation.
    node: Optional[str] = None
    image: Optional[str] = None
    cpus_requested: Optional[float] = None
    memory_mb_requested: Optional[int] = None

    stages: Tuple[ProvisionStage, ...] = ()
    #: Backend-specific extras. The store filters this through an allow-list; a
    #: backend must still not put credentials in it.
    payload: Optional[Dict[str, Any]] = None


@runtime_checkable
class SupportsProvisionFacts(Protocol):
    """Environment backends that can report how they built themselves.

    Optional and ``isinstance``-detected, exactly like
    :class:`SupportsNetCounters`: a backend that cannot report contributes no
    row, and the consumers treat a missing row as absent rather than as zero.

    **Synchronous, and callable after ``start()`` either returned or raised.**
    Both properties are load-bearing. Sync because the interesting call site is
    an ``except`` block on a failed provision, where there may be no live event
    loop and no environment left to talk to — the facts must already be in hand,
    not fetched. And callable-after-raise because the timed-out provisions are
    the rows worth having; a reporter that only works on success would record
    only the cheap cases.

    Implementations must not raise: losing telemetry must never turn a working
    run into a crashed one. Return None when there is nothing to report.
    """

    def provision_facts(self) -> Optional[ProvisionFacts]: ...


# ═══════════════════════════════════════════════════════════════════
# ENVIRONMENT PROTOCOL
# ═══════════════════════════════════════════════════════════════════


class EnvironmentBackend(Protocol):
    """Protocol for environment backends.

    Both Harbor-native and standalone environments implement this.
    The agent loop and tool executor are backend-agnostic.

    ``env`` sets extra variables for that one command, merged over whatever the
    environment already exports. A Harbor task's ``[verifier.env]`` reaches its
    test script this way, so a backend that silently drops it makes every
    LLM-judged task ungradable.
    """

    async def exec(
        self,
        command: str,
        timeout_sec: float = 120.0,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> EnvironmentResult: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


# ═══════════════════════════════════════════════════════════════════
# STANDALONE ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════


class StandaloneEnvironment:
    """Local subprocess execution environment.

    Executes commands via ``subprocess.run()`` in a working directory.
    Suitable for development, testing, and standalone benchmarking
    without the full Harbor framework.

    Parameters
    ----------
    work_dir:
        Working directory for command execution.
    shell_timeout:
        Default timeout in seconds for shell commands.
    """

    def __init__(
        self,
        work_dir: Optional[Path] = None,
        shell_timeout: int = 300,
    ) -> None:
        self.work_dir = work_dir or Path(tempfile.mkdtemp(prefix="tbench_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.shell_timeout = shell_timeout

    async def exec(
        self,
        command: str,
        timeout_sec: float = 0,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> EnvironmentResult:
        """Execute a command via subprocess."""
        timeout = timeout_sec if timeout_sec > 0 else self.shell_timeout
        exec_cwd = cwd or str(self.work_dir)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._exec_sync, command, timeout, exec_cwd, env,
        )

    def _exec_sync(
        self,
        command: str,
        timeout: float,
        cwd: str,
        env: Optional[Mapping[str, str]] = None,
    ) -> EnvironmentResult:
        """Synchronous subprocess execution."""
        try:
            result = subprocess.run(
                ["bash", "-c", command],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, "TERM": "dumb", **(env or {})},
            )
            return EnvironmentResult(
                stdout=result.stdout,
                stderr=result.stderr,
                return_code=result.returncode,
            )
        except subprocess.TimeoutExpired:
            return EnvironmentResult(
                stderr=f"Command timed out after {timeout}s: {command[:200]}",
                return_code=124,  # standard timeout exit code
            )
        except Exception as e:
            return EnvironmentResult(
                stderr=f"Execution error: {e}",
                return_code=1,
            )

    async def net_counters(self) -> Optional[NetCounters]:
        """This host's counters — for this backend the host *is* the environment.

        Unlike the container backends, the totals here are not scoped to the
        workload: everything else on the box shares these interfaces. Useful on
        an idle development machine, misleading on a busy one.
        """
        return read_host_net_counters()

    async def start(self) -> None:
        """Ensure working directory exists."""
        self.work_dir.mkdir(parents=True, exist_ok=True)

    async def stop(self) -> None:
        """No-op for standalone — caller owns cleanup."""
        pass

    def cleanup(self) -> None:
        """Remove the working directory."""
        import shutil
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════
# CANCELLATION
# ═══════════════════════════════════════════════════════════════════


class TaskCancelled(BaseException):
    """Raised inside a task its driver has given up on.

    A BaseException, as asyncio.CancelledError is: the agent loops turn every
    ``Exception`` from an exec into an observation and take another turn (fail
    closed, never fall through to the host), so an ordinary error would keep a
    cancelled task calling the model until its turn cap.
    """


#: Environments whose task was cancelled. Weak, so a finished task's environment
#: is not kept alive by having once been cancelled.
_cancelled_environments: "weakref.WeakSet[Any]" = weakref.WeakSet()


def cancel_environment(backend: Any) -> None:
    """Make every later :class:`SyncEnvironmentWrapper` call on *backend* raise
    :class:`TaskCancelled`, including one already in flight, once it returns."""
    try:
        _cancelled_environments.add(backend)
    except TypeError:  # not weak-referenceable; teardown alone has to stop it
        logger.debug("cannot mark %r cancelled", backend)


def environment_cancelled(backend: Any) -> bool:
    try:
        return backend in _cancelled_environments
    except TypeError:
        return False


# ═══════════════════════════════════════════════════════════════════
# ONE EVENT LOOP PER ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════


class _EnvironmentLoop:
    """An event loop on its own thread, running one environment's sync calls.

    :class:`SyncEnvironmentWrapper` used to run every call in a fresh
    ``asyncio.run``. A backend's HTTP client belongs to the loop that built it,
    so the sandbox backend built a new client, and opened a new connection, for
    every exec: about 40 ms per exec against about 2 ms on one loop, measured
    against a loopback uvicorn server, and it sat inside every ``act`` command
    span of the LiteLLM agent and every probe read. One loop for the
    environment's life keeps one client and its keep-alive connection.

    Stopping it waits for work its calls handed to a thread (``run_in_executor``,
    ``to_thread``), as ``asyncio.run`` did after every call, and for no longer
    than ``asyncio.run`` did. A cancelled StandaloneEnvironment command is such
    work: the loop cannot end before the command does.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._lock = threading.Lock()
        self._closing = False
        self.thread = threading.Thread(
            target=self._run, name="agentsysperf-env-loop", daemon=True,
        )
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            # What asyncio.run does on the way out. Cancelling matters: a caller
            # blocked on a call still in flight (a cancelled task's teardown) gets
            # CancelledError, instead of waiting on a loop that will not run again.
            tasks = asyncio.all_tasks(self.loop)
            for task in tasks:
                task.cancel()
            self.loop.run_until_complete(
                asyncio.gather(*tasks, return_exceptions=True))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.run_until_complete(
                self.loop.shutdown_default_executor(_LOOP_SHUTDOWN_TIMEOUT_S))
            asyncio.set_event_loop(None)
            self.loop.close()

    def submit(self, coro: "Coroutine[Any, Any, Any]") -> Optional[concurrent.futures.Future]:
        """Schedule *coro* here, or return None once :meth:`close` has begun.

        Under the lock that :meth:`close` takes, so a call is either scheduled
        before the stop (and then cancelled by the shutdown above if still
        running) or refused; it can never land on a loop that has stopped.
        """
        with self._lock:
            if self._closing:
                return None
            return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def close(self, timeout: float = 0.0) -> bool:
        """Stop the loop and wait up to *timeout* s for its thread. True once it
        has ended.

        No wait by default: the shutdown can be waiting on a command still
        running, and neither a canceller nor a garbage-collecting thread may
        block on that (see :func:`close_environment_loop`).
        """
        with self._lock:
            if not self._closing:
                self._closing = True
                self.loop.call_soon_threadsafe(self.loop.stop)
        if timeout > 0 and threading.current_thread() is not self.thread:
            self.thread.join(timeout)
        return not self.thread.is_alive()


#: How long a stopping :class:`_EnvironmentLoop` waits for the work its calls
#: handed to threads, and so the longest anything waits for that loop to end.
#: ``asyncio.run``'s own bound, which every sync call ran under before this loop.
_LOOP_SHUTDOWN_TIMEOUT_S = 300.0


#: Environment -> the loop its sync calls run on. Weak, so a finished task's
#: environment is not kept alive by it; a finalizer stops the loop when the
#: environment goes, for owners that never call :func:`close_environment_loop`.
_environment_loops: "weakref.WeakKeyDictionary[Any, _EnvironmentLoop]" = (
    weakref.WeakKeyDictionary())
_environment_loops_lock = threading.Lock()


def _environment_loop(backend: Any, *, start: bool) -> Optional[_EnvironmentLoop]:
    """*backend*'s loop, started on first use when *start*; None for a backend
    that cannot be weakly referenced (it gets a fresh loop per call, as before)."""
    with _environment_loops_lock:
        try:
            runner = _environment_loops.get(backend)
        except TypeError:
            return None
        if runner is None and start:
            runner = _environment_loops[backend] = _EnvironmentLoop()
            weakref.finalize(backend, runner.close).atexit = False
        return runner


def run_on_environment_loop(backend: Any, coro: "Coroutine[Any, Any, Any]") -> Any:
    """Run *coro* on the loop *backend*'s sync calls used, or in ``asyncio.run``
    when there is none.

    For ``stop()``: the clients a backend built on that loop can only be closed
    from it. Unlike :meth:`SyncEnvironmentWrapper._drive` this runs after a
    cancellation too, and does not start a loop.
    """
    runner = _environment_loop(backend, start=False)
    future = (runner.submit(coro)
              if runner is not None and threading.current_thread() is not runner.thread
              else None)
    if future is None:
        return asyncio.run(coro)
    return future.result()


def close_environment_loop(backend: Any) -> None:
    """Stop the loop :class:`SyncEnvironmentWrapper` runs *backend*'s calls on,
    and join its thread. For the environment's owner, after ``stop()``.

    A call still in flight is cancelled. A later sync call starts a new loop.

    Except for a cancelled task, this waits for the thread, so none outlives
    teardown. A cancelled task's loop can be waiting on its command still
    running, and its canceller (``cancel_task``, which run_driver calls before
    its grace window) must not wait on that: the cancelled call waits instead, on
    the task's own thread (:meth:`SyncEnvironmentWrapper._drive`), and so that
    thread still ends only once the task's work has, which is what run_driver's
    grace window watches.
    """
    with _environment_loops_lock:
        try:
            runner = _environment_loops.pop(backend, None)
        except TypeError:
            return
    if runner is None:
        return
    if environment_cancelled(backend):
        runner.close()
    elif not runner.close(timeout=_LOOP_SHUTDOWN_TIMEOUT_S):
        logger.warning(
            "%s: the environment loop's thread is still running %.0f s after "
            "teardown; work it handed to a thread has not returned",
            type(backend).__name__, _LOOP_SHUTDOWN_TIMEOUT_S,
        )


# ═══════════════════════════════════════════════════════════════════
# SYNC WRAPPER
# ═══════════════════════════════════════════════════════════════════


class SyncEnvironmentWrapper:
    """Synchronous wrapper around an async ``EnvironmentBackend``.

    Allows the synchronous agent loop and tool executor to call
    async environments without managing their own event loop.
    """

    def __init__(self, backend: EnvironmentBackend) -> None:
        self._backend = backend
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        #: Whether the backend's exec takes ``polled``; looked up at the first ask.
        self._takes_polled: Optional[bool] = None

    def exec(
        self,
        command: str,
        timeout_sec: float = 120.0,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        *,
        polled: bool = False,
    ) -> EnvironmentResult:
        """Synchronously execute a command.

        ``polled`` is passed to a backend whose ``exec`` takes it (the k8s sandbox's:
        a command whose timeout is above its threshold runs detached and is waited on
        in the pod); any other backend is called without it.
        """
        if polled and self._takes_polled is None:
            try:
                self._takes_polled = "polled" in inspect.signature(
                    self._backend.exec).parameters
            except (TypeError, ValueError):
                self._takes_polled = False
        extra = {"polled": True} if polled and self._takes_polled else {}
        return self._drive(
            self._backend.exec(
                command, timeout_sec=timeout_sec, cwd=cwd, env=env, **extra,
            ),
            timeout_sec=timeout_sec,
        )

    def net_counters(self, *, timeout_sec: float = 30.0) -> Optional[NetCounters]:
        """Synchronously read the backend's counters, or None if it has none.

        Exists so a :class:`~agentsysperf.protocols.Measurement` — whose
        ``observe_span``/``finalize_span`` are synchronous by protocol — can read
        an async backend without owning a loop. Backend exceptions propagate;
        the caller decides whether an unreachable environment is an error or a
        skipped record.
        """
        reader = getattr(self._backend, "net_counters", None)
        if reader is None:
            return None
        return self._drive(reader(), timeout_sec=timeout_sec)

    def cgroup_cpu_stats(
        self, *, timeout_sec: float = 30.0
    ) -> Optional[CgroupCpuStats]:
        """Synchronously read the backend's cgroup CPU accounting, or None.

        Same contract as :meth:`net_counters` above, and it exists for the same
        reason: ``Measurement.observe_span``/``finalize_span`` are synchronous by
        protocol, so a probe cannot await a backend.
        """
        reader = getattr(self._backend, "cgroup_cpu_stats", None)
        if reader is None:
            return None
        return self._drive(reader(), timeout_sec=timeout_sec)

    def _drive(self, coro: "Coroutine[Any, Any, Any]", *, timeout_sec: float) -> Any:
        """Run *coro* to completion from synchronous code.

        On the environment's own long-lived loop (:class:`_EnvironmentLoop`),
        shared by every wrapper of the same backend, so the backend keeps one
        client and connection across calls. The coroutine object is created by
        the caller and only becomes loop-bound when awaited, so handing it to
        another thread's loop is safe. A caller inside a running loop blocks on
        the result, as it did on the worker thread it used to get: that loop
        cannot be re-entered. A backend that cannot be weakly referenced, or a call
        from the environment loop's own thread (which would wait on itself), runs
        in a fresh ``asyncio.run`` as before.
        """
        if environment_cancelled(self._backend):
            coro.close()  # never awaited; closing it keeps that from warning
            raise TaskCancelled(f"{type(self._backend).__name__}: task cancelled")
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        in_loop = loop is not None and loop.is_running()

        runner = _environment_loop(self._backend, start=True)
        future = (runner.submit(coro)
                  if runner is not None and threading.current_thread() is not runner.thread
                  else None)
        if future is None:
            result = self._run_fresh(coro, in_loop=in_loop, timeout_sec=timeout_sec)
        else:
            try:
                result = future.result(timeout=timeout_sec + 10 if in_loop else None)
            except concurrent.futures.CancelledError:
                # The loop was closed under the call: the environment was torn
                # down. Wait for that loop's shutdown, which waits for whatever
                # the call handed to a thread (a StandaloneEnvironment command), so
                # this thread outlives the task's work, as when each call ran in
                # its own asyncio.run; close_environment_loop leaves that wait here.
                runner.thread.join(_LOOP_SHUTDOWN_TIMEOUT_S)
                if environment_cancelled(self._backend):
                    raise TaskCancelled(
                        f"{type(self._backend).__name__}: task cancelled") from None
                raise
            except BaseException:
                future.cancel()  # a timeout or an interrupt: do not leave it running
                raise
        # A call the cancellation interrupted (its pod deleted under it) returns an
        # error result, which the loop would read as the command's own failure.
        if environment_cancelled(self._backend):
            raise TaskCancelled(f"{type(self._backend).__name__}: task cancelled")
        return result

    @staticmethod
    def _run_fresh(
        coro: "Coroutine[Any, Any, Any]", *, in_loop: bool, timeout_sec: float
    ) -> Any:
        """One call in its own ``asyncio.run``: the path every call took before
        :class:`_EnvironmentLoop`, kept for the cases :meth:`_drive` names."""
        if in_loop:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result(timeout=timeout_sec + 10)
        return asyncio.run(coro)
