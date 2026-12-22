#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A Harbor task directory as a Docker container.

Wraps Harbor's ``DockerEnvironment`` to satisfy
:class:`~agentsysperf.benchmarks.environments.base.EnvironmentBackend`, and
manages one container per task (start → exec → stop).

What this couples to is the **Harbor task format**, not any one benchmark: a
directory with an ``environment/`` (Dockerfile + compose), a ``tests/``, and a
``task.yaml`` that Harbor's ``Task`` model can read. Terminal-Bench tasks are
the ones currently packaged that way in this repo, but nothing here knows the
name "terminal-bench" — a benchmark that ships Harbor-format tasks gets this
backend for free.

Two neighbours that are *not* free, recorded so the next person doesn't have to
re-derive it:

**Tau-bench.** ``benchmarks/tau_bench/adapter.py`` never constructs an
``EnvironmentBackend`` at all. tau2's ``Environment`` is an in-process domain
simulator — a Python object holding the airline/retail database and the tool
functions — and the adapter measures it by patching
``Environment.get_response``. There is no shell and no filesystem to provision,
so this class has nothing to attach to *on that path*.

A packaged Harbor tau-bench does exist, though, and an earlier version of this
note wrongly said otherwise. ``sierra-research/tau3-bench`` resolves through
``PackageDatasetClient`` — 375 tasks at
``sha256:a57304f682894ac061090769af771a3617664f3ff6e5417d4eadf8e30433e4d9``,
spanning the telecom, retail, airline and banking_knowledge domains. The reason
it looks absent is that Harbor has **two** registries that do not see each
other: the legacy Supabase ``dataset`` table (80 flat-named rows, what
``harbor datasets list`` shows, no tau row) and the content-addressed package
registry (``org/name``, sha256-pinned), whose ``list_datasets()`` raises
``NotImplementedError`` at ``registry/client/package.py:131``. The package
registry is therefore unlistable from the CLI and only browsable at
hub.harborframework.com — but it is the one ``harbor_loader.py`` already uses,
so the dataset is reachable from existing code.

Whether routing tau3 through a container is *worth* it is a separate question:
it would add provisioning cost to a workload whose time is dominated by LLM
calls and simulated-user turns.

**SWE-bench.** ``benchmarks/swe_bench/adapter.py`` builds its own Docker
environment through mini-swe-agent's ``get_environment_class``, with a
per-instance image (``swebench/sweb.eval.x86_64.<instance>``). That is the
shape Harbor handles well — an image plus a test command — so expressing
SWE-bench instances as Harbor tasks would let both benchmarks share one
environment layer, one staging path and one span breakdown. Still a
repackaging job; this class needs no changes for it.

Harbor's own factory offers 24 backends (``len(list(EnvironmentType))`` ==
``len(_ENVIRONMENT_REGISTRY)`` == 24: docker, gke, ack, openshift, e2b, modal,
…), and none of them has a cpuset concept. Only ``DOCKER`` is wired up here; the
Kubernetes path in this repo goes through
:mod:`~agentsysperf.benchmarks.environments.sandbox` instead, which talks to
our sandbox-router rather than to a cloud provider.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Tuple

from agentsysperf.benchmarks.environments.base import ProvisionFacts
from agentsysperf.benchmarks.span_sink import SpanSink, span_step

if TYPE_CHECKING:
    # Import-time only. `agentsysperf.streams.__init__` imports
    # `streams.orchestrator`, which imports `sanitize_compose_project_name` from
    # THIS module — so a runtime import here is a cycle: importing
    # harbor_environment first leaves it partially initialized when orchestrator
    # reaches back into it, and the import fails. `ResourceBudget` is used only
    # in annotations, and `from __future__ import annotations` defers those, so
    # the type stays available to checkers without the runtime edge.
    from agentsysperf.streams.resources import ResourceBudget

logger = logging.getLogger(__name__)


#: ``(runtime, version, binary)`` for whatever answers to ``docker`` here.
#: Probed once per process and reused; see :func:`_docker_runtime`.
_DOCKER_RUNTIME: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None


def _docker_runtime() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """What ``docker`` actually is on this host: ``(name, version, binary)``.

    Worth asking, because on these nodes it is **not** Docker: ``docker`` is a
    shell shim over ``nerdctl`` (``scripts/nerdctl_shim/docker``) which adds
    ``sudo -E`` and ``--namespace agentsysperf`` and strips ``--wait``. A stored
    provisioning duration labelled "docker" that was really containerd via
    nerdctl is a comparison waiting to go wrong — and the shim's ``sudo`` is
    itself a plausible component of the number.

    ``shutil.which`` is reported alongside the version precisely so a shim shows
    up as a path outside the usual ones rather than hiding behind a version
    string. Probed once, and callers must invoke it *before* starting their
    clock: ~60 ms of ``docker --version`` inside the measured window would be
    the measurement describing its own instrumentation.
    """
    global _DOCKER_RUNTIME
    if _DOCKER_RUNTIME is not None:
        return _DOCKER_RUNTIME
    name: Optional[str] = None
    version: Optional[str] = None
    binary = shutil.which("docker")
    try:
        proc = subprocess.run(
            ["docker", "--version"], capture_output=True, text=True, timeout=30
        )
        if proc.returncode == 0:
            # "nerdctl version 1.7.7" / "Docker version 24.0.7, build ed223bc"
            match = re.match(r"(\S+)\s+version\s+([^\s,]+)", proc.stdout.strip())
            if match:
                name = match.group(1).lower()
                version = match.group(2)
    except (OSError, subprocess.SubprocessError):
        logger.debug("docker --version probe raised", exc_info=True)
    _DOCKER_RUNTIME = (name, version, binary)
    return _DOCKER_RUNTIME


def sanitize_compose_project_name(name: str) -> str:
    """Normalize a run id the same way Harbor's Compose project does."""
    normalized = name.lower()
    if not re.match(r"^[a-z0-9]", normalized):
        normalized = "0" + normalized
    return re.sub(r"[^a-z0-9_-]", "-", normalized)


class HarborEnvironmentAdapter:
    """Wraps a Harbor DockerEnvironment to match EnvironmentBackend protocol.

    Constructed per-task by the adapter when task.extra['harbor'] exists.
    Manages Docker container lifecycle (start → exec commands → stop).

    Parameters
    ----------
    task_path:
        Path to the Harbor task directory (downloaded by harbor_loader).
    session_id:
        Unique session identifier (typically task.id).
    """

    def __init__(
        self,
        task_path: Path,
        session_id: str,
        force_build: bool = True,
    ) -> None:
        self.task_path = task_path
        # session_id is used in tempdir names and docker project names; task
        # ids contain a "/" (e.g. "terminal-bench/mteb-retrieve") which would
        # make mkdtemp try to create a nested path. Sanitize to a flat token.
        self.session_id = sanitize_compose_project_name(session_id)
        self._harbor_env: Optional[Any] = None
        self._trial_dir: Optional[Path] = None
        self._force_build = force_build
        self._budget: Optional[ResourceBudget] = None
        #: Installed by the adapter to time provisioning and staging separately.
        self._span_sink: Optional[SpanSink] = None
        #: Built by :meth:`start`, on the failure path too. See `provision_facts`.
        self._provision: Optional[ProvisionFacts] = None

    def set_span_sink(self, sink: Optional[SpanSink]) -> None:
        """See :class:`SupportsSpanSink`."""
        self._span_sink = sink

    def provision_facts(self) -> Optional[ProvisionFacts]:
        """See :class:`SupportsProvisionFacts`. None until :meth:`start` ran."""
        return self._provision

    def pin(self, budget: ResourceBudget) -> None:
        """Apply this task's runc CPU and memory limits at creation time."""
        self._budget = budget

    def _write_resource_override(self, trial_dir: Path) -> Optional[Path]:
        # Not gated on a pinned budget: `agentsysperf run` never calls pin(), and
        # gating the proxy/network opt-ins on it silently dropped both from a serial
        # Docker run -- all 10 verifiers then failed to install uv/pytest.
        main: dict[str, Any] = {}
        if self._budget is not None and self._budget.cpuset:
            main["cpuset"] = self._budget.cpuset_str()
        if self._budget is not None and self._budget.memory_mb is not None:
            main["mem_limit"] = f"{self._budget.memory_mb}m"
        # Same opt-in and same values as the sandbox backend's image-mode pods, so
        # a Docker-vs-Kubernetes comparison differs only in the substrate. Without
        # it, on a proxy-only network, tests/test.sh's apt-get/uvx time out inside
        # the container: the task scores 0 and the commit phase measures timeouts.
        if os.environ.get("AGENTSYSPERF_SANDBOX_PROXY_ENV", "").strip().lower() in (
                "1", "true", "yes"):
            from agentsysperf.benchmarks.environments.sandbox import _proxy_env

            proxy = _proxy_env()
            if proxy:
                main["environment"] = {e["name"]: e["value"] for e in proxy}
        # Join the runtime's existing `bridge` network instead of creating (and
        # later deleting) one network per compose project. nerdctl 1.7.7's
        # `network create` scans /etc/cni/net.d and host interfaces, so under
        # concurrent churn it fails on entries another task just removed ("route
        # ip+net: no such network interface", missing .conflist): 4/100 tasks at
        # N=32 on master1. One shared network is also what the pods get (one
        # Calico pod network, nothing created per pod).
        #
        # Declared as the project's `default` network being the EXTERNAL `bridge`,
        # not as `network_mode: bridge` on the service: nerdctl compose creates the
        # project's default network regardless of a service's network_mode, so that
        # form left every `network create` (and the race) in place.
        override: dict[str, Any] = {"services": {"main": main}}
        if os.environ.get("AGENTSYSPERF_DOCKER_SHARED_NETWORK", "").strip().lower() in (
                "1", "true", "yes"):
            override["networks"] = {"default": {"name": "bridge", "external": True}}
        if not main and "networks" not in override:
            return None
        path = trial_dir / "docker-compose-resource.json"
        path.write_text(json.dumps(override, indent=2))
        return path

    async def start(self) -> None:
        """Provision the Harbor Docker environment."""
        # Lazy import Harbor dependencies
        try:
            from harbor.models.task.task import Task
            from harbor.models.environment_type import EnvironmentType
            from harbor.environments.factory import EnvironmentFactory
            from harbor.models.trial.config import ResourceMode
            from harbor.models.trial.paths import TrialPaths
        except ImportError as e:
            raise ImportError(
                f"Harbor >=0.8.0 required for Phase C: {e}"
            ) from e

        # Load Harbor Task. Its env templates are resolved under task_env's policy
        # here, before Harbor's environment would resolve them from os.environ.
        from agentsysperf.benchmarks import task_env

        task = task_env.sanitize(Task(self.task_path))

        # Create trial paths (Harbor requires this for bind mounts + logs)
        self._trial_dir = Path(tempfile.mkdtemp(prefix=f"tb_{self.session_id}_"))
        trial_paths = TrialPaths(self._trial_dir)
        trial_paths.trial_dir.mkdir(parents=True, exist_ok=True)

        extra_compose_kwargs: dict[str, Any] = {}
        override = self._write_resource_override(self._trial_dir)
        if override is not None:
            extra_compose_kwargs["extra_docker_compose"] = [override]

        # Create Docker environment.
        #
        # cpu_enforcement_policy=IGNORE is load-bearing for measurement. Harbor
        # rewrites its own resource compose override from task.toml on every
        # start(), and under the default AUTO policy that becomes a hard
        # `cpus: <n>` — a CFS quota. 84 of the 89 TB2 tasks declare `cpus = 1`,
        # so every past Docker trial ran the agent under a 1-CPU quota no matter
        # how wide a cpuset we pinned: more cores measured as less throughput.
        # A task-authored `cpus` is a portability hint ("needs no more than
        # one"), not a measurement requirement, and CPU allocation here is
        # `pin()`'s job — the cpuset written by _write_resource_override is the
        # single source of truth. IGNORE makes Harbor emit no cpus/cpu-request
        # key at all (harbor/environments/base.py:_resource_value returns None,
        # so write_resources_compose_file omits it).
        #
        # Memory is deliberately left on AUTO: the task's memory_mb is a real
        # correctness constraint (an OOM changes the result, a slower core does
        # not), and _write_resource_override sets the same mem_limit anyway.
        #
        # AGENTSYSPERF_DOCKER_CPU_LIMIT=1 opts back into the task's declared `cpus`
        # as a hard CFS limit (LIMIT), which is what image-mode sandbox pods get as
        # `limits.cpu` from the same task.toml value. Use it for a Docker-vs-
        # Kubernetes comparison; otherwise the two runs differ in CPU envelope.
        cpu_policy = (
            ResourceMode.LIMIT
            if os.environ.get("AGENTSYSPERF_DOCKER_CPU_LIMIT", "").strip().lower()
            in ("1", "true", "yes")
            else ResourceMode.IGNORE
        )
        self._harbor_env = EnvironmentFactory.create_environment(
            type=EnvironmentType.DOCKER,
            environment_dir=task.paths.environment_dir,
            environment_name=task.name,
            session_id=self.session_id,
            trial_paths=trial_paths,
            task_env_config=task.config.environment,
            cpu_enforcement_policy=cpu_policy,
            **extra_compose_kwargs,
        )

        # Task-sized streams pre-pull images before timing and pass
        # force_build=False. The normal single-run path keeps the historical
        # force_build=True fallback. Harbor 0.8.0 requires this argument.
        logger.info(
            "Starting Harbor environment for %s (force_build=%s)...",
            task.name,
            self._force_build,
        )
        # Probed before the clock starts: see :func:`_docker_runtime`.
        runtime, runtime_version, runtime_binary = _docker_runtime()
        t0 = time.monotonic()
        error: Optional[BaseException] = None
        try:
            with span_step(self._span_sink, "provision"):
                await self._harbor_env.start(force_build=self._force_build)
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._record_provision(
                time.monotonic() - t0,
                (runtime, runtime_version, runtime_binary),
                task_id=task.name,
                error=error,
            )

        with span_step(self._span_sink, "stage"):
            await self._make_log_tree()
        logger.info(f"Harbor environment ready: {task.name}")

    def _record_provision(
        self,
        elapsed_s: float,
        runtime: Tuple[Optional[str], Optional[str], Optional[str]],
        *,
        task_id: str,
        error: Optional[BaseException],
    ) -> None:
        """Describe this environment's provisioning. Must not raise.

        Three fields deserve their values explained, because each could
        plausibly have been filled in with something wrong instead:

        ``warm_start`` is always False. Harbor's ``start()`` creates containers
        for this session_id every time — there is no pool to reuse, so a
        pre-existing execution context is not merely unobserved here, it does
        not exist. That is a fact about the backend, not a missing measurement.

        No stages. ``harbor_env.start()`` is one opaque call that internally
        pulls or builds an image and runs ``compose up``; the driver cannot see
        the boundary between them. Splitting it by guesswork — or emitting a
        single stage restating this duration — would manufacture detail the
        backend never provided, and a reader summing stages would double-count.
        The absent rows *are* the honest answer: image pull is unattributable on
        this path. (``docker events`` could supply it; deliberately out of scope.)

        ``outcome`` is never ``'deadline'``. Nothing on this path carries a
        timeout we set: a hung pull blocks until the daemon gives up, and
        reporting that as our expired deadline would invent a budget.
        """
        try:
            budget = self._budget
            self._provision = ProvisionFacts(
                backend="harbor",
                outcome="ok" if error is None else "failed",
                mode="build" if self._force_build else "prebuilt",
                warm_start=False,
                runtime=runtime[0],
                runtime_version=runtime[1],
                runtime_binary=runtime[2],
                duration_us=int(elapsed_s * 1_000_000),
                error_kind=type(error).__name__ if error is not None else None,
                error_text=str(error)[:2000] if error is not None else None,
                ready_gate="compose up returned",
                # Not a lookup: harbor talks to a daemon on this host, which is
                # why `net_counters` tags its readings the same way.
                node=socket.gethostname(),
                cpus_requested=(
                    float(len(budget.cpuset))
                    if budget is not None and budget.cpuset
                    else None
                ),
                memory_mb_requested=budget.memory_mb if budget is not None else None,
                payload={
                    "harbor_task_id": task_id,
                    "force_build": self._force_build,
                    "runtime_shim": runtime[2],
                },
            )
        except Exception:
            logger.debug("provisioning facts unavailable", exc_info=True)

    async def _make_log_tree(self) -> None:
        """Create the /logs tree the task's scripts write into.

        Harbor's test scripts redirect reward/CTRF output into /logs/verifier;
        without these dirs the script dies on the redirect, not the assertion.

        Note what is deliberately *not* done here: uploading the task's
        ``tests/``. The oracle is required for scoring — its absence once made
        every Harbor task score 0, because ``bash /tests/test.sh`` exited 127 in
        a freshly started container and ``_score`` treats a failed oracle as
        authoritative over the agent's own verdict — but staging it *before* the
        agent runs hands the agent the answer. SWE-bench's
        ``tests/config.json`` carries the gold patch, ``FAIL_TO_PASS`` and
        ``hints_text``. It is staged in the ``commit`` phase instead, which is
        also where Harbor itself puts it (inside ``Verifier.verify()``).
        """
        await self._harbor_env.exec(
            "mkdir -p /logs/verifier /logs/agent /logs/artifacts", timeout_sec=30,
        )

    async def stage(self, plan: Any) -> None:
        """Materialise a :class:`StagingPlan` in the Docker container.

        The Terminal-Bench Docker path does its own staging inline in
        ``start()`` and does not need this. It exists so a *plan* is a portable
        artifact: a benchmark that states what its tasks need (SWE-bench's
        repo under /testbed, Tau-bench's fixtures) can hand the same plan to
        either backend and get the same environment.
        """
        if self._harbor_env is None:
            raise RuntimeError("Harbor environment not started. Call start() first.")
        with span_step(self._span_sink, "stage"):
            await self._stage_plan(plan)

    async def _stage_plan(self, plan: Any) -> None:
        """The staging work itself; :meth:`stage` owns the span around it."""
        if plan.requires:
            probe = "; ".join(
                f"command -v {n} >/dev/null 2>&1 || echo {n}" for n in plan.requires
            )
            res = await self.exec(probe, timeout_sec=60.0)
            missing = [line.strip() for line in res.stdout.splitlines() if line.strip()]
            if missing:
                raise RuntimeError(
                    f"container image is missing required tooling: {', '.join(missing)}"
                )

        for local, remote in plan.uploads:
            await self._harbor_env.upload_dir(local, remote)
        for remote, content in plan.writes:
            # Harbor exposes no write-bytes call; a heredoc keeps it to one exec
            # and needs no local tempfile.
            text = content.decode() if isinstance(content, bytes) else content
            res = await self.exec(
                f"mkdir -p $(dirname {remote}) && cat > {remote} <<'ASP_EOF'\n"
                f"{text}\nASP_EOF",
                timeout_sec=60.0,
            )
            if res.return_code != 0:
                raise RuntimeError(f"staging write failed for {remote}: {res.stderr[:300]}")
        if plan.mkdirs:
            await self.exec(f"mkdir -p {' '.join(plan.mkdirs)}", timeout_sec=30.0)
        for cmd in plan.commands:
            res = await self.exec(cmd, timeout_sec=600.0)
            if res.return_code != 0:
                raise RuntimeError(
                    f"staging setup command failed: {cmd!r} exited {res.return_code}\n"
                    f"{(res.stderr or res.stdout)[:500]}"
                )

    async def stop(self) -> None:
        """Stop and clean up the Harbor environment."""
        if self._harbor_env is not None:
            try:
                await self._harbor_env.stop(delete=self._force_build)
            except Exception as e:
                logger.warning(f"Harbor env stop failed: {e}", exc_info=True)

        # Clean up trial dir
        if self._trial_dir and self._trial_dir.exists():
            import shutil
            try:
                shutil.rmtree(self._trial_dir, ignore_errors=True)
            except Exception:  # best-effort cleanup of the trial directory  # nosec B110
                pass

    async def exec(
        self,
        command: str,
        timeout_sec: float = 120.0,
        cwd: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> Any:  # Returns EnvironmentResult
        """Execute a command in the Harbor Docker container.

        ``env`` goes to Harbor's own ``exec(env=...)``, which passes it to
        ``docker exec -e`` — out of band, so the values never appear in any
        command line inside the container.

        Returns
        -------
        EnvironmentResult with stdout, stderr, return_code.
        """
        if self._harbor_env is None:
            raise RuntimeError("Harbor environment not started. Call start() first.")

        # Harbor's exec returns ExecResult (similar shape to EnvironmentResult)
        harbor_result = await self._harbor_env.exec(
            command=command,
            timeout_sec=timeout_sec,
            cwd=cwd,
            env=dict(env) if env else None,
        )

        # Convert Harbor's ExecResult to our EnvironmentResult
        from agentsysperf.benchmarks.environments.base import EnvironmentResult
        return EnvironmentResult(
            stdout=harbor_result.stdout or "",
            stderr=harbor_result.stderr or "",
            return_code=harbor_result.return_code,
        )

    async def net_counters(self) -> Optional[Any]:  # Optional[NetCounters]
        """Interface counters from inside the container. See SupportsNetCounters.

        Read with ``cat /proc/net/dev`` rather than ``docker stats`` because the
        container's own procfs is namespaced (it sees only its own veth) and one
        exec is cheaper than the stats stream. Returns None — never a zero — for
        a container that is not up, cannot be read, or has no procfs.

        Tagged with this box's hostname: this backend drives a local Docker
        daemon, so the container is always on the machine running the harness.
        """
        import socket

        from agentsysperf.benchmarks.environments.base import parse_proc_net_dev

        if self._harbor_env is None:
            return None
        try:
            res = await self.exec("cat /proc/net/dev", timeout_sec=15.0)
        except Exception:
            logger.debug("net_counters: exec failed", exc_info=True)
            return None
        if res.return_code != 0:
            return None
        return parse_proc_net_dev(res.stdout, host=socket.gethostname())

    async def cgroup_cpu_stats(self) -> Optional[Any]:  # Optional[CgroupCpuStats]
        """This container's own CPU accounting. See SupportsCgroupCpuStats.

        The single-node half of the dual-backend contract, and it is the *same*
        command the pod backend runs — deliberately, because a cgroup path
        formatted per backend (``system.slice/docker-<id>.scope`` here,
        ``kubepods.slice/…`` there) is how this layer would break silently on one
        of them. Read from inside the container, where ``/sys/fs/cgroup`` is its
        own cgroup, and neither path is ever constructed.

        Read here rather than via ``docker stats`` for three reasons, all of which
        matter: ``docker stats`` reports a *percentage* whose denominator you have
        to infer, it cannot express CFS throttling at all (no ``nr_throttled`` /
        ``throttled_usec``), and it is a daemon round trip per sample. The
        counters below are cumulative integrals, so two reads give an exact total.

        Requires cgroup v2 with a private cgroup namespace (Docker's default on a
        v2 host). On a cgroup-v1 host the parse finds no ``usage_usec`` and
        returns None, which is the honest outcome — not a zero.
        """
        import socket

        from agentsysperf.benchmarks.environments.base import (
            CGROUP_CPU_READ_CMD,
            parse_cgroup_cpu_stat,
        )

        if self._harbor_env is None:
            return None
        try:
            res = await self.exec(CGROUP_CPU_READ_CMD, timeout_sec=15.0)
        except Exception:
            logger.debug("cgroup_cpu_stats: exec failed", exc_info=True)
            return None
        # No return_code gate: the read command tolerates a missing file per line
        # (each `cat` is `2>/dev/null`), so a non-zero status can still carry a
        # usable cpu.stat. The parser decides, and returns None when it cannot.
        return parse_cgroup_cpu_stat(res.stdout, host=socket.gethostname())


def create_harbor_environment(
    task_path: Path,
    session_id: str,
    force_build: bool = True,
) -> HarborEnvironmentAdapter:
    """Factory function for creating Harbor environments.

    Used by the adapter when task.extra['harbor'] is present.
    """
    return HarborEnvironmentAdapter(
        task_path=task_path,
        session_id=session_id,
        force_build=force_build,
    )


__all__ = [
    "HarborEnvironmentAdapter",
    "create_harbor_environment",
    "sanitize_compose_project_name",
]
