#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A Kubernetes agent-sandbox pod as a Harbor ``BaseEnvironment``.

Harbor ships ~25 environment providers (docker, gke, ack, openshift, e2b,
modal, hf_sandbox, …) and none of them speaks to `agent-sandbox
<https://github.com/kubernetes-sigs/agent-sandbox>`_, the upstream Kubernetes
sandbox API this project measures. This class is that provider, written to
Harbor's abstract surface so Harbor's own machinery — ``Verifier`` first, the
oracle agent and artifact collection next — runs against a pod without knowing
it is one. It is deliberately shaped for an eventual upstream contribution:
everything below is either Harbor's contract or the sandbox runtime's, with no
AgentSysPerf concepts in the signatures.

**It is a facade, not a second backend.** The pod is provisioned, staged,
measured and torn down by
:class:`~agentsysperf.benchmarks.environments.sandbox.SandboxPodEnvironment`,
which this class wraps. That is a measurement requirement, not convenience: the
span convention attributes ``admit/provision``, ``admit/stage`` and
``commit/stage`` from inside that class, one pod per task, and a duplicate exec
path would either double-provision or drift. Constructed via :meth:`attach` the
facade *borrows* a started pod and its ``start``/``stop`` are no-ops; the
``owns_pod=True`` path exists so a future upstream version can provision on its
own without a second implementation of exec, upload or download.

Four contract details that are not obvious from Harbor's side:

* **``capabilities.mounted`` is False**, and truthfully so — a pod has no bind
  mount to the host. ``Verifier.verify()`` reads that flag and therefore
  *downloads* ``/logs/verifier`` to ``trial_paths.verifier_dir``. That is the
  whole reason delegation is worth doing: the host gets the CTRF results,
  ``test-stdout.txt`` and the reward files as trial artifacts, where the
  hand-rolled path got one ``cat reward.txt``.
* **The runtime's file API is jailed to ``/app`` in both directions**, so
  downloads cannot name ``/logs/verifier``. :meth:`download_dir` goes through
  the pod's ``fetch_dir``, which tars the tree into ``/app`` first and reads it
  back. Uploads reuse the pod's existing staging path, so a tests upload lands
  inside the ``commit/stage`` sub-span exactly as the legacy oracle staging did.
* **Harbor's ``Verifier`` passes no ``timeout_sec``** to ``exec``, and the pod's
  own default is 120 s — which would truncate SWE-bench's 3000 s verification
  and record a harness timeout as a benchmark result. ``exec_timeout_sec``
  carries the task's ``[verifier].timeout_sec`` in as the default.
* **Only root can be honoured.** The sandbox runtime's ``/execute`` takes a
  command and nothing else; there is no user to switch to. Harbor's
  ``hf_sandbox`` provider logs a debug line and runs as the container user
  anyway. This one raises: a verifier told to drop privileges and silently kept
  at root produces a verdict for a run that never happened as specified.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.definition import require_agent_environment_definition
from harbor.environments.tar_transfer import extract_dir_from_bytes

from agentsysperf.benchmarks.staging import StagingPlan

logger = logging.getLogger(__name__)

#: Harbor allows third-party environments any type string.
ENVIRONMENT_TYPE = "agent-sandbox"

#: The users this backend can actually run a command as. See the module note.
_ROOT_USERS = frozenset({"root", "0"})


class AgentSandboxEnvironment(BaseEnvironment):
    """Harbor environment backed by an agent-sandbox pod.

    Parameters
    ----------
    pod:
        A :class:`SandboxPodEnvironment`. Must already be started when
        ``owns_pod`` is False.
    owns_pod:
        Whether :meth:`start` / :meth:`stop` drive the pod's lifecycle. False
        when the pod belongs to the measured run (see :meth:`attach`).
    exec_timeout_sec:
        Default per-exec timeout, used when Harbor passes none.

    Remaining keyword arguments are Harbor's (``environment_dir``,
    ``environment_name``, ``session_id``, ``trial_paths``, ``task_env_config``,
    …) and are forwarded unchanged.
    """

    def __init__(
        self,
        *,
        pod: Any,
        owns_pod: bool = True,
        exec_timeout_sec: Optional[float] = None,
        polled_exec: bool = False,
        **kwargs: Any,
    ) -> None:
        # Set before super().__init__: it runs the capability validators, which
        # read `capabilities`, and _validate_definition.
        self._pod = pod
        self._owns_pod = owns_pod
        self._exec_timeout_sec = exec_timeout_sec
        #: Long commands run detached and polled (SandboxPodEnvironment._exec_polled),
        #: so no request outlives a router's wait for an answer. Set by the verifier
        #: and by Terminus-2. Whether the pod takes it is asked once, here, and not on
        #: each command.
        self._polled_exec = polled_exec and _accepts_polled(pod.exec)
        super().__init__(**kwargs)

    @classmethod
    def attach(
        cls,
        pod: Any,
        *,
        task: Any,
        trial_paths: Any,
        session_id: str,
        exec_timeout_sec: Optional[float] = None,
        polled_exec: bool = False,
    ) -> "AgentSandboxEnvironment":
        """Wrap an already-started pod for a Harbor *task*.

        The task's baseline network policy is passed through so Harbor's own
        validator decides whether this provider may run the task at all. A pod
        on this cluster has public egress and no allowlist enforcement, and
        ``capabilities`` says so — a task that demands ``no-network`` is
        rejected here rather than scored under a policy nobody applied.
        """
        return cls(
            pod=pod,
            owns_pod=False,
            exec_timeout_sec=exec_timeout_sec,
            polled_exec=polled_exec,
            environment_dir=task.paths.environment_dir,
            environment_name=task.name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task.config.environment,
            network_policy=task.config.environment.resolve_baseline(),
        )

    # ─── Harbor contract: identity ───────────────────────────────────

    @staticmethod
    def type() -> str:
        return ENVIRONMENT_TYPE

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        """All-False is the honest answer for this backend today.

        ``mounted=False`` is load-bearing (it is what makes ``Verifier``
        download the verifier dir). The rest are absent capabilities, not
        untested ones: the pod template sets no GPU, the cluster's
        NetworkPolicy is not per-sandbox, and the image is Linux.
        """
        return EnvironmentCapabilities()

    def _validate_definition(self) -> None:
        require_agent_environment_definition(
            self.environment_dir,
            docker_image=self.task_env_config.docker_image,
        )

    # ─── Harbor contract: lifecycle ──────────────────────────────────

    async def start(self, force_build: bool) -> None:
        """Start the pod, or do nothing when it is borrowed.

        ``force_build`` has no meaning here: a pod runs a prebuilt image and
        this backend never builds one.
        """
        if not self._owns_pod:
            return
        await self._pod.start()

    async def stop(self, delete: bool) -> None:
        """Release the pod, or do nothing when it is borrowed."""
        if not self._owns_pod:
            return
        await self._pod.stop()

    # ─── Harbor contract: exec ───────────────────────────────────────

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        """Run *command* in the pod. See the module note on users and timeouts."""
        resolved_user = self._resolve_user(user)
        if (
            resolved_user is not None
            and str(resolved_user).strip() not in _ROOT_USERS
        ):
            raise RuntimeError(
                f"{ENVIRONMENT_TYPE} cannot run a command as {resolved_user!r}: the "
                "sandbox runtime's /execute API accepts a command and nothing "
                "else, so there is no user to switch to. Running as root instead "
                "would report a result for a run that never happened as "
                "specified."
            )
        # Caller's timeout, else this facade's task-derived default, else the
        # pod's own. `float(timeout_sec) if timeout_sec else self._exec_timeout_sec`
        # collapsed the last two: with no task timeout it passed an explicit None,
        # which overrode the pod's default rather than deferring to it.
        resolved_timeout = (
            float(timeout_sec) if timeout_sec else self._exec_timeout_sec
        )
        kwargs = {"cwd": cwd, "env": self._merge_env(env)}
        if resolved_timeout is not None:
            kwargs["timeout_sec"] = resolved_timeout
        if self._polled_exec:
            kwargs["polled"] = True
        result = await self._pod.exec(command, **kwargs)
        return ExecResult(
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.return_code,
        )

    # ─── Harbor contract: file transfer ──────────────────────────────

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        """Upload one file, preserving its mode bits (tar, not a byte write)."""
        await self._pod.stage(
            StagingPlan(uploads=((Path(source_path), target_path),))
        )

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Upload a tree so its *contents* appear in ``target_dir``.

        Same semantics as Harbor's Docker provider, and the same code path the
        legacy oracle staging used — one gzipped tar unpacked at ``/``.
        """
        await self._pod.stage(
            StagingPlan(uploads=((Path(source_dir), target_dir),))
        )

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        data = await self._pod.fetch_file(source_path)
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_bytes, data)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        data = await self._pod.fetch_dir(source_dir)
        await asyncio.to_thread(extract_dir_from_bytes, data, Path(target_dir))


__all__ = ["ENVIRONMENT_TYPE", "AgentSandboxEnvironment"]


def _accepts_polled(fn: Any) -> bool:
    """Whether a pod's ``exec`` takes ``polled`` (SandboxPodEnvironment does; other pods may not)."""
    import inspect

    try:
        return "polled" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
