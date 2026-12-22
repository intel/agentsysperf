#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Build per-task sandbox environments for ``agentsysperf run -e sandbox``.

The adapter calls ``environment_factory(task)`` once per task, which is the only
hook that sees both the task and the backend. That makes it the right place to
answer the two questions a pod needs answered:

* **which image** — the task's own declared image, so the environment the agent
  gets is the environment the benchmark defines (``provision='image'``);
* **what to stage** — the oracle and log tree the image does not carry.

Kept out of ``cli.py`` so it is testable without a cluster: nothing here talks
to Kubernetes, it only builds the config and plan a pod will later apply.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable, Optional

from agentsysperf.benchmarks.environments import exec_client
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
    resolve_router_url,
)
from agentsysperf.benchmarks.harbor_staging import (
    dockerfile_base_image,
    dockerfile_replay,
    harbor_staging_plan,
)

logger = logging.getLogger(__name__)


def _placement_nodes() -> list:
    """The nodes pods may be spread over, from ``$AGENTSYSPERF_STREAM_NODES``.

    Empty (the default) means *keep pinning to a single node* — whatever
    ``$AGENTSYSPERF_STREAM_NODE`` says — so an unset variable reproduces today's
    behaviour and today's numbers exactly.

    **Why spreading is worth a knob at all.** ``image_ready`` grows 2.56× with
    concurrency and the growth is *per node*: the same N=8 burst costs 13.4 s on one
    node and **8.1 s spread over two** (a bare pod with no initContainer grows only
    1.67× and does not care how it is spread, which is how the per-node part was
    isolated). So placement is the single largest measured lever on the dominant
    term — and unlike `--launch-stagger` it costs no serial ramp.

    **Placement is provenance, not tuning.** It decides which silicon a number
    describes, so a spread run must never be compared against a pinned one without
    saying so. ``environment_provisions.node`` already records the executing node per
    provision, so the evidence is there to tell them apart.
    """
    raw = os.environ.get("AGENTSYSPERF_STREAM_NODES", "").strip()
    if not raw:
        return []
    nodes = [n.strip() for n in raw.split(",") if n.strip()]
    if not nodes:
        raise ValueError(
            f"AGENTSYSPERF_STREAM_NODES={raw!r} parsed to no node names; unset it to "
            f"pin to a single node"
        )
    return nodes


def _node_for_run(run_id: str, nodes: list, fallback: str) -> str:
    """Pick a node for *run_id*, round-robin by its slot index.

    Keyed on the **slot index** (``…_s<slot>_<task>``), not on a counter and not on a
    hash of the task. Two reasons, and both matter:

    * A counter cannot work. Workers are ``mp spawn``ed, so each holds its own copy of
      this factory — a per-factory counter would start at 0 in every worker and send
      every concurrently-provisioning pod to the same node, which is the opposite of
      the intent.
    * The slot index is what is *concurrent*. Spreading by slot puts the pods that
      exist at the same moment on different nodes, which is precisely the contention
      being relieved; spreading by task id would scatter sequential pods and leave
      concurrent ones co-located.

    Deterministic, so a re-run of the same point places identically and the two are
    comparable.
    """
    if not nodes:
        return fallback
    m = re.search(r"_s(\d+)_", run_id or "")
    if m is None:
        # No slot index (e.g. `agentsysperf run`, which is serial): first node, not a
        # random one, so the choice is still reproducible.
        return nodes[0]
    return nodes[int(m.group(1)) % len(nodes)]


def _selected_transport() -> str:
    """The exec transport: ``$AGENTSYSPERF_SANDBOX_TRANSPORT``, default ``httpx``.

    An env var and not a CLI flag, mirroring ``backends.default_backend()``: the
    wire requests are byte-identical between transports, so the only thing this
    changes is **driver CPU per ``/execute``** — which is what makes it a
    measurement knob. `httpx` stays the default so every existing caller keeps
    exactly today's cost.

    Two refusals rather than a silent fallback. An unknown name is a typo, and
    quietly serving `httpx` for `AGENTSYSPERF_SANDBOX_TRANSPORT=aoihttp` would
    publish one transport's cost under the other's name. An unavailable name is
    refused for the same reason: `aiohttp` is not in ``pyproject.toml`` (it is
    here transitively via kubernetes/litellm), so it can genuinely be missing,
    and discovering that mid-run would abandon the comparison halfway.
    """
    from agentsysperf.benchmarks.environments import exec_client

    name = os.environ.get("AGENTSYSPERF_SANDBOX_TRANSPORT", "httpx").strip().lower()
    if name not in ("httpx", "aiohttp"):
        raise ValueError(
            f"unknown AGENTSYSPERF_SANDBOX_TRANSPORT={name!r}; expected "
            f"'httpx' or 'aiohttp'"
        )
    if not exec_client.transport_available(name):
        raise RuntimeError(
            f"transport {name!r} is not importable in this interpreter; install it "
            f"or unset AGENTSYSPERF_SANDBOX_TRANSPORT to use httpx"
        )
    if name != "httpx":
        logger.info("sandbox exec transport = %s (default httpx)", name)
    return name


def harbor_handle(task: Any) -> Optional[Any]:
    """Return a task's Harbor handle, whichever nesting it arrived in.

    ``list_tasks()`` stashes the source TerminalBenchTask under
    ``extra["raw"]``, so the handle usually lives at
    ``extra["raw"].extra["harbor"]`` rather than ``extra["harbor"]``. Checking
    only the outer location is the bug that once silently fell back to host
    execution and let a task's install steps corrupt the driver's virtualenv.
    """
    extra = getattr(task, "extra", None) or {}
    handle = extra.get("harbor")
    if handle is not None:
        return handle
    raw = extra.get("raw")
    return (getattr(raw, "extra", None) or {}).get("harbor")


def _base_image_fallback(
    task: Any, task_path: Any, *, abort: bool
) -> tuple[str, bool]:
    """Resolve a task with no ``docker_image`` to its Dockerfile's base image.

    Returns ``(image, replay)``. SWE-bench Verified declares no ``docker_image``
    at all — its image is named only in ``FROM swebench/sweb.eval.x86_64.…`` —
    and two ``RUN`` steps on top of it are load-bearing (``tests/test.sh``
    invokes ``uv run``). Provisioning the base image and replaying those steps
    is the only way a pod can run the task; a pod cannot build a Dockerfile.

    The environment this produces is *not* byte-identical to a built image (the
    steps run at pod start, not at build time), so it is logged at WARNING
    rather than silently substituted.
    """
    base = dockerfile_base_image(task_path)
    if not base:
        return "", False
    try:
        commands = dockerfile_replay(task_path)
    except RuntimeError as e:
        if abort:
            raise
        logger.warning(
            "task %s declares no docker_image and its Dockerfile is not "
            "replayable, falling back to the warm pool (which cannot score it): "
            "%s", getattr(task, "id", task), e,
        )
        return "", False
    logger.warning(
        "task %s declares no docker_image; provisioning its Dockerfile's base "
        "image %s and replaying %d RUN step(s) at pod start",
        getattr(task, "id", task), base, len(commands),
    )
    return base, True


def make_sandbox_environment_factory(
    *,
    router_url: str = "",
    router_token: str = "",
    provision: str = "auto",
    node: str = "",
    warmpool: str = "python-pool",
    run_group: str = "",
) -> Callable[..., SandboxPodEnvironment]:
    """Return an ``environment_factory`` for the Terminal-Bench adapter.

    Parameters
    ----------
    provision:
        ``image`` runs the task's declared image (scorable, ~6 s to ready),
        ``pool`` claims a generic warm pod (0.08–0.21 s, no task tooling), and
        ``auto`` picks ``image`` when an image is resolvable and falls back to
        ``pool`` when it is not — which is what makes this reusable for
        benchmarks that have no per-task image. "Resolvable" means the task's
        declared ``docker_image`` or, failing that, its Dockerfile's base image
        plus replayed ``RUN`` steps (see :func:`_base_image_fallback`).
    node:
        Pin pods to one node. Placement has to be deterministic or the numbers
        are not comparable between runs.
    """
    if provision not in ("auto", "pool", "image"):
        raise ValueError(
            f"provision must be auto|pool|image, got {provision!r}"
        )

    return _SandboxEnvironmentFactory(
        router_url=router_url, router_token=router_token,
        provision=provision, node=node, warmpool=warmpool,
        run_group=run_group,
    )


class _SandboxEnvironmentFactory:
    """A picklable ``environment_factory``.

    A module-level class rather than a closure because ``run-streams`` spawns its
    workers with ``mp.get_context("spawn")`` and ships the RunConfig — including
    ``adapter_kwargs['environment_factory']`` — across that boundary. A closure
    cannot be pickled, so the sandbox stream backend failed with ``Can't get local
    object 'make_sandbox_environment_factory.<locals>.factory'``. Plain attributes
    only, for the same reason the StreamBackend instances carry none.
    """

    def __init__(self, *, router_url: str, router_token: str, provision: str,
                 node: str, warmpool: str, run_group: str = "") -> None:
        self.router_url = router_url
        self.router_token = router_token
        self.provision = provision
        self.node = node
        #: Spread placement pool. Resolved at CONSTRUCTION time, in the parent, so every
        #: spawned worker inherits the same list and the round-robin is consistent
        #: across processes — reading the env var inside each worker would work too,
        #: but this keeps the decision in one place and pickles as plain strings.
        self.placement_nodes = _placement_nodes()
        self.warmpool = warmpool
        #: Shared by every task of one run-streams point; see
        #: ``SandboxEnvironmentConfig.run_group``. Plain string, so the instance
        #: stays picklable across the ``spawn`` boundary.
        self.run_group = run_group
        #: Prefetch hand-off slot: ``{run_id: already-started SandboxPodEnvironment}``.
        #: A worker that provisioned a pod ahead of time parks it here, keyed by
        #: the run id it built it for, and the adapter's ordinary
        #: ``factory(task, run_id=...)`` call collects it. Empty dict by default,
        #: so an instance that never prefetches behaves exactly as before — and it
        #: stays picklable because it is empty at spawn time (each worker gets its
        #: own copy and only ever populates its own).
        self.prefetched: dict = {}
        # Here and in __setstate__: before any task in every process that builds
        # pods from this factory. See exec_client.warm.
        exec_client.warm()

    def __setstate__(self, state: dict) -> None:
        # A run-streams worker gets this factory by unpickling it at spawn, before
        # its first task.
        self.__dict__.update(state)
        exec_client.warm()

    def take_prefetched(self, run_id: str):
        """Pop a pre-provisioned environment for *run_id*, or ``None``.

        Separate from ``__call__`` so the prefetching side and the consuming side
        are both explicit at their call sites — a factory that silently returned a
        different object depending on hidden state would be the harder thing to
        debug when a pod turns up attached to the wrong task.
        """
        return self.prefetched.pop(run_id, None)

    def __call__(self, task: Any, run_id: str = "") -> SandboxPodEnvironment:
        # Prefetch: if a lookahead already built and started a pod for this run id,
        # hand that back instead of constructing a second one. `start()` is
        # idempotent, so the adapter's own `_start_environment` becomes a no-op
        # and the provision it already paid for stays recorded on the object.
        if run_id:
            warm = self.prefetched.pop(run_id, None)
            if warm is not None:
                logger.info("sandbox env for %s: using pre-provisioned pod (prefetch)",
                            getattr(task, "id", "?"))
                return warm
        # Bind the configured values locally so the body below is unchanged
        # from the original closure — a pure relocation, not a rewrite.
        router_url = self.router_url
        router_token = self.router_token
        provision = self.provision
        # Spread across nodes when asked, else keep pinning exactly as before.
        node = _node_for_run(run_id, self.placement_nodes, self.node)
        warmpool = self.warmpool
        handle = harbor_handle(task)
        plan = None
        image = ""
        replay = False

        if handle is not None:
            if provision in ("auto", "image"):
                from agentsysperf.benchmarks.terminal_bench.prebuild import (
                    docker_image_for_task_path,
                )
                image = docker_image_for_task_path(handle.task_path)
                if not image:
                    image, replay = _base_image_fallback(
                        task, handle.task_path, abort=provision == "image"
                    )
            plan = harbor_staging_plan(handle.task_path, replay_dockerfile=replay)

        mode = provision
        if provision == "auto":
            mode = "image" if image else "pool"
            if mode == "pool":
                # abort-don't-degrade: `auto` silently landing on `pool` used to
                # be a bare INFO line, so an unscorable pod looked like a normal
                # run. A pool pod is generic (no task tooling) and CANNOT score a
                # benchmark that needed its image. Say so loudly; pass
                # --sandbox-provision image to make this a hard failure instead.
                logger.warning(
                    "task %s resolved to no docker image, so provision=auto fell "
                    "back to the warm pool: a generic pod with NO task tooling "
                    "that CANNOT score this benchmark. Use --sandbox-provision "
                    "image to require a scorable environment (it aborts rather "
                    "than degrading).",
                    getattr(task, "id", "?"),
                )
        if mode == "image" and not image:
            raise RuntimeError(
                f"task {getattr(task, 'id', task)!r} declares no docker_image and "
                "its Dockerfile names no single base image, so "
                "--sandbox-provision image cannot run it. Use "
                "--sandbox-provision pool only for benchmarks whose payload is "
                "files plus the runtime image's own tooling."
            )

        config = SandboxEnvironmentConfig(
            router_url=router_url,
            router_token=router_token,
            warmpool=warmpool,
            provision=mode,
            image=image,
            node=node,
            # Size the pod the way the task declares, matching what the runc
            # streams path gives a Docker container.
            cpus=getattr(task, "cpu_budget", None) or None,
            memory_mb=getattr(task, "memory_mb", None) or None,
            name_hint=str(getattr(task, "id", "") or ""),
            # Run identity as labels, so cleanup selects at the apiserver
            # instead of listing the whole namespace and filtering in Python.
            run_id=run_id,
            run_group=self.run_group,
            # Which HTTP library carries /execute. Env-selected in the
            # `default_backend()` shape rather than a CLI flag, because the wire
            # requests are byte-identical either way — the only thing that changes
            # is driver CPU per request, so this is a measurement knob, not a
            # behaviour one.
            transport=_selected_transport(),
        )
        # Here, not in start(): this call precedes the task's admit phase, and the
        # lookup (Kubernetes client + SDK import, ~0.24 s in-pod) is not admit work.
        config.router_url = resolve_router_url(config.router_url)
        logger.info(
            "sandbox env for %s: provision=%s image=%s staging=%s",
            getattr(task, "id", "?"), mode, image or "-",
            plan.describe() if plan else "nothing",
        )
        return SandboxPodEnvironment(config, plan=plan)



__all__ = ["make_sandbox_environment_factory", "harbor_handle"]
