#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The three engines core ships. Every heavy import is inside ``bind`` or ``__call__``."""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional

from agentsysperf.engines import EngineBinding, EngineContext, EngineError


class HostEnvironmentFactory:
    """Picklable. A :class:`StandaloneEnvironment` for tasks that declare no container.

    A task that names an image is refused rather than run on this machine's shell:
    that fallback once let an agent ``pip install`` into the harness's own venv.
    """

    def __call__(self, task: Any, run_id: str = "") -> Any:
        from agentsysperf.benchmarks.harbor_adapter import HarborAdapter

        if HarborAdapter._harbor_handle(task) is not None:
            raise EngineError(f"task {getattr(task, 'id', task)!r} declares a container; engine "
                              "'host' would run its commands on this machine. Use docker or k8s-sandbox.")
        from agentsysperf.benchmarks.environments.base import StandaloneEnvironment

        return StandaloneEnvironment()


class HostEngine:
    """This machine, no container. For benchmarks whose tasks declare none."""

    name = "host"
    commands = ("run",)
    options = ()

    def bind(self, ctx: EngineContext) -> EngineBinding:
        if ctx.benchmark:
            from agentsysperf.run_driver import benchmark_takes_engine

            if benchmark_takes_engine(ctx.benchmark):
                # Every Harbor task carries its container; the factory would refuse each
                # one after the run had started, so refuse the run instead.
                raise EngineError(f"benchmark {ctx.benchmark!r} runs each task in its own container; "
                                  "engine 'host' would run those commands on this machine. "
                                  "Use docker or k8s-sandbox.")
        return EngineBinding(self.name, HostEnvironmentFactory(), None)


class DockerEngine:
    """Harbor's Docker environment per task (the adapter's built-in path) + Docker gates."""

    name = "docker"
    commands = ("run", "run-streams")
    options = ()

    def bind(self, ctx: EngineContext) -> EngineBinding:
        backend = None
        if ctx.command == "run-streams":
            from agentsysperf.streams.backends import DockerStreamBackend

            backend = DockerStreamBackend()
        return EngineBinding(self.name, None, backend)


_PROVISION_REQUIRED = (
    "The k8s-sandbox engine needs --sandbox-provision or AGENTSYSPERF_STREAM_PROVISION "
    "set to `image` or `pool` (got {got!r}).\n"
    "  image — each task's own image: runs the agent and scores it\n"
    "  pool  — a generic warm pod: measures claim/provisioning only; "
    "Terminal-Bench tasks cannot execute there (no bash, read-only /)"
)
_POOL_CANNOT_SCORE = (
    "pool provisioning cannot execute Terminal-Bench (pool pods have no bash and are uid "
    "1000 with a read-only /): every task will error after its claim, so only admission "
    "and provisioning are measured. Use --sandbox-provision image (or "
    "AGENTSYSPERF_STREAM_PROVISION=image) for a run that executes and scores the agent."
)


def stream_provision(environ: Mapping[str, str] = os.environ, flag: Optional[str] = None) -> str:
    """The provisioning mode this engine uses for ``run-streams``: ``--sandbox-provision``
    when given, else ``AGENTSYSPERF_STREAM_PROVISION``.

    Shared with the CLI, which must know before binding whether the tasks will boot from
    their own images (the shipped image screen applies then).
    """
    if flag and flag.strip():
        return flag.strip().lower()
    return environ.get("AGENTSYSPERF_STREAM_PROVISION", "").strip().lower()


class K8sSandboxEngine:
    """Agent-sandbox pods through the router (the Intel Agent Toolkit path)."""

    name = "k8s-sandbox"
    commands = ("run", "run-streams")
    options = ("sandbox_router", "sandbox_provision", "sandbox_node")

    def bind(self, ctx: EngineContext) -> EngineBinding:
        # Called through the module attribute, so tests that stub it keep binding.
        from agentsysperf.benchmarks.terminal_bench import sandbox_factory

        env, opt = os.environ, ctx.options
        if ctx.command == "run":
            # Each task gets its own pod, built from its own image and staged with
            # its own oracle — a single shared config cannot express that.
            factory = sandbox_factory.make_sandbox_environment_factory(
                router_url=opt.get("sandbox_router") or env.get("SANDBOX_ROUTER_URL", ""),
                # Not carried on the (pickled) factory: SandboxEnvironmentConfig reads
                # SANDBOX_ROUTER_TOKEN from the environment when this is empty.
                router_token="",
                provision=opt.get("sandbox_provision") or "auto",
                # Flag over env: a chart Job sets AGENTSYSPERF_STREAM_NODE from the
                # contract's sandbox nodes, so a plain run lands where a ladder does.
                node=opt.get("sandbox_node") or env.get("AGENTSYSPERF_STREAM_NODE", ""),
            )
            return EngineBinding(self.name, factory, None)

        from agentsysperf.streams.backends import SandboxStreamBackend

        # `pool` is the default because it is what the backend's capacity and
        # preflight gates actually measure (ready replicas, pod cpusets). `image`
        # scores — pool pods are uid 1000 with a read-only `/`, so harbor's Verifier
        # cannot create /logs/verifier there — but it claims no pool, which makes
        # those gates describe something the run does not use. Choosing is therefore
        # a real trade, so it is explicit rather than defaulted silently — which the
        # code now enforces: it used to default to `pool` anyway, and a pool run of
        # Terminal-Bench executes no agent at all (every task errors on the pool
        # image's missing `bash`), so an unset variable produced a run that
        # measured nothing and still looked like one.
        provision = stream_provision(env, opt.get("sandbox_provision"))
        if provision not in ("pool", "image"):
            raise EngineError(_PROVISION_REQUIRED.format(got=provision or "nothing"))
        backend = SandboxStreamBackend(pool=env.get("AGENTSYSPERF_STREAM_POOL", "").strip(),
                                       provision=provision)
        pool = backend.pool()          # resolved once: the gates and the factory name one pool
        factory = sandbox_factory.make_sandbox_environment_factory(
            router_url=env.get("SANDBOX_ROUTER_URL", ""),
            router_token="",           # read from the environment in each worker, as above
            provision=provision,
            node=env.get("AGENTSYSPERF_STREAM_NODE", ""),
            warmpool=pool,
            # Every task of this ladder point shares this group label, so a
            # final sweep can find the point's leaks with one selector instead of
            # a namespace-wide read. Per-task run ids are stamped separately by
            # the adapter.
            run_group=ctx.run_id,
        )
        return EngineBinding(
            self.name, factory, backend,
            banner=f"stream backend=sandbox pool={pool} provision={provision}",
            warnings=(_POOL_CANNOT_SCORE,) if provision == "pool" else (),
        )
