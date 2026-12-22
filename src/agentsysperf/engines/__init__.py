#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Execution engines: one name for where a task runs and for the gates that admit it.

An engine answers two questions that used to be answered separately:

* **per task** -- which ``environment_factory(task, run_id=)`` builds the
  :class:`~agentsysperf.benchmarks.environments.base.EnvironmentBackend` the agent's
  commands run in (``None`` = the adapter's own Harbor-Docker path);
* **per concurrent run** -- which :class:`~agentsysperf.streams.backends.StreamBackend`
  answers capacity, preflight, image preparation and cleanup for ``run-streams``.

They were chosen by two different reads of ``AGENTSYSPERF_STREAM_BACKEND`` and paired
by hand in ``cli.py``; with only the backend set, the gates ran against the pod cluster
while every task still tried Docker. :meth:`Engine.bind` returns both from one object,
so they cannot disagree.

Selection: ``--engine`` and ``--environment`` (``run`` only) > ``$AGENTSYSPERF_ENGINE``
and ``$AGENTSYSPERF_STREAM_BACKEND`` (``run-streams`` only) > ``docker``. Two inputs at
the same tier that name different engines are refused, and so is an unknown name.
The pre-2.0 spellings are accepted silently throughout 2.x.

Built-ins (``host``, ``docker``, ``k8s-sandbox``) are resolved from this module even
when the installed metadata predates the entry-point group, so a stale editable
install still runs. Third-party engines register under ``agentsysperf.engines``.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple, runtime_checkable

from agentsysperf.protocols import ENTRY_POINT_ENGINES

#: ``(task, run_id="") -> EnvironmentBackend``. Must be picklable: run-streams ships it
#: across ``mp.get_context("spawn")`` inside ``RunConfig.adapter_kwargs``.
EnvironmentFactory = Callable[..., Any]

DEFAULT_ENGINE = "docker"
ENGINE_ENV = "AGENTSYSPERF_ENGINE"
#: Pre-2.0 name of :data:`ENGINE_ENV`, read by ``run-streams`` only (where it always was).
LEGACY_STREAM_ENV = "AGENTSYSPERF_STREAM_BACKEND"
#: Version of the ``runs.metadata["engine"]`` block. Fields are only ever added.
METADATA_SCHEMA = "engine/v1"

#: Pre-2.0 spellings. Selection only: stored rows keep their own strings
#: (``StreamBackend.name`` = "sandbox", ``ProvisionFacts.backend`` = "k8s_sandbox").
LEGACY_ALIASES: Dict[str, str] = {"sandbox": "k8s-sandbox", "pods": "k8s-sandbox", "k8s": "k8s-sandbox"}

_BUILTIN: Dict[str, str] = {
    "host": "agentsysperf.engines.builtin:HostEngine",
    "docker": "agentsysperf.engines.builtin:DockerEngine",
    "k8s-sandbox": "agentsysperf.engines.builtin:K8sSandboxEngine",
}


class EngineError(ValueError):
    """Engine selection or configuration refused before any work started (CLI exit 2)."""


@dataclass(frozen=True)
class EngineContext:
    command: str                                   # "run" | "run-streams"
    run_id: str = ""                               # run-streams: the ladder point's base id
    options: Mapping[str, Any] = field(default_factory=dict)   # engine flags; None = not given
    benchmark: str = ""                            # run: the -b value; "" = not known


@dataclass(frozen=True)
class EngineBinding:
    """The pair, built once. Both members must be picklable."""

    engine: str
    environment_factory: Optional[EnvironmentFactory]
    stream_backend: Optional[Any]                  # a StreamBackend; None for "run"
    banner: str = ""
    warnings: Tuple[str, ...] = ()
    #: Set by :func:`bind`, never by an engine: how this run named the engine.
    selected_by: str = "library"

    def metadata(self) -> Dict[str, str]:
        """The ``runs.metadata["engine"]`` block. Names no secret and no address."""
        return {"schema": METADATA_SCHEMA, "name": self.engine, "selected_by": self.selected_by}


@runtime_checkable
class Engine(Protocol):
    name: str
    #: Commands this engine can bind for; run-streams needs a StreamBackend.
    commands: Tuple[str, ...]
    #: Keys of ``EngineContext.options`` it consumes; any other given option is refused.
    options: Tuple[str, ...]

    def bind(self, ctx: EngineContext) -> EngineBinding: ...


@dataclass(frozen=True)
class EngineChoice:
    name: str
    source: str            # "--engine" | "--environment" | ENGINE_ENV | LEGACY_STREAM_ENV | "default"


def _claims() -> Dict[str, Tuple[str, ...]]:
    """``{name: (target, ...)}`` -- built-ins first, then every entry point. Imports nothing.

    A plugin registered under an alias claims the canonical name, so it collides with
    the built-in instead of being silently unreachable behind the alias.
    """
    from importlib.metadata import entry_points

    claims: Dict[str, list] = {name: [target] for name, target in _BUILTIN.items()}
    for ep in entry_points(group=ENTRY_POINT_ENGINES):
        targets = claims.setdefault(LEGACY_ALIASES.get(ep.name, ep.name), [])
        if ep.value not in targets:                # core's own registration repeats _BUILTIN
            targets.append(ep.value)
    return {name: tuple(targets) for name, targets in claims.items()}


def installed_engines() -> Dict[str, str]:
    """``{name: "module:attr"}`` -- the built-ins plus every registered plugin. Imports nothing."""
    return {name: targets[0] for name, targets in _claims().items()}


def _target(name: str) -> str:
    claims = _claims()
    targets = claims.get(name)
    if not targets:
        raise EngineError(f"engine {name!r} is not installed; installed engines: {', '.join(sorted(claims))}")
    if len(targets) > 1:
        # Refused only when selected: which code ran under a recorded name must be certain,
        # but one bad install must not block the other engines.
        raise EngineError(f"engine {name!r} is registered more than once ({', '.join(targets)}); "
                          "uninstall the distribution that reuses the name")
    return targets[0]


def _canonical(raw: str, source: str) -> str:
    name = raw.strip().lower()
    name = LEGACY_ALIASES.get(name, name)
    known = installed_engines()
    if name not in known:
        raise EngineError(f"unknown {source}={raw!r}; installed engines: {', '.join(sorted(known))}")
    return name


def resolve_engine(command: str, *, engine: Optional[str] = None, environment: Optional[str] = None,
                   environ: Mapping[str, str] = os.environ) -> EngineChoice:
    """Which engine this invocation selected. Raises :class:`EngineError`; never guesses."""
    picked: list = []                              # (source, canonical) of the highest tier set
    if engine and engine.strip():
        picked.append(("--engine", _canonical(engine, "--engine")))
    if command == "run" and environment and environment.strip():
        picked.append(("--environment", _canonical(environment, "--environment")))
    if not picked:
        new = environ.get(ENGINE_ENV, "").strip()
        # The legacy variable never selected `run`'s environment; it still does not.
        old = environ.get(LEGACY_STREAM_ENV, "").strip() if command == "run-streams" else ""
        if new:
            picked.append((ENGINE_ENV, _canonical(new, ENGINE_ENV)))
        if old:
            picked.append((LEGACY_STREAM_ENV, _canonical(old, LEGACY_STREAM_ENV)))
    if not picked:
        return EngineChoice(DEFAULT_ENGINE, "default")
    if len({name for _, name in picked}) > 1:
        raise EngineError("conflicting engine selection: "
                          + ", ".join(f"{src} -> {name}" for src, name in picked))
    source, name = picked[0]
    return EngineChoice(name, source)


def load_engine(name: str) -> Engine:
    """Import and construct one engine. A plugin that fails to import is an error, not a skip."""
    from importlib import import_module

    target = _target(name)
    module, _, attr = target.partition(":")
    try:
        engine = getattr(import_module(module), attr)()
    except Exception as e:  # noqa: BLE001 -- surfaced with its cause, never swallowed
        raise EngineError(f"engine {name!r} ({target}) failed to load: {type(e).__name__}: {e}") from e
    if getattr(engine, "name", None) != name:
        raise EngineError(f"engine registered as {name!r} reports name {getattr(engine, 'name', None)!r}")
    return engine


def bind(name: str, ctx: EngineContext, *, selected_by: str = "library") -> EngineBinding:
    """Load *name* and bind it for *ctx*, enforcing the rules every engine shares."""
    engine = load_engine(name)
    if ctx.command not in engine.commands:
        raise EngineError(f"engine {name!r} does not support `{ctx.command}` "
                          f"(supports: {', '.join(engine.commands)})")
    stray = sorted(k for k, v in ctx.options.items() if v is not None and k not in engine.options)
    if stray:
        flags = ", ".join("--" + k.replace("_", "-") for k in stray)
        raise EngineError(f"{flags} {'does' if len(stray) == 1 else 'do'} not apply to engine {name!r}")
    binding = engine.bind(ctx)
    if binding.engine != name:
        raise EngineError(f"engine {name!r} returned a binding for {binding.engine!r}")
    if ctx.command == "run-streams" and binding.stream_backend is None:
        raise EngineError(f"engine {name!r} returned no stream backend for run-streams")
    return dataclasses.replace(binding, selected_by=selected_by)


def bind_selected(command: str, *, run_id: str = "") -> EngineBinding:
    """Resolve from the environment only and bind -- for library callers with no CLI."""
    choice = resolve_engine(command)
    return bind(choice.name, EngineContext(command=command, run_id=run_id), selected_by=choice.source)


__all__ = [
    "DEFAULT_ENGINE", "ENGINE_ENV", "LEGACY_ALIASES", "LEGACY_STREAM_ENV", "METADATA_SCHEMA",
    "Engine", "EngineBinding", "EngineChoice", "EngineContext", "EngineError", "EnvironmentFactory",
    "bind", "bind_selected", "installed_engines", "load_engine", "resolve_engine",
]
