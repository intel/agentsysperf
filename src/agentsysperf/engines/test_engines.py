#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One engine name selects both halves; an unknown or conflicting name stops the run."""
from __future__ import annotations

import pickle
import re
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsysperf import engines
from agentsysperf.engines import EngineContext, EngineError, bind, bind_selected, resolve_engine


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("AGENTSYSPERF_ENGINE", "AGENTSYSPERF_STREAM_BACKEND", "AGENTSYSPERF_STREAM_PROVISION",
                "AGENTSYSPERF_STREAM_POOL", "AGENTSYSPERF_STREAM_NODE", "AGENTSYSPERF_STREAM_NODES",
                "SANDBOX_ROUTER_URL", "SANDBOX_ROUTER_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def _plugins(monkeypatch, *eps):
    import importlib.metadata as md

    monkeypatch.setattr(md, "entry_points", lambda group=None: [
        EntryPoint(name, value, "agentsysperf.engines") for name, value in eps])


@pytest.mark.parametrize("command,kw,env,expected", [
    ("run", {}, {}, ("docker", "default")),
    ("run-streams", {}, {}, ("docker", "default")),
    ("run", {"engine": "k8s-sandbox"}, {}, ("k8s-sandbox", "--engine")),
    ("run", {"engine": "sandbox"}, {}, ("k8s-sandbox", "--engine")),           # pre-2.0 `-e sandbox`
    ("run", {"environment": "sandbox"}, {}, ("k8s-sandbox", "--environment")),
    ("run", {"engine": "k8s-sandbox", "environment": "sandbox"}, {}, ("k8s-sandbox", "--engine")),  # agree
    ("run", {}, {"AGENTSYSPERF_ENGINE": "host"}, ("host", "AGENTSYSPERF_ENGINE")),
    ("run-streams", {}, {"AGENTSYSPERF_STREAM_BACKEND": "pods"}, ("k8s-sandbox", "AGENTSYSPERF_STREAM_BACKEND")),
    # the chart's streams Job sets only the pre-2.0 variable; both agreeing is not a conflict
    ("run-streams", {}, {"AGENTSYSPERF_ENGINE": "k8s-sandbox", "AGENTSYSPERF_STREAM_BACKEND": "sandbox"},
     ("k8s-sandbox", "AGENTSYSPERF_ENGINE")),
    # the legacy stream variable never selected `run`'s environment; it still does not
    ("run", {}, {"AGENTSYSPERF_STREAM_BACKEND": "sandbox"}, ("docker", "default")),
    # a flag beats the environment
    ("run-streams", {"engine": "docker"}, {"AGENTSYSPERF_ENGINE": "k8s-sandbox"}, ("docker", "--engine")),
])
def test_precedence(command, kw, env, expected):
    got = resolve_engine(command, environ=env, **kw)
    assert (got.name, got.source) == expected


@pytest.mark.parametrize("command,kw,env,match", [
    ("run", {"engine": "kata"}, {}, "unknown --engine='kata'; installed engines: docker, host, k8s-sandbox"),
    ("run-streams", {}, {"AGENTSYSPERF_STREAM_BACKEND": "actor"}, "unknown AGENTSYSPERF_STREAM_BACKEND='actor'"),
    ("run", {"engine": "docker", "environment": "sandbox"}, {},
     "conflicting engine selection: --engine -> docker, --environment -> k8s-sandbox"),
    ("run-streams", {}, {"AGENTSYSPERF_ENGINE": "docker", "AGENTSYSPERF_STREAM_BACKEND": "sandbox"},
     "conflicting engine selection"),
])
def test_unknown_or_conflicting_is_refused(command, kw, env, match):
    with pytest.raises(EngineError, match=re.escape(match)):
        resolve_engine(command, environ=env, **kw)


def test_docker_pairs_the_adapter_path_with_docker_gates():
    run, streams = bind("docker", EngineContext("run")), bind("docker", EngineContext("run-streams"))
    assert run.environment_factory is None and run.stream_backend is None
    assert streams.environment_factory is None and streams.stream_backend.name == "docker"


def test_k8s_sandbox_streams_binding_is_one_pool_one_provision(monkeypatch):
    from agentsysperf.streams.backends import SandboxStreamBackend

    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")
    monkeypatch.setenv("SANDBOX_ROUTER_TOKEN", "s3cret-token")
    monkeypatch.setattr(SandboxStreamBackend, "pool", lambda self: "python-pool-a")
    b = bind("k8s-sandbox", EngineContext("run-streams", run_id="lad_n8"))
    assert b.stream_backend.name == "sandbox"                    # stored string unchanged
    assert b.environment_factory.warmpool == "python-pool-a"
    assert b.environment_factory.provision == b.stream_backend._provision == "image"
    assert b.environment_factory.run_group == "lad_n8"
    assert b.banner == "stream backend=sandbox pool=python-pool-a provision=image"
    # both halves cross mp "spawn", and the router token does not ride along
    factory_bytes = pickle.dumps(b.environment_factory)
    assert b"s3cret-token" not in factory_bytes
    pickle.loads(factory_bytes), pickle.loads(pickle.dumps(b.stream_backend))


def test_k8s_sandbox_streams_refuses_to_guess_provision():
    with pytest.raises(EngineError, match="AGENTSYSPERF_STREAM_PROVISION"):
        bind("k8s-sandbox", EngineContext("run-streams", run_id="x"))


def test_options_reach_only_the_engine_that_takes_them(monkeypatch):
    monkeypatch.setenv("SANDBOX_ROUTER_TOKEN", "s3cret-token")
    b = bind("k8s-sandbox", EngineContext("run", options={"sandbox_node": "n1", "sandbox_provision": None,
                                                            "sandbox_router": "http://r"}))
    f = b.environment_factory
    assert (f.node, f.provision, f.router_url, f.router_token) == ("n1", "auto", "http://r", "")
    with pytest.raises(EngineError, match="^--sandbox-node does not apply to engine 'docker'$"):
        bind("docker", EngineContext("run", options={"sandbox_node": "n1"}))
    with pytest.raises(ValueError, match="provision must be auto|pool|image"):
        bind("k8s-sandbox", EngineContext("run", options={"sandbox_provision": "warm"}))


def test_host_is_run_only_and_never_runs_a_container_task_on_the_host():
    with pytest.raises(EngineError, match="does not support `run-streams`"):
        bind("host", EngineContext("run-streams"))
    with pytest.raises(EngineError, match="runs each task in its own container"):
        bind("host", EngineContext("run", benchmark="terminal-bench"))
    factory = bind("host", EngineContext("run", benchmark="synthetic_cpu")).environment_factory
    pickle.dumps(factory)
    assert type(factory(SimpleNamespace(id="sample", extra={}))).__name__ == "StandaloneEnvironment"
    with pytest.raises(EngineError, match="declares a container"):
        factory(SimpleNamespace(id="fix-git", extra={"harbor": object()}))


def test_the_binding_says_how_the_engine_was_named(monkeypatch):
    assert bind("docker", EngineContext("run")).metadata() == {
        "schema": "engine/v1", "name": "docker", "selected_by": "library"}
    monkeypatch.setenv("AGENTSYSPERF_ENGINE", "docker")
    assert bind_selected("run-streams").metadata()["selected_by"] == "AGENTSYSPERF_ENGINE"


def test_a_plugin_registers_by_entry_point_and_a_broken_one_is_an_error(monkeypatch):
    _plugins(monkeypatch, ("toy", f"{__name__}:_ToyEngine"), ("broken", "no_such_module_xyz:Engine"))
    assert resolve_engine("run-streams", engine="toy", environ={}).name == "toy"
    b = bind("toy", EngineContext("run-streams", run_id="r"))
    assert b.engine == "toy" and b.stream_backend.name == "toy"
    with pytest.raises(EngineError, match="failed to load: ModuleNotFoundError"):
        bind("broken", EngineContext("run"))
    from agentsysperf.protocols import discover_engines

    assert set(discover_engines()) == {"host", "docker", "k8s-sandbox", "toy"}   # listing skips `broken`


@pytest.mark.parametrize("reused", ["docker", "sandbox"])
def test_a_plugin_reusing_a_name_cannot_be_selected_and_blocks_nothing_else(monkeypatch, reused):
    _plugins(monkeypatch, (reused, f"{__name__}:_ToyEngine"))
    taken = engines.LEGACY_ALIASES.get(reused, reused)
    with pytest.raises(EngineError, match=f"engine '{taken}' is registered more than once"):
        bind(taken, EngineContext("run"))
    other = "k8s-sandbox" if taken == "docker" else "docker"
    assert bind(other, EngineContext("run")).engine == other


def test_builtins_resolve_without_metadata(monkeypatch):
    """A stale editable install has no `agentsysperf.engines` group at all."""
    _plugins(monkeypatch)
    assert set(engines.installed_engines()) == {"host", "docker", "k8s-sandbox"}
    assert bind("docker", EngineContext("run")).engine == "docker"


def test_default_backend_builds_only_the_builtin_backends(monkeypatch):
    from agentsysperf.streams.backends import default_backend

    monkeypatch.setenv("AGENTSYSPERF_ENGINE", "k8s-sandbox")
    assert default_backend().name == "sandbox"
    monkeypatch.setenv("AGENTSYSPERF_ENGINE", "host")
    with pytest.raises(EngineError, match="builds only the docker and k8s-sandbox"):
        default_backend()


def test_the_engine_block_is_stored_with_the_run(tmp_path):
    from agentsysperf.run_driver import RunConfig, _run_metadata
    from agentsysperf.storage import SQLiteResultStore

    block = bind("docker", EngineContext("run"), selected_by="--engine").metadata()
    meta = _run_metadata(RunConfig(benchmark="synthetic_cpu", engine=block), 0)
    assert meta["engine"] == {"schema": "engine/v1", "name": "docker", "selected_by": "--engine"}
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu"), 0)["engine"] is None   # never guessed
    store = SQLiteResultStore(db_path=str(tmp_path / "r.db"))
    store.store_run_metadata(run_id="r1", metadata=meta)
    assert store.get_run("r1")["metadata"]["engine"] == meta["engine"]


#: Shipped engine text points at nothing outside this repository: no home directory, no
#: cluster node by name, no add-on distribution to install. Generic classes only: a guard
#: that spelled out the names it refuses would publish them.
_INTERNAL = re.compile(r"(?i:/home/|\b(?:master|worker)\d)|\bagentsysperf[-_][a-z]")


def test_engine_text_names_nothing_internal(monkeypatch):
    src = Path(engines.__file__).parent
    for f in sorted(src.glob("*.py")):
        if not f.name.startswith("test_"):
            assert not _INTERNAL.search(f.read_text()), f
    messages = []
    for kw, env in [({"engine": "actor"}, {}), ({"engine": "firecracker"}, {}),
                    ({}, {"AGENTSYSPERF_STREAM_BACKEND": "actor"}), ({"engine": "docker", "environment": "pods"}, {})]:
        with pytest.raises(EngineError) as e:
            resolve_engine("run-streams" if not kw.get("environment") else "run", environ=env, **kw)
        messages.append(str(e.value))
    # An unknown name is answered with what is installed and nothing else: no package,
    # daemon or engine of another distribution is suggested.
    installed = ", ".join(sorted(engines.installed_engines()))
    assert all(m.endswith(f"; installed engines: {installed}") for m in messages[:3]), messages[:3]
    for name, ctx in [("host", EngineContext("run-streams")), ("docker", EngineContext("run", options={"sandbox_node": "x"})),
                      ("k8s-sandbox", EngineContext("run-streams")), ("host", EngineContext("run", benchmark="terminal-bench"))]:
        with pytest.raises(EngineError) as e:
            bind(name, ctx)
        messages.append(str(e.value))
    assert not [m for m in messages if _INTERNAL.search(m)], messages


class _ToyBackend:
    name = "toy"
    supports_cpu_pinning = False


class _ToyEngine:
    name = "toy"
    commands = ("run", "run-streams")
    options = ()

    def bind(self, ctx):
        return engines.EngineBinding(self.name, None, _ToyBackend() if ctx.command == "run-streams" else None)


@pytest.mark.parametrize("command", ["run", "run-streams"])
def test_each_commands_engine_help_offers_exactly_the_builtins_it_accepts(command):
    """`run-streams --engine` shared run's help text and so offered host, which
    run-streams refuses with exit 2 (`does not support run-streams`)."""
    from typer.main import get_command

    from agentsysperf.cli import app

    (option,) = [p for p in get_command(app).commands[command].params
                 if "--engine" in getattr(p, "opts", ())]
    offered = {name for name in engines._BUILTIN
               if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", option.help)}
    accepted = {name for name in engines._BUILTIN if command in engines.load_engine(name).commands}
    assert offered == accepted, option.help
