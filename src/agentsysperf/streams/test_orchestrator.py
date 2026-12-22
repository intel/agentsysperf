#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

from __future__ import annotations

import queue
import subprocess

import pytest

from agentsysperf.run_driver import RunConfig, RunSummary
from agentsysperf.streams import orchestrator
from agentsysperf.streams.resources import ResourceBudget, TaskSlot


def test_selected_tasks_preserves_requested_order(monkeypatch):
    class Task:
        def __init__(self, task_id):
            self.task_id = task_id
            self.cpus = 1

    observed = {}

    def load(**kwargs):
        observed.update(kwargs)
        return [Task("terminal-bench/b"), Task("terminal-bench/a")]

    monkeypatch.setattr(orchestrator, "_load_harbor_tasks_cached", load)
    tasks = orchestrator._selected_tasks(RunConfig(), ["a", "b"])
    assert [task.task_id for task in tasks] == ["terminal-bench/a", "terminal-bench/b"]
    # Bare names: the loader matches on the name without its org prefix, so the
    # orchestrator must not hardcode "terminal-bench/" and lock out other datasets.
    assert observed["task_names"] == ["a", "b"]


def test_worker_uses_slot_budget_and_distinct_proxy_port(monkeypatch):
    observed = []
    monkeypatch.setattr(orchestrator.os, "sched_setaffinity", lambda *_: None)
    monkeypatch.setattr(orchestrator, "_docker_storage_stats", lambda: {})
    monkeypatch.setattr(
        orchestrator,
        "_cleanup_point_containers",
        lambda _: {"containers_after": 0, "networks_after": 0},
    )
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda *_: None)

    def fake_run(cfg):
        observed.append(cfg)
        return RunSummary(
            run_id=cfg.run_id,
            total=1,
            passed=0,
            records=0,
            db_path="db",
            execution_failures=2,
            oracle_failures=1,
        )

    monkeypatch.setattr(orchestrator, "run_benchmark", fake_run)
    task_queue = queue.Queue()
    result_queue = queue.Queue()
    task_queue.put(("terminal-bench/example", 0))
    task_queue.put(None)
    orchestrator._worker(
        orchestrator._WorkerArgs(
            stream_id=3,
            slot=TaskSlot(2, ResourceBudget((10, 11))),
            task_queue=task_queue,
            result_queue=result_queue,
            base_cfg=RunConfig(run_id="point", proxy_port=4100),
        )
    )

    assert observed[0].run_id == "point_s3_example"
    assert observed[0].proxy_port == 4103
    assert observed[0].adapter_kwargs["resource_budget"].cpuset == (10, 11)
    result = result_queue.get_nowait()
    assert result["error"] is None
    assert result["execution_failures"] == 2
    assert result["oracle_failures"] == 1


def test_unpinned_worker_skips_affinity(monkeypatch):
    monkeypatch.setattr(
        orchestrator.os,
        "sched_setaffinity",
        lambda *_: (_ for _ in ()).throw(AssertionError("affinity was applied")),
    )
    monkeypatch.setattr(orchestrator, "_docker_storage_stats", lambda: {})
    monkeypatch.setattr(
        orchestrator,
        "_cleanup_point_containers",
        lambda _: {"containers_after": 0, "networks_after": 0},
    )
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda *_: None)
    monkeypatch.setattr(
        orchestrator,
        "run_benchmark",
        lambda cfg: RunSummary(
            run_id=cfg.run_id, total=1, passed=1, records=0, db_path="db"
        ),
    )
    task_queue = queue.Queue()
    result_queue = queue.Queue()
    task_queue.put(("terminal-bench/example", 0))
    task_queue.put(None)

    orchestrator._worker(
        orchestrator._WorkerArgs(
            stream_id=0,
            slot=TaskSlot(4, ResourceBudget(())),
            task_queue=task_queue,
            result_queue=result_queue,
            base_cfg=RunConfig(run_id="point"),
        )
    )
    assert result_queue.get_nowait()["error"] is None


def test_worker_propagates_primary_error_without_cleanup_replacement(monkeypatch):
    monkeypatch.setattr(orchestrator, "_docker_storage_stats", lambda: {})
    monkeypatch.setattr(
        orchestrator,
        "_cleanup_point_containers",
        lambda _: (_ for _ in ()).throw(orchestrator.CleanupError("cleanup")),
    )
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda *_: None)
    monkeypatch.setattr(
        orchestrator,
        "run_benchmark",
        lambda _cfg: (_ for _ in ()).throw(ValueError("primary")),
    )
    task_queue = queue.Queue()
    result_queue = queue.Queue()
    task_queue.put(("terminal-bench/example", 0))
    task_queue.put(None)

    with pytest.raises(orchestrator.WorkerError, match="primary"):
        orchestrator._worker(
            orchestrator._WorkerArgs(
                stream_id=0,
                slot=TaskSlot(1, ResourceBudget(())),
                task_queue=task_queue,
                result_queue=result_queue,
                base_cfg=RunConfig(run_id="point"),
            )
        )

    result = result_queue.get_nowait()
    assert result["fatal"] is True
    assert "primary" in result["error"]
    assert "cleanup" in result["cleanup_error"]


def test_worker_cleanup_uses_sanitized_compose_project_name(monkeypatch):
    prefixes = []
    monkeypatch.setattr(orchestrator, "_docker_storage_stats", lambda: {})
    monkeypatch.setattr(
        orchestrator,
        "_cleanup_point_containers",
        lambda prefix: prefixes.append(prefix) or {
            "containers_after": 0,
            "networks_after": 0,
        },
    )
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda *_: None)
    monkeypatch.setattr(
        orchestrator,
        "run_benchmark",
        lambda cfg: RunSummary(
            run_id=cfg.run_id, total=1, passed=1, records=0, db_path="db"
        ),
    )
    task_queue = queue.Queue()
    result_queue = queue.Queue()
    task_queue.put(("terminal-bench/example", 0))
    task_queue.put(None)

    orchestrator._worker(
        orchestrator._WorkerArgs(
            stream_id=0,
            slot=TaskSlot(1, ResourceBudget(())),
            task_queue=task_queue,
            result_queue=result_queue,
            base_cfg=RunConfig(run_id="run-abc"),
        )
    )
    assert prefixes == ["run-abc_s0_example"]


def test_admission_rejects_unpinned_slots_above_affinity_cap(monkeypatch):
    monkeypatch.setattr(orchestrator, "_available_affinity_cpus", lambda: 4)
    monkeypatch.setattr(
        orchestrator,
        "_docker_capacity",
        lambda: {"cpus": 8, "memory_mb": 10_000},
    )
    monkeypatch.setattr(orchestrator, "_available_memory_mb", lambda: 10_000)
    tasks = [
        type("Task", (), {"task_id": "a", "cpus": 1, "memory_mb": 512})(),
    ]
    slots = [TaskSlot(1, ResourceBudget(())) for _ in range(5)]
    with pytest.raises(ValueError, match="host-safe active cap"):
        orchestrator._admit_stream_capacity(
            tasks, slots, pin_cores=False, base_port=4001, max_slots=4096
        )


def test_admission_records_unpinned_mode_and_declared_capacity(monkeypatch):
    monkeypatch.setattr(orchestrator, "_available_affinity_cpus", lambda: 8)
    monkeypatch.setattr(
        orchestrator,
        "_docker_capacity",
        lambda: {"cpus": 8, "memory_mb": 10_000},
    )
    monkeypatch.setattr(orchestrator, "_available_memory_mb", lambda: 10_000)
    checked = []

    def fake_allocate(base, count):
        """Admission now ALLOCATES ports instead of refusing a busy range."""
        checked.append((base, count))
        return list(range(base, base + count)), []

    monkeypatch.setattr(orchestrator, "_allocate_proxy_ports", fake_allocate)
    tasks = [
        type("Task", (), {"task_id": "a", "cpus": 1, "memory_mb": 512})(),
    ]
    slots = [TaskSlot(1, ResourceBudget(())) for _ in range(2)]
    report = orchestrator._admit_stream_capacity(
        tasks, slots, pin_cores=False, base_port=4100, max_slots=4096
    )
    assert report["mode"] == "unpinned"
    assert report["intentional_oversubscription"] is True
    assert report["declared_memory_mb"] == 1024
    assert checked == [(4100, 2)]
    # The ports a worker will actually bind are recorded, not re-derived: a worker
    # computing base + stream_id would ignore any port admission skipped.
    assert report["proxy_ports"] == [4100, 4101]
    assert report["proxy_ports_skipped"] == []


def test_network_preflight_bounds_large_requests(monkeypatch):
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(orchestrator.subprocess, "run", fake_run)
    orchestrator._preflight_docker_network_capacity(4096)

    creates = [call for call in calls if call[:3] == ["docker", "network", "create"]]
    removes = [call for call in calls if call[:3] == ["docker", "network", "rm"]]
    assert len(creates) == 64
    assert len(removes) == 64


def test_point_metadata_records_cleanup_and_storage_stats(store, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    store.store_run_metadata(
        run_id="point_task",
        metadata={
            "start_time": 1,
            "benchmark_id": "terminal-bench",
            "status": "complete",
        },
    )
    store._get_connection().commit()

    orchestrator._record_point_metadata(
        "point_task",
        {
            "cleanup": {"containers_removed": 1, "networks_removed": 1},
            "docker_storage_before": {"raw": "before"},
            "docker_storage_after": {"raw": "after"},
        },
    )

    metadata = store.get_run("point_task")["metadata"]
    assert metadata["cleanup"]["containers_removed"] == 1
    assert metadata["docker_storage_before"]["raw"] == "before"
    assert metadata["docker_storage_after"]["raw"] == "after"


def test_cleanup_only_targets_point_prefix(monkeypatch):
    calls = []
    containers = ["a", "b"]
    networks = ["point_s0_a_default", "unrelated", "point_s1_b_default"]

    class Proc:
        def __init__(self, stdout="", returncode=0, stderr=""):
            self.stdout = stdout
            self.returncode = returncode
            self.stderr = stderr

    def fake_run(command, **_):
        calls.append(command)
        if command[:2] == ["docker", "ps"]:
            return Proc(" ".join(containers))
        if command[:3] == ["docker", "network", "ls"]:
            return Proc("\n".join(networks))
        if command[:3] == ["docker", "rm", "-f"]:
            containers.clear()
            return Proc()
        if command[:3] == ["docker", "network", "rm"]:
            networks.remove(command[3])
            return Proc()
        return Proc()

    monkeypatch.setattr(orchestrator.subprocess, "run", fake_run)
    report = orchestrator._cleanup_point_containers("point", timeout_s=0)
    assert ["docker", "rm", "-f", "a", "b"] in calls
    assert ["docker", "network", "rm", "point_s0_a_default"] in calls
    assert ["docker", "network", "rm", "point_s1_b_default"] in calls
    assert ["docker", "network", "rm", "unrelated"] not in calls
    assert report["containers_after"] == 0
    assert report["networks_after"] == 0


def test_cleanup_retries_transient_docker_failure(monkeypatch):
    attempts = {"rm": 0}

    def fake_run(command, **_):
        if command[:2] == ["docker", "ps"]:
            return type(
                "Proc", (), {"stdout": "container", "returncode": 0, "stderr": ""}
            )()
        if command[:3] == ["docker", "network", "ls"]:
            return type("Proc", (), {"stdout": "", "returncode": 0, "stderr": ""})()
        if command[:3] == ["docker", "rm", "-f"]:
            attempts["rm"] += 1
            return type(
                "Proc",
                (),
                {
                    "stdout": "",
                    "returncode": 1 if attempts["rm"] == 1 else 0,
                    "stderr": "busy" if attempts["rm"] == 1 else "",
                },
            )()
        return type("Proc", (), {"stdout": "", "returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrator.subprocess, "run", fake_run)
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _: None)
    original = orchestrator._list_scoped_containers

    def list_containers(prefix):
        if attempts["rm"] > 1:
            return []
        return original(prefix)

    monkeypatch.setattr(orchestrator, "_list_scoped_containers", list_containers)
    report = orchestrator._cleanup_point_containers(
        "point", timeout_s=1, retry_interval_s=0
    )
    assert attempts["rm"] == 2
    assert report["containers_removed"] == 1


def test_cleanup_fails_closed_when_matching_resource_remains(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "_list_scoped_containers",
        lambda _: ["container"],
    )
    monkeypatch.setattr(orchestrator, "_list_scoped_networks", lambda _: [])
    monkeypatch.setattr(
        orchestrator.subprocess,
        "run",
        lambda *_args, **_kwargs: type(
            "Proc", (), {"stdout": "", "returncode": 1, "stderr": "busy"}
        )(),
    )
    with pytest.raises(orchestrator.CleanupError, match="remaining containers"):
        orchestrator._cleanup_point_containers("point", timeout_s=0, retry_interval_s=0)


class _Proc:
    def __init__(self, alive=True):
        self.alive = alive

    def is_alive(self):
        return self.alive


def _fatal(error="primary"):
    return {"fatal": True, "error": error, "cleanup_error": None,
            "run_id": "p_s0_a", "task": "a"}


def test_a_fatal_item_stops_dispatch_and_keeps_the_in_flight_results():
    """One fatal item used to SIGTERM every sibling mid-task: their per-task
    cleanup never ran and rows about to be written were lost."""
    import threading

    stop = threading.Event()
    q = queue.Queue()
    for r in ({"fatal": False, "run_id": "p_s1_b"}, _fatal(),
              {"fatal": False, "run_id": "p_s2_c"}):  # c was in flight
        q.put(r)
    procs = [_Proc(), _Proc()]
    seen, results = [], []

    def done(result, n, total):
        seen.append(result["run_id"])
        if n == 3:
            for p in procs:
                p.alive = False  # workers saw the stop and exited

    with pytest.raises(orchestrator.WorkerError, match="primary"):
        orchestrator._supervise(procs, q, 5, results, deadline=1e18, drain_s=30,
                                stop_event=stop, on_task_done=done)

    assert stop.is_set()
    assert seen == ["p_s1_b", "p_s0_a", "p_s2_c"]
    assert len(results) == 3


def test_the_drain_after_a_fatal_item_is_bounded():
    import threading
    import time

    q = queue.Queue()
    q.put(_fatal())
    t0 = time.monotonic()
    with pytest.raises(orchestrator.WorkerError, match="primary"):
        orchestrator._supervise([_Proc()], q, 3, [], deadline=1e18, drain_s=0.3,
                                stop_event=threading.Event())
    assert time.monotonic() - t0 < 5


def test_a_second_fatal_item_does_not_replace_the_first():
    import threading

    q = queue.Queue()
    q.put(_fatal("first"))
    q.put(_fatal("second"))
    with pytest.raises(orchestrator.WorkerError, match="first"):
        orchestrator._supervise([_Proc(alive=False)], q, 3, [], deadline=1e18,
                                drain_s=30, stop_event=threading.Event())


def test_a_stopped_worker_takes_no_new_item(monkeypatch):
    import threading

    monkeypatch.setattr(orchestrator, "run_benchmark",
                        lambda cfg: pytest.fail("ran an item after the stop"))
    stop = threading.Event()
    stop.set()
    task_queue = queue.Queue()
    task_queue.put(("terminal-bench/example", 0))
    task_queue.put(None)

    orchestrator._worker(orchestrator._WorkerArgs(
        stream_id=0, slot=TaskSlot(1, ResourceBudget(())), task_queue=task_queue,
        result_queue=queue.Queue(), base_cfg=RunConfig(run_id="point"),
        stop_event=stop))

    assert task_queue.qsize() == 2


class _BudgetStore:
    def __init__(self, max_connections, in_use, reserved=3):
        self.reading = {"max_connections": max_connections,
                        "superuser_reserved": reserved, "in_use": in_use}
        self.closed = False

    def connection_headroom(self):
        return dict(self.reading)

    def close(self):
        self.closed = True


def _store_is(monkeypatch, store):
    import agentsysperf.storage as storage
    monkeypatch.setattr(storage, "open_store", lambda dsn: store)
    return store


def test_a_rung_the_store_cannot_hold_is_refused_before_it_starts(monkeypatch):
    # The toolkit pgvector's default: 100, 3 reserved. Before this gate a ladder
    # failed near N=90 as a worker error, mid-rung.
    store = _store_is(monkeypatch, _BudgetStore(max_connections=100, in_use=7))
    with pytest.raises(RuntimeError, match="store.max_connections"):
        orchestrator._check_store_headroom(96)
    assert store.closed


def test_a_rung_the_store_can_hold_is_admitted_with_its_reading(monkeypatch):
    _store_is(monkeypatch, _BudgetStore(max_connections=600, in_use=7))
    got = orchestrator._check_store_headroom(192)
    assert got["gate"] == "applied"
    assert (got["free"], got["need"]) == (590, 192 + orchestrator.STORE_CONNECTION_MARGIN)


def test_a_store_without_a_connection_limit_skips_the_gate_and_says_so(monkeypatch):
    class _Sqlite:
        def close(self):
            pass

    _store_is(monkeypatch, _Sqlite())
    got = orchestrator._check_store_headroom(4096)
    assert got["gate"] == "skipped" and "_Sqlite" in got["reason"]


def test_a_rungs_window_records_role_load_even_without_node_layers(monkeypatch):
    # With another process holding the node-wide layers the window has no context;
    # the role observers still answer for it, and that reading must not be lost.
    import agentsysperf.protocols as protocols
    from agentsysperf.streams import role_load

    asked, written = [], []
    monkeypatch.setattr(protocols, "discover_measurements", lambda: {})
    monkeypatch.setattr(role_load, "query", lambda start, end: asked.append((start, end))
                        or {"nodes": {"worker2": {"roles": {"router": {"cpu_cores_mean": 1.5}}}},
                            "errors": [], "source": "test"})
    monkeypatch.setattr(orchestrator, "_record_point_metadata",
                        lambda run_id, md: written.append((run_id, md)))
    window = orchestrator._NodeWindow("rb_n64")
    window.start()
    window.stop()
    ((start, end),) = asked
    assert start <= end
    ((run_id, md),) = written
    assert run_id == "rb_n64__nodewindow"
    assert md["role_load"]["nodes"]["worker2"]["roles"]["router"]["cpu_cores_mean"] == 1.5


def test_a_rungs_window_counts_the_sandbox_nodes_pmu_and_stores_it_with_role_load(monkeypatch):
    import agentsysperf.protocols as protocols
    from agentsysperf.pmu import node_scope
    from agentsysperf.streams import role_load

    written, started = [], []
    monkeypatch.setattr(protocols, "discover_measurements", lambda: {})
    monkeypatch.setattr(role_load, "query", lambda start, end: {"nodes": {}, "errors": [], "source": "t"})
    monkeypatch.setattr(node_scope, "start", lambda run_id: started.append(run_id) or
                        {"key": f"{run_id}:node", "sets": {"worker1": {}}, "errors": {"master1": "403"}, "client": None})
    monkeypatch.setattr(node_scope, "stop", lambda h: {"nodes": {"worker1": {"ipc": 1.1, "effective_ghz": 3.0}},
                                                       "errors": h["errors"], "scope": "kubepods.slice"})
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda run_id, md: written.append((run_id, md)))
    window = orchestrator._NodeWindow("rb_n64")
    window.start(); window.stop()
    assert started == ["rb_n64__nodewindow"]
    ((run_id, md),) = written
    assert md["pmu"]["nodes"]["worker1"]["ipc"] == 1.1 and md["pmu"]["errors"] == {"master1": "403"}
    assert "role_load" in md


def test_a_window_whose_counters_fail_to_start_still_records_the_rung(monkeypatch):
    import agentsysperf.protocols as protocols
    from agentsysperf.pmu import node_scope
    from agentsysperf.streams import role_load

    written = []
    monkeypatch.setattr(protocols, "discover_measurements", lambda: {})
    monkeypatch.setattr(role_load, "query", lambda start, end: {"nodes": {}, "errors": [], "source": "t"})
    monkeypatch.setattr(node_scope, "start", lambda run_id: (_ for _ in ()).throw(OSError("no route")))
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda run_id, md: written.append(md))
    window = orchestrator._NodeWindow("rb_n4")
    window.start(); window.stop()
    assert written[0]["pmu"] is None


def _window_env(monkeypatch, tmp_path):
    """A toolkit Job's provenance, a private SQLite store, and no node-wide layers."""
    import agentsysperf.protocols as protocols
    from agentsysperf.pmu import node_scope
    from agentsysperf.streams import role_load

    for k in ("AGENTSYSPERF_STORE_DSN", "AGENTSYSPERF_STORE_URL", "AGENTSYSPERF_IMAGE_SOURCE_REF"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path))
    monkeypatch.setenv("AGENTSYSPERF_SOURCE_REF", "v2.0.0rc1-5-g4567cdef")
    monkeypatch.setenv("AGENTSYSPERF_CHART", "agentsysperf-driver-0.2.4")
    # The contract's image, as the chart passes it under the toolkit: this is its build.
    for k in ("AGENTSYSPERF_DRIVER_IMAGE", "AGENTSYSPERF_CONTRACT_DRIVER_IMAGE"):
        monkeypatch.setenv(k, "agentsysperf-driver:2.0.0rc1")
    monkeypatch.setattr(protocols, "discover_measurements", lambda: {})
    monkeypatch.setattr(node_scope, "start", lambda run_id: (_ for _ in ()).throw(OSError("no cluster")))
    monkeypatch.setattr(role_load, "query", lambda start, end: {"nodes": {}, "errors": [], "source": "t"})


def test_a_rungs_window_row_names_the_build_that_took_it(monkeypatch, tmp_path):
    """Its readings are measurements too, and the __nodewindow row was the one row of a
    rung with no agentsysperf_version and no provenance."""
    from importlib.metadata import version

    from agentsysperf.storage import open_store

    _window_env(monkeypatch, tmp_path)
    window = orchestrator._NodeWindow("rb_n8")
    window.start(); window.stop()
    store = open_store(None)
    try:
        row = store.get_run("rb_n8__nodewindow")
    finally:
        store.close()
    assert row["agentsysperf_version"] == version("agentsysperf")      # the column, not only JSON
    assert row["metadata"]["provenance"]["source_ref"] == "v2.0.0rc1-5-g4567cdef"
    assert row["metadata"]["provenance"]["chart"] == "agentsysperf-driver-0.2.4"
    assert row["metadata"]["provenance"]["driver_image"] == "agentsysperf-driver:2.0.0rc1"


def test_a_window_holding_node_layers_opens_its_row_with_the_build_too(monkeypatch, tmp_path):
    import types

    import agentsysperf.protocols as protocols
    import agentsysperf.runner as runner
    import agentsysperf.storage as storage

    _window_env(monkeypatch, tmp_path)
    layer = types.SimpleNamespace(name="l1_system", node_scoped=True)
    monkeypatch.setattr(protocols, "discover_measurements", lambda: {"l1_system": layer})
    opened = []

    class _Ctx:
        def __init__(self, **kw):
            opened.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner, "RunContext", _Ctx)
    monkeypatch.setattr(runner, "track_span", lambda ctx, name, **kw: _Ctx())
    monkeypatch.setattr(storage, "open_store", lambda dsn: None)
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda run_id, md: None)
    window = orchestrator._NodeWindow("rb_n8")
    window.start(); window.stop()
    (md,) = [kw["run_metadata"] for kw in opened if "run_metadata" in kw]
    assert md["node_window"] is True and md["agentsysperf_version"]
    assert md["provenance"]["source_ref"] == "v2.0.0rc1-5-g4567cdef"


# ── engines: a library caller with no backend gets the env-selected PAIR ─────


class _StopAfterBinding(Exception):
    pass


def _capture_binding(monkeypatch):
    from agentsysperf import engines

    seen: dict = {}
    real = engines.bind_selected

    def recording(command, **kw):
        seen["binding"] = real(command, **kw)
        return seen["binding"]

    def stop(cfg, _names):
        seen["cfg"] = cfg
        raise _StopAfterBinding

    monkeypatch.setattr(engines, "bind_selected", recording)
    monkeypatch.setattr(orchestrator, "_selected_tasks", stop)
    return seen


def test_without_a_backend_the_env_selected_engine_supplies_both_halves(monkeypatch):
    from agentsysperf.streams.backends import SandboxStreamBackend

    monkeypatch.delenv("AGENTSYSPERF_STREAM_BACKEND", raising=False)
    monkeypatch.setenv("AGENTSYSPERF_ENGINE", "k8s-sandbox")
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")
    monkeypatch.setattr(SandboxStreamBackend, "pool", lambda self: "p")
    seen = _capture_binding(monkeypatch)
    with pytest.raises(_StopAfterBinding):
        orchestrator.run_task_sized_streams(RunConfig(), ["fix-git"], slots=1)
    cfg, binding = seen["cfg"], seen["binding"]
    assert binding.stream_backend.name == "sandbox"
    assert cfg.adapter_kwargs["environment_factory"] is binding.environment_factory
    assert binding.environment_factory.run_group == cfg.run_id and cfg.run_id.startswith("task_sized_streams_")
    assert cfg.engine == {"schema": "engine/v1", "name": "k8s-sandbox", "selected_by": "AGENTSYSPERF_ENGINE"}


def test_a_callers_own_factory_is_kept_and_its_engine_not_guessed(monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_STREAM_BACKEND", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_ENGINE", raising=False)
    seen = _capture_binding(monkeypatch)
    mine = object()
    with pytest.raises(_StopAfterBinding):
        orchestrator.run_task_sized_streams(
            RunConfig(run_id="r", adapter_kwargs={"environment_factory": mine}), ["fix-git"], slots=1)
    assert seen["cfg"].adapter_kwargs["environment_factory"] is mine and seen["cfg"].engine is None


# ── the dataset pin a task run stores ────────────────────────────────────────────
#
# run-streams resolves the dataset once, in the parent, and hands the spawned workers
# the tasks (preresolved_tasks). What that resolution recorded, the resolved pin among
# it, lived in a per-process global the workers never filled, so every task run of a
# rung stored dataset_resolved_ref NULL while the parent had resolved it.


class _StopAtWorkers(Exception):
    pass


class _Backend:
    name = "docker"

    def preflight(self, n):
        pass

    def metadata(self):
        return {}

    def ensure_images(self, tasks):
        pass


def _child_metadata(cfg, out):
    """What a spawned worker's task run stores, built in a fresh interpreter."""
    import dataclasses

    from agentsysperf.run_driver import _run_metadata

    md = _run_metadata(dataclasses.replace(cfg, run_id=f"{cfg.run_id}_s0_fix-git"), 0)
    out.put({k: md[k] for k in ("dataset_ref", "dataset_resolved_ref", "dataset_tasks_skipped",
                                "dataset_skip_reasons")})


def test_every_task_run_of_a_rung_stores_the_pin_the_parent_resolved(monkeypatch):
    import multiprocessing as mp
    from types import SimpleNamespace

    import agentsysperf.benchmarks.harbor_dataset as harbor_dataset
    import agentsysperf.benchmarks.harbor_task as harbor_task
    from agentsysperf import run_driver as rd

    load = SimpleNamespace(resolved_ref="sha256:feed", skipped=["broken-task"],
                           skip_counts={"no_image": 1})
    monkeypatch.setattr(harbor_dataset, "load_harbor_dataset", lambda **kw: load)
    monkeypatch.setattr(harbor_task, "tasks_from_load",
                        lambda _load: [SimpleNamespace(task_id="terminal-bench/fix-git", cpus=1)])
    monkeypatch.setattr(rd, "_harbor_task_cache", {})
    monkeypatch.setattr(rd, "_harbor_dataset_meta", {})
    monkeypatch.setattr(orchestrator, "_admit_stream_capacity", lambda *a, **k: {})
    monkeypatch.setattr(orchestrator, "_check_store_headroom", lambda n: {})
    seen = {}

    def stop(*args):
        seen["cfg"] = args[4]
        raise _StopAtWorkers

    monkeypatch.setattr(orchestrator, "_WorkerArgs", stop)
    with pytest.raises(_StopAtWorkers):
        orchestrator.run_task_sized_streams(
            RunConfig(run_id="rung_n1", dataset_ref="1"), ["fix-git"], slots=1,
            backend=_Backend())

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    child = ctx.Process(target=_child_metadata, args=(seen["cfg"], out))
    child.start()
    got = out.get(timeout=120)
    child.join(timeout=30)
    assert got == {"dataset_ref": "1", "dataset_resolved_ref": "sha256:feed",
                   "dataset_tasks_skipped": 1, "dataset_skip_reasons": {"no_image": 1}}
