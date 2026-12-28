#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Run Terminal-Bench tasks through task-sized runc workers."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import pathlib
import queue
import re
import socket
import subprocess
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, Optional

from agentsysperf.run_driver import (
    TASK_CANCEL_GRACE_S,
    RunConfig,
    _load_harbor_tasks_cached,
    _provenance,
    harbor_dataset_meta,
    _suite_version,
    run_benchmark,
)
from agentsysperf.streams.resources import (
    TaskSlot,
    plan_task_slots,
    plan_unpinned_task_slots,
)

logger = logging.getLogger(__name__)
_DOCKER_NETWORK_PROBE_LIMIT = 64


def _short_name(name: str) -> str:
    return name.split("/")[-1]


class WorkerError(RuntimeError):
    """A task worker failed before it could produce a normal benchmark result."""

    def __init__(
        self,
        message: str,
        *,
        run_id: str | None = None,
        traceback_text: str | None = None,
        cleanup_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.traceback_text = traceback_text
        self.cleanup_error = cleanup_error


class WorkerSupervisionError(WorkerError):
    """The parent could not observe all workers within the supervision bound."""


def _available_affinity_cpus() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError) as exc:
        raise RuntimeError("cannot determine the process CPU affinity") from exc
    if cpus <= 0:
        raise RuntimeError("the process CPU affinity mask is empty")
    return cpus


def _available_memory_mb() -> int:
    """Return MemAvailable, failing closed when the host does not expose it."""
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError("cannot determine available host memory") from exc
    raise RuntimeError("MemAvailable is not exposed by this host")


def _docker_capacity() -> dict[str, int]:
    """Read Docker's CPU and memory capacity before creating any resources."""
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{json .}}"],
            capture_output=True,
            check=False,
            text=True,
            timeout=60,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Docker capacity check could not run") from exc
    if proc.returncode:
        raise RuntimeError(
            f"Docker capacity check failed: {proc.stderr.strip() or proc.returncode}"
        )
    try:
        info = json.loads(proc.stdout)
        cpus = int(info["NCPU"])
        memory_mb = int(info["MemTotal"]) // (1024 * 1024)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Docker capacity output was not valid") from exc
    if cpus <= 0 or memory_mb <= 0:
        raise RuntimeError(f"Docker reported invalid capacity: cpus={cpus}, memory_mb={memory_mb}")
    return {"cpus": cpus, "memory_mb": memory_mb}


def _port_is_free(port: int) -> bool:
    """Can we bind 127.0.0.1:*port* right now? A test bind, not a guess.

    The probe binds with ``SO_REUSEADDR`` because the proxy it gates for does:
    each worker's proxy is ``uvicorn.run(app, host=, port=)``, which binds via
    asyncio's ``loop.create_server``, and that defaults ``reuse_address=True``
    on POSIX. A bare probe bind is *stricter* than the real server and fails on
    a port a previous proxy just released, which sits in ``TIME_WAIT``.

    Through :func:`_check_proxy_ports` that refused the run outright ("proxy
    port 4001 is unavailable" on 11 of 12 consecutive ladder rungs, with nothing
    listening). Through :func:`_allocate_proxy_ports` it steps over the port and
    records it as skipped, which says 4001 was occupied when it was not.

    This does not weaken the check. ``SO_REUSEADDR`` does not permit binding
    over an *active* listener (that needs ``SO_REUSEPORT``), so a port held by a
    running proxy still reads as taken.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _check_proxy_ports(base_port: int, count: int) -> None:
    """Fail closed if the worker proxy ports are out of range or occupied.

    Retained because tests and callers pin this refusal. New code should prefer
    :func:`_allocate_proxy_ports`, which skips an occupied port instead of
    refusing the whole run.
    """
    if not 1 <= base_port <= 65535 or base_port + count - 1 > 65535:
        raise ValueError(
            f"proxy port range {base_port}-{base_port + count - 1} is invalid"
        )
    for port in range(base_port, base_port + count):
        if not _port_is_free(port):
            raise RuntimeError(f"proxy port {port} is unavailable")


def _allocate_proxy_ports(base_port: int, count: int) -> tuple[list[int], list[int]]:
    """*count* bindable ports at or above *base_port*, and the ones skipped.

    **Why this replaces a refusal.** The old gate demanded a *contiguous* free
    range and raised ``proxy port 4001 is unavailable`` otherwise, which made two
    ordinary situations fatal rather than survivable:

    * **Back-to-back runs.** The previous run's replay proxy is still releasing
      4001 when the next is admitted. Measured on an early ladder: N=1 succeeded,
      then N=2, 4, 6 and 8 were each refused in under a second.
    * **Anything else on the box.** One unrelated listener inside
      ``[4001, 4001+N)`` refuses the whole run. The first occupied port above 4001
      on this host is **6443 — kube-apiserver** — so the contiguous form also caps
      the slot count at 2442 regardless of capacity.

    A skipped port is *recorded*, not silently swallowed: the admission evidence
    carries both the ports actually used and the ones stepped over, so a stored
    row says which proxy a worker was on. Still fails closed when it genuinely
    cannot find enough ports — the failure mode being removed is "refused although
    a port was available", not "refused when none was".
    """
    if not 1 <= base_port <= 65535:
        raise ValueError(f"proxy base port {base_port} is invalid")
    chosen: list[int] = []
    skipped: list[int] = []
    port = base_port
    while len(chosen) < count and port <= 65535:
        if _port_is_free(port):
            chosen.append(port)
        else:
            skipped.append(port)
        port += 1
    if len(chosen) < count:
        raise RuntimeError(
            f"only {len(chosen)} of {count} proxy ports are available at or above "
            f"{base_port} (skipped {len(skipped)} occupied); lower the slot count "
            f"or free ports"
        )
    return chosen, skipped


def _read_stream_plan() -> Optional[dict]:
    """A capacity planner's ``plan.json`` as admission provenance, via ``$AGENTSYSPERF_STREAM_PLAN``.

    **Data only.** A plan is a JSON file, not an API: nothing here imports the
    planner that writes it, which is not part of this distribution. Unset
    means no plan, which is the default and changes nothing.

    **The integrity check, and why it is not optional.** ``plan.json`` carries **no
    ``schema`` field** (that is on ``facts.json``), so there is nothing to version
    against — a plan edited by hand, or left over from a different cluster, would
    otherwise be read as authoritative. It does carry ``plan_hash``, a sha256 over
    its own canonical JSON with that key excluded, so the file can verify itself.
    The three lines that recompute it are **deliberately duplicated** from the
    planner's ``derive.plan_hash`` rather than imported; they are pinned by the test
    that reads a real plan, so drift shows up as a failure rather than as a plan
    silently accepted.
    """
    raw = os.environ.get("AGENTSYSPERF_STREAM_PLAN", "").strip()
    if not raw:
        return None
    path = pathlib.Path(raw)
    if not path.is_file():
        raise ValueError(
            f"AGENTSYSPERF_STREAM_PLAN={raw!r} is not a readable file; unset it or "
            f"point it at a density plan.json"
        )
    try:
        plan = json.loads(path.read_text())
    except Exception as exc:
        raise ValueError(f"AGENTSYSPERF_STREAM_PLAN={raw!r} is not valid JSON: {exc}") from exc
    if not isinstance(plan, dict):
        raise ValueError(f"AGENTSYSPERF_STREAM_PLAN={raw!r} is not a JSON object")

    stored = plan.get("plan_hash")
    if not stored:
        raise ValueError(
            f"{raw}: no plan_hash, so this plan cannot verify itself — and plan.json "
            f"carries no schema field either. Refusing rather than trusting it."
        )
    payload = {k: v for k, v in plan.items() if k != "plan_hash"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    recomputed = hashlib.sha256(canonical.encode()).hexdigest()
    if recomputed != stored:
        raise ValueError(
            f"{raw}: plan_hash mismatch — stored {stored[:16]}…, recomputed "
            f"{recomputed[:16]}…. The plan has been edited or truncated since it was "
            f"derived, so its transport/shards/max_feasible_agents describe a "
            f"different cluster. Re-derive the plan rather than running against it."
        )

    shards = plan.get("shards")
    return {
        "plan_path": str(path),
        "plan_hash": stored,
        "plan_hash_verified": True,
        "transport": plan.get("transport"),
        "shards": len(shards) if isinstance(shards, list) else None,
        "max_feasible_agents": plan.get("max_feasible_agents"),
        # The basis travels with the number or the number is unreadable later:
        # density's figures are physical-core-based and run-streams' capacity is
        # logical, so these two must never be compared without it.
        "basis_physical": plan.get("basis_physical"),
    }


def _derived_slot_ceiling(
    *,
    max_slots: int,
    affinity_cpus: int,
    backend_cpus: Optional[int],
    backend_name: str,
    pin_cores: bool,
) -> tuple[int, str]:
    """The largest slot count that passes every slot-count gate, and which one.

    Returns ``(N, gate_name)``. The gate name matters as much as the number: on
    this host ``max_slots`` defaults to 4096, ``affinity_cpus`` is 384 and the
    sandbox backend reports 288 logical CPUs, so the binding gate moves with the
    backend — and a reader told only "288" cannot tell whether raising it means
    editing a flag, adding cores, or scaling a warm pool.

    ``affinity_cpus`` is skipped under ``pin_cores`` because the pinned path is
    gated on the *sum of cpuset widths*, not on the slot count, and pretending
    otherwise would publish a ceiling that a wider task mix breaks.
    """
    limits: list[tuple[int, str]] = [(max_slots, "max_slots")]
    if not pin_cores:
        limits.append((affinity_cpus, "affinity_cpus"))
    if backend_cpus is not None:
        limits.append((backend_cpus, f"{backend_name} capacity"))
    n, gate = min(limits, key=lambda pair: pair[0])
    return n, gate


def _declared_memory_demand_mb(tasks: Sequence[Any], slots: Sequence[TaskSlot]) -> int:
    memory_by_size: dict[int, int] = {}
    for task in tasks:
        size = int(getattr(task, "cpus", 1))
        memory = int(getattr(task, "memory_mb", 0))
        if memory <= 0:
            raise ValueError(f"task {task.task_id!r} has invalid memory budget {memory}")
        memory_by_size[size] = max(memory_by_size.get(size, 0), memory)
    try:
        return sum(memory_by_size[slot.size] for slot in slots)
    except KeyError as exc:
        raise ValueError(f"no memory budget was declared for task size {exc.args[0]}") from exc


def _admit_stream_capacity(
    tasks: Sequence[Any],
    slots: Sequence[TaskSlot],
    *,
    pin_cores: bool,
    base_port: int,
    max_slots: int,
    backend: Any = None,
) -> dict[str, Any]:
    """Validate every resource owned by one live worker slot.

    Backend-agnostic: the gates that are properties of *this host* —
    slot count, CPU affinity, proxy ports — are checked here for every backend,
    and the two that are properties of the execution substrate come from
    ``backend.capacity()``. A backend that cannot answer one returns ``None`` and
    **the gate is skipped with that recorded**, rather than being handed an
    invented number that would fail closed on a limit which does not exist.

    Defaults to Docker, so an existing caller's behaviour is unchanged.
    """
    from agentsysperf.streams.backends import default_backend

    backend = backend or default_backend()

    if not slots:
        raise ValueError("stream planning produced no worker slots")
    if len(slots) > max_slots:
        raise ValueError(
            f"planned slot count {len(slots)} exceeds max_slots={max_slots}"
        )
    if pin_cores and not backend.supports_cpu_pinning:
        # Refused, not ignored. `_worker` would call os.sched_setaffinity on
        # itself, which for a backend whose work runs in a pod on another node
        # constrains only the process that waits — and the run would then record a
        # cpuset as though the workload had been confined to it.
        raise ValueError(
            f"pin_cores is not supported by the {backend.name!r} backend: its "
            f"work does not run in this process, so a CPU affinity mask here "
            f"would constrain the driver and mislabel the run"
        )

    affinity_cpus = _available_affinity_cpus()
    capacity = backend.capacity()
    backend_cpus = capacity.get("cpus")
    backend_memory_mb = capacity.get("memory_mb")

    # The largest slot count that would pass every slot-count gate, and which
    # gate sets it. Computed BEFORE the refusals so each one can name it: "385
    # exceeds 384" tells a reader what failed, "the maximum here is 384, set by
    # affinity_cpus" tells them what to do instead — and the same number is stored
    # so a later reader does not have to re-derive the ceiling from four gates.
    #
    # Only the gates expressible as a bound on N are included. The pinned-cpuset
    # and declared-memory gates depend on which tasks are in the set, not on N
    # alone, so folding them in would invent a ceiling that does not hold for a
    # different task mix. Those two refuse on their own terms below.
    derived_max_slots, binding_gate = _derived_slot_ceiling(
        max_slots=max_slots,
        affinity_cpus=affinity_cpus,
        backend_cpus=backend_cpus,
        backend_name=backend.name,
        pin_cores=pin_cores,
    )
    _ceiling_hint = (
        f" the maximum that would pass every slot-count gate here is "
        f"{derived_max_slots} (set by {binding_gate})"
    )

    if len(slots) > affinity_cpus and not pin_cores:
        raise ValueError(
            f"requested {len(slots)} unpinned slots exceeds the "
            f"host-safe active cap of {affinity_cpus} affinity CPUs; "
            "higher oversubscription is not enabled;" + _ceiling_hint
        )
    if pin_cores and sum(len(slot.budget.cpuset) for slot in slots) > affinity_cpus:
        raise ValueError(
            f"pinned stream slots require more than {affinity_cpus} affinity CPUs"
        )
    if backend_cpus is not None and len(slots) > backend_cpus:
        raise ValueError(
            f"requested {len(slots)} worker slots exceeds {backend.name} capacity "
            f"of {backend_cpus} CPUs;" + _ceiling_hint
        )

    declared_memory_mb = _declared_memory_demand_mb(tasks, slots)
    memory_limit_mb: Optional[int] = None
    if backend_memory_mb is not None:
        memory_capacity_mb = min(_available_memory_mb(), backend_memory_mb)
        memory_limit_mb = int(memory_capacity_mb * 0.8)
        if declared_memory_mb > memory_limit_mb:
            raise ValueError(
                f"declared live container memory {declared_memory_mb} MiB exceeds "
                f"the admission limit of {memory_limit_mb} MiB"
            )

    # Allocate around occupied ports rather than refusing the run. The
    # chosen list is what workers actually bind, so it must travel into the
    # admission evidence AND into _WorkerArgs — a worker computing
    # `base + stream_id` itself would ignore the skips and collide.
    proxy_ports, proxy_ports_skipped = _allocate_proxy_ports(base_port, len(slots))
    return {
        "proxy_ports": proxy_ports,
        "proxy_ports_skipped": proxy_ports_skipped,
        # The ceiling and the gate that sets it, recorded on every admitted
        # run and not only quoted in refusals — so "we ran 8" can be read against
        # "we could have run 288" without re-deriving four gates months later.
        "derived_max_slots": derived_max_slots,
        "derived_max_slots_gate": binding_gate,
        # The capacity plan this run was admitted against, if any. None means
        # no plan was named — not "a plan agreed with this run".
        "density_plan": _read_stream_plan(),
        "mode": "pinned" if pin_cores else "unpinned",
        "backend": backend.name,
        "cpuset_applied": pin_cores,
        "cpu_sizes_are_scheduling_classes": not pin_cores,
        "intentional_oversubscription": not pin_cores,
        "requested_slots": len(slots),
        "affinity_cpus": affinity_cpus,
        # Kept under the historical key so stored rows stay comparable, and named
        # again under a backend-neutral one. None means the backend could not say
        # and the gate did not run — never "zero capacity".
        "docker_cpus": backend_cpus,
        "backend_cpus": backend_cpus,
        "declared_memory_mb": declared_memory_mb,
        "admission_memory_mb": memory_limit_mb,
        "gates_skipped": (
            [] if backend_memory_mb is not None
            else ["declared_memory_vs_backend_capacity"]
        ),
        # WHAT was counted, not just how much. The two backends now report CPU
        # capacity in the same unit by completely different means (Docker's NCPU vs
        # an NRI balloon's declared width), and `backend_cpus: 288` alone cannot be
        # compared to a later run — or to a density figure, whose basis is physical
        # cores. Called after capacity() so a backend can report what that resolved.
        "backend_metadata": backend.metadata(),
        # Kept for comparability with stored rows that predate port allocation. With skips
        # these describe the *requested* window, not the ports used; read
        # `proxy_ports` for what a worker actually bound.
        "proxy_port_start": base_port,
        "proxy_port_end": base_port + len(slots) - 1,
    }


def _preflight_docker_network_capacity(slot_count: int) -> None:
    """Verify Docker can create one bridge network per concurrent worker."""
    probe_count = min(slot_count, _DOCKER_NETWORK_PROBE_LIMIT)
    if probe_count < slot_count:
        logger.warning(
            "Bounding Docker network capacity preflight to %d probes for "
            "%d requested worker slots",
            probe_count,
            slot_count,
        )
    # No leading underscore: containerd/nerdctl enforces
    # ^[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)* on network names where Docker does not.
    prefix = f"agentsysperf_netprobe_{os.getpid()}_"
    created: list[str] = []
    primary_error: BaseException | None = None
    try:
        for index in range(probe_count):
            name = f"{prefix}{index}"
            try:
                proc = subprocess.run(
                    ["docker", "network", "create", name],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=30,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("docker is required for task-sized streams") from exc
            if proc.returncode:
                raise RuntimeError(
                    f"Docker could create only {len(created)}/{probe_count} "
                    f"network probes for {slot_count} requested stream "
                    f"slots: {proc.stderr.strip()}"
                )
            created.append(name)
    except BaseException as exc:
        primary_error = exc
    finally:
        cleanup_errors: list[str] = []
        for name in created:
            try:
                proc = subprocess.run(
                    ["docker", "network", "rm", name],
                    capture_output=True,
                    check=False,
                    text=True,
                )
                if proc.returncode:
                    cleanup_errors.append(f"{name}: {proc.stderr.strip()}")
            except Exception as exc:  # noqa: BLE001
                cleanup_errors.append(f"{name}: {type(exc).__name__}: {exc}")
        if cleanup_errors and primary_error is None:
            primary_error = CleanupError(
                "Docker network capacity probe cleanup failed: "
                + "; ".join(cleanup_errors)
            )
    if primary_error is not None:
        raise primary_error


class CleanupError(RuntimeError):
    """Raised when scoped Docker cleanup cannot reach a verified zero state."""


def _worker_error_from_result(result: Mapping[str, Any]) -> WorkerError:
    """Reconstruct the primary worker failure without losing its traceback."""
    error = result.get("error") or "worker failed without an error message"
    if result.get("error_type") == "CleanupError" and not result.get("cleanup_error"):
        return CleanupError(error)
    return WorkerError(
        error,
        run_id=result.get("run_id"),
        traceback_text=result.get("traceback"),
        cleanup_error=result.get("cleanup_error"),
    )


def _list_scoped_containers(run_id_prefix: str) -> list[str]:
    proc = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"name=^{re.escape(run_id_prefix)}_",
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    if getattr(proc, "returncode", 0):
        raise CleanupError(
            f"docker container listing failed: {getattr(proc, 'stderr', '').strip()}"
        )
    return proc.stdout.split()


def _list_scoped_networks(run_id_prefix: str) -> list[str]:
    proc = subprocess.run(
        ["docker", "network", "ls", "--format", "{{.Name}}"],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    if getattr(proc, "returncode", 0):
        raise CleanupError(
            f"docker network listing failed: {getattr(proc, 'stderr', '').strip()}"
        )
    return [
        name
        for name in proc.stdout.splitlines()
        if name.startswith(f"{run_id_prefix}_")
    ]


def _docker_storage_stats() -> dict[str, Any]:
    """Capture Docker storage usage without deleting any cached images."""
    try:
        proc = subprocess.run(
            ["docker", "system", "df", "--format", "{{json .}}"],
            capture_output=True,
            check=False,
            text=True,
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode:
        return {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
    return {"raw": proc.stdout.strip()}


def _cleanup_point_containers(
    run_id_prefix: str,
    *,
    timeout_s: float = 120.0,
    retry_interval_s: float = 0.25,
) -> dict[str, Any]:
    """Remove and verify only resources belonging to one run prefix.

    Docker may report a stopped container or attached network briefly after
    Harbor returns. Re-listing after every removal attempt turns teardown into
    a barrier and makes transient Docker races visible to the caller.
    """
    if not run_id_prefix:
        raise ValueError("run_id_prefix must be non-empty")

    deadline = time.monotonic() + max(0.0, timeout_s)
    attempts = 0
    first_containers: list[str] | None = None
    first_networks: list[str] | None = None
    last_error: Exception | None = None
    removed_containers: set[str] = set()
    removed_networks: set[str] = set()

    while True:
        attempts += 1
        try:
            containers = _list_scoped_containers(run_id_prefix)
            networks = _list_scoped_networks(run_id_prefix)
            if first_containers is None:
                first_containers = list(containers)
                first_networks = list(networks)

            if not containers and not networks:
                return {
                    "containers_before": len(first_containers or ()),
                    "networks_before": len(first_networks or ()),
                    "containers_removed": len(removed_containers),
                    "networks_removed": len(removed_networks),
                    "containers_after": 0,
                    "networks_after": 0,
                    "attempts": attempts,
                }

            if containers:
                proc = subprocess.run(
                    ["docker", "rm", "-f", *containers],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=60,
                )
                if getattr(proc, "returncode", 0) == 0:
                    removed_containers.update(containers)
                else:
                    last_error = CleanupError(
                        "docker container removal failed: "
                        f"{getattr(proc, 'stderr', '').strip()}"
                    )

            for network in networks:
                proc = subprocess.run(
                    ["docker", "network", "rm", network],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=60,
                )
                if getattr(proc, "returncode", 0) == 0:
                    removed_networks.add(network)
                else:
                    last_error = CleanupError(
                        f"docker network removal failed for {network}: "
                        f"{getattr(proc, 'stderr', '').strip()}"
                    )
        except Exception as exc:  # noqa: BLE001
            last_error = exc

        if time.monotonic() >= deadline:
            try:
                remaining_containers = _list_scoped_containers(run_id_prefix)
                remaining_networks = _list_scoped_networks(run_id_prefix)
            except Exception as exc:  # noqa: BLE001
                remaining_containers = ["<listing failed>"]
                remaining_networks = ["<listing failed>"]
                last_error = exc
            if not remaining_containers and not remaining_networks:
                return {
                    "containers_before": len(first_containers or ()),
                    "networks_before": len(first_networks or ()),
                    "containers_removed": len(removed_containers),
                    "networks_removed": len(removed_networks),
                    "containers_after": 0,
                    "networks_after": 0,
                    "attempts": attempts,
                }
            raise CleanupError(
                f"scoped Docker cleanup failed for {run_id_prefix!r}; "
                f"remaining containers={remaining_containers}, "
                f"networks={remaining_networks}; last error={last_error}"
            ) from last_error

        time.sleep(min(retry_interval_s, max(0.0, deadline - time.monotonic())))


def _selected_tasks(base_cfg: RunConfig, task_names: Sequence[str]) -> list[Any]:
    requested = [_short_name(name) for name in task_names]
    if not requested:
        raise ValueError("task_names must be non-empty")

    resolved = list(
        _load_harbor_tasks_cached(
            dataset_name=base_cfg.dataset_name,
            ref=base_cfg.dataset_ref,
            task_names=requested,
            limit=None,
        )
    )
    by_name = {_short_name(task.task_id): task for task in resolved}
    missing = [name for name in requested if name not in by_name]
    if missing:
        raise ValueError(f"Harbor did not resolve requested task(s): {missing}")
    return [by_name[name] for name in requested]


def _task_histogram(tasks: Iterable[Any]) -> dict[int, int]:
    histogram: dict[int, int] = {}
    for task in tasks:
        size = int(getattr(task, "cpus", 1))
        if size <= 0:
            raise ValueError(f"task {task.task_id!r} has invalid CPU budget {size}")
        histogram[size] = histogram.get(size, 0) + 1
    return histogram


def _ensure_task_images(tasks: Iterable[Any]) -> None:
    """Require all selected task images before timing starts."""
    from agentsysperf.benchmarks.terminal_bench.prebuild import ensure_task_images

    ensure_task_images(tasks)


@dataclass(frozen=True)
class _WorkerArgs:
    stream_id: int
    slot: TaskSlot
    task_queue: Any
    result_queue: Any
    base_cfg: RunConfig
    cleanup_lock: Any = None
    # Crosses a process boundary via mp spawn, so it must stay picklable — see
    # agentsysperf.streams.backends. None means "resolve the default in the
    # worker", which keeps older pickles loadable.
    backend: Any = None
    #: The replay-proxy port this worker owns, allocated by admission.
    #: ``None`` keeps the historical ``base + stream_id`` behaviour, so an older
    #: pickle still loads and a caller that skips admission still works.
    proxy_port: Optional[int] = None
    #: Set by the parent after a fatal item: finish the item in hand, take no more.
    #: ``None`` (an older pickle, or a direct caller) never stops early.
    stop_event: Any = None


def _worker(args: _WorkerArgs) -> None:
    from agentsysperf.streams.backends import default_backend

    backend = args.backend or default_backend()
    # Only where the work runs in THIS process. `_admit_stream_capacity` already
    # refuses pin_cores for a backend that says otherwise, so reaching here with a
    # cpuset and an unpinnable backend would be a bug; guard anyway rather than
    # silently pinning the wrong process.
    if args.slot.budget.cpuset and backend.supports_cpu_pinning:
        os.sched_setaffinity(0, set(args.slot.budget.cpuset))
    # Prefetch (opt-in). Provisioning is 8.56 s of a 28.6 s mean task at N=8 and every
    # task pays it before its agent does anything. A worker cannot know its next
    # task in advance — the queue is shared — so the only way to overlap the
    # provision with work already in flight is to pull one item ahead and build
    # its pod in the background while the current task runs.
    #
    # Default OFF: an unset variable must reproduce today's behaviour exactly, so
    # stored rows stay comparable (same reason `default_backend()` uses an env var).
    prefetch = os.environ.get("AGENTSYSPERF_STREAM_PREFETCH", "").strip().lower() in (
        "1", "true", "yes"
    )
    lookahead: Any = None          # the (name, repeat_index) pulled early, if any
    lookahead_thread: Any = None
    saw_sentinel = False

    def _stopping() -> bool:
        return args.stop_event is not None and args.stop_event.is_set()

    def _run_id_for(nm: str, rep: int) -> str:
        sfx = f"_r{rep}" if rep else ""
        return f"{args.base_cfg.run_id}_s{args.stream_id}_{_short_name(nm)}{sfx}"

    def _prefetch_next() -> None:
        """Pull one item ahead and provision its pod off the critical path.

        Only ever *adds* a warm pod. Every failure path here is swallowed and
        logged: a prefetch that raises must not fail the task currently running,
        and the ordinary path will simply provision normally.
        """
        nonlocal lookahead, lookahead_thread, saw_sentinel
        if lookahead is not None or saw_sentinel or _stopping():
            return
        try:
            nxt = args.task_queue.get_nowait()
        except Exception:  # noqa: BLE001 — empty queue is the common case
            return
        if nxt is None:
            # Never consume a sentinel on the lookahead path: worker termination
            # must stay exactly as it is. Put it back and stop prefetching.
            saw_sentinel = True
            try:
                args.task_queue.put(None)
            except Exception:
                logger.warning("could not return the queue sentinel", exc_info=True)
            return
        lookahead = nxt
        factory = (args.base_cfg.adapter_kwargs or {}).get("environment_factory")
        if factory is None or not hasattr(factory, "prefetched"):
            return  # nothing to prefetch into; the task still runs normally

        nm, rep = nxt
        rid = _run_id_for(nm, rep)

        def _build() -> None:
            try:
                tasks = _selected_tasks(args.base_cfg, [nm])
                env = factory(tasks[0], run_id=rid)
                asyncio.run(env.start())
                factory.prefetched[rid] = env
                logger.info("prefetch: pre-provisioned %s for %s", nm, rid)
            except Exception:
                logger.warning("prefetch of %s failed; it will provision "
                               "normally", nm, exc_info=True)

        lookahead_thread = threading.Thread(
            target=_build, name=f"asp-prefetch-{args.stream_id}", daemon=True)
        lookahead_thread.start()

    while True:
        if _stopping():
            # A pre-provisioned lookahead pod is left to the parent's run-level
            # sweep, which selects on this run's prefix.
            return
        if lookahead is not None:
            item, lookahead = lookahead, None
        else:
            item = args.task_queue.get()
        if item is None:
            return
        name, repeat_index = item
        if prefetch:
            _prefetch_next()
        task_run_id = _run_id_for(name, repeat_index)
        cfg = dataclasses.replace(
            args.base_cfg,
            tasks=[name],
            run_id=task_run_id,
            # A task of a ladder never runs with "every plugin": that registered
            # l3_cgroup per task pod on top of the rung's node-scope counters, and the
            # two sets then shared the core PMU — every rung's running fraction fell to
            # 0.6-0.8 and the per-pod ones to 0.36. The rung's counters are the node
            # window's (one set per node); a task's are the density set.
            profile=args.base_cfg.profile or STREAM_TASK_PROFILE,
            adapter_kwargs={
                **(args.base_cfg.adapter_kwargs or {}),
                # Only hand the adapter a budget the environment can actually
                # apply. `HarborAdapter._pin_environment` RAISES when a budget is
                # present and the environment has no `pin` — which is correct of it,
                # since silently dropping the budget would report a cpuset the
                # workload never had. But passing one unconditionally made every
                # sandbox task fail with "SandboxPodEnvironment does not support
                # task-sized resource pinning": the pod's cpuset is set by the NRI
                # balloon, not by this process. `supports_cpu_pinning` is the
                # backend's own answer to that question, so ask it.
                **({"resource_budget": args.slot.budget}
                   if backend.supports_cpu_pinning else {}),
            },
            # Use the port admission allocated for this worker. Falling back
            # to `base + stream_id` would re-derive a port that admission may have
            # deliberately skipped as occupied.
            proxy_port=(
                args.proxy_port
                if args.proxy_port is not None
                else (args.base_cfg.proxy_port or 4001) + args.stream_id
            ),
            # Every task run shares --output, and every proxy opened (and truncated)
            # the one replay_proxy.log in it. Without --output each task run's
            # directory is already its own ($TMPDIR/agentsysperf_scratch/<run id>).
            proxy_log=(
                pathlib.Path(args.base_cfg.output_dir) / task_run_id / "replay_proxy.log"
                if args.base_cfg.output_dir is not None
                else None
            ),
        )
        summary = None
        primary_error: WorkerError | None = None
        cleanup_report: dict[str, Any] | None = None
        cleanup_error: Exception | None = None
        storage_before = backend.storage_stats()
        try:
            summary = run_benchmark(cfg)
        except Exception as exc:  # noqa: BLE001
            primary_error = WorkerError(
                f"worker task {cfg.run_id} failed: {type(exc).__name__}: {exc}",
                run_id=cfg.run_id,
                traceback_text=traceback.format_exc(),
            )
        finally:
            # The backend owns its own prefix convention: compose project names
            # and DNS-1123 labels do not sanitize the same way.
            try:
                if args.cleanup_lock is None:
                    cleanup_report = backend.cleanup(cfg.run_id)
                else:
                    with args.cleanup_lock:
                        cleanup_report = backend.cleanup(cfg.run_id)
            except Exception as exc:  # noqa: BLE001
                cleanup_error = exc
            storage_after = backend.storage_stats()

        if primary_error is not None and cleanup_error is not None:
            primary_error.cleanup_error = (
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
        error = primary_error or cleanup_error
        result = {
            "stream_id": args.stream_id,
            "task": name,
            "task_size": args.slot.size,
            "repeat": repeat_index,
            "run_id": summary.run_id if summary is not None else cfg.run_id,
            "passed": summary.passed if summary is not None else 0,
            "total": summary.total if summary is not None else 0,
            "execution_failures": (
                summary.execution_failures if summary is not None else 0
            ),
            "oracle_failures": (
                summary.oracle_failures if summary is not None else 0
            ),
            "invalid_reasons": list(summary.invalid_reasons) if summary is not None else [],
            "error": f"{type(error).__name__}: {error}" if error else None,
            "cleanup": cleanup_report,
            "docker_storage_before": storage_before,
            "docker_storage_after": storage_after,
            "fatal": primary_error is not None or cleanup_error is not None,
            "error_type": type(error).__name__ if error else None,
            "traceback": primary_error.traceback_text if primary_error else None,
            "cleanup_error": (
                f"{type(cleanup_error).__name__}: {cleanup_error}"
                if cleanup_error and primary_error
                else None
            ),
        }
        args.result_queue.put(result)
        if summary is not None:
            _record_point_metadata(
                summary.run_id,
                {
                    "stream_id": args.stream_id,
                    "task_size": args.slot.size,
                    "cleanup": cleanup_report,
                    "docker_storage_before": storage_before,
                    "docker_storage_after": storage_after,
                },
            )
        if primary_error is not None:
            raise primary_error
        if cleanup_error is not None:
            raise cleanup_error


#: Suffix marking the parent's node-window ``runs`` row. It is NOT a task, and any
#: consumer that counts task rows must exclude it — ``run-streams`` writes one row
#: per task, so an unrecognised extra row silently inflates a task count (and
#: therefore every per-task average derived from it).
NODE_WINDOW_SUFFIX = "__nodewindow"


#: The measurement profile a ladder's task runs use when none was given: the
#: per-container set with no PMU layer. The rung's hardware counters come from the node
#: window (one node-scope set per sandbox node), never from per-pod sets at density.
STREAM_TASK_PROFILE = "density"


class _NodeWindow:
    """Parent-side owner of the node-scoped measurement layers.

    One ``RunContext`` in the parent process, spanning launch to drain, holding
    ``l1_system`` and ``power`` — the two layers that are meaningless per task.
    Written under ``<base_run_id>__nodewindow`` so the reading is attributed to the
    window it actually covers rather than to an arbitrary task, and so a reader can
    tell it apart from a task row by name.

    Every failure here is swallowed and logged. A node sampler that cannot start is
    a missing *context* row; failing the run over it would trade the whole
    experiment for a diagnostic.

    The row names the build that took it, as a task row does (``agentsysperf_version``
    and ``provenance``, on both of its writes). Its readings are measurements too,
    and it used to be the one row of a rung with neither.
    """

    def __init__(self, base_run_id: str) -> None:
        self.run_id = f"{base_run_id}{NODE_WINDOW_SUFFIX}"
        self._ctx: Any = None
        self._span: Any = None
        self._t0: Optional[float] = None
        self._pmu: Optional[Dict[str, Any]] = None
        identity = {"agentsysperf_version": _suite_version(), "provenance": _provenance()}
        self._identity = {k: v for k, v in identity.items() if v is not None}

    def start(self) -> None:
        # Kept apart from the layers below, which can be absent (another process owns
        # the node-wide ones): the role observers answer for a window either way.
        self._t0 = time.time()
        try:
            # Hardware counters on each sandbox node's pod population for exactly this
            # rung (agentsysperf/pmu/node_scope): one set per node, never one per pod.
            from agentsysperf.pmu import node_scope

            self._pmu = node_scope.start(self.run_id)
            if self._pmu["sets"]:
                logger.info("node pmu: counting on %s", sorted(self._pmu["sets"]))
            if self._pmu["errors"]:
                logger.info("node pmu: not counting on %s", self._pmu["errors"])
        except Exception:
            logger.warning("node pmu: could not start", exc_info=True)
            self._pmu = None
        try:
            from agentsysperf.protocols import discover_measurements
            from agentsysperf.runner import RunContext, track_span

            found = discover_measurements()
            # Only the node-scoped ones. Taking anything process- or
            # container-scoped here would measure the PARENT, which does no task
            # work — a number that looks like driver cost and is not.
            wanted = [m for name, m in sorted(found.items())
                      if name in ("l1_system", "power")
                      and getattr(m, "node_scoped", False)]
            if not wanted:
                logger.info("node window: no node-scoped layers registered; skipping")
                return
            # run_id AND result_store are both required for persistence: without a
            # store RunContext is JSON-only (runner.py:406-410), which is how the
            # first version of this wrote a bare `runs` row and zero measurement
            # rows — the sampler ran and its records went nowhere.
            from agentsysperf.home import store_dsn
            from agentsysperf.storage import open_store

            self._ctx = RunContext(
                measurements=wanted,
                run_id=self.run_id,
                result_store=open_store(store_dsn()),
                run_metadata={"node_window": True, "measured_scope": "stream_window",
                              **self._identity},
            )
            self._ctx.__enter__()
            self._span = track_span(self._ctx, f"{self.run_id}::window",
                                    kind="governance", node_id="stream_window")
            self._span.__enter__()
            logger.info("node window open (%s) holding %s",
                        self.run_id, [getattr(m, "name", "?") for m in wanted])
        except Exception:
            logger.warning("node window failed to start; node-level rows will be "
                           "absent for this run", exc_info=True)
            self._ctx = self._span = None

    def stop(self) -> None:
        # Role load is written LAST: closing the context persists the row's metadata
        # with an upsert, which would replace a role_load merged in before it.
        try:
            self._close_layers()
        finally:
            self._record_role_load()

    def _close_layers(self) -> None:
        if self._span is None and self._ctx is None:
            return
        try:
            if self._span is not None:
                self._span.__exit__(None, None, None)
            if self._ctx is not None:
                # stop() persists metadata + measurements + spans itself; a manual
                # _record_point_metadata here would only re-write the row it already
                # wrote, and did so previously WITHOUT the measurements.
                self._ctx.__exit__(None, None, None)
                logger.info("node window closed (%s): %d record(s)",
                            self.run_id, len(getattr(self._ctx, "records", []) or []))
        except Exception:
            logger.warning("node window failed to close cleanly", exc_info=True)
        finally:
            self._span = self._ctx = None

    def _record_role_load(self) -> None:
        """Ask every role observer for this window and store it as ``role_load``.

        The driver, router, sandbox and store CPU and memory over exactly this rung, per
        node (src/agentsysperf/streams/role_load.py). No observer is a recorded absence,
        never a failed run.
        """
        if self._t0 is None:
            return
        try:
            from agentsysperf.streams import role_load

            reading = role_load.query(self._t0, time.time())
            if not reading["nodes"]:
                logger.info("role load: no observer answered (%s)",
                            "; ".join(reading["errors"]) or "none found")
            pmu = None
            if self._pmu is not None:
                try:
                    from agentsysperf.pmu import node_scope

                    pmu = node_scope.stop(self._pmu)
                except Exception:
                    logger.warning("node pmu: could not read the rung", exc_info=True)
                self._pmu = None
            _record_point_metadata(self.run_id, {
                "node_window": True, "measured_scope": "stream_window",
                **self._identity,
                "role_load": reading,
                # Per node: IPC, miss rates, instructions/s, CPU seconds and effective GHz
                # of kubepods.slice over the rung (node_scope.stop); refusals in errors.
                "pmu": pmu,
            })
        except Exception:
            logger.warning("role load: could not record the window", exc_info=True)
        finally:
            self._t0 = None


def _record_point_metadata(run_id: str, point_metadata: Mapping[str, Any]) -> None:
    """Merge per-run Docker lifecycle evidence into the canonical store."""
    store = None
    try:
        from agentsysperf.home import store_dsn
        from agentsysperf.storage import open_store

        store = open_store(store_dsn())
        current = store.get_run(run_id) or {}
        known = (
            "start_time",
            "end_time",
            "hardware_sku",
            "model",
            "total_tasks",
            "passed_tasks",
            "benchmark_id",
            "optimization_profile",
            "numa_policy",
            "agentsysperf_version",
            "result_digest",
            "owner_id",
            "owner_kind",
            "host_id",
            "status",
        )
        metadata = dict(current.get("metadata") or {})
        metadata.update(point_metadata)
        store.store_run_metadata(
            run_id=run_id,
            metadata={
                **{key: current[key] for key in known if key in current},
                **metadata,
            },
        )
    except Exception:
        logger.warning(
            "failed to record Docker lifecycle metadata for %s", run_id, exc_info=True
        )
    finally:
        if store is not None:
            store.close()


#: Store connections kept free beyond one per slot: this orchestrator's own, the
#: dashboard's, and anything else sharing the store.
STORE_CONNECTION_MARGIN = 10


def _check_store_headroom(slot_count: int) -> dict[str, Any]:
    """Refuse a rung the result store cannot hold, and return the reading to record.

    A worker holds one store connection at a time — its task's (closed when
    run_benchmark returns), then :func:`_record_point_metadata`'s — so a rung needs
    one per slot. Past ``max_connections`` a worker's connect raises mid-rung and
    the rung fails as a worker error long after it started; this makes it a
    refusal before it starts. The toolkit's pgvector defaults to 100, which failed
    a ladder near N=90. A store that cannot report a budget (SQLite) or a reading
    that fails skips the gate, and says so.
    """
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store

    store = open_store(store_dsn())
    try:
        read = getattr(store, "connection_headroom", None)
        if read is None:
            return {"gate": "skipped", "reason": f"{type(store).__name__} has no connection limit"}
        try:
            reading = read()
        except Exception as exc:  # noqa: BLE001
            logger.warning("store connection budget unreadable (%s); the gate is skipped", exc)
            return {"gate": "skipped", "reason": f"unreadable: {exc}"}
    finally:
        store.close()
    free = reading["max_connections"] - reading["superuser_reserved"] - reading["in_use"]
    need = slot_count + STORE_CONNECTION_MARGIN
    if need > free:
        raise RuntimeError(
            f"the result store cannot hold this rung — {slot_count} slots need "
            f"{need} connections (one per slot + {STORE_CONNECTION_MARGIN} margin), and "
            f"it has {free} free: max_connections {reading['max_connections']}, "
            f"{reading['superuser_reserved']} reserved for superusers, "
            f"{reading['in_use']} in use. Raise max_connections (deploy/cluster profile "
            f"store.max_connections) or lower the slot count.")
    return {"gate": "applied", **reading, "free": free, "need": need}


#: Beyond one task's own cap and cancel grace: how long the in-flight items get to
#: finish, and clean up after themselves, once another item has failed fatally.
_FATAL_DRAIN_MARGIN_S = 120.0


def _supervise(
    processes: Sequence[Any],
    result_queue: Any,
    total: int,
    results: list[dict[str, Any]],
    *,
    deadline: float,
    drain_s: float,
    stop_event: Any,
    on_task_done: Callable[[dict[str, Any], int, int], None] | None = None,
) -> int:
    """Collect results until *total* arrive; return how many did.

    A fatal result stops the run, but not by killing the siblings: SIGTERM mid-task
    skipped their per-task cleanup barrier and left their pods to the final sweep,
    and discarded rows that were about to be written. So it sets *stop_event*
    (workers take no new item), keeps collecting until the workers have exited or
    *drain_s* has passed, and then raises the first fatal error. Whatever is still
    running after that is the caller's to terminate.
    """
    completed = 0
    idle_after_exit = 0
    fatal: BaseException | None = None
    stop_by = deadline
    while completed < total:
        if time.monotonic() >= stop_by:
            if fatal is not None:
                logger.error("in-flight stream items still running %.0fs after a "
                             "fatal one; stopping them", drain_s)
                break
            raise WorkerSupervisionError(
                "stream supervision deadline exceeded "
                f"after {completed}/{total} task results"
            )
        try:
            result = result_queue.get(timeout=0.5)
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                idle_after_exit += 1
                if idle_after_exit >= 4:
                    if fatal is not None:
                        break
                    raise WorkerSupervisionError(
                        f"all stream workers exited after "
                        f"{completed}/{total} task results"
                    )
            continue
        idle_after_exit = 0
        results.append(result)
        completed += 1
        if on_task_done is not None:
            on_task_done(result, completed, total)
        if result.get("fatal"):
            if fatal is None:
                fatal = _worker_error_from_result(result)
                stop_event.set()
                stop_by = min(deadline, time.monotonic() + drain_s)
                logger.error("fatal stream item (%s); dispatching no more and "
                             "letting in-flight items finish", fatal)
            else:
                logger.error("another fatal stream item while draining: %s",
                             result.get("error"))
    if fatal is not None:
        raise fatal
    return completed


def _shutdown_workers(processes: Sequence[Any]) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        if process.pid is None:
            continue
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)


def run_task_sized_streams(
    base_cfg: RunConfig,
    task_names: Sequence[str],
    *,
    slots: int | None = None,
    total_cores: int | None = None,
    pin_cores: bool = False,
    max_slots: int = 4096,
    stream_multiple: float = 2.0,
    launch_stagger_s: float = 0.0,
    supervision_timeout_s: float | None = None,
    on_task_done: Callable[[dict[str, Any], int, int], None] | None = None,
    backend: Any = None,
) -> list[dict[str, Any]]:
    """Run a task mix on matching-size runc worker slots.

    The selected Terminal-Bench tasks are resolved and image-prepared in the
    parent. Workers only receive slots that exactly match their queue's task
    CPU budget. Unpinned scheduling is the default and permits oversubscription;
    ``pin_cores=True`` retains the NUMA-local CPU-set behavior.
    """
    if base_cfg.benchmark not in ("terminal-bench", "terminal_bench"):
        raise ValueError("task-sized streams support terminal-bench only")
    if stream_multiple <= 0:
        raise ValueError(f"stream_multiple must be positive, got {stream_multiple}")
    if max_slots <= 0:
        raise ValueError(f"max_slots must be positive, got {max_slots}")
    if slots is not None and total_cores is not None:
        raise ValueError("slots and total_cores are mutually exclusive")
    if pin_cores and slots is not None:
        raise ValueError("slots cannot be combined with pin_cores")
    if pin_cores and total_cores is None:
        raise ValueError("pin_cores requires total_cores")
    requested = total_cores if slots is None else slots
    if requested is None:
        raise ValueError("one of slots or total_cores is required")
    if requested <= 0:
        raise ValueError(f"slot count must be positive, got {requested}")

    # One admission and cleanup path for every engine. A caller that names
    # no backend gets the env-selected engine's PAIR -- gates and per-task factory
    # together -- so the backend can never be the pod cluster while tasks go to Docker.
    # Unset, that is Docker, so an existing caller behaves exactly as before.
    if backend is None:
        from agentsysperf.engines import bind_selected

        if not base_cfg.run_id:  # the run-group label must be the base id the sweep uses
            base_cfg = dataclasses.replace(
                base_cfg, run_id=f"task_sized_streams_{int(time.time())}")
        binding = bind_selected("run-streams", run_id=base_cfg.run_id)
        backend = binding.stream_backend
        kwargs = dict(base_cfg.adapter_kwargs or {})
        if "environment_factory" not in kwargs:
            # Only then is the whole pair in effect, so only then is it recorded; a
            # caller's own factory is respected and its engine is not guessed.
            if binding.environment_factory is not None:
                kwargs["environment_factory"] = binding.environment_factory
            base_cfg = dataclasses.replace(base_cfg, adapter_kwargs=kwargs,
                                           engine=base_cfg.engine or binding.metadata())

    tasks = _selected_tasks(base_cfg, task_names)
    if pin_cores:
        planned_slots = plan_task_slots(requested, _task_histogram(tasks))
    else:
        planned_slots = plan_unpinned_task_slots(
            requested,
            _task_histogram(tasks),
            max_slots=max_slots,
        )
    admission = _admit_stream_capacity(
        tasks,
        planned_slots,
        pin_cores=pin_cores,
        base_port=base_cfg.proxy_port or 4001,
        max_slots=max_slots,
        backend=backend,
    )
    # The ports admission reserved, in slot order. Empty when a caller
    # supplied its own admission dict without them, in which case workers fall
    # back to base + stream_id exactly as before.
    _admitted_ports: list[int] = list(admission.get("proxy_ports") or [])
    if _admitted_ports and admission.get("proxy_ports_skipped"):
        logger.info(
            "proxy ports: using %s, skipped %s as occupied (skipped rather "
            "than refusing the run)",
            _admitted_ports, admission["proxy_ports_skipped"],
        )

    backend.preflight(len(planned_slots))
    # Preflight reads things admission could not (the sandbox backend's pod
    # headroom); refreshed here, or the stored metadata predates the reading.
    admission["backend_metadata"] = backend.metadata()
    admission["store_headroom"] = _check_store_headroom(len(planned_slots))
    backend.ensure_images(tasks)

    base_run_id = base_cfg.run_id or f"task_sized_streams_{int(time.time())}"
    base_cfg = dataclasses.replace(
        base_cfg,
        run_id=base_run_id,
        preresolved_tasks=tasks,
        # The spawned workers never load the dataset, so they store this load's record.
        dataset_meta=harbor_dataset_meta(base_cfg.dataset_name, base_cfg.dataset_ref),
        adapter_kwargs={**(base_cfg.adapter_kwargs or {}), "force_build": False},
        stream_metadata=admission,
    )

    repeats = max(1, math.ceil(stream_multiple * len(planned_slots) / len(tasks)))
    items = [
        (name, repeat_index) for repeat_index in range(repeats) for name in task_names
    ]
    task_size = {_short_name(task.task_id): int(task.cpus) for task in tasks}

    mp_context = mp.get_context("spawn")
    queues = {
        size: mp_context.Queue() for size in {slot.size for slot in planned_slots}
    }
    slots_by_size: dict[int, list[TaskSlot]] = {}
    for slot in planned_slots:
        slots_by_size.setdefault(slot.size, []).append(slot)
    for name, repeat_index in items:
        queues[task_size[_short_name(name)]].put((name, repeat_index))
    for size, size_slots in slots_by_size.items():
        for _ in size_slots:
            queues[size].put(None)

    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store

    open_store(store_dsn()).close()
    results: list[dict[str, Any]] = []
    result_queue = mp_context.Queue()
    # Unserialized cleanup. The global lock made every worker's cleanup serialize against every
    # other's, so N agents could start concurrently but had to FINISH one at a
    # time — a serialization point directly on the per-task overhead path that
    # the first ladders measured as the contended one.
    #
    # It is only safe to drop **because cleanup selects by run-id label**, and the
    # order matters both ways:
    #   * Before the labels, each cleanup did a namespace-wide LIST and matched by name
    #     prefix. Dropping the lock then would have turned one serialized 925 KB
    #     read into up to 2N concurrent ones against the apiserver — which can run
    #     on the driver's own node. Faster in principle, self-inflicted load in
    #     practice.
    #   * With the labels, a worker selects on its OWN per-task run-id label, so two
    #     workers' cleanups address disjoint objects and cannot race over the same
    #     Sandbox.
    # Set AGENTSYSPERF_STREAM_SERIALIZE_CLEANUP=1 to restore the lock — an env var
    # rather than a removal, following `default_backend()`, so the old behaviour
    # stays one variable away if a cluster ever needs it.
    serialize_cleanup = os.environ.get(
        "AGENTSYSPERF_STREAM_SERIALIZE_CLEANUP", ""
    ).strip().lower() in ("1", "true", "yes")
    cleanup_lock = mp_context.Lock() if serialize_cleanup else None
    stop_event = mp_context.Event()
    if serialize_cleanup:
        logger.info("cleanup is serialized across workers (unserialized cleanup disabled by env)")
    processes: list[Any] = []
    stream_id = 0
    for size, size_slots in sorted(slots_by_size.items()):
        for slot in size_slots:
            processes.append(
                mp_context.Process(
                    target=_worker,
                    args=(
                        _WorkerArgs(
                            stream_id,
                            slot,
                            queues[size],
                            result_queue,
                            base_cfg,
                            cleanup_lock,
                            backend,
                            # The port admission actually reserved for this
                            # worker, which may not be base + stream_id if a port
                            # in the window was occupied.
                            _admitted_ports[stream_id]
                            if stream_id < len(_admitted_ports)
                            else None,
                            stop_event,
                        ),
                    ),
                )
            )
            stream_id += 1

    # Node window: the node tier belongs to the PARENT, for the whole window.
    #
    # `l1_system` and `power` are `node_scoped`, so a worker that registers them
    # loses the node lease N-1 times out of N — and the one winner's node reading
    # gets charged to whichever task happened to hold it. Neither outcome is a
    # measurement. Owned here, one sampler covers the window once, and the reading
    # is attributed to the window rather than to a task.
    #
    # Opt-in (`AGENTSYSPERF_STREAM_NODE_WINDOW=1`) because it writes an extra
    # `runs` row: an unset variable reproduces today's behaviour and today's row
    # count exactly. Precedent for a parent-side sampler that runs while children
    # work: `sweep/harbor_sweep.py:306-330`.
    node_window = _NodeWindow(base_run_id) if os.environ.get(
        "AGENTSYSPERF_STREAM_NODE_WINDOW", "").strip().lower() in ("1", "true", "yes") else None

    primary_exception: BaseException | None = None
    try:
        if node_window is not None:
            node_window.start()
        for index, process in enumerate(processes):
            process.start()
            if launch_stagger_s and index < len(processes) - 1:
                time.sleep(launch_stagger_s)
        supervision_deadline = time.monotonic() + (
            supervision_timeout_s
            if supervision_timeout_s is not None
            else max(
                60.0,
                base_cfg.timeout_s
                * math.ceil(len(items) / max(1, len(processes)))
                + 120.0,
            )
        )
        completed = _supervise(
            processes, result_queue, len(items), results,
            deadline=supervision_deadline,
            drain_s=base_cfg.timeout_s + TASK_CANCEL_GRACE_S + _FATAL_DRAIN_MARGIN_S,
            stop_event=stop_event,
            on_task_done=on_task_done,
        )
        if completed != len(items):
            raise WorkerSupervisionError(
                f"stream workers produced {completed}/{len(items)} task results"
            )
        for process in processes:
            process.join(timeout=10)
        failed_workers = [
            process for process in processes if process.exitcode not in (None, 0)
        ]
        if failed_workers:
            raise WorkerError(
                "stream worker failed: "
                + ", ".join(
                    f"pid={process.pid} exitcode={process.exitcode}"
                    for process in failed_workers
                )
            )
    except BaseException as exc:
        primary_exception = exc
        raise
    finally:
        _shutdown_workers(processes)
        if node_window is not None:
            node_window.stop()
        try:
            # The run-level sweep, after every worker's own per-task barrier. Via
            # the backend for the same reason the workers' is: the prefix
            # convention and the resources to remove both differ per backend.
            backend.cleanup(base_run_id)
        except Exception:
            if primary_exception is None:
                raise
            logger.error(
                "stream cleanup failed after primary error; preserving primary error",
                exc_info=True,
            )
    return results


__all__ = [
    "CleanupError",
    "WorkerError",
    "WorkerSupervisionError",
    "run_task_sized_streams",
]
