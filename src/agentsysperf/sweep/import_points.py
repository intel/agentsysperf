#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Import a shell-runner sweep (``point.json`` per cell) into the canonical store.

``harness/scripts/run_density_test_cwf.sh`` — the runner that actually varies
concurrency correctly — writes one ``point.json`` per density cell and nothing
else. The dashboard reads ``sweeps`` / ``sweep_points``. So the working runner is
the one that does not reach the dashboard, and the one that reaches the dashboard
(``harbor_sweep.py``) does not vary its own independent variable. This module
closes that gap without requiring either side to change.

Deliberately generic: any runner that emits ``point.json`` in the documented
shape can be imported, so this is not welded to one script.

See ``docs/adr/0001-two-agent-loops-litellm-and-terminus.md``.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# point.json key -> sweep_points column. Everything not listed here (and not
# dropped below) spills into sweep_points.metadata, which store_sweep_point
# already does for unknown keys — so no migration is needed.
_RENAMES = {
    "concurrency_requested": "concurrency",
    "agents_per_core": "density",
    "p95_agent_exec_s": "p95_trial_latency_s",
}

# Bulky per-trial detail: useful on disk, noise in a JSON column.
_DROP = {"trials", "counters", "__cell_dir__"}

# Raw evidence files the runner leaves beside point.json. Registered as
# artifacts so a rollup can be audited by run_id instead of by remembering a
# path — the same reason the EMON CSV is registered. Kind is the stem, so
# get_artifact_path(run_id, kind="perf_csv") resolves the counters behind a
# cell's IPC figure.
_CELL_ARTIFACTS = (
    ("perf.csv", "perf_csv"),
    ("membw.csv", "membw_csv"),
    ("vmstat.txt", "vmstat_txt"),
    ("telemetry.json", "cpuset_telemetry_json"),
    ("containers.json", "container_telemetry_json"),
    ("harbor_stdout.txt", "harbor_stdout"),
    ("harbor_stderr.txt", "harbor_stderr"),
    ("point.json", "sweep_point_json"),
)

# Node telemetry columns. The runner supplies these from cpuset_telemetry.py; a
# sweep taken before that existed has them absent. Left absent rather than
# zero-filled: ScalingAnalyzer treats a missing value as unmeasured, and a
# fabricated 0.0 would read as "no CPU pressure" and classify a saturated cell
# as headroom_remaining.
_TELEMETRY = (
    "cpu_avg", "cpu_p95", "cpu_peak", "runqueue_max",
    "ctx_sw_per_s", "mem_avail_mb_min", "iowait_pct_avg",
)


def _parse_provenance(path: Path) -> Dict[str, str]:
    """Parse the runner's ``provenance.txt`` (``key: value`` lines)."""
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out


def _agent_from_provenance(prov: Dict[str, str]) -> Optional[str]:
    """Extract the bare agent name from the provenance line.

    ADR 0001: the agent is a recorded parameter, never implied by which file was
    run. A sweep whose agent is unknown cannot be compared to any other sweep,
    so this is load-bearing rather than cosmetic.
    """
    raw = prov.get("agent")
    if not raw:
        return None
    # "oracle (solve.sh, no LLM)" -> "oracle"; "terminus-2 (replay proxy)" -> "terminus-2"
    return raw.split("(")[0].strip() or None


def _driver_host(prov: Dict[str, str]) -> Optional[str]:
    """The node the sweep PROCESS ran on, from either provenance spelling.

    Two runners, two key names: the shell runner writes ``host:`` and the sandbox
    sweep writes ``driver_node: master1 192.0.2.1`` (name then IP). Reading
    only ``host`` left ``runs.host_id`` NULL on every sandbox sweep and
    ``sweeps.metadata.host`` None with it — the field existed, the writer supplied
    the value, and the two never met. Found by importing a real sweep and looking,
    which is the only way this class of gap shows up.
    """
    raw = (prov.get("host") or prov.get("driver_node") or "").strip()
    return raw.split()[0] if raw else None


def _execution_hosts(cell: Dict[str, Any]) -> Tuple[str, ...]:
    """The nodes a cell's work actually ran on, as a sorted tuple.

    Distinct from the driver host: the process that orchestrates a sweep and the
    machines its containers run on are different, and conflating them is how a
    stored row comes to name master1 for work that happened on worker2. The
    runner records it as ``pod_nodes_measured`` (measured after the fact from
    placement, never assumed).

    An empty tuple means the cell did not record placement — older cells, and
    single-node runners that had no reason to. Empty compares equal to empty, so a
    sweep of unrecorded cells still imports; it is a sweep that mixes *recorded*
    hosts that is refused.
    """
    for key in ("pod_nodes_measured", "cpu_nodes_sampled"):
        got = cell.get(key)
        if isinstance(got, (list, tuple)) and got:
            return tuple(sorted(str(h) for h in got))
    return ()


def _cell_sort_key(p: Path) -> Tuple[int, int]:
    """Sort cells by (concurrency, replicate) from the ``n{N}_r{R}`` dir name."""
    m = re.match(r"n(\d+)_r(\d+)$", p.parent.name)
    return (int(m.group(1)), int(m.group(2))) if m else (1 << 30, 0)


def import_sweep(
    results_dir: Path,
    *,
    sweep_id: Optional[str] = None,
    store: Any = None,
    benchmark: Optional[str] = None,
    include_failed: bool = False,
    stamp: Optional[int] = None,
    group_id: Optional[str] = None,
    group_label: str = "",
    scenario: str = "",
) -> Dict[str, Any]:
    """Import every ``point.json`` under *results_dir* into the store.

    Returns a summary dict: ``sweep_id``, ``imported``, ``skipped``, ``vcpu_basis``.

    Cells whose ``cell_status != "ok"`` are skipped unless *include_failed*: a
    cell that failed, or that found a different number of trials than it
    expected, has a wrong throughput denominator. Persisting it would put a
    fabricated operating point on the curve. Skips are logged, never silent.
    """
    results_dir = Path(results_dir)
    points = sorted(results_dir.glob("n*_r*/point.json"), key=_cell_sort_key)
    if not points:
        raise FileNotFoundError(f"no n*_r*/point.json under {results_dir}")

    prov = _parse_provenance(results_dir / "provenance.txt")

    # ADR 0001 applies to the benchmark exactly as it does to the agent below:
    # a recorded parameter, never implied by which importer default was in force.
    # This used to default to "terminal-bench", so an import that omitted the
    # flag labelled the sweep as Terminal-Bench whatever it had actually run —
    # which is how three stored sandbox tool-call sweeps came to carry
    # benchmark='terminal-bench' while their own provenance.txt said
    # "benchmark: sandbox-toolcall". The runner records it; read it.
    benchmark = benchmark or prov.get("benchmark")
    if benchmark:
        # "sandbox-toolcall" or "tb2 (10 tasks)" -> the bare name
        benchmark = benchmark.split("(")[0].strip() or None
    if not benchmark:
        logger.warning(
            "%s has no benchmark in provenance.txt and none was passed — the "
            "sweep will be stored with benchmark=unknown rather than guessing "
            "one (ADR 0001)",
            results_dir,
        )
        benchmark = "unknown"

    agent = _agent_from_provenance(prov)
    if agent is None:
        logger.warning(
            "%s has no agent in provenance.txt — the sweep will be stored with "
            "agent=unknown and cannot be compared against other sweeps (ADR 0001)",
            results_dir,
        )
        agent = "unknown"

    # None, not "": migration 0008 dropped the runs.hardware_sku DEFAULT so that
    # an unrecorded SKU reads as NULL ("not recorded") rather than as a guess —
    # see STORAGE_LAYER.md. An empty string defeats that twice over: it is a
    # recorded value in SQL, and both writers upsert with
    # COALESCE(excluded.hardware_sku, hardware_sku), so "" overwrites a SKU that
    # an earlier import got right while NULL preserves it.
    hardware_sku = prov.get("model_name") or None
    driver_host = _driver_host(prov)

    if store is None:
        from agentsysperf.home import store_dsn
        from agentsysperf.storage import open_store

        store = open_store(store_dsn())

    stamp = int(stamp if stamp is not None else time.time())
    sweep_id = sweep_id or f"sweep_{results_dir.name}_{stamp}"

    loaded: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for f in points:
        try:
            d = json.loads(f.read_text())
        except (ValueError, OSError) as e:
            logger.warning("could not read %s: %s", f, e)
            skipped.append({"cell": f.parent.name, "reason": f"unreadable: {e}"})
            continue
        status = d.get("cell_status", "unknown")
        if status != "ok" and not include_failed:
            logger.warning(
                "skipping cell %s: cell_status=%s (n=%s) — a failed cell has a "
                "wrong throughput denominator and is not an operating point",
                f.parent.name, status, d.get("concurrency_requested"),
            )
            skipped.append({"cell": f.parent.name, "reason": f"cell_status={status}"})
            continue
        # Keep the cell directory: the raw perf/membw/vmstat/telemetry files
        # beside point.json are the only way to audit a rollup, and the importer
        # registers them as artifacts below. Stored under a dunder key so it
        # cannot collide with a real point field and is easy to strip.
        d["__cell_dir__"] = f.parent
        loaded.append(d)

    if not loaded:
        raise ValueError(
            f"no usable cells in {results_dir} "
            f"({len(skipped)} skipped; pass include_failed=True to force)"
        )

    # The density basis is the CPUSET size, not the machine's core count. A
    # 16-core pinned run at n=16 is density 1.0 here and 0.056 under
    # SweepSpec's concurrency/288. The basis MUST travel with the rows or the two
    # definitions get plotted on one axis and mean nothing.
    cores = loaded[0].get("cores_in_cpuset")
    cpuset = loaded[0].get("cpuset")
    if not isinstance(cores, int) or cores <= 0:
        raise ValueError(
            "point.json missing/invalid cores_in_cpuset; cannot derive sweep density basis"
        )
    if any(c.get("cores_in_cpuset") != cores for c in loaded):
        raise ValueError(
            "cells disagree on cores_in_cpuset; a sweep must share one density "
            "basis. Import each cpuset as its own sweep."
        )

    # Same machine, not merely the same NUMBER of cores. The check above compares
    # a count, so two cells that each ran on one 8-core node — a different node
    # each — pass it and land on one curve. That is not a hypothetical: cells of a
    # sweep named "crossnode" all ended up on worker1 because pool placement is
    # incidental, and the reverse happens just as easily. Measured consequence of
    # mixing placements: the same n=12 work read 0.4574 cores per basis core spread
    # over two nodes and 0.9011 on one, so a curve that mixes them is not a curve.
    hosts = {_execution_hosts(c) for c in loaded}
    if len(hosts) > 1:
        raise ValueError(
            "cells ran on different execution hosts "
            f"({sorted(', '.join(h) or '(unrecorded)' for h in hosts)}); a sweep "
            "must share one set of machines, and equal core counts do not make two "
            "nodes one basis. Import each placement as its own sweep."
        )
    execution_hosts = sorted(next(iter(hosts))) if hosts else []

    store.store_sweep_metadata(sweep_id=sweep_id, metadata={
        "created_at": stamp,
        "hardware_sku": hardware_sku,
        "vcpu_basis": cores,
        "vcpu_basis_kind": "cpuset_cores",
        # numa_policy is honest here, unlike SweepSpec's unapplied field: the
        # runner really does pin via a compose-overlay cpuset, verified
        # in-container on the CPU host (CpusetCpus=43-85).
        "numa_policy": f"cpuset_pinned:{cpuset}" if cpuset else "unpinned",
        "model": agent,
        "replay_fixture": None,
        "benchmark": benchmark,
        "data_source": "measured",
        "agent": agent,
        "source_dir": str(results_dir),
        "cpuset": cpuset,
        "numa_node": loaded[0].get("numa_node"),
        "governor": prov.get("governor"),
        "sep_driver_loaded": prov.get("sep_driver_loaded"),
        "host": driver_host,
        # The machines the WORK ran on, as opposed to `host` above (the driver).
        # Recorded because nothing in a stored result said it: 62 of 83 runs had a
        # NULL host_id and only the cell payloads knew the pods were on worker1.
        # A cross-machine comparison has to group on this, and it cannot be
        # recovered later.
        "execution_hosts": execution_hosts or None,
        "task": prov.get("task"),
        "cells_skipped": len(skipped),
    })

    # sweep_points.run_id and the scaling verdict both reference runs(run_id).
    # Insert the parent rows first or the FKs dangle (same reason
    # harbor_sweep._ensure_run_row exists).
    def _ensure_run(run_id: str, kind: str) -> None:
        meta = {
            "start_time": stamp,
            "hardware_sku": hardware_sku,
            "model": agent,
            "benchmark": benchmark,
            "run_kind": kind,
            # host_id is the node the run PROCESS was on — the same meaning
            # run_driver gives it (`socket.gethostname()`), so the column stays one
            # quantity. It was NULL on every sweep row ever written, which made
            # "group by host" silently drop 62 of 83 runs. The nodes the work ran
            # on are `execution_hosts`, deliberately a separate key: overloading
            # one field with "where it was driven" and "where it executed" is the
            # confusion this whole pass exists to end.
            "host_id": driver_host,
            "execution_hosts": execution_hosts or None,
        }
        if kind == "sweep_cell":
            meta["sweep_id"] = sweep_id
        store.store_run_metadata(run_id=run_id, metadata=meta)

    _ensure_run(sweep_id, "sweep")

    imported = 0
    for d in loaded:
        n = d.get("concurrency_requested")
        rep = d.get("replicate")
        if n is None or rep is None:
            logger.warning(
                "skipping cell with missing concurrency_requested/replicate: %s",
                d.get("cell") or "<unknown>",
            )
            skipped.append({"cell": d.get("cell") or "<unknown>", "reason": "missing required keys"})
            continue
        run_id = f"{sweep_id}::n{n}_r{rep}"
        _ensure_run(run_id, "sweep_cell")
        point: Dict[str, Any] = {"run_id": run_id}
        for k, v in d.items():
            if k in _DROP:
                continue
            point[_RENAMES.get(k, k)] = v
        # Absent, not zero — see _TELEMETRY.
        for k in _TELEMETRY:
            point.setdefault(k, None)
        point["agent"] = agent
        point["data_source"] = "measured"

        store.store_sweep_point(sweep_id=sweep_id, point=point)
        _register_cell_artifacts(store, run_id, d.get("__cell_dir__"))
        imported += 1

    if not any(c.get("cpu_avg") is not None for c in loaded):
        logger.warning(
            "no cell in %s carries cpu_avg — ScalingAnalyzer cannot classify a "
            "bottleneck and every cell will read 'headroom_remaining' regardless "
            "of actual saturation. Re-run with harness/scripts/cpuset_telemetry.py "
            "wired in.",
            results_dir,
        )

    # Run the sweep-level analysis here, not as a separate step. The Python
    # runner (sweep/harbor_sweep.py) calls analyze_sweep itself, but this
    # shell-runner bridge did not — so every imported sweep landed with zero
    # verdicts, and the dashboard rendered no knee marker and no bottleneck
    # label for them. There is no CLI that backfills it: `agentsysperf analyze`
    # reads a results DIRECTORY of MeasurementRecords and only prints, so it can
    # neither see sweep_points nor write to the store.
    verdict = _analyze_imported_sweep(store, sweep_id, loaded)

    group_node: Optional[str] = None
    if group_id:
        group_node = _join_group(
            store, sweep_id=sweep_id, group_id=group_id, label=group_label,
            scenario=scenario, execution_hosts=execution_hosts, stamp=stamp,
        )

    logger.info(
        "imported %d cell(s) into sweep %s (basis=%s cores, agent=%s); %d skipped",
        imported, sweep_id, cores, agent, len(skipped),
    )
    return {
        "sweep_id": sweep_id,
        "imported": imported,
        "skipped": skipped,
        "vcpu_basis": cores,
        "agent": agent,
        "group_id": group_id,
        "group_node": group_node,
        "verdict": verdict,
    }


def _join_group(
    store: Any,
    *,
    sweep_id: str,
    group_id: str,
    label: str,
    scenario: str,
    execution_hosts: List[str],
    stamp: int,
) -> str:
    """Attach this sweep to a multi-node experiment, with real node provenance.

    The tier-2 layer (``sweep_groups`` / ``sweep_group_nodes``,
    :mod:`agentsysperf.multinode.group`) has existed since migration 0010 and was
    **unreachable from this path**: its only driver was ``HarborSweep``, which is
    Docker-bound and single-node. So N single-node density sweeps could not be
    declared one experiment, and both tables stayed empty.

    Two refusals rather than a guess, because the group's whole purpose is making
    a cross-node comparison defensible:

    * **One host per sweep.** ``sweep_group_nodes`` is keyed by host and a sweep
      is a node's ladder by design, so a sweep whose cells spanned two nodes has
      no single ``host_id`` — and the measured 0.4574-vs-0.9011 cores-per-basis-core
      swing between placements is why averaging them is not an option.
    * **Provenance must come from the node it describes.** ``capture_node_identity``
      reads *this* machine, so using it for a remote worker would file the driver's
      kernel and microcode under the worker's name. A node that cannot be probed is
      refused, not approximated.
    """
    import socket

    from agentsysperf.multinode.group import SweepGroup, register_group, register_node
    from agentsysperf.multinode.node_identity import (
        capture_node_identity,
        identity_from_facts,
    )

    if len(execution_hosts) != 1:
        raise ValueError(
            f"cannot join group {group_id!r}: this sweep ran on "
            f"{execution_hosts or ['(unrecorded)']} — a group node is one host's "
            f"ladder, so import each placement as its own sweep and join them "
            f"separately"
        )
    host = execution_hosts[0]

    register_group(store, SweepGroup(
        group_id=group_id, label=label or group_id, scenario=scenario,
        created_at=stamp,
    ))

    if host == socket.gethostname():
        identity = capture_node_identity(host_id=host)
    else:
        from agentsysperf.multinode.remote_facts import probe_node

        facts = probe_node(host)
        identity = identity_from_facts(facts)
        if identity is None:
            raise ValueError(
                f"cannot join group {group_id!r}: node {host!r} is not reachable "
                f"for a provenance probe ({facts.error.strip() or 'no reason given'}). "
                f"A group whose nodes are unattributed cannot support the "
                f"comparison it exists for, so this is refused rather than filed "
                f"under the driver's own hardware."
            )
        # The probe reports the node's own hostname; keep the name the cells used
        # so `sweeps.host_id` matches `pod_nodes_measured`.
        identity.host_id = host

    register_node(store, group_id=group_id, identity=identity, sweep_id=sweep_id)
    logger.info("sweep %s joined group %s as node %s", sweep_id, group_id, host)
    return host


def _register_cell_artifacts(store: Any, run_id: str, cell_dir: Optional[Path]) -> int:
    """Register a cell's raw evidence files so they are addressable by run_id.

    Returns the number registered. Absent files are skipped silently: a sweep
    taken before a given collector existed simply has fewer files, which is not
    an error. Never raises — losing an artifact pointer must not fail an import
    whose measurements already landed.
    """
    if cell_dir is None:
        return 0
    n = 0
    for filename, kind in _CELL_ARTIFACTS:
        p = Path(cell_dir) / filename
        if not p.is_file():
            continue
        try:
            store.store_artifact(run_id=run_id, kind=kind, name=filename,
                                 path=p.resolve())
            n += 1
        except Exception:  # noqa: BLE001
            logger.warning("could not register %s for %s", p, run_id, exc_info=True)
    return n


def _analyze_imported_sweep(store: Any, sweep_id: str, loaded: Sequence[Dict[str, Any]]):
    """Store one ScalingAnalyzer verdict for a just-imported sweep.

    Returns the verdict string, or None if the sweep could not be analyzed.
    Never raises: a failed analysis must not lose an import that already
    succeeded.
    """
    from agentsysperf.analyzers.scaling import ScalingAnalyzer

    points = store.query_sweep_points(sweep_id)
    if not points:
        return None

    # The oversubscription ratio compares runqueue_max against logical_cpus, so
    # the basis must match the SCOPE the runqueue was sampled at. The runner
    # reads /proc/loadavg-style host-wide runqueue, so a 16-core cpuset run on a
    # 288-CPU box must divide by 288 — dividing by 16 declares
    # scheduler_oversubscription on a box that is 94% idle. (Same scope trap
    # fixed in the dashboard's _pressure_scores.)
    host_wide = any(c.get("runqueue_is_host_wide") for c in loaded)
    host_cpus = next(
        (c.get("logical_cpus_host") for c in loaded if c.get("logical_cpus_host")), None
    )
    cpuset_cores = next(
        (c.get("cores_in_cpuset") for c in loaded if c.get("cores_in_cpuset")), None
    )

    if host_wide:
        if not host_cpus:
            logger.warning(
                "sweep %s marks runqueue_is_host_wide but carries no logical_cpus_host; "
                "skipping the scaling verdict to avoid a scope mismatch",
                sweep_id,
            )
            return None
        basis = host_cpus
    else:
        basis = cpuset_cores
    if not basis:
        logger.warning(
            "sweep %s carries neither logical_cpus_host nor cores_in_cpuset; "
            "skipping the scaling verdict rather than guessing a runqueue basis",
            sweep_id,
        )
        return None

    try:
        result = ScalingAnalyzer().analyze_sweep(points, logical_cpus=int(basis))
    except Exception:  # noqa: BLE001 — analysis must not fail the import
        logger.warning("scaling analysis failed for %s", sweep_id, exc_info=True)
        return None
    if result is None:
        return None

    from dataclasses import replace
    try:
        store.store_analysis_results(
            run_id=sweep_id, results=[replace(result, span_id=sweep_id)]
        )
    except Exception:  # noqa: BLE001
        logger.warning("could not store scaling verdict for %s", sweep_id, exc_info=True)
        return None
    logger.info(
        "scaling verdict for %s: %s (conf=%.2f, runqueue basis=%s CPUs%s)",
        sweep_id, result.verdict, result.confidence, basis,
        " host-wide" if (host_wide and host_cpus) else " cpuset",
    )
    return result.verdict


__all__ = ["import_sweep"]
