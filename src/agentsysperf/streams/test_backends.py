#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One admission and cleanup path, two backends.

``run-streams`` already implements a process model of one OS process per slot, and
could not run on a pod cluster, because four of its steps shell out to ``docker``
and a pod cluster has no ``docker`` binary. Both backends must route through the
same admission and cleanup code, so what these tests pin is that the seam is in
the right place:

* Docker stays the **default**, so no existing caller changes behaviour.
* A backend that cannot answer a gate returns ``None`` and the gate is **skipped
  and recorded**, never handed an invented number.
* ``pin_cores`` is **refused** where pinning would constrain the driver instead of
  the workload, rather than silently applied.
* Backends stay **picklable**, because they cross an ``mp`` spawn boundary.
"""

from __future__ import annotations

import pickle

import pytest

from agentsysperf.streams.backends import (
    DockerStreamBackend,
    SandboxStreamBackend,
    StreamBackend,
    default_backend,
)
from agentsysperf.streams.orchestrator import _admit_stream_capacity
from agentsysperf.streams.resources import TaskSlot


class _FakeBudget:
    def __init__(self, cpuset=()):
        self.cpuset = tuple(cpuset)


def _slot(size=1, cpuset=()):
    slot = TaskSlot.__new__(TaskSlot)
    object.__setattr__(slot, "size", size)
    object.__setattr__(slot, "budget", _FakeBudget(cpuset))
    return slot


class _Task:
    def __init__(self, task_id="t", cpus=1, memory_mb=1024):
        self.task_id = task_id
        self.cpus = cpus
        self.memory_mb = memory_mb


class _Backend:
    """A stand-in whose capacity answers are dictated by the test."""

    def __init__(self, *, name="fake", cpus=None, memory_mb=None, pinning=True):
        self.name = name
        self.supports_cpu_pinning = pinning
        self._cpus = cpus
        self._memory_mb = memory_mb
        self.preflighted = []
        self.cleaned = []

    def capacity(self):
        return {"cpus": self._cpus, "memory_mb": self._memory_mb}

    def preflight(self, slot_count):
        self.preflighted.append(slot_count)

    def ensure_images(self, tasks):
        return None

    def cleanup(self, run_id):
        self.cleaned.append(run_id)
        return {"verified_zero": True}

    def storage_stats(self):
        return {}

    def metadata(self):
        return {"backend": self.name}


# ── Both real backends satisfy the contract ─────────────────────────────────

@pytest.mark.parametrize("backend", [DockerStreamBackend(), SandboxStreamBackend()])
def test_both_backends_satisfy_the_protocol(backend):
    assert isinstance(backend, StreamBackend)


@pytest.mark.parametrize("backend", [DockerStreamBackend(), SandboxStreamBackend()])
def test_backends_survive_a_spawn_pickle(backend):
    """They are passed to workers inside _WorkerArgs through mp spawn.

    An unpicklable field would fail at process start with an error that names the
    queue rather than the backend.
    """
    revived = pickle.loads(pickle.dumps(backend))
    assert revived.name == backend.name
    assert revived.supports_cpu_pinning == backend.supports_cpu_pinning


def test_docker_is_the_default(monkeypatch):
    """The seam is additive: nothing changes for a caller that never asks."""
    monkeypatch.delenv("AGENTSYSPERF_STREAM_BACKEND", raising=False)
    assert default_backend().name == "docker"


def test_the_backend_is_selected_explicitly_not_autodetected(monkeypatch):
    """Guessing from "is docker installed" would switch backends on a host with
    both, and which machine a benchmark ran on is not something to infer."""
    monkeypatch.setenv("AGENTSYSPERF_STREAM_BACKEND", "sandbox")
    assert default_backend().name == "sandbox"
    monkeypatch.setenv("AGENTSYSPERF_STREAM_BACKEND", "nonsense")
    with pytest.raises(ValueError, match="unknown AGENTSYSPERF_STREAM_BACKEND"):
        default_backend()


def test_the_pod_backend_refuses_cpu_pinning():
    """Its work runs in a pod on another node; a mask here binds the driver."""
    assert SandboxStreamBackend().supports_cpu_pinning is False
    assert DockerStreamBackend().supports_cpu_pinning is True


def test_the_pod_backend_reports_no_storage_rather_than_the_drivers_disk():
    """Docker's figure is this host's layer cache. On the pod path the images live
    on the nodes, so the same key would describe the wrong machine."""
    assert SandboxStreamBackend().storage_stats() == {}


# ── Admission is shared, and skips what a backend cannot answer ──────────────

def test_a_backend_that_cannot_size_memory_has_that_gate_skipped():
    """The warm pool fixes the pods' limits before a task is chosen, so checking a
    task's declared memory against them would test a budget nothing controls."""
    got = _admit_stream_capacity(
        [_Task(memory_mb=1024)], [_slot()],
        pin_cores=False, base_port=45001, max_slots=8,
        backend=_Backend(cpus=8, memory_mb=None),
    )
    assert got["gates_skipped"] == ["declared_memory_vs_backend_capacity"]
    assert got["admission_memory_mb"] is None
    assert got["backend_cpus"] == 8


def test_a_backend_that_can_size_memory_still_gets_the_gate():
    got = _admit_stream_capacity(
        [_Task(memory_mb=1024)], [_slot()],
        pin_cores=False, base_port=45010, max_slots=8,
        backend=_Backend(cpus=8, memory_mb=64_000),
    )
    assert got["gates_skipped"] == []
    assert got["admission_memory_mb"] > 0


def test_the_memory_gate_still_fails_closed_when_it_applies():
    with pytest.raises(ValueError, match="exceeds the admission limit"):
        _admit_stream_capacity(
            [_Task(memory_mb=10_000_000)], [_slot()],
            pin_cores=False, base_port=45020, max_slots=8,
            backend=_Backend(cpus=8, memory_mb=64_000),
        )


def test_an_unanswerable_cpu_capacity_does_not_read_as_zero():
    """None must skip the gate. Zero would refuse every possible slot count."""
    got = _admit_stream_capacity(
        [_Task()], [_slot()],
        pin_cores=False, base_port=45030, max_slots=8,
        backend=_Backend(cpus=None, memory_mb=None),
    )
    assert got["backend_cpus"] is None
    assert got["docker_cpus"] is None      # historical key, same value


def test_the_cpu_capacity_gate_fails_closed_when_answered():
    with pytest.raises(ValueError, match="exceeds fake capacity of 2 CPUs"):
        _admit_stream_capacity(
            [_Task()], [_slot() for _ in range(4)],
            pin_cores=False, base_port=45040, max_slots=8,
            backend=_Backend(cpus=2, memory_mb=64_000),
        )


def test_pinning_is_refused_for_a_backend_that_cannot_honour_it():
    """Refused, not ignored: silently unpinning would let the run record a cpuset
    as though the workload had been confined to it."""
    with pytest.raises(ValueError, match="pin_cores is not supported"):
        _admit_stream_capacity(
            [_Task()], [_slot(cpuset=(0, 1))],
            pin_cores=True, base_port=45050, max_slots=8,
            backend=_Backend(cpus=8, memory_mb=64_000, pinning=False),
        )


def test_the_admission_evidence_names_the_backend():
    """A stored stream_scheduling row must say which substrate produced it."""
    got = _admit_stream_capacity(
        [_Task()], [_slot()],
        pin_cores=False, base_port=45060, max_slots=8,
        backend=_Backend(name="sandbox", cpus=8),
    )
    assert got["backend"] == "sandbox"


def test_the_host_gates_apply_to_every_backend():
    """Slot count and proxy ports are properties of this host, not the substrate."""
    with pytest.raises(ValueError, match="exceeds max_slots"):
        _admit_stream_capacity(
            [_Task()], [_slot() for _ in range(4)],
            pin_cores=False, base_port=45070, max_slots=2,
            backend=_Backend(cpus=64, memory_mb=64_000),
        )
    # An out-of-range base port is still refused. Port allocation changed the wording (the
    # allocator validates the base rather than a precomputed contiguous range),
    # but not the fact that this fails closed.
    with pytest.raises(ValueError, match="proxy base port"):
        _admit_stream_capacity(
            [_Task()], [_slot()],
            pin_cores=False, base_port=70000, max_slots=8,
            backend=_Backend(cpus=64, memory_mb=64_000),
        )


def test_no_slots_is_refused_before_any_backend_call():
    """Nothing should probe a cluster to discover that the plan was empty."""
    backend = _Backend(cpus=8)
    with pytest.raises(ValueError, match="no worker slots"):
        _admit_stream_capacity(
            [_Task()], [], pin_cores=False, base_port=45080, max_slots=8,
            backend=backend,
        )
    assert backend.preflighted == []


def test_the_admission_evidence_records_what_was_counted():
    """`backend_cpus: 288` alone cannot be compared to a later run, or to a density
    figure whose basis is physical cores. The unit has to be stored with it."""
    got = _admit_stream_capacity(
        [_Task()], [_slot()],
        pin_cores=False, base_port=45090, max_slots=8,
        backend=DockerStreamBackend_with_capacity(8),
    )
    assert got["backend_metadata"]["capacity_basis"]["unit"] == "logical_cpus"


def DockerStreamBackend_with_capacity(cpus):
    """A DockerStreamBackend whose only stubbed part is the `docker info` read.

    Constructed here rather than with a fake so the *real* `metadata()` is what the
    assertion above sees.
    """
    backend = DockerStreamBackend()
    backend.capacity = lambda: {"cpus": cpus, "memory_mb": None}  # type: ignore[method-assign]
    return backend


# ── the pod backend reaches the cluster through the API, not a binary ─────────

def test_the_pod_backend_names_no_kubectl():
    """The property the client-based reads exist to establish, asserted on the source.

    Not a style check. A `kubectl` shellout makes this backend unrunnable in the
    containerized driver, which carries no such binary — the exact deployment the
    backend was built for. The regression is invisible until a real cluster run,
    hence a source guard.

    Parsed rather than grepped: the docstrings deliberately name `kubectl`, since
    the history is why the module reads the way it does, and a text search cannot
    tell an explanation from a dependency.
    """
    import ast
    from pathlib import Path

    import agentsysperf.streams.backends as mod

    tree = ast.parse(Path(mod.__file__).read_text())

    argv_tokens = {n.value for n in ast.walk(tree)
                   if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "kubectl" not in argv_tokens


def test_capacity_multiplies_the_per_node_balloon_by_the_nodes_in_use(monkeypatch):
    """Per-node width times the nodes the pool's pods are on — density's per-node
    sum, kept: deduplicating would report one node's worth for two nodes' silicon."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setattr(pool_api, "balloon_capacity_cpus",
                        lambda: (288, {"basis": "declared_balloon_policy",
                                       "unit": "logical_cpus"}))
    monkeypatch.setattr(pool_api, "pool_nodes", lambda _p: ["worker1", "worker2"])
    backend = SandboxStreamBackend(pool="python-pool-worker1")

    assert backend.capacity() == {"cpus": 576, "memory_mb": None}
    basis = backend.metadata()["capacity_basis"]
    assert basis["node_count"] == 2
    assert basis["nodes"] == ["worker1", "worker2"]
    assert basis["gate"] == "applied"
    assert basis["unit"] == "logical_cpus"


def test_an_unreadable_balloon_skips_the_gate_rather_than_inventing_a_width(monkeypatch):
    """A fabricated capacity would refuse a run against a limit that does not exist,
    or admit one past a limit that does. None makes the generic gate skip, recorded."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setattr(pool_api, "balloon_capacity_cpus",
                        lambda: (None, {"basis": "unavailable", "reason": "no client"}))
    monkeypatch.setattr(pool_api, "pool_nodes", lambda _p: ["worker1"])
    backend = SandboxStreamBackend(pool="python-pool-worker1")

    assert backend.capacity() == {"cpus": None, "memory_mb": None}
    assert backend.metadata()["capacity_basis"]["gate"] == "skipped"


def test_a_pool_with_no_readable_pods_skips_the_gate_too(monkeypatch):
    """Zero nodes would make the product zero, which refuses every slot count."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setattr(pool_api, "balloon_capacity_cpus",
                        lambda: (288, {"basis": "declared_balloon_policy"}))
    monkeypatch.setattr(pool_api, "pool_nodes", lambda _p: [])
    backend = SandboxStreamBackend(pool="python-pool-worker1")

    assert backend.capacity()["cpus"] is None
    basis = backend.metadata()["capacity_basis"]
    assert basis["gate"] == "skipped"
    assert "no pods readable" in basis["reason"]


def test_the_pool_is_recorded_because_it_decides_which_nodes_were_measured(monkeypatch):
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setattr(pool_api, "balloon_capacity_cpus", lambda: (288, {}))
    monkeypatch.setattr(pool_api, "pool_nodes", lambda _p: ["worker2"])
    backend = SandboxStreamBackend(pool="python-pool-worker2")
    backend.capacity()

    assert backend.metadata()["warm_pool"] == "python-pool-worker2"
    assert backend.metadata()["capacity_basis"]["warm_pool"] == "python-pool-worker2"


def test_pool_preflight_still_needs_a_ready_pod_per_slot(monkeypatch):
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "pool")
    monkeypatch.setattr(pool_api, "pool_ready", lambda _p: 2)
    backend = SandboxStreamBackend(pool="python-pool-worker1")

    backend.preflight(2)
    with pytest.raises(RuntimeError, match="2 ready pod"):
        backend.preflight(3)


def test_image_preflight_does_not_cap_slots_at_the_pool_size(monkeypatch):
    """Image provisioning claims no pool pod, so 2 ready pods admit 192 slots —
    but zero is still refused, since capacity() reads the pool's nodes."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")
    ready = {"n": 2}
    monkeypatch.setattr(pool_api, "pool_ready", lambda _p: ready["n"])
    backend = SandboxStreamBackend(pool="python-pool-worker1")

    backend.preflight(192)
    ready["n"] = 0
    with pytest.raises(RuntimeError, match="no ready pod"):
        backend.preflight(1)


def test_ambiguous_pool_discovery_refuses_instead_of_choosing(monkeypatch):
    """Two per-node pools are ready on this cluster right now. Choosing silently
    would decide which machine the benchmark measured."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.delenv("AGENTSYSPERF_STREAM_POOL", raising=False)
    monkeypatch.setattr(pool_api, "list_warm_pools",
                        lambda: ["python-pool", "python-pool-worker1",
                                 "python-pool-worker2"])
    monkeypatch.setattr(pool_api, "pool_ready",
                        lambda p: 0 if p == "python-pool" else 104)
    monkeypatch.setattr(pool_api, "pool_pod_names", lambda p: [f"{p}-abcde"])

    with pytest.raises(RuntimeError, match="refusing to choose"):
        SandboxStreamBackend().pool()


def test_a_cluster_without_the_v1beta1_api_is_named_not_reported_as_an_empty_pool(monkeypatch):
    """An agent-sandbox that serves no v1beta1 answers every warm-pool read with a 404.
    Discovery read that as "no pools", and the run refused with "no warm pool has ready
    pods", which sends the operator to scale a pool that cannot exist."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    class _NotFound(Exception):
        status = 404

    class _NoV1beta1:
        def list_namespaced_custom_object(self, **_kw):
            raise _NotFound()

        def get_api_resources(self, **_kw):
            raise _NotFound()

    monkeypatch.delenv("AGENTSYSPERF_STREAM_POOL", raising=False)
    monkeypatch.setattr(pool_api, "_apis", lambda: (object(), _NoV1beta1()))

    with pytest.raises(RuntimeError) as raised:
        SandboxStreamBackend().pool()
    assert "no warm pool has ready pods" not in str(raised.value)
    assert "does not serve extensions.agents.x-k8s.io/v1beta1" in str(raised.value)


def test_cleanup_that_cannot_reach_zero_is_a_failure(monkeypatch):
    """A leaked claim holds a pool pod out of circulation, so the next slot's
    preflight fails for a reason that has nothing to do with the next slot."""
    from agentsysperf.benchmarks.environments import pool as pool_api
    from agentsysperf.streams.orchestrator import CleanupError

    monkeypatch.setattr(pool_api, "list_sandboxes",
                        lambda _p, label_selector="": ["run-x-s0"])
    monkeypatch.setattr(pool_api, "delete_sandbox", lambda _n: False)
    monkeypatch.setattr(pool_api, "list_claims", lambda _sel: [])

    with pytest.raises(CleanupError, match="left 1 Sandbox"):
        SandboxStreamBackend(pool="p").cleanup("run-x")


def test_cleanup_verifies_zero_rather_than_presuming_it(monkeypatch):
    """The usual pool-mode outcome: a released claim leaves nothing behind. The
    barrier proves that instead of assuming it."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setattr(pool_api, "list_sandboxes", lambda _p, label_selector="": [])
    monkeypatch.setattr(pool_api, "list_claims", lambda _sel: [])
    report = SandboxStreamBackend(pool="p").cleanup("Run_X/1")

    assert report["verified_zero"] is True
    assert report["prefix"] == "run-x-1"      # DNS-1123, matching how names are built


def test_cleanup_selects_by_label_before_scanning_the_namespace(monkeypatch):
    """The barrier must ask the apiserver for *this run's* Sandboxes.

    The old form listed every Sandbox in the namespace and filtered client-side —
    measured at 211 objects / 925,517 bytes / ~32 ms per call, twice per task,
    inside a global lock — and matched nothing anyway, because Sandbox names are
    ``asp-<task>-<uuid8>`` and carry no run id. So ``verified_zero`` was True by
    construction. This pins both halves of the fix: a label selector is used, and
    an unlabelled-namespace scan is NOT what found the pod.
    """
    from agentsysperf.benchmarks.environments import pool as pool_api
    from agentsysperf.benchmarks.environments.sandbox import RUN_ID_LABEL

    calls = []

    def fake_list(prefix, label_selector=""):
        calls.append((prefix, label_selector))
        if label_selector == f"{RUN_ID_LABEL}=w0-n4-s0-fix-git":
            # First scan finds the pod; the verify scan after the delete is empty.
            seen_before = sum(1 for c in calls[:-1] if c[1] == label_selector)
            return [] if seen_before else ["asp-fix-git-ab12cd34"]
        return []

    monkeypatch.setattr(pool_api, "list_sandboxes", fake_list)
    monkeypatch.setattr(pool_api, "delete_sandbox", lambda _n: True)
    monkeypatch.setattr(pool_api, "list_claims", lambda _sel: [])

    report = SandboxStreamBackend(pool="p").cleanup("w0_n4_s0_fix-git")

    assert report["deleted"] == ["asp-fix-git-ab12cd34"]
    assert report["verified_zero"] is True
    # The barrier says HOW it matched, so a zero from a selector that hit nothing
    # is not mistaken for a zero from a pod that was found and removed.
    assert report["matched_by"] == f"{RUN_ID_LABEL}=w0-n4-s0-fix-git"
    # Every lookup carried a selector; none was a bare namespace-wide read. This
    # is the assertion that caught the first implementation: when the verify scan
    # legitimately returned empty, it fell through the whole selector chain into a
    # namespace-wide fallback, so every SUCCESSFUL cleanup still paid the 925 KB
    # read that label selection exists to remove.
    assert all(sel for _p, sel in calls), calls
    # Exactly two lookups: find, then verify with the same selector.
    assert len(calls) == 2, calls


def test_a_leaked_pool_claim_is_found_and_released(monkeypatch):
    """Pool mode leaks a SandboxClaim, not a Sandbox: the Sandbox belongs to the
    warm pool, so a barrier that lists only Sandboxes reported a held pool pod as
    a verified zero."""
    from agentsysperf.benchmarks.environments import pool as pool_api
    from agentsysperf.benchmarks.environments.sandbox import RUN_ID_LABEL

    live = {"asp-claim-1"}
    selectors = []

    def fake_claims(selector):
        selectors.append(selector)
        return sorted(live) if selector == f"{RUN_ID_LABEL}=run-x-s0-fix-git" else []

    def fake_delete(name):
        live.discard(name)
        return True

    monkeypatch.setattr(pool_api, "list_sandboxes", lambda _p, label_selector="": [])
    monkeypatch.setattr(pool_api, "list_claims", fake_claims)
    monkeypatch.setattr(pool_api, "delete_claim", fake_delete)

    report = SandboxStreamBackend(pool="p").cleanup("run-x_s0_fix-git")

    assert report["claims_deleted"] == ["asp-claim-1"]
    assert report["claims_remaining"] == []
    assert report["verified_zero"] is True
    assert all(selectors), selectors


def test_a_claim_that_will_not_release_fails_the_barrier(monkeypatch):
    from agentsysperf.benchmarks.environments import pool as pool_api
    from agentsysperf.streams.orchestrator import CleanupError

    monkeypatch.setattr(pool_api, "list_sandboxes", lambda _p, label_selector="": [])
    monkeypatch.setattr(pool_api, "list_claims", lambda _sel: ["asp-claim-1"])
    monkeypatch.setattr(pool_api, "delete_claim", lambda _n: False)

    with pytest.raises(CleanupError, match="1 SandboxClaim"):
        SandboxStreamBackend(pool="p").cleanup("run-x")


def test_a_clean_run_never_reads_the_whole_namespace(monkeypatch):
    """The name-prefix fallback matched nothing (names are ``asp-<task>-<uuid8>``,
    which no run id reduces to), so every clean cleanup paid a namespace-wide read
    for an empty answer. Every lookup must now carry a selector."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    sandbox_selectors, claim_selectors = [], []
    monkeypatch.setattr(
        pool_api, "list_sandboxes",
        lambda _p, label_selector="": sandbox_selectors.append(label_selector) or [])
    monkeypatch.setattr(
        pool_api, "list_claims", lambda sel: claim_selectors.append(sel) or [])

    report = SandboxStreamBackend(pool="p").cleanup("run-x")

    assert report["verified_zero"] is True
    assert sandbox_selectors and all(sandbox_selectors), sandbox_selectors
    assert claim_selectors and all(claim_selectors), claim_selectors


# ── derived slot ceiling, capacity-plan handoff, exec transport ──────────────

def test_a_refusal_names_the_derived_ceiling_and_the_gate():
    """A refusal that says only "4 exceeds 2" tells a reader what broke; it does
    not tell them what to ask for instead, or which of four gates to go and raise."""
    with pytest.raises(ValueError, match="maximum that would pass every slot-count gate"):
        _admit_stream_capacity(
            [_Task()], [_slot() for _ in range(4)],
            pin_cores=False, base_port=46100, max_slots=4096,
            backend=_Backend(cpus=2, memory_mb=64_000),
        )


def test_the_ceiling_is_recorded_on_an_admitted_run_too(monkeypatch):
    """Recorded, not only quoted: "we ran 8" is only readable against "we could
    have run N", and re-deriving N from four gates months later is how a stale
    ceiling gets quoted."""
    from agentsysperf.streams import orchestrator

    # Pinned above the fake backend's 288, as the sibling test does. Otherwise the
    # host's own affinity is the binding gate on any box with fewer CPUs than that,
    # and the test measures the machine it runs on instead of the recording.
    monkeypatch.setattr(orchestrator, "_available_affinity_cpus", lambda: 384)
    got = _admit_stream_capacity(
        [_Task()], [_slot()],
        pin_cores=False, base_port=46110, max_slots=4096,
        backend=_Backend(cpus=288, memory_mb=None),
    )
    assert got["derived_max_slots"] == 288
    assert got["derived_max_slots_gate"] == "fake capacity"


def test_the_ceiling_picks_the_binding_gate_not_the_smallest_name():
    from agentsysperf.streams.orchestrator import _derived_slot_ceiling

    assert _derived_slot_ceiling(max_slots=4096, affinity_cpus=384, backend_cpus=288,
                                 backend_name="sandbox", pin_cores=False) == (288, "sandbox capacity")
    assert _derived_slot_ceiling(max_slots=4096, affinity_cpus=384, backend_cpus=None,
                                 backend_name="docker", pin_cores=False) == (384, "affinity_cpus")
    assert _derived_slot_ceiling(max_slots=2, affinity_cpus=384, backend_cpus=288,
                                 backend_name="sandbox", pin_cores=False) == (2, "max_slots")
    # Under pin_cores the affinity gate is on the SUM of cpuset widths, not the
    # slot count, so including it here would publish a ceiling a wider task mix breaks.
    assert _derived_slot_ceiling(max_slots=4096, affinity_cpus=4, backend_cpus=288,
                                 backend_name="sandbox", pin_cores=True) == (288, "sandbox capacity")


def test_an_edited_plan_is_refused_not_misread(tmp_path, monkeypatch):
    """``plan.json`` has no ``schema`` field, so ``plan_hash`` is the only thing
    that can tell a hand-edited or stale plan from a derived one."""
    import json as _json

    from agentsysperf.streams.orchestrator import _read_stream_plan

    good = {"transport": "aiohttp", "shards": [{"a": 1}], "max_feasible_agents": 119,
            "basis_physical": 288}
    import hashlib
    canon = _json.dumps(good, sort_keys=True, separators=(",", ":"), default=str)
    good["plan_hash"] = hashlib.sha256(canon.encode()).hexdigest()

    p = tmp_path / "plan.json"
    p.write_text(_json.dumps(good))
    monkeypatch.setenv("AGENTSYSPERF_STREAM_PLAN", str(p))
    got = _read_stream_plan()
    assert got["transport"] == "aiohttp" and got["shards"] == 1
    assert got["max_feasible_agents"] == 119
    # The basis rides along or the number is unreadable later: density is
    # physical-core-based and run-streams' capacity is logical.
    assert got["basis_physical"] == 288
    assert got["plan_hash_verified"] is True

    tampered = dict(good, max_feasible_agents=9999)      # hash left stale
    p.write_text(_json.dumps(tampered))
    with pytest.raises(ValueError, match="plan_hash mismatch"):
        _read_stream_plan()

    no_hash = {k: v for k, v in good.items() if k != "plan_hash"}
    p.write_text(_json.dumps(no_hash))
    with pytest.raises(ValueError, match="cannot verify itself"):
        _read_stream_plan()


def test_an_unset_plan_is_the_default_and_changes_nothing(monkeypatch):
    from agentsysperf.streams.orchestrator import _read_stream_plan

    monkeypatch.delenv("AGENTSYSPERF_STREAM_PLAN", raising=False)
    assert _read_stream_plan() is None


def test_the_transport_is_env_selected_and_a_typo_is_refused(monkeypatch):
    """Wire requests are byte-identical between transports, so the only thing this
    changes is driver CPU per /execute — publishing one transport's cost under the
    other's name is the failure this refusal prevents."""
    from agentsysperf.benchmarks.terminal_bench.sandbox_factory import _selected_transport

    monkeypatch.delenv("AGENTSYSPERF_SANDBOX_TRANSPORT", raising=False)
    assert _selected_transport() == "httpx"
    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_TRANSPORT", "aiohttp")
    assert _selected_transport() == "aiohttp"
    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_TRANSPORT", "aoihttp")
    with pytest.raises(ValueError, match="unknown AGENTSYSPERF_SANDBOX_TRANSPORT"):
        _selected_transport()


def _image_backend(monkeypatch, *, node="", nodes="", headroom):
    from agentsysperf.benchmarks.environments import pool as pool_api

    monkeypatch.setenv("AGENTSYSPERF_STREAM_PROVISION", "image")
    monkeypatch.setenv("AGENTSYSPERF_STREAM_NODE", node)
    monkeypatch.setenv("AGENTSYSPERF_STREAM_NODES", nodes)
    monkeypatch.setattr(pool_api, "pool_ready", lambda _p: 1)
    monkeypatch.setattr(pool_api, "node_pod_headroom", lambda n: headroom.get(n))
    return SandboxStreamBackend(pool="python-pool")


def test_a_rung_a_pinned_node_cannot_hold_is_refused(monkeypatch):
    """Pinned pods skip the scheduler, so past maxPods the kubelet rejects them as
    OutOfpods and the tasks error rather than queue (110 per node by default)."""
    backend = _image_backend(monkeypatch, node="master2",
                             headroom={"master2": {"allocatable": 110, "used": 40}})
    backend.preflight(66)  # 40 + 66 + 4 margin == 110
    assert backend.metadata()["pod_headroom"]["gate"] == "applied"
    with pytest.raises(RuntimeError, match=r"master2: 40 pods running \+ 67"):
        backend.preflight(67)


def test_spread_checks_each_node_for_its_round_robin_share(monkeypatch):
    backend = _image_backend(monkeypatch, nodes="master1,master2", headroom={
        "master1": {"allocatable": 256, "used": 33},
        "master2": {"allocatable": 110, "used": 40}})
    backend.preflight(128)  # 64 per node: master2 has 40 + 64 + 4 = 108
    with pytest.raises(RuntimeError, match="master2") as e:
        backend.preflight(140)  # 70 per node: master2 overflows, master1 does not
    assert "master1" not in str(e.value)
    assert backend.metadata()["pod_headroom"]["nodes"]["master1"]["share"] == 70


def test_an_unreadable_node_skips_the_gate_there_and_says_so(monkeypatch):
    backend = _image_backend(monkeypatch, node="master2", headroom={})
    backend.preflight(500)
    recorded = backend.metadata()["pod_headroom"]
    assert recorded["gate"] == "partial" and recorded["nodes"] == {"master2": None}


def test_unpinned_pods_are_scheduled_so_there_is_no_pod_gate(monkeypatch):
    backend = _image_backend(monkeypatch, headroom={})
    backend.preflight(500)
    assert backend.metadata()["pod_headroom"]["gate"] == "skipped"


def test_under_the_toolkits_cpu_policy_the_gate_skips_and_says_why(monkeypatch):
    """No sandbox balloon to admit against: the generic gate skips, and the recorded basis
    is the toolkit's reserved pool, read on the nodes the pool's pods are on."""
    from agentsysperf.benchmarks.environments import pool as pool_api

    asked = []

    def basis(nodes):
        asked.append(nodes)
        return (None, {"basis": "toolkit_reserved_pool", "unit": "logical_cpus",
                       "reason": "the toolkit's nri_cpu_balloons role owns the node policies"})

    monkeypatch.setattr(pool_api, "sandbox_cpu_basis", basis)
    monkeypatch.setattr(pool_api, "pool_nodes", lambda _p: ["worker2"])
    backend = SandboxStreamBackend(pool="python-pool-worker2")

    assert backend.capacity() == {"cpus": None, "memory_mb": None}
    assert asked == [["worker2"]]
    recorded = backend.metadata()["capacity_basis"]
    assert recorded["basis"] == "toolkit_reserved_pool" and recorded["gate"] == "skipped"
    assert recorded["nodes"] == ["worker2"] and recorded["warm_pool"] == "python-pool-worker2"
