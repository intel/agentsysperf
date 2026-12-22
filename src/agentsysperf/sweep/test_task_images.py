#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""A sweep's task images are made ready once, before its first cell.

`sweep run` passed Harbor ``--force-build`` on every cell, so every trial rebuilt its
task image from the Dockerfile inside the measured cell (one build at a time per task
image), and a task whose Dockerfile no longer builds failed inside the sweep. Now the
tasks' prebuilt images are required locally, pulled when missing, before the first
cell; ``--force-build`` is opt-in and builds each task once first. Either way a task
that cannot be made ready refuses the sweep before any cell runs or row is written.

Docker is faked at ``subprocess.run``; the task directories are real Harbor tasks on
disk, read with Harbor's own models.

Run: pytest src/agentsysperf/sweep/test_task_images.py -q
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsysperf.sweep import harbor_sweep as hs
from agentsysperf.sweep import images
from agentsysperf.sweep.harbor_sweep import HarborSweep
from agentsysperf.sweep.spec import SweepRefused, SweepSpec

_REAL_RUN = subprocess.run


def _task(root: Path, name: str, *, image: str | None = "", dockerfile: bool = True) -> Path:
    """A Harbor task directory; *image* "" means example/<name>:1, None means no image."""
    d = root / name
    d.mkdir(parents=True)
    image = f"example/{name}:1" if image == "" else image
    (d / "task.toml").write_text(
        'version = "1.0"\n[task]\n'
        f'name = "terminal-bench/{name}"\n'
        "[environment]\n" + (f'docker_image = "{image}"\n' if image else "")
    )
    (d / "instruction.md").write_text("do the thing\n")
    (d / "environment").mkdir()
    if dockerfile:
        (d / "environment" / "Dockerfile").write_text("FROM debian:12\n")
    (d / "tests").mkdir()
    (d / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    return d


class _Docker:
    """Fake `docker` CLI: image inspect / pull / build, recorded in one event log."""

    def __init__(self, events: list, *, local=(), pullable=(), broken_builds=()) -> None:
        self.events = events
        self.local = set(local)
        self.pullable = set(pullable)
        self.broken = set(broken_builds)

    def __call__(self, argv, **kwargs):
        if not argv or argv[0] != "docker":
            return _REAL_RUN(argv, **kwargs)
        self.events.append(("docker", *argv[1:]))
        if argv[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(argv, 0 if argv[3] in self.local else 1, "", "")
        if argv[1] == "pull":
            if argv[2] in self.pullable:
                self.local.add(argv[2])
                return subprocess.CompletedProcess(argv, 0, "", "")
            return subprocess.CompletedProcess(argv, 1, "", f"pull access denied for {argv[2]}")
        if argv[1] == "build":
            task = Path(argv[-1]).parent.name
            if task in self.broken:
                out = "\n".join(f"#{i} step {i}" for i in range(30)) + (
                    "\n#30 fatal: could not read Username for 'https://github.com'"
                    "\nERROR: failed to solve: exit code: 128")
                return subprocess.CompletedProcess(argv, 1, out, None)
            return subprocess.CompletedProcess(argv, 0, "built\n", None)
        raise AssertionError(f"unexpected docker call {argv}")


class _StubProxy:
    env = {"OPENAI_API_BASE": "http://127.0.0.1:4001/v1"}

    def __init__(self, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


@pytest.fixture
def dataset(tmp_path) -> Path:
    root = tmp_path / "dataset"
    _task(root, "fix-git")
    _task(root, "path-tracing")
    return root


@pytest.fixture
def events() -> list:
    return []


def _sweep(tmp_path, store, dataset, events, monkeypatch, **kw) -> HarborSweep:
    monkeypatch.setattr(hs, "ReplayProxy", _StubProxy)
    spec = SweepSpec(output_dir=tmp_path / "out", densities=[0.5], vcpu_basis=4,
                     tasks=["terminal-bench/fix-git", "terminal-bench/path-tracing"],
                     dataset_path=dataset, llm_mode="off", **kw)
    sweep = HarborSweep(spec, store=store)

    def cell(jobs_dir: Path, concurrency, proxy_env) -> int:
        events.append(("cell", concurrency))
        trial = jobs_dir / "job-0" / "fix-git__1"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(json.dumps({
            "task_name": "terminal-bench/fix-git",
            "verifier_result": {"rewards": {"reward": 1.0}}}))
        return 0

    monkeypatch.setattr(sweep, "_harbor_run", cell)
    return sweep


def _nothing_stored(store) -> bool:
    conn = store._get_connection()
    return (store.query_sweeps() == []
            and conn.execute("SELECT count(*) AS n FROM runs").fetchone()["n"] == 0)


# ── Harbor's command ─────────────────────────────────────────────────


@pytest.mark.parametrize("force_build", [False, True])
def test_harbor_gets_force_build_only_when_asked(tmp_path, store, monkeypatch, force_build):
    spec = SweepSpec(output_dir=tmp_path, tasks=["terminal-bench/fix-git"], llm_mode="off",
                     force_build=force_build)
    seen = {}
    def fake_run(argv, **_kwargs):
        seen["argv"] = argv
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hs.subprocess, "run", fake_run)
    jobs = tmp_path / "cell" / "jobs"
    jobs.mkdir(parents=True)
    HarborSweep(spec, store=store)._harbor_run(jobs, 2, _StubProxy.env)
    assert ("--force-build" in seen["argv"]) is force_build


# ── prebuilt (the default) ───────────────────────────────────────────


def test_prebuilt_images_are_made_local_before_the_first_cell_and_recorded(
        tmp_path, store, dataset, events, monkeypatch):
    docker = _Docker(events, local={"example/fix-git:1"}, pullable={"example/path-tracing:1"})
    monkeypatch.setattr(subprocess, "run", docker)
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch)
    sweep_id = sweep.run()

    first_cell = events.index(("cell", 2))
    assert ("docker", "pull", "example/path-tracing:1") in events[:first_cell]
    assert not [e for e in events if e[:2] == ("docker", "pull") and "fix-git" in e[2]]
    assert not [e for e in events if e[:2] == ("docker", "build")]
    meta = store.query_sweeps()[0]["metadata"]
    assert meta["image_source"] == "prebuilt"
    assert meta["task_images"] == {
        "terminal-bench/fix-git": {"source": "prebuilt", "image": "example/fix-git:1"},
        "terminal-bench/path-tracing": {"source": "prebuilt", "image": "example/path-tracing:1"},
    }
    assert store.query_sweep_points(sweep_id)


def test_a_task_without_a_prebuilt_image_refuses_the_sweep(
        tmp_path, store, dataset, events, monkeypatch):
    _task(dataset, "make-doom-for-mips", image=None)
    monkeypatch.setattr(subprocess, "run", _Docker(events, local={"example/fix-git:1"}))
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch)
    sweep.spec.tasks = ["terminal-bench/fix-git", "terminal-bench/make-doom-for-mips"]
    with pytest.raises(SweepRefused) as err:
        sweep.run()
    assert ("terminal-bench/make-doom-for-mips: declares no prebuilt docker_image"
            in str(err.value))
    assert "--force-build" in str(err.value)
    assert ("cell", 2) not in events and _nothing_stored(store)


def test_every_image_that_cannot_be_pulled_is_named(tmp_path, store, dataset, events, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _Docker(events))      # nothing local or pullable
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch)
    with pytest.raises(SweepRefused) as err:
        sweep.run()
    msg = str(err.value)
    assert msg.startswith("2 task(s) have no usable prebuilt image")
    assert "terminal-bench/fix-git: could not pre-pull required image 'example/fix-git:1'" in msg
    assert "terminal-bench/path-tracing: could not pre-pull" in msg
    assert "pull access denied" in msg
    assert ("cell", 2) not in events and _nothing_stored(store)


def test_no_docker_refuses_the_sweep_once(tmp_path, store, dataset, events, monkeypatch):
    def no_docker(argv, **kwargs):
        if argv and argv[0] == "docker":
            raise FileNotFoundError(2, "No such file or directory", "docker")
        return _REAL_RUN(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", no_docker)
    with pytest.raises(SweepRefused, match="`docker` was not found on PATH"):
        _sweep(tmp_path, store, dataset, events, monkeypatch).run()
    assert _nothing_stored(store)


# ── --force-build ────────────────────────────────────────────────────


def test_force_build_builds_each_task_once_from_harbors_context_before_the_first_cell(
        tmp_path, store, dataset, events, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _Docker(events))
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch, force_build=True)
    sweep.run()

    builds = [e for e in events if e[:2] == ("docker", "build")]
    assert builds == [
        ("docker", "build", "--file", str(dataset / t / "environment" / "Dockerfile"),
         str(dataset / t / "environment"))
        for t in ("fix-git", "path-tracing")
    ]
    assert events.index(builds[-1]) < events.index(("cell", 2))
    assert not [e for e in events if e[:2] == ("docker", "pull")]
    meta = store.query_sweeps()[0]["metadata"]
    assert meta["image_source"] == "local_build"
    assert meta["task_images"] == {"terminal-bench/fix-git": {"source": "local_build"},
                                   "terminal-bench/path-tracing": {"source": "local_build"}}


def test_force_build_names_every_task_that_does_not_build_with_its_last_lines(
        tmp_path, store, dataset, events, monkeypatch):
    _task(dataset, "train-fasttext")
    monkeypatch.setattr(subprocess, "run",
                        _Docker(events, broken_builds={"fix-git", "train-fasttext"}))
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch, force_build=True)
    sweep.spec.tasks = ["terminal-bench/fix-git", "terminal-bench/path-tracing",
                        "terminal-bench/train-fasttext"]
    with pytest.raises(SweepRefused) as err:
        sweep.run()
    msg = str(err.value)
    assert msg.startswith("2 task(s) did not build")
    assert "terminal-bench/fix-git: docker build exited 1; its last 20 line(s):" in msg
    assert "terminal-bench/train-fasttext: docker build exited 1" in msg
    assert "path-tracing" not in msg
    assert "could not read Username for 'https://github.com'" in msg
    assert "#12 step 12" in msg and "#11 step 11" not in msg     # the tail, not the head
    assert ("cell", 2) not in events and _nothing_stored(store)


def test_force_build_refuses_a_task_with_no_dockerfile(tmp_path, store, dataset, events, monkeypatch):
    _task(dataset, "prebuilt-only", dockerfile=False)
    monkeypatch.setattr(subprocess, "run", _Docker(events))
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch, force_build=True)
    sweep.spec.tasks = ["terminal-bench/prebuilt-only"]
    with pytest.raises(SweepRefused, match="terminal-bench/prebuilt-only: no Dockerfile in"):
        sweep.run()
    assert _nothing_stored(store)


# ── what is prepared, from where ─────────────────────────────────────


@pytest.mark.parametrize("force_build", [False, True])
def test_a_dry_run_prepares_nothing(tmp_path, store, dataset, events, monkeypatch, force_build):
    monkeypatch.setattr(subprocess, "run", _Docker(events))
    monkeypatch.setattr(images, "resolve_tasks",
                        lambda spec: pytest.fail("a dry run resolved the sweep's tasks"))
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch, force_build=force_build)
    sweep.run(dry_run=True)
    assert events == []
    assert "image_source" not in store.query_sweeps()[0]["metadata"]


def test_a_task_missing_from_the_dataset_path_is_refused(tmp_path, store, dataset, events,
                                                        monkeypatch):
    sweep = _sweep(tmp_path, store, dataset, events, monkeypatch)
    sweep.spec.tasks = ["terminal-bench/fix-git", "terminal-bench/nope"]
    with pytest.raises(SweepRefused, match=r"terminal-bench/nope: no Harbor task directory at"):
        sweep.run()
    assert _nothing_stored(store)


def test_registry_tasks_come_from_the_dataset_harbor_runs(dataset, monkeypatch):
    from agentsysperf import run_driver
    from agentsysperf.benchmarks.harbor_task import HarborTaskHandle

    seen = {}

    def load(**kw):
        seen.update(kw)
        return [SimpleNamespace(task_id="terminal-bench/fix-git",
                                extra={"harbor": HarborTaskHandle(dataset / "fix-git", "x")})]

    monkeypatch.setattr(run_driver, "_load_harbor_tasks_cached", load)
    spec = SweepSpec(tasks=["terminal-bench/fix-git"], llm_mode="off")
    got = images.resolve_tasks(spec)
    assert seen == {"dataset_name": "terminal-bench/terminal-bench-2", "ref": None,
                    "task_names": ["fix-git"], "limit": None}
    assert list(got) == ["terminal-bench/fix-git"]

    spec = SweepSpec(tasks=["terminal-bench/fix-git", "gpu-task"], llm_mode="off")
    with pytest.raises(SweepRefused, match="gpu-task: not admitted from terminal-bench/"):
        images.resolve_tasks(spec)


def test_a_registry_that_cannot_be_read_refuses_the_sweep(monkeypatch):
    from agentsysperf import run_driver

    def load(**kw):
        raise ConnectionError("registry unreachable")

    monkeypatch.setattr(run_driver, "_load_harbor_tasks_cached", load)
    with pytest.raises(SweepRefused, match="ConnectionError: registry unreachable"):
        images.resolve_tasks(SweepSpec(tasks=["terminal-bench/fix-git"], llm_mode="off"))
