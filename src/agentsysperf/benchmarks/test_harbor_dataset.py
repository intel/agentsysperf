#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Admission screening and reference pinning for Harbor task supply.

Everything here except :func:`test_load_harbor_dataset_end_to_end` runs offline:
:func:`screen_task` is a pure function of a task directory, so it is tested
against synthesized dirs (one per refusal reason) *and* against whatever the real
task cache holds — the cached sweep is what catches a Harbor schema change
turning a previously-measurable task into a refusal.

Why refusals matter enough to test: a task needing a GPU, a Windows container,
multiple steps, a separate verifier container or MCP servers does not fail
loudly here. It either crashes provisioning or scores 0 for a reason that has
nothing to do with the hardware — a fabricated data point on a scaling curve.

Run: pytest src/agentsysperf/benchmarks/test_harbor_dataset.py -q
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agentsysperf.benchmarks.harbor_dataset import (
    SKIP_GPUS,
    SKIP_INVALID_TASK_DIR,
    SKIP_MCP_SERVERS,
    SKIP_MULTI_STEP,
    SKIP_NON_LINUX,
    SKIP_SEPARATE_VERIFIER,
    SKIP_TPU,
    HarborDatasetLoad,
    SkippedTask,
    dataset_ref_arg,
    load_harbor_dataset,
    resolve_dataset_client,
    screen_task,
    task_ref_str,
    task_short_name,
)

harbor = pytest.importorskip("harbor")

TB2_CACHE = Path("~/.cache/harbor/tasks/packages/terminal-bench").expanduser()


# ═══════════════════════════════════════════════════════════════════
# TASK DIR FIXTURES
# ═══════════════════════════════════════════════════════════════════


def _task_dir(
    root: Path,
    *,
    name: str = "task",
    environment: str = "",
    extra_sections: str = "",
    test_script: str = "test.sh",
) -> Path:
    """A minimal Harbor task dir that ``screen_task`` admits as-is."""
    task_dir = root / name
    task_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'version = "1.0"\n'
        "[task]\n"
        f'name = "asp-test/{name}"\n'
        'description = "synthesized for admission screening"\n'
        "[environment]\n"
        'docker_image = "example/fake:latest"\n'
        f"{environment}"
        f"{extra_sections}"
    )
    (task_dir / "instruction.md").write_text("do the thing\n")
    (task_dir / "environment").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text("FROM example/fake:latest\n")
    if test_script:
        (task_dir / "tests").mkdir()
        (task_dir / "tests" / test_script).write_text("#!/bin/bash\nexit 0\n")
    return task_dir


def test_baseline_task_is_admitted(tmp_path):
    """The fixture itself must pass, or every refusal test below is vacuous."""
    assert screen_task(_task_dir(tmp_path)) is None


# ═══════════════════════════════════════════════════════════════════
# ONE TEST PER REFUSAL REASON
# ═══════════════════════════════════════════════════════════════════


def test_refuses_gpu_task(tmp_path):
    skip = screen_task(_task_dir(tmp_path, environment="gpus = 1\n"))
    assert skip is not None and skip.reason == SKIP_GPUS
    assert "gpus=1" in skip.detail


def test_refuses_tpu_task(tmp_path):
    skip = screen_task(
        _task_dir(tmp_path, extra_sections='[environment.tpu]\ntype = "v6e"\ntopology = "2x4"\n')
    )
    assert skip is not None and skip.reason == SKIP_TPU


def test_refuses_windows_task(tmp_path):
    """A Windows container needs a Windows host; the cpuset path is Linux-only."""
    skip = screen_task(
        _task_dir(tmp_path, environment='os = "windows"\n', test_script="test.bat")
    )
    assert skip is not None and skip.reason == SKIP_NON_LINUX
    assert skip.detail == "windows"


def test_refuses_multi_step_task(tmp_path):
    """Harbor blanks Task.instruction for multi-step tasks — nothing to hand an agent."""
    task_dir = _task_dir(
        tmp_path,
        extra_sections='[[steps]]\nname = "first"\n[[steps]]\nname = "second"\n',
    )
    for step in ("first", "second"):
        step_dir = task_dir / "steps" / step
        step_dir.mkdir(parents=True)
        (step_dir / "instruction.md").write_text("step\n")
        (step_dir / "tests").mkdir()
        (step_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    skip = screen_task(task_dir)
    assert skip is not None and skip.reason == SKIP_MULTI_STEP
    assert "2 steps" in skip.detail


def test_refuses_separate_verifier_task(tmp_path):
    """Scoring would need a second container this repo never provisions."""
    skip = screen_task(
        _task_dir(tmp_path, extra_sections='[verifier]\nenvironment_mode = "separate"\n')
    )
    assert skip is not None and skip.reason == SKIP_SEPARATE_VERIFIER


def test_refuses_mcp_task(tmp_path):
    """Our agent loop exposes only `shell` and `submit`."""
    skip = screen_task(
        _task_dir(
            tmp_path,
            extra_sections=(
                "[[environment.mcp_servers]]\n"
                'name = "fetch"\ntransport = "sse"\nurl = "http://mcp:8000/sse"\n'
            ),
        )
    )
    assert skip is not None and skip.reason == SKIP_MCP_SERVERS
    assert "fetch" in skip.detail


def test_refuses_dir_that_is_not_a_task(tmp_path):
    empty = tmp_path / "not-a-task"
    empty.mkdir()
    skip = screen_task(empty)
    assert skip is not None and skip.reason == SKIP_INVALID_TASK_DIR


def test_missing_test_script_is_refused_as_invalid_dir(tmp_path):
    """Documents the ordering: SKIP_NO_TEST_SCRIPT is unreachable in practice.

    A Linux task with no tests/test.sh fails ``Task.is_valid_dir`` (Harbor's own
    ``_validate_tests``), and every other route to a missing test script — steps,
    a separate verifier, a non-Linux OS — is refused by an earlier check. The
    SKIP_NO_TEST_SCRIPT branch is therefore belt-and-braces against a future
    Harbor that relaxes validation; nothing should key off it as a distinct
    reason today.
    """
    skip = screen_task(_task_dir(tmp_path, test_script=""))
    assert skip is not None and skip.reason == SKIP_INVALID_TASK_DIR


def test_refusal_ordering_reports_the_blocking_property_first(tmp_path):
    """A task that trips several checks reports steps, the most fundamental."""
    task_dir = _task_dir(
        tmp_path,
        environment="gpus = 4\n",
        extra_sections='[[steps]]\nname = "only"\n',
    )
    step_dir = task_dir / "steps" / "only"
    step_dir.mkdir(parents=True)
    (step_dir / "instruction.md").write_text("step\n")
    (step_dir / "tests").mkdir()
    (step_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    skip = screen_task(task_dir)
    assert skip is not None and skip.reason == SKIP_MULTI_STEP


# ═══════════════════════════════════════════════════════════════════
# THE REAL CACHE
# ═══════════════════════════════════════════════════════════════════


def _cached_task_dirs() -> list[Path]:
    if not TB2_CACHE.is_dir():
        return []
    return sorted(p.parent for p in TB2_CACHE.glob("*/*/task.toml"))


@pytest.mark.skipif(not _cached_task_dirs(), reason="no cached terminal-bench tasks")
def test_every_cached_tb2_task_is_admitted():
    """Screening must not quietly start refusing tasks we already measure.

    A Harbor upgrade that adds a field, or a dataset revision that adds a
    GPU/MCP task, shows up here as a refusal — which is the point: the count
    that reaches a run has to be attributable, not silently smaller.
    """
    refused = [(p.parent.name, s) for p in _cached_task_dirs()
               if (s := screen_task(p)) is not None]
    assert not refused, f"cached tasks newly refused: {refused}"


@pytest.mark.skipif(not _cached_task_dirs(), reason="no cached terminal-bench tasks")
def test_cached_tb2_task_count_is_sane():
    """Guards the glob itself: a layout change would silently screen zero dirs."""
    assert len(_cached_task_dirs()) >= 50


# ═══════════════════════════════════════════════════════════════════
# REFERENCE STRINGS
# ═══════════════════════════════════════════════════════════════════


def test_task_ref_str_pins_a_package_task_by_digest():
    from harbor.models.task.id import PackageTaskId

    ref = task_ref_str(
        PackageTaskId(org="terminal-bench", name="hello-world", ref="sha256:abc123")
    )
    assert ref == "terminal-bench/hello-world@sha256:abc123"


def test_task_ref_str_falls_back_to_latest_for_an_unpinned_package_task():
    """Records that the reference is NOT pinned rather than implying it is."""
    from harbor.models.task.id import PackageTaskId

    ref = task_ref_str(PackageTaskId(org="terminal-bench", name="hello-world"))
    assert ref == "terminal-bench/hello-world@latest"


def test_task_ref_str_pins_a_git_task_by_commit():
    from harbor.models.task.id import GitTaskId

    ref = task_ref_str(
        GitTaskId(
            git_url="https://github.com/x/y",
            git_commit_id="deadbeef",
            path=Path("tasks/foo"),
        )
    )
    assert ref == "https://github.com/x/y#tasks/foo@deadbeef"


def test_task_ref_str_marks_an_uncommitted_git_task_as_head():
    from harbor.models.task.id import GitTaskId

    ref = task_ref_str(GitTaskId(git_url="https://github.com/x/y", path=Path("t/foo")))
    assert ref.endswith("@HEAD")


def test_task_ref_str_labels_a_local_task():
    from harbor.models.task.id import LocalTaskId

    assert task_ref_str(LocalTaskId(path=Path("/tmp/t"))) == "local:/tmp/t"


def test_task_ref_str_degrades_to_str_for_an_unknown_id_type():
    """Structural, not isinstance-based: a new Harbor id type must not raise."""
    class _Future:
        def __str__(self) -> str:
            return "future-id"

    assert task_ref_str(_Future()) == "future-id"


def test_dataset_ref_arg_defaults_package_datasets_to_latest():
    assert dataset_ref_arg("terminal-bench/terminal-bench-2", None) == (
        "terminal-bench/terminal-bench-2@latest"
    )


def test_dataset_ref_arg_leaves_legacy_datasets_unversioned():
    """`@latest` is an error on the legacy registry, not a default."""
    assert dataset_ref_arg("swebench-verified", None) == "swebench-verified"


@pytest.mark.parametrize("name", ["terminal-bench/terminal-bench-2", "swebench-verified"])
def test_dataset_ref_arg_honours_an_explicit_ref(name):
    assert dataset_ref_arg(name, "sha256:abc") == f"{name}@sha256:abc"


def test_task_short_name_strips_the_org_prefix():
    from harbor.models.task.id import PackageTaskId

    assert task_short_name(
        PackageTaskId(org="terminal-bench", name="hello-world")
    ) == "hello-world"


# ═══════════════════════════════════════════════════════════════════
# REGISTRY ROUTING
# ═══════════════════════════════════════════════════════════════════


def test_org_slash_name_routes_to_the_package_registry():
    from harbor.registry.client.package import PackageDatasetClient

    assert isinstance(
        resolve_dataset_client("terminal-bench/terminal-bench-2"), PackageDatasetClient
    )


def test_flat_name_routes_to_the_legacy_registry():
    from harbor.registry.client.package import PackageDatasetClient

    assert not isinstance(
        resolve_dataset_client("swebench-verified"), PackageDatasetClient
    )


def test_explicit_registry_path_wins_over_name_routing(tmp_path):
    """The air-gapped route: a local registry.json must not be overridden by
    the fact that the dataset happens to be named org/name."""
    from harbor.registry.client.package import PackageDatasetClient

    registry = tmp_path / "registry.json"
    registry.write_text("[]")  # a registry.json is a bare list of dataset rows
    client = resolve_dataset_client(
        "terminal-bench/terminal-bench-2", registry_path=registry
    )
    assert not isinstance(client, PackageDatasetClient)


# ═══════════════════════════════════════════════════════════════════
# SKIP ACCOUNTING
# ═══════════════════════════════════════════════════════════════════


def test_skip_counts_group_by_reason():
    load = HarborDatasetLoad(
        skipped=[
            SkippedTask("a", SKIP_GPUS),
            SkippedTask("b", SKIP_GPUS),
            SkippedTask("c", SKIP_MCP_SERVERS),
        ]
    )
    assert load.skip_counts == {SKIP_GPUS: 2, SKIP_MCP_SERVERS: 1}


# ═══════════════════════════════════════════════════════════════════
# END TO END
# ═══════════════════════════════════════════════════════════════════


#: A TB2 task that exists in the dataset and is already in the local cache, so
#: the end-to-end test resolves metadata over the network but downloads nothing.
#: (TB2 has no "hello-world" — that is a Harbor sample-dataset name.)
E2E_TASK = "chess-best-move"


def test_load_harbor_dataset_end_to_end():
    """The one test that actually talks to a registry.

    Skipped when the package registry is unreachable (air-gapped lab, corp
    proxy) — but not silently: the skip message names the failure, because
    "0 tasks loaded" and "registry down" must never look the same. A ValueError
    is deliberately NOT skipped: that is the dataset contract failing (task not
    in the dataset), which is a bug in us, not a missing network.
    """
    try:
        load = load_harbor_dataset(
            "terminal-bench/terminal-bench-2",
            task_names=[E2E_TASK],
        )
    except ValueError:
        raise
    except Exception as e:  # network, auth, registry schema
        pytest.skip(f"harbor package registry unreachable: {type(e).__name__}: {e}")

    assert len(load.tasks) == 1, f"skipped instead: {load.skipped}"
    record = load.tasks[0]
    assert record.short_name == E2E_TASK
    assert record.name == f"terminal-bench/{E2E_TASK}"
    assert record.task_path.is_dir()
    # The pin is the point: a run's provenance row is worthless without it.
    assert record.task_ref.startswith(f"terminal-bench/{E2E_TASK}@sha256:")
    assert record.content_hash
    assert load.resolved_ref, "dataset version/content hash not resolved"
    assert screen_task(record.task_path) is None
