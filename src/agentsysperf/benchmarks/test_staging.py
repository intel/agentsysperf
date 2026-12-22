#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from agentsysperf.benchmarks.staging import StagingPlan, build_tar


def _members(blob: bytes) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        return {m.name: m for m in tar.getmembers()}


def test_build_tar_strips_leading_slash_so_extract_at_root_lands_absolute(tmp_path):
    # The pod unpacks with `tar -C /`; a member stored as "/tests/x" would be
    # rewritten by tar with a warning, so the paths must already be relative.
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text("echo hi\n")
    names = _members(build_tar(uploads=((tests, "/tests"),))).keys()
    assert "tests/test.sh" in names
    assert not any(n.startswith("/") for n in names)


def test_build_tar_preserves_executable_bit(tmp_path):
    # /tests/test.sh is invoked as `bash /tests/test.sh` today, but task setup
    # scripts are executed directly; losing +x turns that into exit 126.
    src = tmp_path / "tests"
    src.mkdir()
    script = src / "run.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    plain = src / "data.txt"
    plain.write_text("x")
    plain.chmod(0o644)
    members = _members(build_tar(uploads=((src, "/tests"),)))
    assert members["tests/run.sh"].mode & 0o111
    assert not members["tests/data.txt"].mode & 0o111


def test_build_tar_writes_inline_bytes_at_a_nested_path(tmp_path):
    # The runtime's /upload creates no parent dirs, which is why writes go
    # through the archive too — tar makes the tree on extract.
    blob = build_tar(writes=(("/opt/asp/reward.txt", b"1"),))
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        member = tar.getmember("opt/asp/reward.txt")
        assert member.size == 1
        extracted = tar.extractfile(member)
        assert extracted is not None
        assert extracted.read() == b"1"


def test_build_tar_uploads_single_file_to_its_destination_path(tmp_path):
    src = tmp_path / "solve.sh"
    src.write_text("true\n")
    assert "opt/solve.sh" in _members(build_tar(uploads=((src, "/opt/solve.sh"),)))


def test_build_tar_aborts_on_a_missing_source_instead_of_shipping_a_short_archive(
    tmp_path,
):
    # Silently skipping the source is how a task ends up with no oracle and a
    # reward of 0 that looks like a real failure.
    with pytest.raises(FileNotFoundError, match="staging source"):
        build_tar(uploads=((tmp_path / "absent", "/tests"),))


def test_empty_plan_is_falsey_so_backends_can_skip_staging_entirely():
    assert not StagingPlan()
    assert StagingPlan(mkdirs=("/logs",))
    assert StagingPlan(requires=("git",))
    # A workdir-only plan counts as work: the sandbox runtime pins cwd=/app, so
    # dropping it would silently start the agent in the wrong directory.
    assert StagingPlan(workdir="/app/repo")


def test_describe_names_every_kind_of_work_for_the_run_log():
    described = StagingPlan(
        uploads=((Path("/t"), "/tests"),),
        writes=(("/a", b"x"),),
        mkdirs=("/logs",),
        commands=("git init",),
        workdir="/app/repo",
    ).describe()
    for fragment in ("1 upload(s)", "1 file(s)", "1 dir(s)", "1 setup cmd(s)"):
        assert fragment in described
    assert "workdir=/app/repo" in described
    assert StagingPlan().describe() == "nothing"
