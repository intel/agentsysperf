#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Backend-agnostic file staging for benchmark execution environments.

Why this exists: most agentic benchmarks need files to exist *inside* the
execution environment before the agent starts, and every backend puts them
there differently.

  Terminal-Bench  tests/ at /tests, plus the /logs tree its test scripts write
  SWE-bench       the repo checkout and a patch under /testbed
  Tau-bench       fixture/seed data the tools read

A Docker backend gets most of this from the task image and the rest from
Harbor's ``upload_dir``. A Kubernetes sandbox pod starts from a generic warm
image and gets *nothing*. Rather than teach each adapter about each backend, a
:class:`StagingPlan` states **what** must exist in the environment and each
backend decides **how** to put it there.

The plan is deliberately declarative and inert: building one touches no
network and no cluster, so an adapter can construct and unit-test a plan
without an environment. ``requires`` is what keeps a partially-satisfiable
environment from silently scoring 0 — a backend that cannot provide a listed
binary must abort, per the project's abort-don't-degrade rule.
"""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable


@dataclass(frozen=True)
class StagingPlan:
    """What must exist inside an execution environment before the agent runs.

    Paths in ``uploads``, ``writes`` and ``mkdirs`` are **absolute paths inside
    the environment**. A backend that cannot honour an absolute path must
    abort rather than silently relocate it: a task whose oracle lives at
    ``/tests/test.sh`` scores 0 forever if the file quietly lands elsewhere.

    Attributes
    ----------
    uploads:
        ``(local_path, remote_path)`` pairs. A local directory is staged *as*
        ``remote_path`` (contents of ``tests/`` appear in ``/tests``), matching
        Harbor's ``upload_dir`` semantics.
    writes:
        ``(remote_path, content)`` for files generated in memory — a patch, a
        config, a token file — with no local copy to point at.
    mkdirs:
        Directories to create before ``commands`` run. Terminal-Bench's test
        scripts redirect into ``/logs/verifier`` and die on the redirect, not
        the assertion, when it is missing.
    commands:
        Setup commands, run in order after files land. A non-zero exit aborts
        staging: setup that half-ran is a corrupt measurement, not a slow one.
    requires:
        Binaries that must be on ``PATH`` in the environment. Probed before
        ``commands``; a missing one aborts with the list.
    workdir:
        Directory the agent's commands should run in — the task's Docker
        ``WORKDIR`` equivalent. Backends whose exec channel has a fixed cwd
        (the sandbox runtime hardcodes ``/app``) must apply this per command.
    """

    uploads: tuple[tuple[Path, str], ...] = ()
    writes: tuple[tuple[str, bytes], ...] = ()
    mkdirs: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    workdir: Optional[str] = None

    def __bool__(self) -> bool:
        """True when the plan asks for anything at all."""
        return bool(
            self.uploads or self.writes or self.mkdirs
            or self.commands or self.requires or self.workdir
        )

    def describe(self) -> str:
        """One-line summary for logs (what was staged, without dumping paths)."""
        parts = []
        if self.uploads:
            parts.append(f"{len(self.uploads)} upload(s)")
        if self.writes:
            parts.append(f"{len(self.writes)} file(s)")
        if self.mkdirs:
            parts.append(f"{len(self.mkdirs)} dir(s)")
        if self.commands:
            parts.append(f"{len(self.commands)} setup cmd(s)")
        if self.workdir:
            parts.append(f"workdir={self.workdir}")
        return ", ".join(parts) or "nothing"


@runtime_checkable
class SupportsStaging(Protocol):
    """Environment backends that can materialise a :class:`StagingPlan`.

    Kept separate from ``EnvironmentBackend`` so capability is detectable:
    adapters ``isinstance``-check rather than probing for a method name, and a
    backend that cannot stage stays a valid environment.
    """

    async def stage(self, plan: StagingPlan) -> None:
        """Make *plan* true in this environment, or raise."""
        ...


def build_tar(
    uploads: tuple[tuple[Path, str], ...] = (),
    writes: tuple[tuple[str, bytes], ...] = (),
) -> bytes:
    """Pack a plan's payload into one gzipped tar, rooted for extraction at ``/``.

    Members are stored with leading slashes stripped, so extracting with
    ``tar -C /`` puts ``/tests/test.sh`` exactly where the plan asked.

    One archive rather than one request per file is not just a speed choice:
    the sandbox runtime's upload endpoint writes with a plain ``open()`` and
    does **not** create parent directories, so a nested upload path 500s. A tar
    extracted by the shell creates its own tree and preserves mode bits — the
    oracle script needs its exec bit.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for local, remote in uploads:
            local = Path(local)
            if not local.exists():
                raise FileNotFoundError(
                    f"staging source does not exist: {local} (for {remote})"
                )
            tf.add(local, arcname=remote.lstrip("/"))
        for remote, content in writes:
            if isinstance(content, str):
                content = content.encode()
            info = tarfile.TarInfo(remote.lstrip("/"))
            info.size = len(content)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


__all__ = ["StagingPlan", "SupportsStaging", "build_tar"]
