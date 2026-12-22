#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One owner per node for the node-wide measurement layers.

**The defect this exists to stop.** ``l3_perf`` and ``perfspect`` shell out to
profilers that count the *whole node*. ``run_benchmark`` registers every
discovered probe unconditionally, so N concurrent benchmark processes each start
their own collector on the same PMU. Measured on this hardware with three
concurrent ``perf stat -a`` sessions: counter-enabled fractions of **22–91%** and
cycle counts diverging **1.81e9 / 4.98e9 / 1.96e9** for the same interval. Every
one of those runs stores plausible-looking counters, and nothing anywhere says
they were multiplexed. That is the project's worst failure shape — wrong, in a way
that reads as data.

``l1_system`` has a milder version of the same problem: reading ``/proc/stat``
concurrently corrupts nothing, but it makes N runs each record the node's load as
if it were theirs, when in fact they *are* the load. One owner is right for both,
for different reasons.

**Why a file lock rather than a flag from the orchestrator.** The concurrency here
is not only ``run-streams``: two ``agentsysperf run`` invocations in two terminals
produce exactly the same PMU contention, and a flag threaded through one
orchestrator would not help them. ``flock`` is per-node by construction (the lock
file is on the node's own filesystem), needs no daemon, and is released by the
kernel when the holder exits — including on SIGKILL, which a lease with a timeout
or a PID file would get wrong.

**Losing the election is not an error.** The loser keeps every task-scoped layer
(``l1``, ``net``, ``cgroup_cpu``) and skips only the node-wide ones, with the
reason recorded so a reader of the coverage line sees "another process owns it"
instead of "the probe is broken". Aborting would be worse than the defect: a
12-worker sweep would refuse to run because worker 2 could not have the PMU.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: Where the lease lives. Under ``/tmp`` deliberately: it must be on the node
#: running the collectors, so a shared or networked home directory would make two
#: nodes contend for one lease and leave the second node unmeasured. Overridable
#: for tests and for hosts with an unusual tmp policy.
LOCK_PATH_ENV = "AGENTSYSPERF_NODE_LEASE_PATH"
DEFAULT_LOCK_PATH = "/tmp/agentsysperf-node-layers.lock"  # nosec B108

#: The reason stamped onto a probe that lost the election, read by
#: ``run_driver._measurement_skip_reason`` for the run's coverage line.
DENIED_ATTR = "_node_lease_denied"
DENIED_REASON = (
    "another process on this node owns the node-wide layers for the duration of "
    "its run (concurrent node-wide collection multiplexes the PMU and would "
    "report counters that look valid but are not)"
)


def lock_path() -> Path:
    return Path(os.environ.get(LOCK_PATH_ENV) or DEFAULT_LOCK_PATH)


def _open_lease_file(path: Path) -> int:
    """A descriptor to flock *path* through, whoever on the node created the file.

    The file is never written: the lease is the flock, not the content. It is created
    ``0o644``, because flock takes an exclusive lock on a read-only descriptor too, so
    another user's process needs only to read it, and no one else may write it.

    Only the create carries ``O_CREAT``, and with ``O_EXCL``: in a sticky directory such
    as ``/tmp`` that never follows a planted symlink to create its target, and an
    existing file opened without ``O_CREAT`` is not refused by ``fs.protected_regular``
    when another user owns it. The owner's descriptor is read-write, which an NFSv4
    client needs for an exclusive flock; another user's is read-only, which is all a
    local filesystem needs.
    """
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        pass
    try:
        return os.open(path, os.O_RDWR)
    except PermissionError:
        return os.open(path, os.O_RDONLY)


class NodeLayerLease:
    """Exclusive, node-local, non-blocking lease over the node-wide layers.

    Non-blocking on purpose. Waiting would serialise concurrent workers behind
    each other's whole benchmark run, turning a measurement-scope rule into a
    throughput collapse — and the point of losing is to carry on without the
    node layers, not later.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = path or lock_path()
        self._fd: Optional[int] = None
        self.held = False

    def acquire(self) -> bool:
        """Try to become this node's node-layer owner. Never raises."""
        try:
            import fcntl
        except ImportError:                     # pragma: no cover - non-POSIX
            # No flock available. Grant the lease: refusing would disable the
            # node layers outright on a platform where nothing has been shown to
            # conflict, which trades a real capability for a hypothetical one.
            logger.debug("node lease: no fcntl on this platform; granting")
            self.held = True
            return True
        try:
            fd = _open_lease_file(self._path)
        except OSError as exc:
            logger.warning(
                "node lease: cannot open %s (%s); granting the lease rather than "
                "silently disabling the node-wide layers", self._path, exc,
            )
            self.held = True
            return True
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            self.held = False
            return False
        self._fd = fd
        self.held = True
        return True

    def release(self) -> None:
        """Drop the lease. Idempotent; safe to call when it was never held."""
        fd, self._fd = self._fd, None
        self.held = False
        if fd is None:
            return
        try:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass                                # closing the fd releases it too
        try:
            os.close(fd)
        except OSError:
            pass

    def __enter__(self) -> "NodeLayerLease":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


__all__ = [
    "DENIED_ATTR",
    "DENIED_REASON",
    "DEFAULT_LOCK_PATH",
    "LOCK_PATH_ENV",
    "NodeLayerLease",
    "lock_path",
]
