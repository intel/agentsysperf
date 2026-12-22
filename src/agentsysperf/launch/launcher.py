#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Start, observe and cancel a dashboard-launched run. No Streamlit, no rendering.

**The filesystem is the status of record, not ``st.session_state`` and not the database.**
Two facts force that:

* ``persist_run`` is called exactly once, at the *end* of a run
  (``run_driver.py:916``), so the ``runs`` table has **no row at all** while a run is in
  flight. Liveness cannot come from the store.
* Streamlit re-runs its script on every interaction and ``st.session_state`` is per
  session, so anything held in the server process is lost on refresh and invisible to a
  second viewer.

So each run owns a directory under :func:`launch_dir`, written by
``scripts/asp_launch.sh`` and readable by anyone. A browser refresh, a second operator, or
a restart of the dashboard all rebuild the full picture by listing it.

**Why the child is double-detached.** ``spawn`` runs ``sh -c '... &'`` under
``setsid``: the immediate child exits in milliseconds and is reaped here, and the
grandchild survives in its own session. A long-lived Streamlit process must not accumulate
zombies, and it cannot hold a ``Popen`` handle for a run that outlives the page anyway.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentsysperf.launch.presets import LAUNCH_PRESETS, placement_args

logger = logging.getLogger(__name__)

#: Off by default, checked on every call. A *file* rather than an env var or a module
#: constant because Streamlit does not reload ``agentsysperf`` modules and an env var
#: would need a server restart to change — so the kill switch would be unusable in the
#: moment it is needed. `touch` to enable, `rm` to disable; the next click obeys.
SENTINEL_NAME = "launch_enabled"

#: Set to ``off``, launching is refused whatever the sentinel says, for the life of the
#: process. The dashboard chart sets it unless ``launchEnabled``: its default store is a
#: hostPath of the node's own ``~/.agentsysperf``, so the sentinel there is the host
#: operator's switch, and a ``touch`` for a local demo would otherwise also arm the
#: ingress-exposed pod.
LAUNCH_PIN_ENV = "AGENTSYSPERF_LAUNCH"

#: One run at a time, held by the wrapper for the life of the run. The kernel releases a
#: flock when the holder exits *including on SIGKILL*, which is why this is a lock and not
#: a PID file or a timestamp lease.
#: A fixed node path on purpose (not gettempdir()): the host wrapper and the dashboard pod
#: must agree on it, and the pod sees the node's /tmp through a hostPath, not its TMPDIR.
LAUNCH_LOCK = "/tmp/agentsysperf-launch.lock"  # nosec B108

#: The density sweep's lock. Checked, never taken: a browser click must not add load to a
#: density experiment in progress, because that silently contaminates someone's curve.
#: Same fixed-path contract as LAUNCH_LOCK.
DENSITY_LOCK = "/tmp/agentsysperf-density.lock"  # nosec B108

#: Keep the newest N launch directories. No cron and no systemd here, so the wrapper
#: prunes on start.
KEEP_LAUNCHES = 20

_WRAPPER = "scripts/asp_launch.sh"


def wrapper_path() -> Path:
    """Where ``scripts/asp_launch.sh`` is, for this install's layout.

    ``parents[2]`` is the directory holding the ``agentsysperf`` package: for a
    regular install that is site-packages, where the dashboard image COPYs the
    wrapper (deploy/dashboard/Dockerfile). ``parents[3]`` is the repo root of a
    src-layout checkout (src/agentsysperf/...), i.e. an editable install. The
    first that holds the wrapper wins; neither existing is reported by the
    caller as a Rejection naming the first candidate.
    """
    here = Path(__file__).resolve()
    candidates = [here.parents[2] / _WRAPPER, here.parents[3] / _WRAPPER]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

#: Terminal states. Anything else means "still going, or died without saying so".
TERMINAL = frozenset({"done", "failed", "timeout", "killed", "rejected"})

_RUN_ID_RE = re.compile(r"\Aui-[a-z0-9]+-[0-9]{8}-[0-9]{6}\Z")


@dataclass(frozen=True)
class Rejection:
    """A launch that was refused, with the reason the operator should see."""

    reason: str


def home() -> Path:
    """``$AGENTSYSPERF_HOME`` or ``~/.agentsysperf`` — the same resolution the store uses.

    Deliberately mirrors ``agentsysperf.home`` rather than hardcoding a path, so the
    launch directory always sits beside the ``results.db`` this process would write.
    """
    from agentsysperf.home import agentsysperf_home

    return Path(agentsysperf_home())


def launch_dir() -> Path:
    return home() / "launches"


def sentinel_path() -> Path:
    return home() / SENTINEL_NAME


def launch_pinned_off() -> bool:
    return os.environ.get(LAUNCH_PIN_ENV) == "off"


def launching_enabled() -> bool:
    return not launch_pinned_off() and sentinel_path().exists()


def _lock_held_by_other(path: str) -> Optional[int]:
    """``pid`` of the holder if *path* is flocked by someone else, else ``None``.

    Test-and-release: take the lock non-blocking and immediately drop it. Never blocks, so
    a page render cannot hang on it.
    """
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                try:
                    content = Path(path).read_text().strip()
                    return int(content.split()[0])
                except (OSError, ValueError, IndexError):
                    return -1  # held, holder unidentifiable
            return None
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def mint_run_id(preset_key: str, now: Optional[float] = None) -> str:
    """``ui-<preset>-<YYYYmmdd>-<HHMMSS>``.

    The ``ui-`` prefix is load-bearing, not decoration: these rows land in the same
    database the reference runs live in, and a reader (or a cleanup) must be able to tell
    a demo click from a measurement campaign at a glance.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now if now else time.time()))
    slug = re.sub(r"[^a-z0-9]+", "", preset_key.lower()) or "run"
    return f"ui-{slug}-{stamp}"


def store_census() -> Dict[str, Any]:
    """Row counts + the set of run ids, read before a launch.

    This is what makes the loop *provable* instead of merely plausible: the new run is
    identified by set difference against this snapshot, never by "the newest row". That
    distinction matters concretely here — the density sweep writes runs in bulk, so
    "newest" can point at somebody else's concurrent work.
    """
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store

    out: Dict[str, Any] = {"db_path": None, "run_ids": [], "counts": {},
                           "at": time.time()}
    try:
        store = open_store(store_dsn(), read_only=True)
    except Exception:  # noqa: BLE001 — bad DSN / missing driver
        return out
    try:
        # describe(), never the DSN: this is displayed, and a DSN carries the password.
        out["db_path"] = store.describe()
        if not store.ping():  # no SQLite file yet (read-only never creates it) / server down
            return out
        for table in ("runs", "task_results", "measurements",
                      "environment_provisions", "environment_provision_stages"):
            out["counts"][table] = store.count_rows(table)
        out["run_ids"] = [r["run_id"] for r in store.list_runs(limit=1_000_000)]
    finally:
        store.close()
    return out


def spawn(preset_key: str, requester: str = "unknown") -> Any:
    """Start *preset_key* detached. Returns the run id, or a :class:`Rejection`.

    Every refusal path returns rather than raises, because each one is a normal thing for
    an operator to see and the UI should render it as a sentence, not a traceback.
    """
    preset = LAUNCH_PRESETS.get(preset_key)
    if preset is None:
        # Unknown key stops here: no argv is constructed from anything the caller sent.
        return Rejection(f"unknown preset {preset_key!r}")
    if launch_pinned_off():
        return Rejection(f"launching is disabled for this deployment ({LAUNCH_PIN_ENV}=off)")
    if not launching_enabled():
        return Rejection(
            f"launching is disabled. Enable it on master1 with: "
            f"touch {sentinel_path()}"
        )
    density_pid = _lock_held_by_other(DENSITY_LOCK)
    if density_pid is not None:
        return Rejection(
            f"a density experiment holds {DENSITY_LOCK} (pid {density_pid}); refusing, "
            f"because adding load now would contaminate that run's curve"
        )
    running = _lock_held_by_other(LAUNCH_LOCK)
    if running is not None:
        return Rejection(
            f"another launch is already running (pid {running}). One at a time."
        )

    wrapper = wrapper_path()
    if not wrapper.exists():
        return Rejection(f"launch wrapper missing at {wrapper}")
    repo = wrapper.parents[1]   # the tree holding scripts/: the checkout, or site-packages

    run_id = mint_run_id(preset_key)
    d = launch_dir() / run_id
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return Rejection(f"cannot create {d}: {exc}")

    # The sandbox node comes from the cluster contract in this process's environment
    # (never from the request); a preset that needs no cluster gets nothing appended.
    placement = list(placement_args()) if preset.needs_cluster else []
    argv = list(preset.argv) + placement + ["--run-id", run_id, "--output", str(d / "artifacts")]
    _write_json(d / "request.json", {
        "run_id": run_id, "preset": preset_key, "label": preset.label,
        "argv": argv, "cap_s": preset.cap_s, "requester": requester,
        "launched_at": time.time(),
    })
    # The snapshot is taken HERE — before the child exists — and written to disk rather
    # than held in session state. Both matter: taken before, it is evidence rather than a
    # guess about what was already there; written to disk, a browser refresh or a second
    # viewer still has it. This is what lets the new run be identified by set difference
    # instead of by "the newest row", which on this cluster can be another operator's
    # bulk-written density sweep.
    _write_json(d / "census.json", store_census())
    _write_json(d / "status.json", {"state": "queued", "run_id": run_id,
                                    "preset": preset_key, "queued_at": time.time()})

    # The wrapper takes the lock, writes status, execs the run under `timeout -s INT`,
    # and records the terminal state itself — so nothing here needs to survive.
    cmd = ["setsid", "bash", str(wrapper), str(d), str(preset.cap_s), *argv]
    quoted = " ".join(_shquote(c) for c in cmd)
    try:
        proc = subprocess.Popen(
            ["sh", "-c", f"{quoted} </dev/null >/dev/null 2>&1 &"],
            cwd=str(repo), env=_child_env(repo),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
        proc.wait(timeout=15)  # the `sh` exits at once; reaping it avoids a zombie
    except (OSError, subprocess.SubprocessError) as exc:
        _write_json(d / "status.json", {"state": "failed", "run_id": run_id,
                                        "error": f"spawn failed: {exc}"})
        return Rejection(f"spawn failed: {exc}")
    return run_id


def _shquote(s: str) -> str:
    import shlex

    return shlex.quote(s)


#: Never inherited into a child. Measured, not theoretical: the dashboard process's own
#: environment carries ``AWS_BEARER_TOKEN_BEDROCK`` and other vendor session tokens,
#: so ``env=os.environ`` would hand a live credential to a process any anonymous visitor
#: can start — turning "press a button" into "spend money". An allowlist is used instead
#: of a denylist so a *new* secret in the parent environment is excluded by default,
#: rather than leaking until someone remembers to add it to a blocklist.
_ENV_ALLOW = ("HOME", "PATH", "LANG", "LC_ALL", "TERM", "USER", "LOGNAME", "KUBECONFIG",
              "AGENTSYSPERF_HOME", "AGENTSYSPERF_STORE_DSN", "AGENTSYSPERF_STORE_URL")


def _child_env(repo: Path) -> Dict[str, str]:
    """A built-from-scratch environment for the child.

    ``AWS_EC2_METADATA_DISABLED`` is set literally rather than inherited: the dashboard's
    own environment does **not** have it, and without it every LLM call pays a ~2.01 s
    IMDS timeout charged to the wrong phase — which has previously inverted an analyzer's
    verdict. It must be exactly ``"true"``; botocore ignores ``1``/``yes``.
    ``LITELLM_LOCAL_MODEL_COST_MAP`` is set the same way, so the child's litellm loads
    its packaged model-cost map instead of fetching one from GitHub as it starts.
    """
    env = {k: os.environ[k] for k in _ENV_ALLOW if k in os.environ}
    env.setdefault("HOME", str(Path.home()))
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env["AWS_EC2_METADATA_DISABLED"] = "true"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONUNBUFFERED"] = "1"
    env["AGENTSYSPERF_LAUNCHED_BY"] = "dashboard"
    return env


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomic, so a reader never sees half a document."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)


def read_status(run_id: str) -> Dict[str, Any]:
    """Status of one run, with liveness resolved. ``{}`` if unknown."""
    d = launch_dir() / run_id
    status = _read_json(d / "status.json")
    if not status:
        return {}
    status["request"] = _read_json(d / "request.json")
    status["leaks"] = _read_json(d / "leaks.json")
    status["census_before"] = _read_json(d / "census.json")
    status["state"] = derive_state(status, run_id)
    return status


def derive_state(status: Dict[str, Any], run_id: str) -> str:
    """The state to show, correcting a stale ``running`` for a process that is gone.

    A wrapper killed with SIGKILL never gets to write a terminal status, so a
    ``status.json`` saying ``running`` is not evidence that anything is. Trust the process
    table over the file, and verify identity — a bare ``/proc/<pid>`` check would be
    fooled by PID reuse into reporting a colleague's shell as this run.
    """
    state = status.get("state", "unknown")
    if state in TERMINAL:
        return state
    pid = status.get("pid")
    if not pid:
        return state
    if not _pid_is_run(int(pid), run_id):
        return "vanished"
    return state


def _pid_is_run(pid: int, run_id: str) -> bool:
    """True only if *pid* is alive **and** its cmdline names *run_id*."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except (OSError, UnicodeDecodeError):
        return False
    return run_id in cmdline


def tail_log(run_id: str, nbytes: int = 16384) -> str:
    """Last *nbytes* of the run's console log, starting on a line boundary.

    Bounded because the log is rendered into an unauthenticated page and a runaway run
    could otherwise ship an unbounded file to a browser.
    """
    path = launch_dir() / run_id / "console.log"
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > nbytes:
                fh.seek(size - nbytes)
                fh.readline()  # discard the partial first line
            data = fh.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def list_launches(limit: int = 20) -> List[Dict[str, Any]]:
    """Newest first, by directory name (which is timestamp-ordered by construction)."""
    root = launch_dir()
    if not root.is_dir():
        return []
    out = []
    for d in sorted((p for p in root.iterdir() if p.is_dir()),
                    key=lambda p: p.name, reverse=True)[:limit]:
        status = read_status(d.name)
        if status:
            out.append(status)
    return out


def cancel(run_id: str) -> str:
    """Stop a run. Returns a sentence for the operator.

    **SIGINT to the process group, not SIGTERM.** SIGINT raises ``KeyboardInterrupt``,
    which unwinds context managers and runs ``atexit`` — so measurement teardown happens.
    SIGTERM does not, and skipping teardown is how a ``perf stat`` gets orphaned and
    keeps contending the PMU long after the run. Negative pgid so the run's children are
    included.
    """
    if not _RUN_ID_RE.match(run_id):
        return f"refusing to cancel {run_id!r}: not a dashboard-minted run id"
    status = _read_json(launch_dir() / run_id / "status.json")
    pgid = status.get("pgid") or status.get("pid")
    if not pgid:
        return "no pid recorded for that run; nothing to cancel"
    pid = int(status.get("pid") or pgid)
    if not _pid_is_run(pid, run_id):
        # Identity check before signalling: PID reuse would otherwise let this kill an
        # unrelated process owned by the same user — a colleague's ssh session or another
        # benchmark.
        return ("that process is no longer identifiable as this run (it has exited, or "
                "the pid was reused); refusing to signal it")
    try:
        os.killpg(int(pgid), signal.SIGINT)
    except OSError as exc:
        return f"could not signal process group {pgid}: {exc}"
    return (f"sent SIGINT to process group {pgid}. Teardown runs on SIGINT, so "
            f"measurement processes should exit cleanly; the leak check will confirm.")


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


__all__ = ["LAUNCH_LOCK", "LAUNCH_PIN_ENV", "Rejection", "cancel", "derive_state",
           "launch_dir", "launch_pinned_off", "launching_enabled", "list_launches",
           "mint_run_id", "read_status",
           "sentinel_path", "spawn", "store_census", "tail_log"]
