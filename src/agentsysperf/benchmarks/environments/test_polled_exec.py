#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Polled exec for the verifier, against a real shell.

The router caps a request at 180 s while the runtime keeps running a command it
has given up on; a verifier test longer than that came back 504 and its result
download queued behind it. A polled exec therefore starts the command detached and
waits on it in the pod, in requests that stay under the cap.

Each request here runs as the runtime runs it: ``bash -c`` of the request's text
(inside the ``_detached`` wrapper unless the request goes without), with captured
output, one request at a time, and on to the end when the client gives up (v0.5.0
calls ``subprocess.run`` inside an ``async def``). The shell text is the thing under
test, so nothing answers on its behalf; tools are taken away by running the request
with a PATH that lacks them.
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import os
import shutil
import signal
import threading
import time
import types

import pytest

from agentsysperf.benchmarks.environments import sandbox as sb
from agentsysperf.benchmarks.environments.base import TaskCancelled, cancel_environment

_TOOLS = ("bash", "cat", "mkfifo", "rm", "sleep", "timeout")
_ROUTER_ERROR = "Sandbox router error: 502 Bad Gateway"
_RELEASED_ERROR = ("Sandbox exec error: TypeError: Header value must be str or bytes, "
                   "not <class 'NoneType'>")


class _Pod:
    """A pod's ``/execute``: ``bash -c <request>``, output captured, as the runtime does.

    ``serial`` (the default) is the v0.5.0 runtime: one request at a time, each run to
    its end even when the client has given up or been cancelled. The client gives up
    as ``exec_client`` does, at the request's timeout plus ``pad`` (5 s), with rc 124;
    a ``wedged`` pod answers nothing before that. Releasing the claim records what is
    still in the pod; the pod takes no request after that.
    """

    def __init__(self, tmp_path, monkeypatch, *, provision="image", serial=True):
        self.root = tmp_path / "pod"
        self.root.mkdir()
        monkeypatch.setattr(sb, "_POLLED_ROOT", str(self.root))
        # Every command polled, the short timeouts used here included.
        monkeypatch.setenv("AGENTSYSPERF_EXEC_POLL_ABOVE_S", "0")
        self.env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
            router_url="http://router.invalid:8080", provision=provision, image="i"))
        self.env._sandbox_id = "pod-1"
        self.env._sandbox = types.SimpleNamespace(terminate=self.release)
        monkeypatch.setattr(self.env, "_exec_raw", self.request)
        self.cmd_pid = tmp_path / "cmd.pid"  # where a test's command writes its pid
        self.at_release = None     # (state prefixes, command alive) when the claim went
        self.after_release = []    # requests sent once it had
        self.vars = dict(os.environ, TMPDIR=str(tmp_path))
        self.serial = serial
        self.locks = {}            # event loop -> the runtime's one-at-a-time lock
        self.sent = []
        self.jobs = []             # every request's run in the pod
        self.failing = False       # every request answers with a router error
        self.wedged = False        # no request is answered before the client gives up
        self.pad = 5.0             # exec_client's margin on a request's timeout
        #: The Go router's --response-header-timeout: a request not answered this long
        #: after it was sent gets a 502, and runs on in the pod. None: no such cut.
        self.header_timeout = None
        self.cut = []              # requests that router cut
        self.answered = []         # requests answered, as the driver got them
        self.lose_next = False     # the next request runs, but its answer is lost
        self.stale = []            # requests whose answer was lost, still running
        self.sleeps = []
        real_sleep = asyncio.sleep

        async def sleep(s, *a, **kw):
            self.sleeps.append(s)
            return await real_sleep(s, *a, **kw)
        monkeypatch.setattr(sb.asyncio, "sleep", sleep)

    def without(self, *tools):
        """Run requests with a PATH that lacks *tools*."""
        bin_dir = self.root.parent / "bin"
        bin_dir.mkdir(exist_ok=True)
        for tool in _TOOLS:
            if tool not in tools and not (bin_dir / tool).exists():
                (bin_dir / tool).symlink_to(shutil.which(tool))
        self.vars["PATH"] = str(bin_dir)

    def release(self):
        self.at_release = (self.states(), self.cmd_alive())

    def cmd_alive(self):
        """Whether the command whose pid is in ``cmd_pid`` still runs (a zombie does not)."""
        try:
            with open(f"/proc/{int(self.cmd_pid.read_text())}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
        except (OSError, ValueError):
            return False

    async def request(self, cmd, timeout, detached=True, sandbox_id=None):
        self.sent.append(cmd)
        if self.at_release is not None:
            self.after_release.append(cmd)
            return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)
        if (sandbox_id or self.env._sandbox_id) is None:  # exec_client's header is None
            return types.SimpleNamespace(stdout="", stderr=_RELEASED_ERROR, return_code=1)
        if self.failing:
            return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)
        if self.wedged:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.Event().wait(), timeout + self.pad)
            return types.SimpleNamespace(stdout="", stderr="timed out", return_code=124)
        job = asyncio.ensure_future(self._serve(sb._detached(cmd, timeout) if detached else cmd))
        self.jobs.append(job)
        if self.lose_next:
            self.lose_next = False
            self.stale.append(job)
            return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)
        limit = timeout + self.pad
        if self.header_timeout is not None and self.header_timeout < limit:
            limit = self.header_timeout
        try:
            out, err, code = await asyncio.wait_for(asyncio.shield(job), limit)
        except asyncio.TimeoutError:
            if limit == self.header_timeout:
                self.cut.append(cmd)
                return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)
            return types.SimpleNamespace(stdout="", stderr="timed out", return_code=124)
        self.answered.append(cmd)
        return types.SimpleNamespace(stdout=out, stderr=err, return_code=code)

    async def _serve(self, text):
        lock = (self.locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
                if self.serial else contextlib.nullcontext())
        async with lock:
            proc = await asyncio.create_subprocess_exec(
                shutil.which("bash"), "-c", text, env=self.vars,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await proc.communicate()
        return out.decode(), err.decode(), proc.returncode

    async def drain(self):
        """Let the requests still running in the pod end, before their loop does."""
        await asyncio.wait_for(asyncio.gather(*self.jobs), 10)

    def states(self):
        """The prefixes of the polled-exec state files in the pod."""
        return sorted({f.rsplit(".", 1)[0] for f in glob.glob(f"{self.root}/.asp-polled-*")})

    def status_mtime(self):
        (path,) = glob.glob(f"{self.root}/.asp-polled-*.rc")
        return os.stat(path).st_mtime

    def run(self, command, timeout_sec=900.0):
        return asyncio.run(self.env.exec(command, timeout_sec=timeout_sec, polled=True))

    def run_and_drain(self, command, timeout_sec=900.0):
        """:meth:`run`, and when it returned; a request it cut runs on in the pod. A
        TaskCancelled it raised comes back in place of its result."""
        async def run():
            try:
                res = await self.env.exec(command, timeout_sec=timeout_sec, polled=True)
            except TaskCancelled as e:
                res = e
            returned = time.monotonic()
            await self.drain()
            return res, returned
        return asyncio.run(run())


def _kill_what_ran_in(tmp_path):
    """Kill every process a request started: they all carry this test's TMPDIR."""
    mark = f"TMPDIR={tmp_path}".encode()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                if mark in f.read().split(b"\0"):
                    os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass


@pytest.fixture
def pod(tmp_path, monkeypatch):
    yield _Pod(tmp_path, monkeypatch)
    # Nothing a test started may outlive it: runners and what they ran.
    _kill_what_ran_in(tmp_path)


@pytest.fixture
def pool_pod(tmp_path, monkeypatch):
    yield _Pod(tmp_path, monkeypatch, provision="pool")
    _kill_what_ran_in(tmp_path)


@pytest.fixture(params=["serial", "concurrent"])
def any_pool_pod(request, tmp_path, monkeypatch):
    """A pool pod on the v0.5.0 runtime, and on one that serves requests concurrently."""
    yield _Pod(tmp_path, monkeypatch, provision="pool", serial=request.param == "serial")
    _kill_what_ran_in(tmp_path)


@pytest.fixture
def concurrent_pod(tmp_path, monkeypatch):
    """A runtime that serves requests concurrently, where two waiters can meet."""
    yield _Pod(tmp_path, monkeypatch, serial=False)
    _kill_what_ran_in(tmp_path)


_CMD = "sleep {}; echo hi; echo oops >&2; exit 7"


def test_a_short_command_is_one_request_and_no_sleep(pod):
    t0 = time.monotonic()
    res = pod.run(_CMD.format(0.3))
    took = time.monotonic() - t0
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert len(pod.sent) == 1, "start and wait are one request, and no rm follows"
    assert not [s for s in pod.sleeps if s > 0], "the driver never sleeps on this path"
    assert took < 0.3 + 0.5


def test_a_command_ending_at_once_is_seen_at_once(pod):
    res = pod.run("echo hi; echo oops >&2; exit 7")
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert len(pod.sent) == 1


def test_a_command_longer_than_the_window_takes_a_request_per_window(pod, monkeypatch):
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    t0 = time.monotonic()
    res = pod.run(_CMD.format(2.5))
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert len(pod.sent) == 3 and "mkfifo" in pod.sent[0] and "mkfifo" not in pod.sent[1]
    assert time.monotonic() - t0 < 2.5 + 0.5


def test_output_and_quoting_survive_the_detour(pod):
    res = pod.run("printf '%s\\n' \"it's\" 'a \"b\"'; printf 'no newline'")
    assert res.return_code == 0 and res.stdout == "it's\na \"b\"\nno newline"


def test_only_bash_mkfifo_and_cat_are_needed(pod):
    """No base64, setsid, nohup, mkdir or mv: the detached path needs none of them."""
    pod.without("timeout", "sleep", "rm")
    res = pod.run(_CMD.format(0).replace("sleep 0; ", ""))
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert len(pod.sent) == 1


def test_no_writable_directory_takes_the_blocking_path(pod, monkeypatch):
    monkeypatch.setattr(sb, "_POLLED_ROOT", "/proc/no-such-dir")
    res = pod.run(_CMD.format(0))
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert len(pod.sent) == 2 and pod.sent[1] == _CMD.format(0)


def test_a_pod_without_a_writable_directory_sends_later_commands_blocking(pod, monkeypatch):
    """Found once per pod: its later commands do not pay a refused start each."""
    monkeypatch.setattr(sb, "_POLLED_ROOT", "/proc/no-such-dir")

    async def once(*args):  # the blocking path's own request, as exec_client sends it
        return await pod.request(args[7], args[8], detached=False)

    async def session():
        return None
    monkeypatch.setattr(sb.exec_client, "exec_once", once)
    monkeypatch.setattr(pod.env, "_session", session)
    assert pod.run(_CMD.format(0)).return_code == 7 and len(pod.sent) == 2
    res = pod.run(_CMD.format(0))
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert pod.sent[2:] == [sb._detached(_CMD.format(0), 900.0)]


@pytest.mark.parametrize("missing", [(), ("timeout",)])
def test_the_command_can_be_interrupted_as_on_the_blocking_path(pod, missing):
    """A plain `&` would start it with SIGINT ignored, and a trap on it would never fire."""
    pod.without(*missing)
    res = pod.run("trap 'echo interrupted; exit 3' INT; kill -INT $$; sleep 0.5; echo not")
    assert (res.return_code, res.stdout) == (3, "interrupted\n")


def test_a_timeout_is_124_with_the_partial_output(pod):
    t0 = time.monotonic()
    res = pod.run("echo partial; sleep 30", timeout_sec=2)
    assert (res.return_code, res.stdout) == (124, "partial\n")
    assert time.monotonic() - t0 < 4


def test_a_dead_pod_is_rc_1_with_the_router_error_not_a_timeout(pod, monkeypatch):
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    monkeypatch.setattr(sb, "_POLL_FAIL_S", 2.0)
    real = pod.request

    async def dies_after_the_start(cmd, timeout, detached=True):
        res = await real(cmd, timeout, detached)
        pod.failing = True
        return res
    pod.env._exec_raw = dies_after_the_start
    t0 = time.monotonic()
    res = pod.run("sleep 20", timeout_sec=600)
    assert (res.return_code, res.stderr) == (1, _ROUTER_ERROR)
    assert time.monotonic() - t0 < 1 + 2.0 + 2


def test_the_failure_budget_counts_from_the_end_of_the_first_failure(pod, monkeypatch):
    """A window that ends in an error (a router cut, a reset at its end) has not used
    up the budget: counted from its start, a 2 s window left -0.5 s of a 1.5 s one."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    monkeypatch.setattr(sb, "_POLL_FAIL_S", 1.5)
    real = pod.request

    async def second_answer_lost_at_its_end(cmd, timeout, detached=True, sandbox_id=None):
        res = await real(cmd, timeout, detached, sandbox_id)
        if len(pod.sent) == 2:
            return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)
        return res
    pod.env._exec_raw = second_answer_lost_at_its_end
    res = pod.run("sleep 5; echo hi")
    assert (res.return_code, res.stdout) == (0, "hi\n")
    assert len(pod.sent) == 3


def test_a_request_after_a_lost_answer_still_answers_before_the_routers_cut(
        pod, monkeypatch):
    """The v0.5.0 runtime runs the lost request's wait to its end, and the next request
    queues behind it: that one waits 1 s in the pod, so each answer comes within the
    window of its request's send, under a router that cuts any request not answered
    by then (the Go router's --response-header-timeout, scaled: a 3 s window under a
    3.6 s cut)."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 3)
    pod.header_timeout = 3.6
    pod.lose_next = True
    res = pod.run("sleep 6; echo hi")
    assert (res.return_code, res.stdout) == (0, "hi\n")
    assert pod.cut == [], "a request outlived the router's header timeout"
    assert len(pod.sent) == 3


def test_a_request_queued_behind_an_open_window_and_cut_is_followed_by_a_short_wait(
        pod, monkeypatch, tmp_path):
    """A cancelled caller leaves its window open in an image-mode pod, and the next
    command's first request queues behind it on the v0.5.0 runtime, so the router cuts
    that one at its header timeout while it still waits in the pod. The retry waits
    1 s and queues behind the cut one, which ends a window after it started: it still
    answers in time. A full window there would be cut as well, and so on to the end of
    the failure budget with the command still running (scaled: a 3 s window under a
    3.6 s cut)."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 3)
    pod.header_timeout = 3.6
    ran = tmp_path / "ran"

    async def cancel_then_run():
        first = asyncio.ensure_future(pod.env.exec("sleep 200", timeout_sec=600, polled=True))
        await asyncio.sleep(0.3)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        n = len(pod.sent)
        res = await pod.env.exec(f"echo x >>{ran}; sleep 6; echo hi", timeout_sec=600,
                                 polled=True)
        return res, pod.sent[n:]
    res, sent = asyncio.run(cancel_then_run())
    assert (res.return_code, res.stdout) == (0, "hi\n")
    assert ran.read_text() == "x\n", "the command ran other than once"
    assert pod.cut == [sent[0]], "a request after the cut one was cut too"
    assert len(sent) == 3


@pytest.mark.parametrize("after_start", [False, True])
def test_a_routers_4xx_is_returned_at_once(pod, monkeypatch, after_start):
    """A sandbox not found or a token refused: retrying changes nothing, and the blocking
    path returns it at once."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    not_found = "Sandbox router error: 404 sandbox not found"
    real = pod.request

    async def gone(cmd, timeout, detached=True, sandbox_id=None):
        if after_start and not pod.answered:
            return await real(cmd, timeout, detached, sandbox_id)
        pod.sent.append(cmd)
        return types.SimpleNamespace(stdout="", stderr=not_found, return_code=1)
    pod.env._exec_raw = gone
    t0 = time.monotonic()
    res = pod.run("sleep 5")
    assert (res.return_code, res.stdout, res.stderr) == (1, "", not_found)
    assert len(pod.sent) == (2 if after_start else 1)
    assert time.monotonic() - t0 < (1 if after_start else 0) + 0.5


def test_a_pod_gone_before_the_first_answer_fails_within_the_start_budget(pod, monkeypatch):
    """Before any answer has carried the command's state, failures end the exec after
    _POLL_START_FAIL_S, not _POLL_FAIL_S: a command to a dead pod fails in seconds."""
    monkeypatch.setattr(sb, "_POLL_START_FAIL_S", 1.5)
    pod.failing = True
    t0 = time.monotonic()
    res = pod.run("echo hi")
    assert (res.return_code, res.stderr) == (1, _ROUTER_ERROR)
    assert len(pod.sent) == 3 and time.monotonic() - t0 < 2 + 0.5


_TOO_LONG = "Failed to execute command: [Errno 7] Argument list too long: 'bash'"
_NO_FORK = "Failed to execute command: [Errno 11] Resource temporarily unavailable"


def test_a_start_the_runtime_could_not_run_takes_the_blocking_path(pod, tmp_path):
    """The runtime's own error to the first request (its text past the kernel's limit on
    one argument): nothing ran, and the blocking path, whose text is shorter, runs it."""
    real = pod.request

    async def too_long(cmd, timeout, detached=True, sandbox_id=None):
        if "mkfifo" in cmd:
            pod.sent.append(cmd)
            return types.SimpleNamespace(stdout="", stderr=_TOO_LONG, return_code=1)
        return await real(cmd, timeout, detached, sandbox_id)
    pod.env._exec_raw = too_long
    ran = tmp_path / "ran"
    res = pod.run(f"echo x >>{ran}; echo hi; echo oops >&2; exit 7")
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert ran.read_text() == "x\n"
    assert len(pod.sent) == 2 and "mkfifo" not in pod.sent[1]
    assert not [s for s in pod.sleeps if s > 0], "the blocking path follows at once"


@pytest.mark.parametrize("started", [False, True])
def test_a_request_the_runtime_could_not_run_after_another_is_sent_again(
        pod, monkeypatch, tmp_path, started):
    """Only the first request's refusal proves that nothing ran. After a request that
    failed (it may have started the command) or once the command runs, a request the
    runtime could not run (a fork that failed) is sent again, and the command runs once."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    real = pod.request

    async def fork_fails_second(cmd, timeout, detached=True, sandbox_id=None):
        if len(pod.sent) < 2 and (len(pod.sent) == 1 or not started):
            pod.sent.append(cmd)
            err = _NO_FORK if len(pod.sent) == 2 else _ROUTER_ERROR
            return types.SimpleNamespace(stdout="", stderr=err, return_code=1)
        return await real(cmd, timeout, detached, sandbox_id)
    pod.env._exec_raw = fork_fails_second
    ran = tmp_path / "ran"
    res = pod.run(f"echo x >>{ran}; sleep 2.5; echo hi")
    assert (res.return_code, res.stdout) == (0, "hi\n")
    assert ran.read_text() == "x\n", "the command ran other than once"
    assert all(c.startswith("d=") for c in pod.sent), "it took the blocking path"


def _stop_the_runner(pod, after_requests=1, command_too=False):
    """SIGSTOP the runner once *after_requests* requests have been answered, and with
    *command_too* the command's process group as well; the runner's pid.

    The first request's shell is the runner's parent: stopped before that shell exits,
    the runner's group is orphaned with a stopped member, and the kernel ends it with
    SIGHUP. Stopped later, it stays stopped, as a stopped runner was seen to live."""
    while len(pod.answered) < after_requests or not pod.cmd_pid.exists() or \
            not pod.cmd_pid.read_text().strip():
        time.sleep(0.01)
    (pid_file,) = glob.glob(f"{pod.root}/.asp-polled-*.pid")
    with open(pid_file) as f:
        runner = int(f.read())
    os.kill(runner, signal.SIGSTOP)
    if command_too:
        os.killpg(os.getpgid(int(pod.cmd_pid.read_text())), signal.SIGSTOP)
    return runner


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return False


@pytest.mark.parametrize("missing", [(), ("timeout",)])
@pytest.mark.parametrize("command_stopped", [False, True])
def test_an_overrun_kills_a_stopped_runner_and_its_command(pod, monkeypatch,
                                                           missing, command_stopped):
    """SIGTERM waits for a SIGCONT that never comes: the kill is SIGKILL, and the pod is
    left with no runner, no command and no state."""
    pod.without(*missing)
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    monkeypatch.setattr(sb, "_POLL_GRACE_S", 1.0)
    seen = {}
    thread = threading.Thread(target=lambda: seen.setdefault(
        "runner", _stop_the_runner(pod, command_too=command_stopped)))
    thread.start()
    t0 = time.monotonic()
    res = pod.run(f"echo $$ >{pod.cmd_pid}; echo partial; sleep 30", timeout_sec=3)
    took = time.monotonic() - t0
    thread.join()
    assert (res.return_code, res.stdout) == (124, "partial\n")
    assert 3 + 1 <= took < 3 + 1 + 1 + 1
    time.sleep(0.2)
    assert not _alive(seen["runner"]), "the runner was left stopped"
    assert not pod.cmd_alive(), "the command outlived the kill"
    assert pod.states() == [] and pod.env._polled_leftovers == []


@pytest.mark.parametrize("after_requests", [0, 1])
def test_a_cancelled_caller_kills_a_stopped_runner_in_a_pool_pod(pool_pod, monkeypatch,
                                                                 after_requests):
    """Stopped in the first window, the runner is ended by the kernel when that request's
    shell exits, and its command, in timeout's group, runs on: the kill still finds it."""
    pod = pool_pod
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)

    async def stop_then_cancel():
        task = asyncio.ensure_future(pod.env.exec(
            f"echo $$ >{pod.cmd_pid}; sleep 300", timeout_sec=600, polled=True))
        runner = await asyncio.to_thread(_stop_the_runner, pod, after_requests)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await pod.drain()
        return runner
    runner = asyncio.run(stop_then_cancel())
    time.sleep(0.2)
    assert not _alive(runner) and not pod.cmd_alive()
    assert pod.states() == [] and pod.env._polled_leftovers == []


def _lose_the_first_request(pod, where):
    """The first request fails: *where* ``"before"`` it reaches the pod (a router 500
    from a keep-alive race, a reset), or ``"after"`` the pod has started it (its answer
    is lost; the request runs on in the pod)."""
    real = pod.request

    async def first_one_lost(cmd, timeout, detached=True, sandbox_id=None):
        if not pod.sent:
            if where == "before":
                pod.sent.append(cmd)
                return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)
            pod.lose_next = True
        return await real(cmd, timeout, detached, sandbox_id)
    pod.env._exec_raw = first_one_lost


@pytest.mark.parametrize("where", ["before", "after"])
@pytest.mark.parametrize("serial", [True, False])
@pytest.mark.parametrize("duration", [0, 1.5])
def test_a_lost_first_request_runs_the_command_exactly_once(tmp_path, monkeypatch,
                                                            where, serial, duration):
    """The start goes again until a request has answered with the command's state, and
    the pod runs the command only where it has not run yet."""
    pod = _Pod(tmp_path, monkeypatch, serial=serial)
    try:
        _lose_the_first_request(pod, where)
        ran = tmp_path / "ran"
        res = pod.run(f"echo x >>{ran}; sleep {duration}; echo hi; echo oops >&2; exit 7")
        assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
        assert ran.read_text() == "x\n", "the command ran other than once"
        assert "mkfifo" in pod.sent[1], "the start was not sent again"
        # Sent again 1 s after a start lost on its way, the start waits 1 s (see the
        # next test): a longer command takes one more request.
        assert len(pod.sent) == (3 if where == "before" and duration else 2)
        assert len(pod.states()) == 1
    finally:
        _kill_what_ran_in(tmp_path)


def test_a_start_sent_again_does_not_restart_a_finished_command(pod, tmp_path):
    """A start that reached the pod and ran the command to its end, its answer lost."""
    _lose_the_first_request(pod, "after")
    ran = tmp_path / "ran"
    res = pod.run(f"echo x >>{ran}; echo hi")
    assert (res.return_code, res.stdout, ran.read_text()) == (0, "hi\n", "x\n")


def test_a_lost_answer_is_retried_and_both_waiters_wake_at_the_end(concurrent_pod):
    """EOF wakes every reader: a byte-signal would let the stale waiter take it."""
    pod = concurrent_pod

    async def lose_the_first_answer():
        pod.lose_next = True
        res = await pod.env.exec(_CMD.format(1.5), timeout_sec=900, polled=True)
        got = time.time()
        (stale,) = pod.stale
        await asyncio.wait_for(stale, 1.0)  # the stale waiter has ended too
        return res, got, time.time()
    res, got, stale_got = asyncio.run(lose_the_first_answer())
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert got - pod.status_mtime() < 0.5 and stale_got - pod.status_mtime() < 0.5
    assert len(pod.sent) == 2


def test_a_lost_answer_on_a_serial_runtime_is_answered_when_the_command_ends(pod):
    """The retry queues behind the stale waiter, which the command's end releases."""
    async def lose_the_first_answer():
        pod.lose_next = True
        return await pod.env.exec(_CMD.format(1.5), timeout_sec=900, polled=True)
    res = asyncio.run(lose_the_first_answer())
    got = time.time()
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert got - pod.status_mtime() < 0.5 and len(pod.sent) == 2


@pytest.mark.parametrize("missing", [(), ("timeout",)])
def test_a_stopped_command_is_waited_for_until_it_exits(pod, missing):
    """A job-control shell's wait returns when its job stops; the runner's must not."""
    pod.without(*missing)

    async def stop_then_continue():
        task = asyncio.ensure_future(pod.env.exec(
            f"echo $$ >{pod.cmd_pid}; kill -STOP $$; echo finished; exit 3",
            timeout_sec=600, polled=True))
        while not pod.cmd_pid.exists() or not pod.cmd_pid.read_text().strip():
            await asyncio.sleep(0.01)
        job = int(pod.cmd_pid.read_text())
        while open(f"/proc/{job}/stat").read().rsplit(")", 1)[1].split()[0] != "T":
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.5)
        answered_while_stopped = task.done()
        os.kill(job, signal.SIGCONT)
        return answered_while_stopped, await task
    answered_while_stopped, res = asyncio.run(stop_then_continue())
    assert not answered_while_stopped
    assert (res.return_code, res.stdout) == (3, "finished\n")


def test_a_killed_runner_is_137_not_a_wait_to_the_deadline(pod, tmp_path):
    async def kill_the_runner():
        task = asyncio.ensure_future(pod.env.exec("sleep 20", timeout_sec=600, polled=True))
        await asyncio.sleep(0.5)
        (pid_file,) = glob.glob(f"{pod.root}/.asp-polled-*.pid")
        with open(pid_file) as f:
            runner = int(f.read())
        os.kill(runner, signal.SIGKILL)  # what it runs is left to the fixture
        return await task
    t0 = time.monotonic()
    res = asyncio.run(kill_the_runner())
    assert res.return_code == 137 and "died" in res.stderr
    assert time.monotonic() - t0 < 2


def test_no_mkfifo_waits_in_a_sleep_loop(pod):
    pod.without("mkfifo")
    res = pod.run(_CMD.format(0.5))
    got = time.time()
    assert (res.return_code, res.stdout, res.stderr) == (7, "hi\n", "oops\n")
    assert len(pod.sent) == 1 and got - pod.status_mtime() < 0.5


def test_the_sleep_loops_window_is_bounded_by_wall_time(pod, monkeypatch):
    """A slow fork or a throttled CPU must not stretch the window toward the router's
    cut: here each `sleep 0.2` of the loop takes three times as long."""
    pod.without("mkfifo")
    real_sleep = shutil.which("sleep")
    slow = pod.root.parent / "bin" / "sleep"
    slow.unlink()
    slow.write_text(f'#!/bin/sh\n{real_sleep} "$1"; {real_sleep} "$1"; {real_sleep} "$1"\n')
    slow.chmod(0o755)
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    took = []
    real = pod.request

    async def timed(cmd, timeout, detached=True, sandbox_id=None):
        t = time.monotonic()
        res = await real(cmd, timeout, detached, sandbox_id)
        took.append(time.monotonic() - t)
        return res
    pod.env._exec_raw = timed
    res = pod.run(f"{real_sleep} 4.5; echo hi")
    assert (res.return_code, res.stdout) == (0, "hi\n")
    assert len(took) >= 3 and max(took) < 2 + 0.6 + 0.4, "a window outran its bound"


def test_a_background_child_does_not_hold_the_result(pod, tmp_path):
    t0 = time.monotonic()
    res = pod.run(f"sleep 15 & echo $! >{tmp_path}/bg.pid; echo hi")
    assert (res.return_code, res.stdout) == (0, "hi\n")
    assert time.monotonic() - t0 < 1


def test_an_overrun_without_timeout_is_seen_at_the_deadline(pod, monkeypatch, tmp_path):
    """The last window ends at the deadline, not up to a window past it."""
    pod.without("timeout")
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 5)
    monkeypatch.setattr(sb, "_POLL_GRACE_S", 1.0)
    t0 = time.monotonic()
    res = pod.run(f"echo $$ >{tmp_path}/cmd.pid; echo partial; sleep 30", timeout_sec=1)
    took = time.monotonic() - t0
    assert (res.return_code, res.stdout) == (124, "partial\n")
    assert 1 + 1 <= took < 1 + 1 + 1.5
    assert pod.states() == []


def test_an_overrun_without_timeout_kills_the_command(pod, monkeypatch, tmp_path):
    """No `timeout` in the image: past the deadline the runner's group is killed."""
    pod.without("timeout")
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    monkeypatch.setattr(sb, "_POLL_GRACE_S", 1.0)
    res = pod.run(f"echo $$ >{tmp_path}/cmd.pid; echo partial; sleep 30", timeout_sec=1)
    assert (res.return_code, res.stdout) == (124, "partial\n")
    cmd = int((tmp_path / "cmd.pid").read_text())
    time.sleep(0.2)
    assert _gone(cmd), "the command outlived its timeout"
    assert pod.states() == [] and pod.env._polled_leftovers == []


def _gone(pid):
    """The process is dead, reaped or not. A CI job container's PID 1 (`tail -f /dev/null`)
    never reaps the orphans it inherits, so there a killed command stays a zombie, and its
    /proc entry with it."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def _cancel_mid_wait(pod, command, after_s=0.5):
    """Cancel the caller *after_s* into *command*; how long the cancel took."""
    async def cancel():
        task = asyncio.ensure_future(pod.env.exec(command, timeout_sec=600, polled=True))
        await asyncio.sleep(after_s)
        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        took = time.monotonic() - t0
        await pod.drain()
        return took
    return asyncio.run(cancel())


def test_a_cancelled_caller_leaves_an_image_mode_pod_to_its_teardown(pod, monkeypatch, tmp_path):
    """No kill: it would queue behind the wait in the pod, which goes with its Sandbox."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    took = _cancel_mid_wait(pod, f"echo $$ >{tmp_path}/cmd.pid; sleep 30")
    assert took < 0.2, "the cancel waited on the pod"
    assert len(pod.sent) == 1
    (left,) = pod.states()
    assert pod.env._polled_leftovers == [left], "the verifier's download takes them"


def test_a_cancelled_caller_kills_its_command_in_a_pool_pod(pool_pod, monkeypatch, tmp_path):
    """The kill queues behind the window still open in the pod, and must outlast it."""
    pod = pool_pod
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    took = _cancel_mid_wait(pod, f"echo $$ >{tmp_path}/cmd.pid; sleep 30")
    assert 1.0 < took < 2 + 0.5, "the kill ran behind the open window, and only that"
    assert "kill -9 -- -$p" in pod.sent[-1] and "rm -f" in pod.sent[-1]
    time.sleep(0.2)
    assert _gone(int((tmp_path / 'cmd.pid').read_text()))
    assert pod.states() == [] and pod.env._polled_leftovers == []


def test_a_cancelled_caller_in_a_pool_pod_returns_when_timeout_ends_the_command(pool_pod):
    """Harbor's verifier timeout: the command's own timeout ends the window at once."""
    pod = pool_pod

    async def harbor_timeout():
        t0 = time.monotonic()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(pod.env.exec("sleep 30", timeout_sec=1, polled=True), 1.0)
        return time.monotonic() - t0
    assert asyncio.run(harbor_timeout()) < 1 + 1 + 0.5
    assert pod.states() == [] and pod.env._polled_leftovers == []


def _cancel_task(pod, after_s, *, mark=True, stop=True, pod_deleted=False, before=None,
                 deleting_s=None):
    """What cancel_task does from the driver's thread: mark the environment, then
    stop(). An image-mode pod's deletion takes its processes and its answers; with
    *deleting_s*, stop() spends that long deleting the Sandbox CR first."""
    seen = {}

    def run():
        time.sleep(after_s)
        if before is not None:
            before()
        if mark:
            cancel_environment(pod.env)
        seen["at"], seen["sent"] = time.monotonic(), len(pod.sent)
        if pod_deleted:
            pod.failing = True
            _kill_what_ran_in(pod.root.parent)
        if stop:
            if deleting_s is None:
                pod.env._owned_sandbox = None
            else:
                pod.env._owned_sandbox = "sandbox-1"
                pod.env._delete_owned_sandbox = lambda: time.sleep(deleting_s)
            asyncio.run(pod.env.stop())
        seen["stopped_at"] = time.monotonic()
    thread = threading.Thread(target=run)
    thread.start()
    return thread, seen


@pytest.mark.parametrize("mark", [True, False])
def test_a_task_cancelled_from_another_thread_ends_at_once_when_its_pod_goes(pod, mark):
    """Not a minute of retries against a deleted pod while the driver's grace runs out."""
    thread, seen = _cancel_task(pod, 0.5, mark=mark, pod_deleted=True)
    res, returned = pod.run_and_drain("sleep 300", 600)
    thread.join()
    if mark:  # the mark alone ends it, before stop() has finished
        assert isinstance(res, TaskCancelled)
        assert returned - seen["at"] < 0.5 and len(pod.sent) == seen["sent"]
    else:     # stop() clearing the sandbox id ends it
        assert res.return_code == 1
        assert returned - seen["stopped_at"] < 1.0 + 0.5
    assert pod.env._polled_leftovers == [], "a released pod's state is not kept"


def test_a_pool_pod_goes_back_only_once_its_command_and_state_are_gone(
        any_pool_pod, monkeypatch, tmp_path):
    """The claim is released after one request that kills the command and removes the
    state, earlier commands' leftovers included, and cancel_task waits for neither.
    The v0.5.0 runtime answers that kill when the window open in the pod ends; one
    that serves requests concurrently answers it at once."""
    pod = any_pool_pod
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    earlier = f"{pod.root}/.asp-polled-earlier0000"

    def an_earlier_commands_leftovers():
        open(f"{earlier}.o", "w").close()
        pod.env._polled_leftovers.append(earlier)
    thread, seen = _cancel_task(pod, 0.5, before=an_earlier_commands_leftovers)
    res, returned = pod.run_and_drain(f"echo $$ >{tmp_path}/cmd.pid; sleep 300", 600)
    thread.join()
    assert isinstance(res, TaskCancelled)
    assert seen["stopped_at"] - seen["at"] < 0.1, "cancel_task waited on the pod"
    assert pod.at_release == ([], False), "released with the command or its state still there"
    (kill,) = pod.sent[seen["sent"]:]
    assert "kill -9 -- -$p" in kill and f"{earlier}.*" in kill
    assert pod.after_release == []
    if pod.serial:
        assert 1.0 < returned - seen["at"] < 1.5 + 0.5, "the kill ran behind the window, and only that"
    else:
        assert returned - seen["at"] < 0.5, "the wait in flight was not ended"
    assert pod.env._polled_leftovers == [] and pod.env._polled_handoff is None
    assert pod.env._polled_live == {}


def test_a_cancel_between_two_requests_sends_no_further_wait(pool_pod, monkeypatch, tmp_path):
    """stop() landing while no request is in flight still stops the next one."""
    pod = pool_pod
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    pod.lose_next = True  # the driver sleeps 1 s before its next wait
    thread, seen = _cancel_task(pod, 0.5)
    with pytest.raises(TaskCancelled):
        pod.run(f"echo $$ >{tmp_path}/cmd.pid; sleep 300", timeout_sec=600)
    thread.join()
    (kill,) = pod.sent[seen["sent"]:]
    assert "kill -9 -- -$p" in kill and pod.at_release == ([], False)


def test_a_cancel_task_during_a_cancelled_callers_kill_releases_after_it(
        pool_pod, monkeypatch, tmp_path):
    """Harbor's verifier timeout queues the kill behind the window; the driver's cap
    then lands while it waits. The claim must not go back before that kill has run."""
    pod = pool_pod
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)

    async def verifier_timeout_then_cap():
        task = asyncio.ensure_future(pod.env.exec(
            f"echo $$ >{tmp_path}/cmd.pid; sleep 300", timeout_sec=600, polled=True))
        await asyncio.sleep(0.5)
        task.cancel()
        thread, seen = _cancel_task(pod, 0.3)
        with pytest.raises(asyncio.CancelledError):
            await task
        await pod.drain()
        return thread, seen
    thread, seen = asyncio.run(verifier_timeout_then_cap())
    thread.join()
    assert seen["stopped_at"] - seen["at"] < 0.1, "cancel_task waited on the pod"
    assert pod.at_release == ([], False), "released before the kill had run"
    assert pod.after_release == [] and pod.env._polled_handoff is None


def test_stop_ends_an_image_mode_wait_at_once(pod, monkeypatch):
    """The pod answers on while it is deleted; the wait in flight is not waited out."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    thread, seen = _cancel_task(pod, 0.5)
    res, returned = pod.run_and_drain("sleep 300", 600)
    thread.join()
    assert isinstance(res, TaskCancelled)
    assert returned - seen["at"] < 0.5 and len(pod.sent) == seen["sent"]
    assert pod.env._polled_leftovers == []


def test_a_cut_kill_the_pod_never_answers_gives_up_when_the_window_would_end(
        pool_pod, monkeypatch, tmp_path):
    """A pod or router that has stopped answering: the kill waits for what is left of
    the window open in the pod, not w + 30 s from the cancel, so the task still ends
    inside the driver's cancel grace, and the claim is released all the same."""
    pod = pool_pod
    pod.pad = 0.5
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 3)
    thread, seen = _cancel_task(pod, 1.0, before=lambda: setattr(pod, "wedged", True))
    res, returned = pod.run_and_drain(f"echo $$ >{tmp_path}/cmd.pid; sleep 300", 600)
    thread.join()
    assert isinstance(res, TaskCancelled)
    (kill,) = pod.sent[seen["sent"]:]
    assert "kill -9 -- -$p" in kill
    # The window had 2 s left; the client adds its pad.
    assert 2.0 < returned - seen["at"] < 2.0 + 0.5 + 0.5
    assert pod.at_release is not None and pod.after_release == []
    assert pod.env._polled_handoff is None and pod.env._polled_live == {}


def test_a_cut_is_taken_back_from_the_callers_task(pod, monkeypatch):
    """The cut cancels the caller's task; a cancel the caller already carries (caught,
    never taken back) must not make the exec read the cut as the caller's own."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)

    async def caller():
        task = asyncio.current_task()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(1)
        assert task.cancelling() == 1
        thread, seen = _cancel_task(pod, 0.5, mark=False)
        res = await pod.env.exec("sleep 300", timeout_sec=600, polled=True)
        returned = time.monotonic()
        await asyncio.sleep(0)  # not cancelled by the cut
        await pod.drain()
        thread.join()
        return res, returned - seen["at"], task.cancelling()
    res, took, cancelling = asyncio.run(caller())
    assert res.return_code == 1 and "cancelled" in res.stderr
    assert took < 0.5 and cancelling == 1


def test_a_cut_landing_with_the_callers_timeout_still_raises_its_timeout(pod, monkeypatch):
    """Harbor's verifier timeout and the cut in the same turn of the loop: the exec takes
    back only its own cancel, so asyncio's timeout still sees its own and reports it."""
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)

    async def caller():
        loop = asyncio.get_running_loop()
        exec_ = pod.env.exec("sleep 300", timeout_sec=600, polled=True)

        async def both_at_once():
            await asyncio.sleep(0.5)
            (live,) = pod.env._polled_live.values()
            live[2] = True                      # what stop() marks
            cm.reschedule(loop.time())          # the timeout fires in the next turn,
            loop.call_soon(sb._cut_window, live)  # and so does the cut
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(None) as cm:
                both = asyncio.ensure_future(both_at_once())
                await exec_
        await both
        await pod.drain()
        return asyncio.current_task().cancelling()
    assert asyncio.run(caller()) == 0


def test_a_verifier_cut_in_an_image_mode_pod_ends_without_its_download(
        pod, monkeypatch, tmp_path):
    """Harbor's Verifier, through the facade: after the cut it must not go on to
    download_dir, whose tar would go to a pod whose Sandbox stop() is still deleting
    and queue behind the window still open there."""
    pytest.importorskip("harbor")
    import harbor.verifier.verifier as harbor_verifier
    from harbor.models.task.task import Task

    task_dir = tmp_path / "task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "environment").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\n")
    (task_dir / "task.toml").write_text('version = "1.0"\n[verifier]\ntimeout_sec = 900.0\n')
    (task_dir / "instruction.md").write_text("x\n")
    (task_dir / "tests" / "test.sh").write_text("true\n")
    monkeypatch.setattr(harbor_verifier, "build_execution_command",
                        lambda *a, **kw: "sleep 300")
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 2)
    target = pod.env.harbor_verifier_target(
        task=Task(task_dir), trial_dir=tmp_path / "trial", session_id="s",
        timeout_sec=900.0, polled_exec=True)

    async def no_upload(*a, **kw):
        return None
    blocking = []  # fetch_dir's tar and rm take the blocking path

    async def once(*args):
        blocking.append(args[7])
        return types.SimpleNamespace(stdout="", stderr=_ROUTER_ERROR, return_code=1)

    async def session():
        return None
    monkeypatch.setattr(target.environment, "upload_dir", no_upload)
    monkeypatch.setattr(sb.exec_client, "exec_once", once)
    monkeypatch.setattr(pod.env, "_session", session)
    verifier = harbor_verifier.Verifier(
        task=Task(task_dir), trial_paths=target.trial_paths, environment=target.environment)
    thread, seen = _cancel_task(pod, 0.5, deleting_s=0.5)

    async def verify():
        res = None
        try:
            res = await verifier.verify()
        except BaseException as e:  # noqa: BLE001 - what the verifier ended in
            res = e
        returned = time.monotonic()
        await pod.drain()
        return res, returned
    res, returned = asyncio.run(verify())
    thread.join()
    assert pod.sent[seen["sent"]:] == [] and blocking == [], (
        "a request went to the pod being deleted")
    assert isinstance(res, TaskCancelled), res
    assert returned - seen["at"] < 0.3, "the verifier waited on the pod being deleted"


def test_a_cancel_mark_on_a_pool_pod_still_held_kills_the_command(pool_pod, monkeypatch, tmp_path):
    pod = pool_pod
    monkeypatch.setattr(sb, "_POLL_WAIT_S", 1)
    thread, _ = _cancel_task(pod, 0.3, stop=False)
    with pytest.raises(TaskCancelled):
        pod.run(f"echo $$ >{tmp_path}/cmd.pid; sleep 300", timeout_sec=600)
    thread.join()
    assert "kill -9 -- -$p" in pod.sent[-1]
    time.sleep(0.2)
    assert _gone(int((tmp_path / 'cmd.pid').read_text()))
    assert pod.states() == [] and pod.env._polled_leftovers == []


def test_the_state_is_removed_by_the_next_start(pod):
    pod.run("true")
    (first,) = pod.states()
    assert pod.env._polled_leftovers == [first]
    pod.run("true")
    assert len(pod.sent) == 2, "no rm request of its own"
    assert f"rm -f {first}.*" in pod.sent[1]
    assert first not in pod.states() and len(pod.states()) == 1


def test_the_verifier_download_takes_the_leftovers(pod):
    pod.run("true")
    (left,) = pod.states()
    sent = []

    async def exec_(command, **kw):
        sent.append(command)
        return sb.EnvironmentResult(stdout="", stderr="", return_code=0)
    pod.env.exec = exec_
    pod.env._sandbox = types.SimpleNamespace(files=types.SimpleNamespace(read=lambda n: b"tgz"))
    assert asyncio.run(pod.env.fetch_dir("/logs/verifier")) == b"tgz"
    assert len(sent) == 2 and sent[1].startswith("rm -f /app/asp_fetch_")
    assert sent[1].endswith(f" {left}.*") and pod.env._polled_leftovers == []


@pytest.mark.parametrize("provision, rm_requests", [("pool", 1), ("image", 0)])
def test_teardown_removes_leftovers_only_from_a_pool_pod(tmp_path, monkeypatch,
                                                         provision, rm_requests):
    pod = _Pod(tmp_path, monkeypatch, provision=provision)
    pod.run("true")
    sent = []

    async def exec_(command, **kw):
        sent.append(command)
        return sb.EnvironmentResult(stdout="", stderr="", return_code=0)
    pod.env.exec = exec_
    pod.env._sandbox = types.SimpleNamespace(terminate=lambda: None)
    pod.env._owned_sandbox = None
    asyncio.run(pod.env.stop())
    assert len([c for c in sent if c.startswith("rm -f")]) == rm_requests
    assert pod.env._polled_leftovers == []


@pytest.mark.parametrize("timeout_sec, threshold, polled", [
    (None, None, False),   # no timeout of its own: one request
    (20.0, None, False),   # at the default threshold
    (20.5, None, True),    # above it
    (25.0, None, True),    # a 25 s command waits in the pod, 5 s under the Go router
    (120.0, "170", False), # a toolkit whose router allows a longer wait
    (171.0, "170", True),
])
def test_only_a_command_with_a_timeout_above_the_threshold_waits_in_the_pod(
        monkeypatch, timeout_sec, threshold, polled):
    if threshold is None:
        monkeypatch.delenv("AGENTSYSPERF_EXEC_POLL_ABOVE_S", raising=False)
    else:
        monkeypatch.setenv("AGENTSYSPERF_EXEC_POLL_ABOVE_S", threshold)
    env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
        router_url="http://router.invalid:8080", provision="image", image="i"))
    env._sandbox_id = "pod-1"
    calls = []

    async def detached(shell_cmd, timeout_sec):
        calls.append(("detached", timeout_sec))
        return sb.EnvironmentResult(stdout="ok", stderr="", return_code=0)

    async def once(*args):
        calls.append(("blocking", args[8]))
        return types.SimpleNamespace(stdout="ok", stderr="", return_code=0)

    async def session():
        return None
    monkeypatch.setattr(env, "_exec_polled", detached)
    monkeypatch.setattr(sb.exec_client, "exec_once", once)
    monkeypatch.setattr(env, "_session", session)
    res = asyncio.run(env.exec("make test", timeout_sec=timeout_sec, polled=True))
    assert res.stdout == "ok"
    assert calls == [("detached" if polled else "blocking", timeout_sec or 120.0)]
    calls.clear()
    asyncio.run(env.exec("make test", timeout_sec=900.0))
    assert calls == [("blocking", 900.0)], "a caller that does not ask stays blocking"


def test_every_command_path_asks_for_the_in_pod_wait(monkeypatch):
    """The oracle, Harbor's setup and hand-rolled oracle go through SyncEnvironmentWrapper,
    which passes polled to a backend that takes it; the LiteLLM agent's is
    test_retrieve_phase_wiring's test_the_loop_asks_for_the_in_pod_wait."""
    from agentsysperf.benchmarks.environments.base import SyncEnvironmentWrapper
    from agentsysperf.benchmarks.harbor_adapter import HarborAdapter
    from agentsysperf.testing import oracle_invoker

    class Takes:
        def __init__(self):
            self.kwargs = []

        async def exec(self, command, timeout_sec=None, cwd=None, env=None, polled=False):
            self.kwargs.append(polled)
            return sb.EnvironmentResult(stdout="", stderr="", return_code=0)

    class DoesNot:
        def __init__(self):
            self.calls = 0

        async def exec(self, command, timeout_sec=None, cwd=None, env=None):
            self.calls += 1
            return sb.EnvironmentResult(stdout="", stderr="", return_code=0)

    takes, does_not = Takes(), DoesNot()
    oracle_invoker._exec(takes, "bash /solution/solve.sh", 900.0)
    HarborAdapter._exec_in_env(takes, "true", timeout_sec=30.0)
    SyncEnvironmentWrapper(takes).exec("true", timeout_sec=120.0)
    assert takes.kwargs == [True, True, False]
    oracle_invoker._exec(does_not, "true", 900.0)
    assert does_not.calls == 1, "a backend without the parameter is called as before"


@pytest.mark.parametrize("polled_exec, detached", [(False, False), (True, True)])
def test_the_facade_takes_the_detached_path_when_asked(tmp_path, monkeypatch,
                                                      polled_exec, detached):
    """The verifier and Terminus-2 ask (polled_exec=True); a facade not asked stays on
    single requests at any threshold."""
    pytest.importorskip("harbor")
    from harbor.models.task.task import Task

    monkeypatch.setenv("AGENTSYSPERF_EXEC_POLL_ABOVE_S", "0")
    task_dir = tmp_path / "task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "environment").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\n")
    (task_dir / "task.toml").write_text('version = "1.0"\n[verifier]\ntimeout_sec = 900.0\n')
    (task_dir / "instruction.md").write_text("x\n")
    (task_dir / "tests" / "test.sh").write_text("true\n")
    env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
        router_url="http://router.invalid:8080", provision="image", image="i"))
    env._sandbox_id = "pod-1"
    calls = []

    async def polled(shell_cmd, timeout_sec):
        calls.append("detached")
        return sb.EnvironmentResult(stdout="", stderr="", return_code=0)

    async def once(*args):
        calls.append("blocking")
        return types.SimpleNamespace(stdout="", stderr="", return_code=0)

    async def session():
        return None
    monkeypatch.setattr(env, "_exec_polled", polled)
    monkeypatch.setattr(env, "_session", session)
    monkeypatch.setattr(sb.exec_client, "exec_once", once)
    facade = env.harbor_verifier_target(
        task=Task(task_dir), trial_dir=tmp_path / "trial", session_id="s",
        timeout_sec=900.0, polled_exec=polled_exec).environment
    asyncio.run(facade.exec("tmux send-keys ls Enter"))
    assert calls == ["detached" if detached else "blocking"]
