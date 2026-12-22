#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The held runtime-ready probe, against the generated boot script.

The pod is image mode's own ``sh -c`` script (``_image_pod_template``), run here with
four substitutions: this interpreter for ``python3``, a stand-in ``pip`` that sleeps and
exits with a chosen status, a stand-in runtime ``main.py`` that runs commands the way
the real one does, and a temporary directory for the runtime mount. The driver side is
the real ``_await_runtime`` -> ``exec`` -> ``exec_client`` over httpx, straight to the
pod's port: no router, so these are the pod's behaviours, not router latency.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import threading
import time
import types

import pytest

from agentsysperf.benchmarks.environments import sandbox as sb

pytest.importorskip("uvicorn")
pytestmark = pytest.mark.skipif(not os.path.exists("/proc/uptime"), reason="needs /proc/uptime")


@pytest.fixture(autouse=True)
def _no_operator_switches(monkeypatch):
    """Each test sets the switches it needs; an operator's exported A/B arm (the poll,
    a hold cap) must not reach the others and turn their held probe into a poll."""
    for name in ("AGENTSYSPERF_RUNTIME_HELD_PROBE", "AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S",
                 "AGENTSYSPERF_RUNTIME_POLL_S"):
        monkeypatch.delenv(name, raising=False)


_MAIN = '''
import json, shlex, subprocess

async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            else:
                await send({"type": "lifespan.shutdown.complete"})
                return
    body, more = b"", True
    while more:
        message = await receive()
        body, more = body + message.get("body", b""), message.get("more_body", False)
    p = subprocess.run(shlex.split(json.loads(body)["command"]), capture_output=True, text=True)
    out = json.dumps({"stdout": p.stdout, "stderr": p.stderr, "exit_code": p.returncode})
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": out.encode()})
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(port: int, timeout: int) -> sb.SandboxPodEnvironment:
    env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
        router_url=f"http://127.0.0.1:{port}", provision="image", image="task:1",
        pod_port=port, runtime_ready_timeout=timeout))
    env._sandbox_id = "local"
    return env


class _Pod:
    """The boot script running locally; ``lines`` is its log, as ``kubectl logs``."""

    def __init__(self, tmp_path, monkeypatch, *, timeout: int, pip_s: float, pip_rc: int = 0,
                 main: str = _MAIN) -> None:
        mount = tmp_path / "mount"
        (mount / "app").mkdir(parents=True)
        (mount / "app" / "main.py").write_text(main)
        fake = tmp_path / "fakepip" / "pip"
        fake.mkdir(parents=True)
        (fake / "__init__.py").write_text("")
        # A negative pip_rc: pip killed by that signal (an OOM kill, say).
        end = (f"os.kill(os.getpid(), {-pip_rc})" if pip_rc < 0 else f"sys.exit({pip_rc})")
        (fake / "__main__.py").write_text(
            f"import os, sys, time\ntime.sleep({pip_s})\n{end}\n")
        monkeypatch.setenv("AGENTSYSPERF_RUNTIME_BOOT_TRACE", "1")
        monkeypatch.setattr(sb, "_RUNTIME_PROBE_HELD",
                            sb._RUNTIME_PROBE_HELD.replace(sb._RUNTIME_MOUNT, str(mount)))
        self.port = _free_port()
        self.env = _env(self.port, timeout)
        script = self.env._image_pod_template()["spec"]["containers"][0]["command"][-1]
        assert self.env._runtime_probe == "held", "the default"
        script = (script.replace(sb._RUNTIME_MOUNT, str(mount))
                  .replace("mkdir -p /app\n", "")
                  .replace("('0.0.0.0',", "('127.0.0.1',")
                  .replace("exec python3 -c", f"exec {sys.executable} -c"))
        self.proc = subprocess.Popen(
            ["sh", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "PYTHONPATH": str(tmp_path / "fakepip")})
        self.lines: list = []
        self._listening = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        assert self._listening.wait(10), f"the pod never bound its port: {self.lines}"

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line)
            if line.startswith("asp-boot listen"):
                self._listening.set()

    def stamp(self, tag: str) -> float:
        (value,) = [float(ln.split()[2]) for ln in self.lines if ln.startswith(f"asp-boot {tag} ")]
        return value

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()


#: A runtime that answers with TCP_NODELAY as set on the connection it is answering.
_NODELAY_MAIN = '''
import json, os, socket

def _nodelay(client):
    for fd in os.listdir("/proc/self/fd"):
        try:
            if not os.readlink(f"/proc/self/fd/{fd}").startswith("socket:"):
                continue
            with socket.socket(fileno=os.dup(int(fd))) as s:
                if s.type == socket.SOCK_STREAM and s.getpeername() == client:
                    return s.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        except OSError:
            continue

async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            else:
                await send({"type": "lifespan.shutdown.complete"})
                return
    more = True
    while more:
        more = (await receive()).get("more_body", False)
    out = json.dumps({"stdout": f"nodelay:{_nodelay(tuple(scope['client']))}", "stderr": "",
                      "exit_code": 0})
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": out.encode()})
'''


def test_the_held_pod_answers_with_nagle_off(tmp_path, monkeypatch):
    """uvicorn's own listener comes from asyncio, whose connections get TCP_NODELAY; a
    socket the boot made itself gets it only if it names IPPROTO_TCP. With protocol 0
    every response's body waited on the client's delayed ACK: ~40 ms per /execute."""
    pod = _Pod(tmp_path, monkeypatch, timeout=20, pip_s=0.1, main=_NODELAY_MAIN)
    try:
        asyncio.run(pod.env._await_runtime())
        res = asyncio.run(pod.env.exec("true"))
    finally:
        pod.close()
    assert res.return_code == 0, res
    assert res.stdout == "nodelay:1"


def _timed_execs(env: sb.SandboxPodEnvironment) -> list:
    """Wrap ``env.exec``; the list fills with (seconds, return code) per probe."""
    calls: list = []
    real = env.exec

    async def timed(*a, **kw):
        t0 = time.monotonic()
        res = await real(*a, **kw)
        calls.append((time.monotonic() - t0, res.return_code))
        return res
    env.exec = timed  # type: ignore[method-assign]
    return calls


def test_one_held_probe_is_answered_as_the_runtime_serves(tmp_path, monkeypatch):
    pod = _Pod(tmp_path, monkeypatch, timeout=20, pip_s=0.6)
    try:
        t0 = time.monotonic()
        asyncio.run(pod.env._await_runtime())
        took, answered = time.monotonic() - t0, time.time()
    finally:
        pod.close()
    assert pod.env._runtime_attempts == 1, "one probe per pod"
    assert took >= 0.5, "it waited out the install"
    assert 0 < answered - pod.stamp("serve") < 1.0, "answered once the runtime served"
    assert sb._UPTIME_TICK_US <= pod.env._runtime_resolution_us < 1_000_000
    assert "cpus_allowed" in pod.env._container_affinity, "the probe still reads affinity"


_CRASHING_MAIN = "raise ImportError('the runtime is broken')\n"


@pytest.mark.parametrize("pip_rc, main, exit_code", [
    (3, _MAIN, 3),            # the install fails: pip's status, as with the poll
    (-9, _MAIN, 137),         # pip is killed: 128 + the signal, as the poll's sh says
    (0, _CRASHING_MAIN, 1),   # the runtime dies after the port was bound
], ids=["install-fails", "install-killed", "runtime-crashes"])
def test_a_boot_that_dies_releases_the_held_probe_at_once(
        tmp_path, monkeypatch, pip_rc, main, exit_code):
    """The bound socket goes with the process, so the held probe fails then, not at
    the hold cap; the rest of the budget is the poll's schedule of refused probes."""
    pod = _Pod(tmp_path, monkeypatch, timeout=2, pip_s=0.4, pip_rc=pip_rc, main=main)
    calls = _timed_execs(pod.env)
    try:
        t0 = time.monotonic()
        with pytest.raises(sb._RuntimeNeverAnswered):
            asyncio.run(pod.env._await_runtime())
        took = time.monotonic() - t0
        assert pod.proc.wait(5) == exit_code
    finally:
        pod.close()
    first_s, first_rc = calls[0]
    assert first_rc != 0 and 0.3 < first_s < 1.5, calls
    assert len(calls) >= 2 and all(rc != 0 for _, rc in calls)
    assert took < 2.2, "at the budget: no sleep runs past it"


def test_a_hold_never_runs_past_the_deadline(monkeypatch):
    """A boot that never serves (pip hung, port bound): holds are cut at the cap and at
    the deadline, and none is followed by a sleep past it."""
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S", "1")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        env = _env(listener.getsockname()[1], timeout=2)
        t0 = time.monotonic()
        with pytest.raises(sb._RuntimeNeverAnswered, match="held probe was not answered"):
            asyncio.run(env._await_runtime())
        took = time.monotonic() - t0
    assert env._runtime_attempts == 2, "two 1 s holds, back to back"
    assert 1.9 < took < 2.3


def test_a_cut_hold_is_sent_again_at_once(monkeypatch):
    """A hold cut unanswered (here at the cap; a router or proxy timeout is the same
    failure) has already waited out the poll's sleep, so the next probe follows at
    once, while the install runs. No probe starts sooner than the poll's schedule,
    counted from each probe's start, would send it: never more requests than a poll."""
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S", "1")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        env = _env(listener.getsockname()[1], timeout=4)
        spans: list = []
        real = env._held_probe

        async def timed(hold_s):
            t0 = time.monotonic()
            res = await real(hold_s)
            spans.append((t0, time.monotonic()))
            return res
        env._held_probe = timed  # type: ignore[method-assign]
        with pytest.raises(sb._RuntimeNeverAnswered):
            asyncio.run(env._await_runtime())
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    # The schedule's intervals are 0.5, 0.75, 1.125 s: the first two are under the
    # 1 s hold, the third leaves 0.125 s; the last hold ends at the 4 s deadline.
    assert len(spans) == 4, spans
    assert gaps[0] < 0.05 and gaps[1] < 0.05, gaps
    assert 0.1 < gaps[2] < 0.2, gaps
    starts = [a for a, _ in spans]
    for i, interval in enumerate((0.5, 0.75, 1.125)):
        assert starts[i + 1] - starts[i] >= interval - 0.01


def test_stop_ends_a_held_probe(monkeypatch):
    """A cancelled task is torn down from another thread while start() waits: the held
    probe ends then, and start() finds no pod, as it would after a poll."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        env = _env(listener.getsockname()[1], timeout=60)
        outcome: dict = {}

        def wait() -> None:
            try:
                asyncio.run(env._await_runtime())
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                outcome["exc"], outcome["at"] = exc, time.monotonic()

        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        deadline = time.monotonic() + 5
        while env._held_wait is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert env._held_wait is not None, "the probe is held"
        stopped = time.monotonic()
        asyncio.run(env.stop())
        waiter.join(10)
    assert isinstance(outcome.get("exc"), RuntimeError)
    assert not isinstance(outcome["exc"], sb._RuntimeNeverAnswered)
    assert "not started" in str(outcome["exc"])
    assert outcome["at"] - stopped < 1.0, "the poll's 0.5 s backoff, not the hold"
    assert env._runtime_attempts == 2, "the held probe, then the exec that found no pod"


def test_cancelling_start_is_not_mistaken_for_a_stop():
    """Only stop() turns a cancelled hold into a failed probe; a cancel of start()
    itself (run-streams' drain, an interrupt) still propagates, at once."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        env = _env(listener.getsockname()[1], timeout=60)

        async def cancel_while_held() -> float:
            task = asyncio.ensure_future(env._await_runtime())
            deadline = time.monotonic() + 5
            while env._held_wait is None and not task.done() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert env._held_wait is not None, "the probe is held"
            t0 = time.monotonic()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return time.monotonic() - t0

        assert asyncio.run(cancel_while_held()) < 0.5
    assert env._held_wait is None


def test_the_lag_is_read_from_the_probe_or_not_at_all():
    assert sb._held_lag_us("asp-serve-uptime:100.00\nasp-probe-uptime:100.05\n") == 50_000
    assert sb._held_lag_us("asp-serve-uptime:100.00\nasp-probe-uptime:100.00\n") == \
        sb._UPTIME_TICK_US, "under one tick is one tick, never a 0 that reads as unset"
    assert sb._held_lag_us("asp-serve-uptime:\nasp-probe-uptime:100.00\n") is None
    assert sb._held_lag_us("Cpus_allowed_list:\t0-3\n") is None


@pytest.mark.parametrize("value, mode", [
    (None, "held"), ("", "held"), ("1", "held"), ("0", "poll"), ("false", "poll"),
    ("no", "poll"), ("OFF", "poll")])
def test_held_is_the_default_and_the_switch_restores_the_poll(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", raising=False)
    else:
        monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", value)
    assert sb._runtime_probe_mode() == mode


def test_the_poll_arm_builds_the_pod_without_the_hold(monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", "0")
    env = _env(8888, timeout=30)
    script = env._image_pod_template()["spec"]["containers"][0]["command"][-1]
    assert env._runtime_probe == "poll"
    assert "socket" not in script and "uvicorn.run(main.app, host='0.0.0.0'" in script


class _PodStatus:
    """The pod API for one task pod, as the kubelet reports it, counting reads.

    For a local boot: Running while its process runs, then Failed with the container
    terminated, its exit code and the end of its log (FallbackToLogsOnError's message).
    Without one: the given exit code from the first read, or Running for None.
    """

    def __init__(self, pod=None, *, exit_code=None, log="", read_s=0.0):
        self.pod, self.exit_code, self.log, self.read_s = pod, exit_code, log, read_s
        self.reads: list = []
        self.timeouts: list = []

    def read_namespaced_pod(self, name, namespace, _request_timeout=None):
        self.reads.append(time.monotonic())
        self.timeouts.append(_request_timeout)
        time.sleep(self.read_s)  # a stalled API: the request timeout is not honoured
        rc = self.pod.proc.poll() if self.pod is not None else self.exit_code
        log = "".join(self.pod.lines) if self.pod is not None else self.log
        state = types.SimpleNamespace(terminated=None if rc is None else types.SimpleNamespace(
            exit_code=rc, reason="Error" if rc else "Completed", message=log[-2048:]))
        phase = "Running" if rc is None else ("Failed" if rc else "Succeeded")
        return types.SimpleNamespace(status=types.SimpleNamespace(
            phase=phase, reason=None, message=None,
            container_statuses=[types.SimpleNamespace(state=state)]))


@pytest.mark.parametrize("pip_rc, main, exit_code", [
    (3, _MAIN, 3),
    (0, _CRASHING_MAIN, 1),
], ids=["install-fails", "runtime-crashes"])
def test_a_container_that_exits_ends_the_wait_when_the_pod_says_so(
        tmp_path, monkeypatch, pip_rc, main, exit_code):
    """The probes see a refusing port, as during the install; the pod says the container
    is gone, so the wait ends then, with its exit code and log, not at the budget."""
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 0.5)
    pod = _Pod(tmp_path, monkeypatch, timeout=60, pip_s=0.4, pip_rc=pip_rc, main=main)
    api = _PodStatus(pod)
    monkeypatch.setattr(sb, "_core_v1", lambda: api)
    try:
        t0 = time.monotonic()
        with pytest.raises(sb.SandboxRuntimeExited, match=f"exited with code {exit_code}") as err:
            asyncio.run(pod.env._await_runtime())
        took = time.monotonic() - t0
    finally:
        pod.close()
    assert took < 3, "not the 60 s budget"
    assert "asp-boot listen" in str(err.value), "the end of the container's log"
    if main is _CRASHING_MAIN:
        assert "the runtime is broken" in str(err.value)
    assert all(r - t0 >= 0.5 for r in api.reads), "no read before _RUNTIME_LOOK_S"


def test_a_held_boot_that_answers_reads_no_pod(tmp_path, monkeypatch):
    """The pod is read only after a failed probe: a held boot has none, so even with no
    delay before the first read, the success path makes no request of its own."""
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 0.0)
    pod = _Pod(tmp_path, monkeypatch, timeout=20, pip_s=0.6)
    api = _PodStatus(pod)
    monkeypatch.setattr(sb, "_core_v1", lambda: api)
    try:
        asyncio.run(pod.env._await_runtime())
    finally:
        pod.close()
    assert pod.env._runtime_attempts == 1 and api.reads == []


def _poll_env(monkeypatch, timeout: int, api: _PodStatus) -> tuple:
    """A poll-mode wait whose probes all fail; the list fills with each probe's start."""
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", "0")
    monkeypatch.setattr(sb, "_core_v1", lambda: api)
    env = _env(_free_port(), timeout)
    starts: list = []

    async def refused(*a, **kw):
        starts.append(time.monotonic())
        return sb.EnvironmentResult(stderr="Sandbox router error: 502", return_code=1)
    env.exec = refused  # type: ignore[method-assign]
    return env, starts


def test_the_poll_ends_at_the_first_read_after_the_container_exits(monkeypatch):
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 0.3)
    api = _PodStatus(exit_code=127, log="sh: 3: exec: python3: not found\n")
    env, starts = _poll_env(monkeypatch, 60, api)
    t0 = time.monotonic()
    with pytest.raises(sb.SandboxRuntimeExited, match="exited with code 127 .*python3: not found"):
        asyncio.run(env._await_runtime())
    assert time.monotonic() - t0 < 1.0, "the probe at 0.5 s, then one read"
    assert len(starts) == 2 and len(api.reads) == 1


def test_a_slow_install_keeps_the_polls_schedule_and_its_deadline(monkeypatch):
    """A pod still running is read at most once per _RUNTIME_LOOK_S, its read does not
    move the next probe, and the wait still ends at its budget as a deadline."""
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 1.0)
    api = _PodStatus(read_s=0.2)
    env, starts = _poll_env(monkeypatch, 4, api)
    with pytest.raises(sb._RuntimeNeverAnswered):
        asyncio.run(env._await_runtime())
    offsets = [s - starts[0] for s in starts]
    assert len(offsets) == 4, offsets
    for got, want in zip(offsets, (0.0, 0.5, 1.25, 2.375)):
        assert want <= got < want + 0.05, offsets
    assert len(api.reads) == 2, "after the 1.25 s and 2.375 s probes"
    assert api.reads[1] - api.reads[0] >= 1.0


def test_the_pod_names_a_container_that_has_exited(monkeypatch):
    env = _env(8888, timeout=30)

    def read(api):
        monkeypatch.setattr(sb, "_core_v1", lambda: api)
        return env._pod_rejection("local")
    assert read(_PodStatus()) is None, "still running"
    assert read(_PodStatus(exit_code=0)) == \
        "Succeeded: the container exited with code 0 (Completed)"
    got = read(_PodStatus(exit_code=1, log="x" * 5000 + "ERROR: No matching distribution"))
    assert got.startswith("Failed: the container exited with code 1 (Error): x")
    assert got.endswith("ERROR: No matching distribution") and len(got) < 700, "the log's end"


async def _raised_at(env: sb.SandboxPodEnvironment) -> tuple:
    """When ``_await_runtime`` raised, and what: inside the loop, so a read thread still
    running (which ``asyncio.run`` then waits for) is not counted."""
    t0 = time.monotonic()
    try:
        await env._await_runtime()
    except Exception as exc:  # noqa: BLE001 - the test reads it
        return time.monotonic() - t0, exc
    return time.monotonic() - t0, None


@pytest.mark.parametrize("arm", ["poll", "held"])
def test_a_stalled_pod_read_moves_no_probe_and_not_the_deadline(monkeypatch, arm):
    """The API server does not answer in time (load, a dead keep-alive connection, the
    client retrying): the probes keep their schedule, the wait still ends at its budget,
    and no second read starts while the first is out."""
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 1.0)
    api = _PodStatus(read_s=3.0)
    if arm == "poll":
        env, starts = _poll_env(monkeypatch, 4, api)
    else:
        monkeypatch.setattr(sb, "_core_v1", lambda: api)
        env, starts = _env(_free_port(), 4), []  # nothing listens: every probe refused
        real = env._held_probe

        async def held(hold_s):
            starts.append(time.monotonic())
            return await real(hold_s)
        env._held_probe = held  # type: ignore[method-assign]
    took, exc = asyncio.run(_raised_at(env))
    assert isinstance(exc, sb._RuntimeNeverAnswered), exc
    offsets = [s - starts[0] for s in starts]
    for got, want in zip(offsets, (0.0, 0.5, 1.25, 2.375)):
        assert want <= got < want + 0.1, offsets
    assert len(offsets) == 4, offsets
    # The poll's last sleep ends at its 4.06 s probe time; a held wait at the deadline.
    assert took < (4.2 if arm == "poll" else 4.05), took
    assert len(api.reads) == 1, "the read after the 1.25 s probe is still out at 2.375 s"
    assert api.timeouts == [1.0], "the read carries its own request timeout"


def test_a_read_that_answers_late_still_ends_the_wait(monkeypatch):
    """A read still out when the next probe is due is not lost: its answer is waited for
    in the sleeps that follow, and ends the wait when it comes."""
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 0.3)
    api = _PodStatus(exit_code=1, log="ERROR: No matching distribution", read_s=1.5)
    env, starts = _poll_env(monkeypatch, 60, api)
    took, exc = asyncio.run(_raised_at(env))
    assert isinstance(exc, sb.SandboxRuntimeExited), exc
    assert "No matching distribution" in str(exc)
    # Read at the 0.5 s probe, answered at 2.0 s, in the sleep after the 1.25 s probe.
    assert 1.9 < took < 2.2, took
    assert len(starts) == 3 and len(api.reads) == 1


def test_a_cut_hold_is_sent_again_while_its_read_runs(monkeypatch):
    """A hold cut unanswered is sent again at once; the pod read after it runs during the
    next hold instead of between the two."""
    monkeypatch.setattr(sb, "_RUNTIME_LOOK_S", 0.0)
    monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S", "0.8")
    api = _PodStatus(read_s=0.3)
    monkeypatch.setattr(sb, "_core_v1", lambda: api)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        env = _env(listener.getsockname()[1], timeout=2)
        spans: list = []
        real = env._held_probe

        async def timed(hold_s):
            t0 = time.monotonic()
            res = await real(hold_s)
            spans.append((t0, time.monotonic()))
            return res
        env._held_probe = timed  # type: ignore[method-assign]
        with pytest.raises(sb._RuntimeNeverAnswered):
            asyncio.run(env._await_runtime())
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    assert len(spans) == 3, "0.8 s holds, back to back, to the 2 s deadline"
    assert all(g < 0.05 for g in gaps), gaps
    # One after each of the first two cuts; none once the budget is spent.
    assert len(api.reads) == 2, (api.reads, spans)
    assert all(0 <= r - a[1] < 0.05 for r, a in zip(api.reads, spans)), (api.reads, spans)


@pytest.mark.parametrize("value, want", [
    (None, 25.0), ("170", 170.0), ("2.5", 2.5), ("0", 25.0), ("-1", 25.0), ("x", 25.0)])
def test_a_hold_is_cut_before_the_go_routers_header_timeout(monkeypatch, value, want):
    """The Go router (agent-sandbox v1.x) ends any request not answered in 30 s; the
    driver cuts its own holds first unless the operator says every hop allows more."""
    if value is not None:
        monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE_MAX_S", value)
    assert sb._held_probe_max_s() == want


@pytest.mark.parametrize("arm", ["held", "poll"])
def test_the_readiness_probe_is_one_blocking_request(monkeypatch, arm):
    """A polled exec starts its command through the runtime this waits for, so the
    probe must never take that path, however long it holds."""
    if arm == "poll":
        monkeypatch.setenv("AGENTSYSPERF_RUNTIME_HELD_PROBE", "0")
    env = _env(8888, timeout=30)
    env._runtime_probe = sb._runtime_probe_mode()
    calls: list = []

    async def answered(command, **kw):
        calls.append(kw)
        return sb.EnvironmentResult(stdout="", return_code=0)
    env.exec = answered  # type: ignore[method-assign]
    asyncio.run(env._await_runtime())
    assert len(calls) == 1 and calls[0]["polled"] is False, calls
