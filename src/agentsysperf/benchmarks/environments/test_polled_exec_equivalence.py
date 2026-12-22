#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The polled path returns what the blocking path returns, command for command.

Agent commands take the in-pod wait when their timeout is above
``AGENTSYSPERF_EXEC_POLL_ABOVE_S``, so the agent must not see a difference: the same
stdout, stderr, exit status, timeout status, cwd and env. Each case runs the same
command both ways through the real ``SandboxPodEnvironment.exec`` and
``exec_client`` (httpx, over loopback) against a runtime whose ``/execute`` is the
upstream v0.5.0 handler: ``shlex.split`` of the command, ``subprocess.run`` with
``capture_output=True, text=True``, and ``Failed to execute command: <error>`` with
rc 1 when that raises, as it does for output that is not UTF-8. It serves one request
at a time, as the upstream one does. Only the pid in a shell's notice of a command
killed by a signal is replaced before the comparison; it differs from run to run.
"""

from __future__ import annotations

import asyncio
import os
import re
import socket
import subprocess
import sys
import time

import pytest

from agentsysperf.benchmarks.environments import exec_client
from agentsysperf.benchmarks.environments import sandbox as sb

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytestmark = pytest.mark.skipif(not os.path.exists("/proc/uptime"), reason="needs /proc/uptime")

#: The upstream runtime's /execute (python-runtime-sandbox main.py), its cwd aside.
_MAIN = '''
import os
import shlex
import subprocess

from fastapi import FastAPI
from pydantic import BaseModel


class ExecuteRequest(BaseModel):
    command: str


class ExecuteResponse(BaseModel):
    stdout: str
    stderr: str
    exit_code: int


app = FastAPI()


@app.post("/execute", response_model=ExecuteResponse)
async def execute_command(request: ExecuteRequest):
    try:
        args = shlex.split(request.command)
        process = subprocess.run(args, capture_output=True, text=True,
                                 cwd=os.environ["ASP_TEST_APP_DIR"])
        return ExecuteResponse(stdout=process.stdout, stderr=process.stderr,
                               exit_code=process.returncode)
    except Exception as e:
        return ExecuteResponse(stdout="", stderr=f"Failed to execute command: {str(e)}",
                               exit_code=1)
'''


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    """The runtime on a loopback port: (port, its /tmp, its cwd)."""
    root = tmp_path_factory.mktemp("runtime")
    (root / "main.py").write_text(_MAIN)
    app_dir, pod_tmp = root / "app", root / "tmp"
    app_dir.mkdir()
    pod_tmp.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, uvicorn; sys.path.insert(0, sys.argv[1]); import main; "
         "uvicorn.run(main.app, host='127.0.0.1', port=int(sys.argv[2]), log_level='warning')",
         str(root), str(port)],
        env={**os.environ, "ASP_TEST_APP_DIR": str(app_dir), "TMPDIR": str(pod_tmp)},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            assert proc.poll() is None and time.monotonic() < deadline, "the runtime never served"
            time.sleep(0.05)
    yield port, pod_tmp, app_dir
    proc.kill()
    proc.wait()


def _env(port: int, workdir=None) -> sb.SandboxPodEnvironment:
    env = sb.SandboxPodEnvironment(sb.SandboxEnvironmentConfig(
        router_url=f"http://127.0.0.1:{port}", provision="image", image="task:1",
        pod_port=port))
    env._sandbox_id = "local"
    env._workdir = workdir
    return env


#: bash right-aligns the pid in five columns, so a short one comes with spaces before it.
_PID = re.compile(r"^(bash: line \d+: ) *\d+ ", re.M)


def _seen(res):
    return res.stdout, _PID.sub(r"\1PID ", res.stderr), res.return_code


def _both(runtime, monkeypatch, commands, *, timeout_sec=120.0, workdir=None, **kw):
    """Run *commands* in order on the blocking path, then on the polled one: what each
    returned, and how many requests the polled path sent."""
    port, pod_tmp, _ = runtime
    monkeypatch.setattr(sb, "_POLLED_ROOT", str(pod_tmp))
    sent = []
    real = exec_client.exec_once

    async def counted(*args):
        sent.append(args[7])
        return await real(*args)
    monkeypatch.setattr(sb.exec_client, "exec_once", counted)

    async def run():
        out = {}
        for polled in (False, True):
            env = _env(port, workdir)
            sent.clear()
            out[polled] = [_seen(await env.exec(c, timeout_sec=timeout_sec, polled=polled, **kw))
                           for c in commands]
            out[polled, "requests"] = len(sent)
            out[polled, "sizes"] = [len(text.encode()) for text in sent]
            for client in env._clients.values():
                await exec_client.close_session(client)
        return out
    return asyncio.run(run())


_CASES = {
    "exit status": "echo hi; echo oops >&2; exit 7",
    "nothing at all": "true",
    "no trailing newline": "printf 'no newline'; printf 'err' >&2",
    "quoting": "printf '%s\\n' \"it's\" 'a \"b\"' '$HOME'",
    "large stdout": "head -c 3000000 /dev/zero | tr '\\0' a; echo",
    "large stderr": "head -c 1000000 /dev/zero | tr '\\0' b >&2; echo out",
    "streams interleaved": "for i in 1 2 3; do echo out$i; echo err$i >&2; done",
    "nul and control bytes": "printf 'a\\0b\\001c\\033[0m\\n'",
    "carriage returns": "printf 'x\\r\\ny\\rz\\r'; printf 'p\\r' >&2",
    "not utf-8 on stdout": "echo start; printf 'a\\377b\\376'",
    "not utf-8 on stderr": "echo fine; printf 'e\\377' >&2",
    "utf-8 cut short on stdout": "printf 'caf\\303'",
    "valid utf-8": "printf 'caf\\303\\251 \\342\\202\\254\\n'",
    "reads stdin": "cat; echo rc=$?; read x; echo read=$? x=$x",
    "killed": "echo a; echo b >&2; kill -9 $$",
    "segfault": "kill -SEGV $$",
    "terminated": "echo a; kill -TERM $$",
    "interrupted": "kill -INT $$",
    "hung up": "kill -HUP $$",
    "broken pipe": "kill -PIPE $$",
    "an interrupt it traps": "trap 'echo trapped; exit 3' INT; kill -INT $$; sleep 1; echo not",
    "shell flags and traps": "echo $-; trap -p; echo $0",
    "a background child": "sleep 1 & echo started",
    "not found": "no-such-command-anywhere; echo rc=$?",
}


@pytest.mark.parametrize("command", list(_CASES.values()), ids=list(_CASES))
def test_the_same_command_gives_the_same_result(runtime, monkeypatch, command):
    out = _both(runtime, monkeypatch, [command])
    assert out[True] == out[False]
    assert out[True, "requests"] == 1, "a short command costs one request"


#: Linux's limit on one argument (MAX_ARG_STRLEN), its NUL included: the runtime passes a
#: request's text to bash as one.
_ARG_MAX = 32 * 4096


def _heredoc(size: int) -> str:
    head, tail = "cat <<'EOF'\n", "\nEOF\necho end"
    return head + "a" * (size - len(head) - len(tail)) + tail


@pytest.mark.parametrize("size, blocking_rc", [(130_000, 0), (140_000, 1)],
                         ids=["fits the blocking text only", "fits neither"])
def test_a_command_near_the_argument_limit_gives_the_same_result(runtime, monkeypatch,
                                                                  size, blocking_rc):
    """A polled start is about 900 bytes longer than the blocking text, so a command
    can fit one and not the other. The runtime cannot run that start at all (E2BIG), so
    nothing ran and the blocking path answers: at once, in one more request."""
    out = _both(runtime, monkeypatch, [_heredoc(size)])
    assert out[True] == out[False] and out[False][0][2] == blocking_rc
    assert out[True, "requests"] == 2
    start, blocking = out[True, "sizes"]
    assert start + 1 > _ARG_MAX and (blocking + 1 <= _ARG_MAX) == (blocking_rc == 0)


def test_a_router_that_is_gone_gives_the_same_error_in_seconds(monkeypatch):
    """Nothing listens: the blocking path fails at once, the polled one after its start
    budget (shortened here), with the same answer."""
    monkeypatch.setattr(sb, "_POLL_START_FAIL_S", 1.0)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def run():
        out = {}
        for polled in (False, True):
            env = _env(port)
            t0 = time.monotonic()
            out[polled] = _seen(await env.exec("echo hi", timeout_sec=120.0, polled=polled))
            out[polled, "s"] = time.monotonic() - t0
            for client in env._clients.values():
                await exec_client.close_session(client)
        return out
    out = asyncio.run(run())
    assert out[True] == out[False] and out[True][2] == 1
    assert out[True, "s"] < 1.0 + 1 + 1


def test_a_timeout_is_124_with_the_partial_output_on_both(runtime, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_EXEC_POLL_ABOVE_S", "0")
    out = _both(runtime, monkeypatch, ["echo partial; echo e >&2; sleep 30"], timeout_sec=1)
    assert out[True] == out[False] == [("partial\n", "e\n", 124)]


def test_cwd_and_env_are_the_same_and_do_not_persist(runtime, monkeypatch, tmp_path):
    work = tmp_path / "work dir"
    work.mkdir()
    out = _both(runtime, monkeypatch, [
        "pwd; echo \"$A|$B\"; cd /; export Z=1",
        "pwd; echo z=$Z",
    ], workdir=f"'{work}'", env={"A": "1 2", "B": "it's"})
    assert out[True] == out[False]
    assert out[True][0][0] == f"{work}\n1 2|it's\n" and out[True][1][0] == f"{work}\nz=\n"


def test_the_runtimes_own_cwd_is_the_same(runtime, monkeypatch):
    out = _both(runtime, monkeypatch, ["pwd"])
    assert out[True] == out[False] == [(f"{runtime[2]}\n", "", 0)]
