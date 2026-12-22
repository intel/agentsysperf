#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The `docker` -> nerdctl shim's argv rewriting.

Lives under the package rather than next to the script because ``scripts/`` is
outside ``testpaths``, and this shim is load-bearing for the whole single-node
half of the dual-backend contract: harbor's Docker environment shells out to
``docker compose`` for every exec, so an argv mistake here takes out the backend.

It has already taken it out once. ``nerdctl compose exec`` allocates a pseudo-TTY
by default and harbor passes ``--no-TTY`` only for sidecars, so with stdout
captured nerdctl panicked (``provided file is not a console``), exited 2, and put
the Go traceback on **stdout** — so callers saw it as command output. Every exec on
the Docker path failed: the cgroup and net probes recorded "unreadable for every
span" and the agent's own tool calls got a traceback instead of a shell, while the
run reported exit 0 and a reward of 0.0. Nothing raised, so only the measurements
showed it.

The fake ``sudo`` below is how the shim is observable: it ``exec``s
``sudo -E /usr/local/bin/nerdctl``, and ``sudo`` resolves through ``PATH``.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SHIM = Path(__file__).resolve().parents[4] / "scripts" / "nerdctl_shim" / "docker"


@pytest.fixture
def run_shim(tmp_path):
    """Call the shim and return the argv it would have handed to nerdctl."""
    fake_sudo = tmp_path / "sudo"
    fake_sudo.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake_sudo.chmod(0o755)

    def _run(*argv: str, stdin_devnull: bool = False) -> list[str]:
        env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
        # A pipe by default: the shim rewrites `compose exec` only when fd 0 is
        # /dev/null (harbor's "no input"), and these tests exercise the compose path.
        stdin = {"stdin": subprocess.DEVNULL} if stdin_devnull else {"input": ""}
        proc = subprocess.run([str(SHIM), *argv], capture_output=True, text=True,
                              env=env, timeout=30, **stdin)
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.split("\n")[:-1]

    return _run


def test_compose_exec_gets_no_tty(run_shim):
    """The fix: without it nerdctl panics on a captured stdout."""
    argv = run_shim("compose", "-p", "proj", "exec", "main", "bash", "-c", "echo hi")
    assert "-T" in argv


def test_the_flag_lands_before_the_service_not_in_the_command(run_shim):
    """Compose flags must precede SERVICE. Appended after it, `-T` would be passed
    to the task's own shell — which is a different bug with the same flag."""
    argv = run_shim("compose", "exec", "main", "bash", "-c", "echo hi")
    assert argv.index("-T") < argv.index("main")
    assert argv[-3:] == ["bash", "-c", "echo hi"]


def test_flags_harbor_already_passes_are_preserved(run_shim):
    """`-w` and `-e` carry the workdir and out-of-band env; dropping either would
    silently change what the command sees."""
    argv = run_shim("compose", "exec", "-w", "/app", "-e", "K=V", "main", "true")
    assert argv[argv.index("-w") + 1] == "/app"
    assert argv[argv.index("-e") + 1] == "K=V"
    assert "-T" in argv


def test_no_tty_is_not_added_twice(run_shim):
    """Harbor passes --no-TTY itself for sidecar services."""
    argv = run_shim("compose", "exec", "--no-TTY", "sidecar", "true")
    assert argv.count("-T") == 0
    assert argv.count("--no-TTY") == 1


def test_a_plain_exec_is_left_alone(run_shim):
    """`nerdctl exec` is a different command with different flags; only the compose
    form defaults to a TTY in the way that panics."""
    argv = run_shim("exec", "some-container", "true")
    assert "-T" not in argv


def test_compose_up_is_not_given_the_exec_flag(run_shim):
    argv = run_shim("compose", "up", "--detach")
    assert "-T" not in argv


def test_wait_is_still_dropped(run_shim):
    """nerdctl 1.7.7 `compose up` does not implement --wait."""
    argv = run_shim("compose", "up", "--detach", "--wait")
    assert "--wait" not in argv
    assert "--detach" in argv


def test_exec_without_input_bypasses_compose_and_its_stdin(run_shim):
    """nerdctl never forwards EOF on `compose exec`'s always-attached stdin, so a
    command that reads stdin hangs to the 120 s command timeout. With no input
    (stdin=/dev/null) the shim uses plain `nerdctl exec`, which attaches none."""
    argv = run_shim("compose", "--project-name", "proj", "-f", "a.yaml", "exec",
                    "-T", "-w", "/app", "-e", "K=V", "main", "bash", "-c", "sed -n 1p",
                    stdin_devnull=True)
    assert "compose" not in argv and "-T" not in argv and "-i" not in argv
    assert argv[argv.index("exec") + 1:] == ["-w", "/app", "-e", "K=V", "proj-main-1",
                                             "bash", "-c", "sed -n 1p"]


def test_exec_with_input_keeps_compose(run_shim):
    """Uploads pipe a tar on stdin; they must stay on `compose exec`."""
    argv = run_shim("compose", "-p", "proj", "exec", "main", "tar", "x")
    assert "compose" in argv and "-T" in argv


def test_the_namespace_and_env_preservation_are_unconditional(run_shim):
    """`--namespace agentsysperf` keeps this out of `k8s.io`, and `-E` is what lets
    harbor's PREBUILT_IMAGE_NAME survive sudo — without it compose interpolates
    `image: ${PREBUILT_IMAGE_NAME}` to empty and every up/down fails."""
    argv = run_shim("ps")
    assert argv[0] == "-E"
    assert argv[argv.index("--namespace") + 1] == "agentsysperf"
