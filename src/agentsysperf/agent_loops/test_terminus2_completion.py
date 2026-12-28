#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Completion-gated Terminus-2: block on executed shell commands, not on
keystrokes into an interactive program. No Docker: a fake tmux session."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor.agents.terminus_2.terminus_2")

from harbor.agents.terminus_2.terminus_2 import Command  # noqa: E402

from agentsysperf.agent_loops.terminus2_completion import Terminus2Completion  # noqa: E402


class _Env:
    def __init__(self, fg):
        self.fg = fg

    async def exec(self, command, user=None):
        return SimpleNamespace(return_code=0, stdout=self.fg + "\n")


class _Session:
    _session_name = "main"
    _user = None

    def __init__(self, fg="bash"):
        self.environment = _Env(fg)
        self.sent = []

    def _is_executing_command(self, key):
        return key.endswith("\n") or key == "Enter"

    async def send_keys(self, keys, block=False, min_timeout_sec=0.0, max_timeout_sec=180.0):
        self.sent.append((keys, block, min_timeout_sec, max_timeout_sec))

    async def get_incremental_output(self):
        return "out"


def _agent():
    a = Terminus2Completion.__new__(Terminus2Completion)  # no LLM / env setup
    a._timeout_template = "timeout {timeout_sec} {command} {terminal_state}"
    a._limit_output_length = lambda s, max_bytes=10000: s
    return a


def _run(session, *cmds):
    return asyncio.run(_agent()._execute_commands(list(cmds), session))


def test_shell_command_blocks_until_done():
    s = _Session("bash")
    timed_out, out = _run(s, Command("make\n", 15.0))
    assert not timed_out and out == "out"
    keys, block, _min, max_t = s.sent[0]
    assert block is True and max_t >= 15.0


def test_control_keys_keep_model_duration():
    s = _Session("bash")
    _run(s, Command("C-c", 1.0))
    assert s.sent[0][1] is False and s.sent[0][2] == 1.0


def test_interactive_program_is_not_blocked():
    s = _Session("python3")
    _run(s, Command("print(1)\n", 0.5))
    assert s.sent[0][1] is False, "blocking would type the tmux hook into the REPL"


def test_blocking_timeout_returns_timeout_observation():
    s = _Session("bash")

    async def boom(*a, **k):
        raise TimeoutError()

    s.send_keys = boom
    timed_out, out = _run(s, Command("sleep 999\n", 5.0))
    assert timed_out and out.startswith("timeout")
