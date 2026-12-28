#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Terminus-2 that waits for each shell command to finish.

Stock Harbor Terminus-2 sends every command with
``send_keys(block=False, min_timeout_sec=duration)``: it sleeps the
model-chosen ``duration`` and then reads the screen, whether or not the
command has finished. Under record/replay that duration is frozen in the
fixture, so:

- a fast CPU idles for the rest of the recorded sleep (its speed is hidden);
- a slow CPU reads the screen before the command finishes and diverges from
  the recording (the replay proxy's observation check catches this).

This subclass sends a command that EXECUTES at a shell prompt with
``block=True``, so Terminus-2 returns as soon as the command completes
(Harbor appends ``; tmux wait -S done`` and waits on it), capped by
``max(duration, completion_timeout_sec)``. Keystrokes that do not execute a
command (``C-c``, typing into an editor) and anything sent while the pane is
running an interactive program keep the model's ``duration``: blocking there
would type the completion hook into that program.

Use with Harbor as ``harbor run -a agentsysperf.agent_loops.terminus2_completion:Terminus2Completion``
(``SweepSpec.command_wait = "completion"`` does this). Record and replay must
use the same mode; fixtures carry it as ``command_wait``.
"""
from __future__ import annotations

import os
import shlex
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Command, Terminus2

# Foreground processes that mean "the pane is at a shell prompt".
_SHELLS = frozenset({"bash", "sh", "dash", "zsh", "ash", "ksh", "fish"})


class Terminus2Completion(Terminus2):
    """Terminus-2 with completion-gated (not fixed-sleep) command waits."""

    #: Upper bound on one command's blocking wait, seconds. A command that has
    #: not finished by then returns Terminus-2's normal timeout observation.
    completion_timeout_sec: float = float(
        os.environ.get("AGENTSYSPERF_COMPLETION_TIMEOUT_SEC", "180"))

    # name() is inherited ("terminus-2") on purpose: Harbor keys option schemas
    # and trajectory metadata on it. The wait mode is recorded in the fixture
    # (command_wait) and the sweep spec instead.

    async def _pane_at_shell(self, session: Any) -> bool:
        """True when the pane's foreground process is a shell."""
        try:
            result = await session.environment.exec(
                command=("tmux display-message -p -t "
                         f"{shlex.quote(session._session_name)} '#{{pane_current_command}}'"),
                user=getattr(session, "_user", None),
            )
        except Exception:  # noqa: BLE001 — unknown state: do not block
            return False
        if getattr(result, "return_code", 1) != 0:
            return False
        return (getattr(result, "stdout", "") or "").strip() in _SHELLS

    def _should_block(self, session: Any, command: Command) -> bool:
        is_exec = getattr(session, "_is_executing_command", None)
        return bool(is_exec and is_exec(command.keystrokes))

    async def _execute_commands(self, commands: list[Command], session: Any):
        for command in commands:
            try:
                if self._should_block(session, command) and await self._pane_at_shell(session):
                    await session.send_keys(
                        command.keystrokes,
                        block=True,
                        max_timeout_sec=max(command.duration_sec, self.completion_timeout_sec),
                    )
                else:
                    await session.send_keys(
                        command.keystrokes,
                        block=False,
                        min_timeout_sec=command.duration_sec,
                    )
            except TimeoutError:
                return True, self._timeout_template.format(
                    timeout_sec=max(command.duration_sec, self.completion_timeout_sec),
                    command=command.keystrokes,
                    terminal_state=self._limit_output_length(
                        await session.get_incremental_output()
                    ),
                )
        return False, self._limit_output_length(await session.get_incremental_output())


__all__ = ["Terminus2Completion"]
