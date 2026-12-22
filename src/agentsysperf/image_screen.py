#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The shipped Terminal-Bench 2 image screen, applied where a task's own image boots the Sandbox.

Image-mode provisioning starts the sandbox runtime with ``exec python3`` and then runs
``pip install`` for its dependencies, so on a task image without either the Sandbox never
becomes ready, and the task waits out ``--timeout``. ``data/tb2_screen.json`` is one run of
``scripts/screen_task_images.sh`` over every task of the dataset; only ``OK`` is
runnable there.

Under image provisioning a task set the tool chose (``run-streams``' packaged default,
or a ``run -n``/``--full`` slice of the dataset) drops the tasks the screen did not
pass, and a task the operator named that failed it is refused: the tool may change its
own choice, not the operator's. A task the screen has no entry for runs, with a
warning, because the screen cannot speak for it. An operator who rebuilt an image names
the task in :data:`SCREEN_OK_ENV`, and the run records that it did.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCREEN_RESOURCE = "data/tb2_screen.json"
#: Tasks whose images the operator rebuilt and screened OK, comma-separated.
SCREEN_OK_ENV = "AGENTSYSPERF_SANDBOX_SCREEN_OK"
SCREEN_SCRIPT = "scripts/screen_task_images.sh"

#: Where each selection came from. Only a named one is refused; the others are trimmed.
DEFAULT_SET = "default"
NAMED = "--tasks"
DATASET_SLICE = "dataset"

_MEANING = {"NOPY": "no python3", "NOPIP": "python3 without pip"}


def _meaning(result: str) -> str:
    if result.startswith("FAIL("):
        return "the probe pod never ran"
    return _MEANING.get(result, "not runnable")


@dataclass(frozen=True)
class Screen:
    dataset: str
    results: Mapping[str, str]


def load_screen() -> Screen:
    """The screen as installed with the package."""
    data = json.loads(files("agentsysperf").joinpath(SCREEN_RESOURCE).read_text(encoding="utf-8"))
    return Screen(str(data["dataset"]), {str(t["task"]): str(t["screen"]) for t in data["tasks"]})


def _bare_name(name: str) -> str:
    """*name* without its org prefix: ``terminal-bench/fix-git`` is ``fix-git``.

    The task loaders accept either spelling as the same task (a stored task id carries
    the prefix), so the screen looks both up by this one.
    """
    return name.split("/")[-1]


def operator_ok(environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The task names in :data:`SCREEN_OK_ENV`, in order, without repeats."""
    names = (t.strip() for t in environ.get(SCREEN_OK_ENV, "").split(","))
    return tuple(dict.fromkeys(t for t in names if t))


@dataclass(frozen=True)
class Selection:
    """The tasks a run will execute, and what the screen did to the set it was given."""

    tasks: Tuple[str, ...]
    source: str
    #: False when the run does not provision from task images: the screen does not apply.
    applied: bool = False
    dataset: str = ""
    screen_dataset: str = ""
    dropped: Mapping[str, str] = field(default_factory=dict)
    refused: Mapping[str, str] = field(default_factory=dict)
    unscreened: Tuple[str, ...] = ()
    #: Tasks the screen did not pass that run anyway because SCREEN_OK_ENV names them.
    operator_ok: Mapping[str, str] = field(default_factory=dict)

    @property
    def covers_dataset(self) -> bool:
        return self.dataset == self.screen_dataset

    def metadata(self) -> Dict[str, Any]:
        """``runs.metadata.task_selection``. ``image_screen`` is None where it did not apply."""
        screen: Optional[Dict[str, Any]] = None
        if self.applied:
            screen = {"resource": f"agentsysperf/{SCREEN_RESOURCE}",
                      "dataset": self.screen_dataset,
                      "covers_dataset": self.covers_dataset,
                      "dropped": dict(self.dropped),
                      "unscreened": list(self.unscreened)}
            if self.operator_ok:
                screen["operator_ok"] = {"env": SCREEN_OK_ENV, "tasks": dict(self.operator_ok)}
        return {"source": self.source, "tasks": list(self.tasks), "image_screen": screen}

    def notes(self) -> List[str]:
        """What the operator must be told before the run starts; one line each."""
        out: List[str] = []
        if not self.applied:
            return out
        if not self.covers_dataset:
            # Not the screen script: it assumes Terminal-Bench 2's image names.
            out.append(f"The shipped image screen covers {self.screen_dataset}, not {self.dataset}, "
                       f"so these tasks run unscreened: a task image without python3 and pip "
                       f"never brings its Sandbox up, and the task waits out --timeout.")
            return out
        if self.dropped:
            what = "the default set" if self.source == DEFAULT_SET else "the selection"
            out.append(f"Image provisioning: dropped {len(self.dropped)} task(s) from {what} that the "
                       f"shipped image screen did not pass: "
                       + ", ".join(f"{t} ({r})" for t, r in self.dropped.items())
                       + f"; running {len(self.tasks)}.")
        if self.unscreened:
            out.append("Not in the shipped image screen, which cannot speak for them, so they run "
                       "unscreened: " + ", ".join(self.unscreened)
                       + f". {SCREEN_SCRIPT} <node> <task...> checks their images.")
        if self.operator_ok:
            out.append(f"{SCREEN_OK_ENV} runs task(s) the shipped image screen did not pass: "
                       + ", ".join(f"{t} ({r})" for t, r in self.operator_ok.items()) + ".")
        return out

    def refusal(self) -> str:
        """Why a run that names tasks the screen failed is refused, or "" when it is not."""
        if self.refused:
            lines = [f"Refused: under image provisioning a task image needs python3 and pip, and "
                     f"the shipped image screen (agentsysperf/{SCREEN_RESOURCE}) failed "
                     f"{len(self.refused)} of the named task(s):"]
            lines += [f"  {t}: {r} ({_meaning(r)})" for t, r in self.refused.items()]
        elif not self.tasks:
            lines = ["Refused: under image provisioning every task of the "
                     f"{'default set' if self.source == DEFAULT_SET else 'selection'} failed the "
                     f"shipped image screen (agentsysperf/{SCREEN_RESOURCE})."]
        else:
            return ""
        lines.append("  Such a task's Sandbox never becomes ready, and the task waits out --timeout. "
                     f"Screen the images on your cluster with {SCREEN_SCRIPT} <node> <task...>; "
                     f"a task you rebuilt and screened OK can be named in {SCREEN_OK_ENV}.")
        return "\n".join(lines)


def select(names: Sequence[str], *, source: str, image: bool, dataset: str,
           environ: Mapping[str, str] = os.environ) -> Selection:
    """Apply the screen to *names* when *image* provisioning is in effect.

    A *source* other than :data:`NAMED` drops the tasks the screen did not pass; a named
    one keeps them in :attr:`Selection.refused`, for the caller to refuse the run. A name
    is screened, trusted and recorded by its :func:`_bare_name`; :attr:`Selection.tasks`
    keeps the caller's spelling.
    """
    names = tuple(names)
    if not image:
        return Selection(names, source)
    screen = load_screen()
    if dataset != screen.dataset:
        return Selection(names, source, True, dataset, screen.dataset,
                         unscreened=tuple(dict.fromkeys(names)))
    trusted = {_bare_name(t) for t in operator_ok(environ)}
    kept: List[str] = []
    dropped: Dict[str, str] = {}
    refused: Dict[str, str] = {}
    unscreened: List[str] = []
    let_through: Dict[str, str] = {}
    for name in names:
        bare = _bare_name(name)
        result = screen.results.get(bare)
        if result is None:
            unscreened.append(name)
        elif result != "OK" and bare in trusted:
            let_through[bare] = result
        elif result != "OK":
            (refused if source == NAMED else dropped)[bare] = result
            continue
        kept.append(name)
    return Selection(tuple(kept), source, True, dataset, screen.dataset, dropped, refused,
                     tuple(dict.fromkeys(unscreened)), let_through)


__all__ = ["DATASET_SLICE", "DEFAULT_SET", "NAMED", "SCREEN_OK_ENV", "SCREEN_RESOURCE",
           "SCREEN_SCRIPT", "Screen", "Selection", "load_screen", "operator_ok", "select"]
