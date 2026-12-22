#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What a task's own configuration may take from the driver's environment.

A Harbor task declares ``[environment.env]`` and ``[verifier.env]``. Their values may
be templates, ``${VAR}`` or ``${VAR:-default}``, which Harbor resolves from the
environment of the process running it and then exports into the task's container.
That container runs agent-written code and has the public internet, and the task
itself is third-party dataset content. The driver's environment, meanwhile, holds
the driver's credentials: the router token, the store's DSN, the LLM key. Resolved
as Harbor does it, a task naming ``${SANDBOX_ROUTER_TOKEN}`` gets the token.

So a template may read only a variable the operator has listed in
``AGENTSYSPERF_TASK_ENV_ALLOW`` (comma-separated; empty by default), and never one of
the driver's own credentials, listed or not. An LLM-judged task that needs a key, as
tau3-bench's do, runs once its key is listed; listing it hands that key to the task's
code, the agent's included. A template that may not be resolved falls back to its
``:-default``; without one, the task is refused at admission, by name, before any
pod exists.

Every Harbor ``Task`` that reaches an environment or a verifier goes through
:func:`sanitize` first, which replaces each template with its resolved value, so
Harbor's own resolution finds nothing left to resolve.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Mapping, Optional

ALLOW_ENV = "AGENTSYSPERF_TASK_ENV_ALLOW"

#: Harbor's own template syntax (harbor.utils.env), so the two cannot disagree on
#: what counts as a template.
_TEMPLATE = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")

#: The driver's own credentials. Never handed to a task, even when listed.
_NEVER = frozenset({"SANDBOX_ROUTER_TOKEN", "PGPASSWORD", "DATABASE_URL", "KUBECONFIG"})
_NEVER_PATTERN = re.compile(r"^(AGENTSYSPERF_|LANGFUSE_|PG)|_DSN$|ROUTER_TOKEN")

SECTIONS = ("environment", "verifier")


class TaskEnvRefused(RuntimeError):
    """A task's declared env names a variable it may not have."""


def never_shared(name: str) -> bool:
    """Whether *name* is one of the driver's own credentials."""
    return name in _NEVER or bool(_NEVER_PATTERN.search(name))


def allowed(environ: Optional[Mapping[str, str]] = None) -> frozenset:
    """The variables the operator lets task templates read."""
    env = os.environ if environ is None else environ
    names = {n.strip() for n in (env.get(ALLOW_ENV) or "").split(",")}
    return frozenset(n for n in names if n and not never_shared(n))


def resolve(declared: Mapping[str, Any], *, task_id: str, section: str,
            environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """*declared* with every template replaced by what the policy allows.

    Literal values pass through. Raises :class:`TaskEnvRefused` for a template
    that may not be resolved and has no default.
    """
    env = os.environ if environ is None else environ
    permitted = allowed(env)
    out: Dict[str, str] = {}
    for key, value in declared.items():
        match = _TEMPLATE.fullmatch(str(value))
        if not match:
            out[key] = str(value)
            continue
        var, default = match.group(1), match.group(2)
        if var in permitted and var in env:
            out[key] = env[var]
        elif default is not None:
            out[key] = default
        elif never_shared(var):
            raise TaskEnvRefused(
                f"{task_id} [{section}.env] {key} asks for ${{{var}}}, one of the driver's "
                "own credentials, which no task is given.")
        elif var not in permitted:
            raise TaskEnvRefused(
                f"{task_id} [{section}.env] {key} asks for ${{{var}}}. Tasks run "
                "agent-written code, so the driver hands a task only the variables "
                f"listed in {ALLOW_ENV}. List {var} there to share it with this "
                "task's code, or leave the task out.")
        else:
            raise TaskEnvRefused(
                f"{task_id} [{section}.env] {key} asks for ${{{var}}}, which is allowed "
                "but not set on this host.")
    return out


def refusal(task: Any, *, environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Why *task* (a Harbor ``Task``) may not run here, or ``None``."""
    try:
        _resolved_sections(task, environ)
    except TaskEnvRefused as exc:
        return str(exc)
    return None


def sanitize(task: Any, *, environ: Optional[Mapping[str, str]] = None) -> Any:
    """Replace the templates in *task*'s env sections with their resolved values.

    In place, and returns *task*. Raises :class:`TaskEnvRefused` as :func:`resolve`.
    """
    for section, resolved in _resolved_sections(task, environ).items():
        getattr(task.config, section).env = resolved
    return task


def _resolved_sections(task: Any, environ: Optional[Mapping[str, str]]) -> Dict[str, Dict[str, str]]:
    name = str(getattr(task, "name", "") or "task")
    out: Dict[str, Dict[str, str]] = {}
    for section in SECTIONS:
        config = getattr(task.config, section, None)
        declared = dict(getattr(config, "env", None) or {})
        if declared:
            out[section] = resolve(declared, task_id=name, section=section, environ=environ)
    return out
