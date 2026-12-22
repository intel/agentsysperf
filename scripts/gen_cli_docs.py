#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
"""Generate docs/CLI.md from the Typer app, so the reference cannot drift from --help.

    python scripts/gen_cli_docs.py            # rewrite docs/CLI.md
    python scripts/gen_cli_docs.py --check    # exit 1 when docs/CLI.md is stale

The walk reads the click command tree that ``typer`` builds from
``agentsysperf.cli.app``: every command, its arguments, its options with their
defaults, and the first paragraph of its help. Nothing here is typed by hand, which is
the point: the README's command table and this file are checked against the app by
``src/agentsysperf/test_cli_docs.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "CLI.md"

HEADER = """# Command-line reference

Generated from the Typer app by `scripts/gen_cli_docs.py`; do not edit by hand
(`python scripts/gen_cli_docs.py --check` is a CI gate). `agentsysperf <command> --help`
prints the same text with the full option descriptions.

Every command exits 0 on success, 1 when a run failed, 2 on a refused configuration
(before any work starts), 75 when another experiment holds the cluster lease, and 143
after SIGTERM.
"""


def _command_tree():
    from typer.main import get_command

    from agentsysperf.cli import app

    return get_command(app)


def _walk(cmd, path: List[str]) -> Iterator[Tuple[List[str], object]]:
    yield path, cmd
    subs = getattr(cmd, "commands", None)
    if subs:
        for name in sorted(subs):
            yield from _walk(subs[name], path + [name])


def _first_paragraph(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    para = text.split("\n\n", 1)[0]
    return " ".join(line.strip() for line in para.splitlines())


def _type_name(param) -> str:
    t = getattr(param, "type", None)
    name = getattr(t, "name", "") or ""
    return {"text": "str", "integer": "int", "float": "float", "path": "path",
            "boolean": "flag", "choice": "choice"}.get(name.lower(), name) or "value"


def _default(param) -> str:
    if getattr(param, "is_flag", False):
        return ""
    # A string show_default is what --help prints in place of the value: a default that
    # depends on the host (gettempdir()) is written symbolically, never as this host's.
    shown = getattr(param, "show_default", None)
    if isinstance(shown, str):
        return shown
    d = param.default
    if d is None or d == () or d == []:
        return ""
    if isinstance(d, (list, tuple)):
        return ", ".join(str(x) for x in d)
    return str(d)


def _escape(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def render() -> str:
    root = _command_tree()
    out = [HEADER]
    entries = list(_walk(root, ["agentsysperf"]))

    out.append("## Commands\n")
    out.append("| Command | Purpose |\n|---|---|")
    for path, cmd in entries:
        if getattr(cmd, "commands", None) and len(path) == 1:
            continue
        label = " ".join(path)
        kind = " (group)" if getattr(cmd, "commands", None) else ""
        out.append(f"| `{label}`{kind} | {_escape(_first_paragraph(cmd.help))} |")
    out.append("")

    for path, cmd in entries:
        if len(path) == 1:
            continue
        label = " ".join(path)
        out.append(f"## `{label}`\n")
        if cmd.help:
            out.append(cmd.help.strip() + "\n")
        if getattr(cmd, "commands", None):
            out.append("Subcommands: " + ", ".join(f"`{label} {n}`" for n in sorted(cmd.commands)) + "\n")
            continue
        args = [p for p in cmd.params if not hasattr(p, "opts") or getattr(p, "param_type_name", "") == "argument"]
        opts = [p for p in cmd.params if getattr(p, "param_type_name", "") == "option" and "--help" not in p.opts]
        if args:
            out.append("| Argument | Type | Purpose |\n|---|---|---|")
            for p in args:
                out.append(f"| `{p.name}` | {_type_name(p)} | {_escape(getattr(p, 'help', '') or '')} |")
            out.append("")
        if opts:
            out.append("| Option | Type | Default | Purpose |\n|---|---|---|---|")
            for p in opts:
                names = ", ".join(f"`{o}`" for o in list(p.opts) + list(p.secondary_opts))
                default = _default(p)
                out.append(f"| {names} | {_type_name(p)} | {_escape(default)} | {_escape(p.help or '')} |")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/CLI.md differs from the app")
    ap.add_argument("--out", type=Path, default=OUT)
    ns = ap.parse_args(argv)
    text = render()
    if ns.check:
        current = ns.out.read_text() if ns.out.exists() else ""
        if current != text:
            print(f"{ns.out} is stale: run python scripts/gen_cli_docs.py", file=sys.stderr)
            return 1
        print(f"{ns.out} is up to date")
        return 0
    ns.out.write_text(text)
    print(f"wrote {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
