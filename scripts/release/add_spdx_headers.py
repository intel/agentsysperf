#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Every tracked code and config file starts with the copyright and SPDX header.

    python scripts/release/add_spdx_headers.py               # add it where it is missing
    python scripts/release/add_spdx_headers.py --check       # list what lacks it; exit 1 if any
    python scripts/release/add_spdx_headers.py PATH...       # only these files (tracked or not)

The header is the eight-line ``begin_copyright_notice`` block at the top of this file:
``#`` comments, ``--`` for SQL, ``//`` for JavaScript, and for a Helm template the same
``#`` lines inside a ``{{- /* ... */ -}}`` comment, so the template renders exactly as it
did without it. It goes on line 1, or after a shebang and, in a Dockerfile, after any
parser directive (``# syntax=``), both of which must stay first.

A re-run changes nothing: a file that names an ``SPDX-License-Identifier`` in its first
lines is left alone. Which files need the header is decided by kind (``STYLE_BY_SUFFIX``,
Dockerfiles, Helm templates, extensionless scripts with a shebang); every other kind is
exempt by name in ``EXEMPT_SUFFIXES``/``EXEMPT_NAMES`` with its reason, and ``--check``
fails on a tracked file of a kind it has no rule for, so a new file type is a decision
rather than a gap. ``TOOLKIT_TWO_LINE`` lists the files derived from the Agent Toolkit's
dashboard chart, which keep that project's two-line form.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_NOTICE = (
    "=========================== begin_copyright_notice ============================",
    "",
    " Copyright (C) 2026 Intel Corporation",
    "",
    " SPDX-License-Identifier: Apache-2.0",
    "",
    "============================ end_copyright_notice =============================",
)

#: Comment prefix per style; "template" is a Go-template comment around "#" lines.
_PREFIX = {"hash": "#", "dockerfile": "#", "sql": "--", "slash": "//", "template": "#"}

STYLE_BY_SUFFIX = {
    ".py": "hash", ".sh": "hash", ".yaml": "hash", ".yml": "hash", ".toml": "hash",
    ".cfg": "hash", ".service": "hash", ".sql": "sql", ".js": "slash", ".tpl": "template",
}

#: Kinds that carry no header, and why.
EXEMPT_SUFFIXES = {
    ".md": "documentation",
    ".json": "JSON has no comment syntax (dashboards, test manifests, diagram specs)",
    ".jsonl": "JSON Lines has no comment syntax (recorded replay fixtures)",
    ".png": "binary image",
    ".txt": "plain text read as data: task lists, test data, pip requirement sets "
            "(requirements.txt is generated), the Helm NOTES message",
}
EXEMPT_NAMES = {
    "LICENSE": "the license text itself",
    ".gitignore": "ignore list for git, not code",
    ".dockerignore": "ignore list for the image build context, not code",
}

#: Toolkit-derived chart files: they keep the toolkit's two-line form,
#: "Copyright (C) 2025-2026 Intel Corporation" + "SPDX-License-Identifier: Apache-2.0".
TOOLKIT_TWO_LINE = frozenset({
    "deploy/dashboard/chart/Chart.yaml",
    "deploy/dashboard/chart/values.yaml",
    "deploy/dashboard/chart/templates/_helpers.tpl",
    "deploy/dashboard/chart/templates/deployment.yaml",
    "deploy/dashboard/chart/templates/ingress.yaml",
    "deploy/dashboard/chart/templates/launch-rbac.yaml",
    "deploy/dashboard/chart/templates/pvc.yaml",
    "deploy/dashboard/chart/templates/service.yaml",
    "deploy/dashboard/chart/templates/serviceaccount.yaml",
})

#: How far into a file the header is looked for (shebang + template wrapper + block).
HEAD_LINES = 12

_COPYRIGHT = re.compile(r"Copyright \(C\) \d{4}(?:-\d{4})? Intel Corporation")
_SPDX = "SPDX-License-Identifier: Apache-2.0"
_DOCKER_DIRECTIVE = re.compile(r"#\s*(?:syntax|escape|check)\s*=", re.IGNORECASE)


def header(style: str) -> str:
    """The header block for ``style``, newline-terminated."""
    lines = [_PREFIX[style] + line for line in _NOTICE]
    if style == "template":
        lines = ["{{- /*", *lines, "*/ -}}"]
    return "\n".join(lines) + "\n"


def style_for(rel: str, root: Path = ROOT) -> str | None:
    """The comment style ``rel`` needs, or None when its kind is exempt or unknown."""
    path = Path(rel)
    name, suffix = path.name, path.suffix
    if name == "Dockerfile" or name.startswith("Dockerfile.") or name.endswith(".Dockerfile"):
        return "dockerfile"
    style = STYLE_BY_SUFFIX.get(suffix)
    if style is None and not suffix:
        try:
            with open(root / rel, "rb") as fh:
                if fh.read(2) == b"#!":
                    return "hash"
        except OSError:
            return None
    if suffix in (".yaml", ".yml"):
        parts = path.parts
        for i, part in enumerate(parts[:-1]):  # <chart>/templates/**: rendered by Helm
            if part == "templates" and (root.joinpath(*parts[:i]) / "Chart.yaml").exists():
                return "template"
    return style


def exempt_reason(rel: str) -> str | None:
    path = Path(rel)
    return EXEMPT_NAMES.get(path.name) or EXEMPT_SUFFIXES.get(path.suffix)


def problem(rel: str, text: str) -> str | None:
    """Why ``text`` (the content of ``rel``) lacks an acceptable header, or None."""
    head = text.splitlines()[:HEAD_LINES]
    if not (any(_SPDX in line for line in head) and any(_COPYRIGHT.search(line) for line in head)):
        return f"no 'Copyright (C) <year> Intel Corporation' + '{_SPDX}' in the first {HEAD_LINES} lines"
    if rel in TOOLKIT_TWO_LINE:
        return None
    if not (any("begin_copyright_notice" in line for line in head)
            and any("end_copyright_notice" in line for line in head)):
        return "the header is not the begin/end_copyright_notice block"
    return None


def with_header(text: str, style: str) -> str:
    """``text`` with the header added; unchanged if it already names an SPDX identifier."""
    if any("SPDX-License-Identifier" in line for line in text.splitlines()[:HEAD_LINES]):
        return text
    lines = text.splitlines(keepends=True)
    keep = 1 if lines and lines[0].startswith("#!") else 0
    if style == "dockerfile":
        while keep < len(lines) and _DOCKER_DIRECTIVE.match(lines[keep]):
            keep += 1
    first = "".join(lines[:keep])
    if first and not first.endswith("\n"):
        first += "\n"
    rest = "".join(lines[keep:])
    sep = "" if not rest or rest.startswith("\n") else "\n"
    return first + header(style) + sep + rest


def tracked(root: Path = ROOT) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                         capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def scan(paths: list[str], root: Path = ROOT, *, fix: bool = False) -> tuple[list[str], list[str]]:
    """(problems, changed) over ``paths``, repo-relative. With ``fix``, add missing headers."""
    problems, changed = [], []
    for rel in paths:
        file = root / rel
        if file.is_symlink() or not file.is_file():
            continue
        style = style_for(rel, root)
        if style is None:
            if exempt_reason(rel) is None:
                problems.append(f"{rel}: no header rule for this kind of file: give it a style "
                                "in STYLE_BY_SUFFIX or an exemption in EXEMPT_SUFFIXES/EXEMPT_NAMES")
            continue
        text = file.read_text(encoding="utf-8")
        if fix:
            new = with_header(text, style)
            if new != text:
                file.write_text(new, encoding="utf-8")
                changed.append(rel)
                text = new
        why = problem(rel, text)
        if why:
            problems.append(f"{rel}: {why}")
    return problems, changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    ap.add_argument("paths", nargs="*", help="files to process (default: every tracked file)")
    args = ap.parse_args(argv)
    if args.paths:
        paths = [str(Path(p).resolve().relative_to(ROOT)) for p in args.paths]
    else:
        paths = tracked()
        stale = sorted(TOOLKIT_TWO_LINE - set(paths))
        if stale:
            print("TOOLKIT_TWO_LINE lists files that are not tracked: " + ", ".join(stale))
            return 1
    problems, changed = scan(paths, fix=not args.check)
    for rel in changed:
        print(f"added: {rel}")
    for line in problems:
        print(line)
    if not args.check:
        print(f"{len(changed)} file(s) given the header; {len(problems)} problem(s) left")
    else:
        print(f"{len(problems)} file(s) without an acceptable header")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
