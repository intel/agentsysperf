#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
"""Every repository path a shipped Markdown document names must exist.

    python scripts/release/doc_refcheck.py            # every tracked *.md
    python scripts/release/doc_refcheck.py README.md docs/*.md

Checked: Markdown link targets (``[text](path)``), and repository-rooted paths in
inline code or fenced blocks (``docs/...``, ``src/...``, ``deploy/...``, ... or a root
file such as ``pyproject.toml``). Not checked, deliberately: URLs, placeholders
(``<node>``, ``/path/to``, ``my_pkg``), paths under ``/tmp`` or a home directory,
module-relative names (``platform/detect.py``), output files a run creates, and the
entries of ``CHANGELOG.md`` below the newest, which name the tree their release shipped
rather than this one. The companion check for ``agentsysperf <command> --flag`` is
``src/agentsysperf/test_cli_docs.py``.

Exit status 1 when any reference is broken; each is printed as ``path:line: target``.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TOP_DIRS = ("docs", "src", "deploy", "scripts", "examples", "experiments", "fixtures",
            "harness", "monitoring", "config", ".github")
ROOT_FILES = ("README.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "SECURITY.md", "LICENSE",
              "CHANGELOG.md", "pyproject.toml", "requirements.txt", "demo_app.py",
              "live_dashboard.py", "multinode_demo.py", "run_simple_benchmark.py",
              "generate_summary.py", ".gitignore", ".dockerignore", ".pre-commit-config.yaml")

_LINK = re.compile(r"\]\(([^)\s#]+)(?:#[^)]*)?\)")
_CODE = re.compile(r"`([^`\n]+)`")
_PATH = re.compile(r"(?<![\w$./-])((?:\.\./)*(?:" + "|".join(map(re.escape, TOP_DIRS)) + r")/[A-Za-z0-9_./*<>-]+|(?:\.\./)*(?:"
                   + "|".join(map(re.escape, ROOT_FILES)) + r"))(?![\w-])")
_PLACEHOLDER = re.compile(r"<|\$\{|\{|/path/to|my_pkg|my_plugin|your_|<your|\.\.\.")

#: Paths a document may name although they are deliberately not in the tree.
KNOWN_ABSENT = {
    "config/cluster.yaml": "gitignored: the user copies config/cluster.example.yaml to it",
    "harness/results": "an exclusion guard in code and docs; the directory is not shipped",
    "harness/datasets": "the local dataset copy the harness scripts create; not tracked",
}


def _deliberately_absent(target: str) -> bool:
    t = target.rstrip("/")
    if t in KNOWN_ABSENT or any(t.startswith(k + "/") for k in KNOWN_ABSENT):
        return True
    if "**" in t:
        return True  # a gitignore-style pattern, not a file
    # A gitignored path (a run's output, a local config) is named legitimately.
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", t],
                       capture_output=True, check=False)
    return r.returncode == 0


def _tracked_md() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "*.md"],
                         capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def _exists(target: str, docdir: Path) -> bool:
    target = target.rstrip("/").rstrip(".,;:")
    if "*" in target:
        import glob
        return bool(glob.glob(str(ROOT / target))) or bool(glob.glob(str(docdir / target)))
    for base in (docdir, ROOT):
        if (base / target).exists():
            return True
    return False


def check(doc: str) -> list[str]:
    path = ROOT / doc
    docdir = path.parent
    problems = []
    in_fence = False
    changelog = path.name == "CHANGELOG.md"
    entries = 0
    for line_no, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if changelog and line.startswith("## "):
            entries += 1
            if entries > 1:
                break  # an older release's entry describes the tree that release shipped
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        candidates = set()
        if in_fence:
            candidates.update(_PATH.findall(line))
        for m in _LINK.finditer(line):
            t = m.group(1)
            if t.startswith(("http://", "https://", "mailto:")):
                continue
            candidates.add(t)
        for code in _CODE.findall(line):
            if _PLACEHOLDER.search(code):
                continue
            candidates.update(_PATH.findall(code))
        for c in sorted(candidates):
            # Prefixes of paths outside the repository, skipped rather than opened.
            if _PLACEHOLDER.search(c) or c.startswith(("/tmp", "~", "/home", "/var", "/opt", "/work", "/data")):  # nosec B108
                continue
            if not _exists(c, docdir) and not _deliberately_absent(c):
                problems.append(f"{doc}:{line_no}: {c}")
    return problems


def main(argv: list[str]) -> int:
    docs = argv or _tracked_md()
    problems: list[str] = []
    for doc in docs:
        rel = os.path.relpath(Path(doc).resolve(), ROOT) if os.path.isabs(doc) else doc
        if (ROOT / rel).is_file():
            problems.extend(check(rel))
    for p in problems:
        print(p)
    print(f"{len(docs)} documents, {len(problems)} broken references", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
