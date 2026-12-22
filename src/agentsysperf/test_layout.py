#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The src layout, as an invariant.

The import package is ``src/agentsysperf``; a built wheel ships exactly one top-level
directory (``agentsysperf``) and ``import agentsysperf`` resolves to the installed
package, never to the repo root being on ``sys.path``. Two ways for that to regress,
each checked here:

- a file lands under a top-level ``agentsysperf/`` again (a stale checkout, a bad
  merge, a tool writing to the old path): the wheel would ship nothing from it
  while an editable install from the repo root would still import it;
- ``src/`` grows an ``__init__.py``, making ``src`` an importable package from the
  repo root. That is the flat-layout mistake this layout exists to prevent: any
  other distribution shipping a top-level ``src`` would clobber ours, and a
  project directory holding ``src/__init__.py`` would shadow the install.

Run: python -m pytest src/agentsysperf/test_layout.py -q
"""

import subprocess
import sys
from pathlib import Path

import pytest

import agentsysperf

PACKAGE_DIR = Path(agentsysperf.__file__).resolve().parent     # .../src/agentsysperf
SRC_DIR = PACKAGE_DIR.parent                                    # .../src
REPO_ROOT = SRC_DIR.parent

# A regular install (site-packages/agentsysperf) has no pyproject.toml two levels up;
# these invariants are about the checkout, so they skip rather than fail there.
checkout_only = pytest.mark.skipif(
    not (REPO_ROOT / "pyproject.toml").exists(),
    reason="agentsysperf is imported from an installed package, not a checkout",
)


def _tracked_files():
    """`git ls-files` at the repo root, or None when this is not a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [p for p in out.stdout.split("\0") if p]


@checkout_only
def test_the_package_lives_under_src():
    assert PACKAGE_DIR.name == "agentsysperf"
    assert SRC_DIR.name == "src", f"agentsysperf imported from {PACKAGE_DIR}, not a src layout"
    assert not (REPO_ROOT / "agentsysperf").exists(), "a top-level agentsysperf/ shadows src/agentsysperf"


@checkout_only
def test_no_tracked_file_sits_under_a_top_level_agentsysperf_dir():
    tracked = _tracked_files()
    if tracked is None:
        pytest.skip("not a git checkout (installed package or exported tree)")
    assert any(p.startswith("src/agentsysperf/") for p in tracked), "git ls-files saw no src/agentsysperf/"
    stray = sorted(p for p in tracked if p.startswith("agentsysperf/"))
    assert not stray, f"tracked files under a top-level agentsysperf/: {stray[:10]}"


@checkout_only
def test_src_is_not_a_package():
    assert not (SRC_DIR / "__init__.py").exists(), "src/__init__.py would make `src` an import package"
    tracked = _tracked_files()
    if tracked is not None:
        assert "src/__init__.py" not in tracked


@checkout_only
def test_import_src_is_not_possible_from_the_repo_root():
    # A fresh interpreter with the repo root as CWD (hence on sys.path): the directory
    # `src/` exists there, so a regular package would import; a namespace package
    # would too, silently, unless the check below is as strict as it is.
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.find_spec('src')\n"
        "if spec is not None and spec.origin not in (None, 'namespace'):\n"
        "    print('REGULAR', spec.origin); sys.exit(1)\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
