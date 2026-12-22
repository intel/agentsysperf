#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Every tracked code and config file carries the copyright and SPDX header.

The rules (which kinds of file need it, which are exempt and why, the toolkit-derived
files that keep their two-line form) live in ``scripts/release/add_spdx_headers.py``,
the script that adds the header; this module holds the tree to them and checks that
the header the script writes leaves each kind of file working: a shebang still first,
SQL that still executes, a Helm template that renders exactly as before.

A checkout invariant (it reads ``git ls-files``), so it skips when the package is
imported from site-packages.

Run: python -m pytest src/agentsysperf/test_spdx_headers.py -q
"""
from __future__ import annotations

import ast
import importlib.util
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

import agentsysperf

REPO_ROOT = Path(agentsysperf.__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "release" / "add_spdx_headers.py"

pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / "pyproject.toml").exists() or not SCRIPT.exists(),
    reason="agentsysperf is imported from an installed package, not a checkout",
)


def _load():
    spec = importlib.util.spec_from_file_location("add_spdx_headers", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def spdx():
    return _load()


def _tracked(spdx):
    try:
        return spdx.tracked(REPO_ROOT)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (installed package or exported tree)")


def test_every_tracked_code_and_config_file_carries_the_header(spdx):
    problems, _ = spdx.scan(_tracked(spdx), REPO_ROOT)
    assert not problems, (
        f"{len(problems)} file(s) without an acceptable header; run "
        "`python scripts/release/add_spdx_headers.py`, or record an exemption there:\n"
        + "\n".join(problems[:25]))


def test_the_toolkit_two_line_allowlist_names_tracked_files_only(spdx):
    stale = sorted(spdx.TOOLKIT_TWO_LINE - set(_tracked(spdx)))
    assert not stale, f"TOOLKIT_TWO_LINE names files that are not tracked: {stale}"


def test_the_two_line_form_is_accepted_only_where_it_is_listed(spdx):
    two_line = "# Copyright (C) 2025-2026 Intel Corporation\n# SPDX-License-Identifier: Apache-2.0\nx: 1\n"
    listed = sorted(spdx.TOOLKIT_TWO_LINE)[0]
    assert spdx.problem(listed, two_line) is None
    assert spdx.problem("deploy/chart/values.yaml", two_line), "the two-line form passed outside the allowlist"
    assert spdx.problem("deploy/chart/values.yaml", spdx.header("hash") + "\nx: 1\n") is None


def test_a_file_of_a_kind_with_no_rule_is_reported_not_skipped(spdx, tmp_path):
    (tmp_path / "tool.rs").write_text("fn main() {}\n")
    (tmp_path / "notes.md").write_text("# notes\n")
    problems, changed = spdx.scan(["tool.rs", "notes.md"], tmp_path, fix=True)
    assert changed == []
    assert len(problems) == 1 and problems[0].startswith("tool.rs: no header rule")


def test_the_header_goes_after_a_shebang_and_the_script_still_parses(spdx, tmp_path):
    src = "#!/usr/bin/env python3\n\"\"\"Doc.\"\"\"\nprint('ok')\n"
    new = spdx.with_header(src, "hash")
    assert new.splitlines()[0] == "#!/usr/bin/env python3"
    assert new.splitlines()[1].startswith("#=") and "begin_copyright_notice" in new.splitlines()[1]
    assert ast.dump(ast.parse(new)) == ast.dump(ast.parse(src)), "the module docstring or code moved"
    assert ast.get_docstring(ast.parse(new)) == "Doc."
    script = tmp_path / "s.sh"
    script.write_text(spdx.with_header("#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", "hash"))
    if shutil.which("bash"):
        assert subprocess.run(["bash", str(script)], capture_output=True, text=True).stdout == "ok\n"


def test_a_dockerfile_parser_directive_stays_on_top(spdx):
    new = spdx.with_header("# syntax=docker/dockerfile:1\nFROM python:3.12-slim\n", "dockerfile")
    assert new.splitlines()[0] == "# syntax=docker/dockerfile:1"
    assert "begin_copyright_notice" in new.splitlines()[1]


def test_a_headed_migration_still_executes(spdx):
    sql = spdx.with_header("-- Migration — a table.\nCREATE TABLE t (x INTEGER);\n", "sql")
    assert sql.startswith("--=") and "-- SPDX-License-Identifier: Apache-2.0" in sql
    conn = sqlite3.connect(":memory:")
    conn.executescript(sql)
    assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [("t",)]


@pytest.mark.parametrize("style", ["hash", "dockerfile", "sql", "slash", "template"])
def test_rerunning_changes_nothing(spdx, style):
    once = spdx.with_header("body\n", style)
    assert spdx.with_header(once, style) == once
    assert spdx.problem("x", once) is None


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_a_headed_helm_template_renders_exactly_as_before(spdx, tmp_path):
    body = ("{{- if .Values.on }}\napiVersion: v1\nkind: ConfigMap\nmetadata:\n"
            "  name: {{ .Release.Name }}\n{{- end }}\n")

    def render(template: str) -> str:
        chart = tmp_path / ("c" + str(len(list(tmp_path.iterdir()))))
        (chart / "templates").mkdir(parents=True)
        (chart / "Chart.yaml").write_text("apiVersion: v2\nname: c\nversion: 0.1.0\n")
        (chart / "values.yaml").write_text("on: true\n")
        (chart / "templates" / "cm.yaml").write_text(template)
        assert spdx.style_for("templates/cm.yaml", chart) == "template"
        out = subprocess.run(["helm", "template", "r", str(chart)], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        return out.stdout

    assert render(spdx.with_header(body, "template")) == render(body)
