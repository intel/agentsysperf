#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""deploy/cluster/apply.sh's store step: which toolkit checkout's pgvector chart it upgrades.

The function runs as apply.sh ships it, cut out of the script, against fake checkouts of
each toolkit layout; the rest of the script needs a cluster.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

APPLY = Path(__file__).resolve().parents[2] / "deploy" / "cluster" / "apply.sh"


def _pgvector_chart(toolkit: Path) -> subprocess.CompletedProcess:
    fn = re.search(r"^pgvector_chart\(\) \{\n.*?^\}\n", APPLY.read_text(), re.S | re.M).group(0)
    return subprocess.run(["bash", "-c", fn + 'pgvector_chart "$1"', "bash", str(toolkit)],
                          capture_output=True, text=True)


def _checkout(root: Path, *charts: str) -> Path:
    for c in charts:
        (root / c).mkdir(parents=True)
        (root / c / "Chart.yaml").write_text("name: pgvector\n")
    return root


@pytest.mark.parametrize("layout, want", [
    (("core/helm-charts/pgvector",), "core/helm-charts/pgvector"),   # classic, and public 1.x
    (("charts/pgvector",), "charts/pgvector"),                       # public agent-toolkit 2.x
    (("core/helm-charts/pgvector", "charts/pgvector"), "core/helm-charts/pgvector"),
], ids=["classic", "public-2.x", "both-classic-first"])
def test_the_store_step_upgrades_the_pgvector_chart_the_checkout_has(tmp_path, layout, want):
    got = _pgvector_chart(_checkout(tmp_path, *layout))
    assert got.returncode == 0, got.stderr
    assert got.stdout.strip() == str(tmp_path / want)


def test_a_checkout_without_a_pgvector_chart_is_refused(tmp_path):
    (tmp_path / "charts" / "pgvector").mkdir(parents=True)          # a directory is not a chart
    got = _pgvector_chart(tmp_path)
    assert got.returncode == 1 and got.stdout == ""


def test_the_store_step_upgrades_only_the_chart_it_found():
    """No second path to the chart: without one the step refuses instead of guessing."""
    src = APPLY.read_text()
    assert 'chart=$(pgvector_chart "$TOOLKIT") ||' in src
    assert re.findall(r"helm upgrade pgvector (\S+)", src) == ['"$chart"']
