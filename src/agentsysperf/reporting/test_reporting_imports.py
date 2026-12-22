#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`import agentsysperf.reporting` must not need matplotlib.

The driver and dashboard images install neither matplotlib nor python-pptx
(requirements-driver.txt), yet `agentsysperf report --format md` imports this
package. The pptx generator loads on first use, so the markdown path and the
entry-point listing work without the plotting stack.

Run: pytest src/agentsysperf/reporting/test_reporting_imports.py
"""
from __future__ import annotations

import importlib
import sys

import pytest

PLOTTING = ("matplotlib", "matplotlib.pyplot", "seaborn", "pptx", "pptx.util",
            "pptx.dml.color", "pptx.enum.text")


@pytest.fixture
def without_plotting(monkeypatch):
    """A sys.modules in which the plotting stack is uninstalled and the reporting
    package is not yet imported. Setting a module to None makes `import` raise
    ImportError, which is what a missing distribution does."""
    for name in list(sys.modules):
        if name == "agentsysperf.reporting" or name.startswith("agentsysperf.reporting."):
            monkeypatch.delitem(sys.modules, name)
    for name in PLOTTING:
        monkeypatch.setitem(sys.modules, name, None)
    yield


def test_the_reporting_package_imports_without_matplotlib(without_plotting):
    reporting = importlib.import_module("agentsysperf.reporting")
    assert reporting.MarkdownReportGenerator().__class__.__name__ == "MarkdownReportGenerator"
    assert "agentsysperf.reporting.xeon_pptx" not in sys.modules, "pptx loaded eagerly"


def test_the_pptx_generator_is_the_one_that_needs_the_plotting_stack(without_plotting):
    reporting = importlib.import_module("agentsysperf.reporting")
    with pytest.raises(ImportError):
        reporting.XeonPowerPointGenerator  # noqa: B018 — the attribute access is the import
    with pytest.raises(AttributeError):
        reporting.NoSuchGenerator  # noqa: B018


def test_the_pptx_entry_point_still_resolves_through_the_lazy_hook():
    from importlib.metadata import entry_points

    (ep,) = [e for e in entry_points(group="agentsysperf.report_generators") if e.name == "xeon_pptx"]
    assert ep.value == "agentsysperf.reporting:XeonPowerPointGenerator"
    pytest.importorskip("matplotlib")
    assert ep.load().__name__ == "XeonPowerPointGenerator"


def test_report_pptx_without_the_plotting_stack_names_the_fix_and_exits_2(
        without_plotting, monkeypatch, store):
    """The driver image leaves matplotlib out, and `report --format pptx` there ended in
    a ModuleNotFoundError traceback. A missing dependency is a refused configuration:
    one line that says what to install, and exit 2."""
    from typer.testing import CliRunner

    from agentsysperf.cli import app

    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    store.store_run_metadata(run_id="r", metadata={"start_time": 1})
    store._get_connection().commit()

    res = CliRunner().invoke(app, ["report", "r", "--format", "pptx"])
    assert res.exit_code == 2, res.output
    assert res.exception is None or isinstance(res.exception, SystemExit), res.exception
    # rich wraps the line at the terminal's width, so compare it whitespace-normalised.
    out = " ".join(res.output.split())
    assert "pip install matplotlib seaborn python-pptx" in out
    assert "--format md" in out
    assert "Traceback" not in out
