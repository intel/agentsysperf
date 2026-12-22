#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The suite writes its temp files, default store and DuckDB's extensions under basetemp.

conftest's ``_private_temp_dirs`` does the work; these pin what it must cover, so a run
neither fills the shared ``$TMPDIR``, nor rewrites another run's fixed-name scratch
directories, nor stores a run in the developer's own result store, nor installs ~110 MB
of DuckDB extensions into ``~/.duckdb``.

Run: python -m pytest src/agentsysperf/test_suite_hermeticity.py -q
"""

import os
import tempfile
from pathlib import Path

import pytest


def _inside(path, base) -> bool:
    return Path(path).resolve().is_relative_to(Path(base).resolve())


def test_temp_files_and_subprocess_temp_files_go_under_basetemp(tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    assert _inside(tempfile.gettempdir(), base)
    assert _inside(os.environ["TMPDIR"], base), "a subprocess would use the shared TMPDIR"
    with tempfile.TemporaryDirectory() as made:
        assert _inside(made, base)


def test_the_scratch_and_output_defaults_go_under_basetemp(tmp_path_factory):
    """These modules computed their default from gettempdir() when first imported, which
    for most tests is at collection, before any fixture runs."""
    from agentsysperf import run_driver, runner
    from agentsysperf.sweep import SweepSpec

    base = tmp_path_factory.getbasetemp()
    assert _inside(runner._TMP, base) and _inside(run_driver._TMP, base)
    assert _inside(runner.RunContext(measurements=[]).output_dir, base)
    assert _inside(SweepSpec().output_dir, base)


def test_a_run_that_names_no_store_writes_under_basetemp(tmp_path_factory):
    """test_a_plain_run_with_no_run_id_still_runs stores a real run without naming a store;
    with AGENTSYSPERF_HOME unset it landed in the developer's own results.db."""
    from agentsysperf.home import default_db_path, store_dsn

    assert _inside(os.environ["AGENTSYSPERF_HOME"], tmp_path_factory.getbasetemp())
    assert _inside(default_db_path(), tmp_path_factory.getbasetemp())
    assert not store_dsn(), "an exported store DSN would receive the suite's rows"


def test_duckdb_installs_extensions_under_basetemp(tmp_path_factory):
    pytest.importorskip("duckdb")
    from agentsysperf.storage import duckdb_analytics

    con = duckdb_analytics._connect()
    try:
        (directory,) = con.execute("SELECT current_setting('extension_directory')").fetchone()
    finally:
        con.close()
    assert _inside(directory, tmp_path_factory.getbasetemp()), directory
