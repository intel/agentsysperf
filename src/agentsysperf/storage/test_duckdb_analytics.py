#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""DuckDB analytics accelerator + Parquet export.

Skips the live-DuckDB checks if the optional extra isn't installed *or* if
DuckDB's sqlite/postgres extension can't be loaded, but ALWAYS verifies the
no-extra contract: the module imports cleanly and core never needs it.
Run: pytest src/agentsysperf/storage/test_duckdb_analytics.py -q
"""
from __future__ import annotations

import functools
import importlib
from pathlib import Path

import pytest

from agentsysperf.protocols import MeasurementRecord
from agentsysperf.storage.sqlite_store import SQLiteResultStore

try:
    import duckdb  # noqa: F401
    HAVE_DUCKDB = True
except ImportError:
    HAVE_DUCKDB = False


@functools.lru_cache(maxsize=None)
def _have_extension(kind: str) -> bool:
    """Whether DuckDB can load its *kind* extension (``sqlite`` or ``postgres``).

    Separate from HAVE_DUCKDB: the extension is not part of the pip package. It
    is fetched from DuckDB's registry on first use and cached in the extension
    directory (the session's own, set by conftest's ``_private_temp_dirs``), so on a
    host with no egress these tests cannot run even though `import duckdb` succeeds.
    Skipping is what this file already promises for an unavailable dependency;
    without this guard it reported a hard failure that looked like a store bug. The
    probe connects the way the module does (``_connect``), so it sees the same proxy
    setting and extension directory.
    """
    if not HAVE_DUCKDB:
        return False
    import agentsysperf.storage.duckdb_analytics as dk
    con = dk._connect()
    try:
        con.execute(f"INSTALL {kind}; LOAD {kind};")
        return True
    except duckdb.Error:
        return False
    finally:
        con.close()


def _skip_without_extension(kind: str) -> None:
    """Skip unless the *kind* extension loads. Called from the test, not as a skipif
    mark: a mark is evaluated at collection, before the session fixtures have moved
    DuckDB's extension directory off ~/.duckdb, so the probe would install it there."""
    if not _have_extension(kind):
        pytest.skip(f"duckdb {kind} extension unavailable (no egress?)")


def _skip_without_extension_for(store) -> None:
    """The ``store`` fixture is SQLite or Postgres; ATTACH needs that extension."""
    _skip_without_extension(store.name)


def test_module_imports_without_using_duckdb():
    """The module must import even if duckdb is absent (lazy dependency)."""
    mod = importlib.import_module("agentsysperf.storage.duckdb_analytics")
    assert hasattr(mod, "attach") and hasattr(mod, "export_parquet")


def test_missing_extra_raises_clear_hint(monkeypatch):
    """If duckdb can't be imported, _duckdb() raises a clear install hint, not a
    raw ModuleNotFoundError surfacing from deep in the call. Simulate the
    missing module by making `import duckdb` fail."""
    import builtins
    import agentsysperf.storage.duckdb_analytics as dk

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "duckdb":
            raise ImportError("No module named 'duckdb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    with pytest.raises(ImportError) as ei:
        dk._duckdb()
    assert "agentsysperf[analytics]" in str(ei.value)


def test_core_does_not_import_duckdb_analytics():
    """Importing the storage package / store must NOT pull in duckdb_analytics
    (it's read-side-only; core and dashboards never touch it)."""
    # The store modules themselves must not reference the analytics module or duckdb.
    import agentsysperf.storage.postgres_store as pg_mod
    import agentsysperf.storage.sqlite_store as sqlite_mod
    for store_mod in (sqlite_mod, pg_mod):
        src = Path(store_mod.__file__).read_text()
        assert "duckdb_analytics" not in src, store_mod.__name__
        assert "import duckdb" not in src, store_mod.__name__


@pytest.mark.skipif(not HAVE_DUCKDB, reason="analytics extra not installed")
def test_attach_reads_same_counts_as_the_store(store):
    _skip_without_extension_for(store)
    store.store_run_metadata(run_id="r", metadata={"start_time": 1, "benchmark_id": "terminal-bench"})
    store.store_measurements(run_id="r", records=[
        MeasurementRecord(span_id="r::a", layer="l1", payload={"ipc": 2.0, "cache_miss_pct": 10.0}),
        MeasurementRecord(span_id="r::b", layer="l3", payload={"ipc": 1.5, "cache_miss_pct": 40.0}),
    ])
    store._get_connection().commit()
    store_n = store.count_rows("measurements")

    import agentsysperf.storage.duckdb_analytics as dk
    assert dk.measurement_count(dsn=store.dsn) == store_n, \
        f"DuckDB attach count != {store.name} (duplication?)"
    agg = dk.ipc_by_benchmark(dsn=store.dsn)
    assert agg and agg[0][0] == "terminal-bench"


@pytest.mark.skipif(not HAVE_DUCKDB, reason="analytics extra not installed")
def test_attach_failure_does_not_echo_the_password():
    """DuckDB's own error quotes the connection string; a quote in the password
    must not break the ATTACH statement either."""
    _skip_without_extension("postgres")
    from agentsysperf.storage.errors import StoreError
    import agentsysperf.storage.duckdb_analytics as dk

    with pytest.raises(StoreError) as exc:
        dk.attach("postgresql://u:SEKRIT'pw@127.0.0.1:1/db")
    assert "SEKRIT" not in str(exc.value)
    assert "Unable to connect" in str(exc.value), exc.value  # the ATTACH ran; the quote held
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


@pytest.mark.skipif(not HAVE_DUCKDB, reason="analytics extra not installed")
def test_attach_with_no_dsn_reads_the_default_sqlite_file(tmp_path, monkeypatch):
    """No DSN anywhere: attach() must find the same file open_store() would."""
    _skip_without_extension("sqlite")
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    store = SQLiteResultStore.open()
    store.store_run_metadata(run_id="r", metadata={"start_time": 1, "benchmark_id": "terminal-bench"})
    store.store_measurements(run_id="r", records=[
        MeasurementRecord(span_id="r::a", layer="l1", payload={"ipc": 2.0, "cache_miss_pct": 10.0}),
        MeasurementRecord(span_id="r::b", layer="l3", payload={"ipc": 1.5, "cache_miss_pct": 40.0}),
    ])
    store._get_connection().commit()
    sqlite_n = store._get_connection().execute("SELECT count(*) FROM measurements").fetchone()[0]

    import agentsysperf.storage.duckdb_analytics as dk
    assert dk.measurement_count() == sqlite_n, "DuckDB attach count != SQLite (duplication?)"
    agg = dk.ipc_by_benchmark()
    assert agg and agg[0][0] == "terminal-bench"


@pytest.mark.skipif(not HAVE_DUCKDB, reason="analytics extra not installed")
def test_parquet_roundtrip(tmp_path, store):
    _skip_without_extension_for(store)
    store.store_run_metadata(run_id="r", metadata={"start_time": 1})
    store.store_measurements(run_id="r", records=[
        MeasurementRecord(span_id="r::a", layer="l1", payload={"ipc": 2.0})])
    store._get_connection().commit()

    import agentsysperf.storage.duckdb_analytics as dk
    out = tmp_path / "m.parquet"
    dk.export_parquet(out, dsn=store.dsn)
    assert out.exists()
    back = dk.read_parquet(out)
    assert len(back) == 1


@pytest.mark.parametrize("env, expected", [
    ("http://proxy.example.com:912/", "proxy.example.com:912"),
    ("proxy.example.com:3128", "proxy.example.com:3128"),
    ("https://proxy.example.com", "proxy.example.com:443"),
    ("http://proxy.example.com", "proxy.example.com:80"),
    # Credentials are DuckDB settings of their own; they are not forwarded.
    ("http://user:pw@proxy.example.com:8080/", "proxy.example.com:8080"),
])
def test_the_proxy_url_becomes_the_host_port_duckdb_parses(monkeypatch, env, expected):
    """DuckDB's http_proxy takes host:port; a URL fails every extension load."""
    import agentsysperf.storage.duckdb_analytics as dk

    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.setenv("http_proxy", env)
    assert dk._proxy_for_duckdb() == expected


def test_no_proxy_in_the_environment_sets_none(monkeypatch):
    import agentsysperf.storage.duckdb_analytics as dk

    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    assert dk._proxy_for_duckdb() is None


@pytest.mark.parametrize("table", ["measurements; DROP TABLE runs", "runs--", "a b", ""])
def test_export_refuses_a_table_name_that_is_not_an_identifier(tmp_path, table):
    """Table names cannot be bound, so anything but a bare identifier is refused
    before a connection is opened."""
    import agentsysperf.storage.duckdb_analytics as dk

    with pytest.raises(ValueError, match="invalid table name"):
        dk.export_parquet(tmp_path / "m.parquet", table=table)


@pytest.mark.skipif(not HAVE_DUCKDB, reason="analytics extra not installed")
def test_attach_refuses_an_alias_that_is_not_an_identifier():
    import agentsysperf.storage.duckdb_analytics as dk

    with pytest.raises(ValueError, match="invalid alias"):
        dk.attach(alias="perf (TYPE sqlite); --")


@pytest.mark.parametrize("argv", [["analytics"], ["export", "out.parquet"]])
def test_the_cli_prints_the_install_hint_with_the_extras_name(monkeypatch, tmp_path, argv):
    """Measured in the driver image, which ships no DuckDB: rich read "[analytics]" in the
    hint as a markup tag and printed "pip install agentsysperf", which installs nothing."""
    from typer.testing import CliRunner

    import agentsysperf.storage.duckdb_analytics as dk
    from agentsysperf import cli

    def _missing(*_a, **_k):
        raise ImportError(dk._INSTALL_HINT)

    monkeypatch.setattr(dk, "measurement_count", _missing)
    monkeypatch.setattr(dk, "export_parquet", _missing)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli.app, argv)
    assert result.exit_code == 1
    assert "pip install agentsysperf[analytics]" in result.output
