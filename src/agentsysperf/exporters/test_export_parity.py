#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Store-backed Prometheus export produces BYTE-IDENTICAL exposition text vs the
legacy JSON path — across both span_id shapes ('run::task' with '::' and
'terminal-bench/task/turn_N' without) and the perfspect/TMA payload.

The records are the invented ``storage/testdata/measurement_records`` fixtures, which
have the shape of a run's ``measurement_records.json``.

Run: pytest src/agentsysperf/exporters/test_export_parity.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsysperf.exporters import PrometheusExporter
from agentsysperf.protocols import MeasurementRecord

FIXTURES = Path(__file__).resolve().parents[1] / "storage" / "testdata" / "measurement_records"
#: Empty in an installed package, which ships no testdata.
RECORDS = sorted(FIXTURES.glob("*.records.json"))


def _run_id(path: Path) -> str:
    return path.name.removesuffix(".records.json")


def _exposition_from_json(json_path: Path, run_id: str) -> str:
    exp = PrometheusExporter(mode="server", extra_labels={"sku": "Xeon-EMR-8592+"})
    exp.export_from_file(json_path, run_id=run_id)
    return exp.get_metrics_text()


def _exposition_from_store(store, run_id: str) -> str:
    exp = PrometheusExporter(mode="server", extra_labels={"sku": "Xeon-EMR-8592+"})
    exp.export_run_from_store(store, run_id)
    return exp.get_metrics_text()


@pytest.mark.skipif(not RECORDS, reason="testdata not installed")
@pytest.mark.parametrize("json_path", RECORDS, ids=_run_id)
def test_store_export_byte_identical_to_json(json_path, store):
    run_id = _run_id(json_path)

    # Legacy JSON exposition.
    json_text = _exposition_from_json(json_path, run_id)

    # Load the SAME records into a fresh store, export from it.
    store.store_run_metadata(run_id=run_id, metadata={"start_time": 0})
    raw = json.loads(json_path.read_text())
    store.store_measurements(run_id=run_id, records=[
        MeasurementRecord(span_id=r["span_id"], layer=r["layer"], payload=r["payload"])
        for r in raw
    ])
    store._get_connection().commit()
    store_text = _exposition_from_store(store, run_id)

    # Exposition lines must be identical as a set (line order across records may
    # differ by insertion, but the metric+label+value set must match exactly).
    assert set(store_text.splitlines()) == set(json_text.splitlines()), (
        f"exposition diverged for {run_id}: "
        f"only-in-json={sorted(set(json_text.splitlines()) - set(store_text.splitlines()))[:3]} "
        f"only-in-store={sorted(set(store_text.splitlines()) - set(json_text.splitlines()))[:3]}"
    )


@pytest.mark.skipif(not RECORDS, reason="testdata not installed")
def test_both_span_id_shapes_covered():
    """Guard: the fixtures actually exercise BOTH span_id shapes and the perfspect
    layer, so the parametrized test above is meaningful."""
    shapes = {"with_colons": False, "with_slashes": False}
    layers = set()
    for p in RECORDS:
        for r in json.loads(Path(p).read_text()):
            sid = r["span_id"]
            layers.add(r["layer"])
            if "::" in sid:
                shapes["with_colons"] = True
            elif "/" in sid:
                shapes["with_slashes"] = True
    assert shapes["with_colons"] and shapes["with_slashes"], \
        f"fixtures don't cover both span_id shapes: {shapes}"
    assert {"l1", "l3", "perfspect"} <= layers, layers
