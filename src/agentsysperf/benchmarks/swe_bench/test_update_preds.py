#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The SWE-bench predictions file keeps every instance it has seen.

``_update_preds`` used to replace a file that did not parse with ``{}``, so one
half-written file silently cost every earlier instance's prediction.
"""
import json
import logging

from agentsysperf.benchmarks.swe_bench.adapter import _update_preds


def test_predictions_accumulate(tmp_path):
    preds = tmp_path / "preds.json"
    _update_preds(preds, "a", "m", "patch-a")
    _update_preds(preds, "b", "m", "patch-b")
    data = json.loads(preds.read_text())
    assert sorted(data) == ["a", "b"]
    assert data["b"] == {"model_name_or_path": "m", "instance_id": "b", "model_patch": "patch-b"}
    assert [p.name for p in tmp_path.iterdir()] == ["preds.json"]   # no temp file left


def test_an_unreadable_file_is_kept_not_dropped(tmp_path, caplog):
    preds = tmp_path / "preds.json"
    preds.write_text('{"a": {"model_patch": "patch-a"')                # cut off mid-write
    with caplog.at_level(logging.WARNING):
        _update_preds(preds, "b", "m", "patch-b")
    assert sorted(json.loads(preds.read_text())) == ["b"]
    (kept,) = tmp_path.glob("preds.json.unreadable-*")
    assert kept.read_text() == '{"a": {"model_patch": "patch-a"'
    assert "does not parse" in caplog.text and kept.name in caplog.text
