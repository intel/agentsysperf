#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Prometheus text parser on the synthetic vLLM / DCGM expositions."""

from __future__ import annotations

import math

import pytest

from agentsysperf.measurements.vllm_serving.conftest import TESTDATA, fixture_text
from agentsysperf.measurements.vllm_serving.exposition import parse, parse_types

FIXTURES = sorted(p.name for p in TESTDATA.glob("*.metrics.txt"))


def test_all_six_fixtures_are_present():
    assert len(FIXTURES) == 6


@pytest.mark.parametrize("name", FIXTURES)
def test_every_sample_line_parses(name):
    text = fixture_text(name)
    expected = sum(1 for ln in text.splitlines() if ln.strip() and not ln.startswith("#"))
    samples = parse(text)
    assert len(samples) == expected        # == grep -vc '^#' on the file
    assert all(isinstance(s.value, float) for s in samples)


def test_inf_buckets_and_created_samples():
    s = parse(fixture_text("vllm_gpu_synthetic.metrics.txt"))
    inf = [x for x in s if x.name == "vllm:time_to_first_token_seconds_bucket"
           and x.labels["le"] == "+Inf"]
    assert len(inf) == 1 and inf[0].value == 1200.0
    assert any(x.name == "vllm:prompt_tokens_created" for x in s)
    assert math.isinf(float(inf[0].labels["le"]))


def test_types_are_read():
    t = parse_types(fixture_text("vllm_gpu_synthetic.metrics.txt"))
    assert t["vllm:prompt_tokens_total"] == "counter"
    assert t["vllm:time_to_first_token_seconds"] == "histogram"
    assert t["vllm:kv_cache_usage_perc"] == "gauge"
    assert parse_types(fixture_text("dcgm_synthetic.metrics.txt"))[
        "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION"] == "counter"


def test_escaped_label_values_and_special_values():
    text = (
        '# HELP m a metric\n'
        'm{a="x\\"y",b="back\\\\slash",c="line\\nbreak",d="comma, }brace"} 1.5 1700000000000\n'
        'n +Inf\n'
        'o{} -Inf\n'
        'p NaN\n'
        'q{le="0.5",} 2e+03\n'
    )
    s = parse(text)
    assert s[0].labels == {"a": 'x"y', "b": "back\\slash", "c": "line\nbreak",
                           "d": "comma, }brace"}
    assert s[0].value == 1.5                     # trailing timestamp ignored
    assert math.isinf(s[1].value) and s[1].value > 0
    assert math.isinf(s[2].value) and s[2].value < 0 and s[2].labels == {}
    assert math.isnan(s[3].value)
    assert s[4].labels == {"le": "0.5"} and s[4].value == 2000.0


def test_a_malformed_line_raises():
    with pytest.raises(ValueError):
        parse('m{a="unterminated} 1\n')
    with pytest.raises(ValueError):
        parse("m\n")


def test_fixtures_match_their_pinned_sha256():
    import hashlib
    import json
    manifest = json.loads((TESTDATA / "MANIFEST.json").read_text())
    assert manifest["scope"] == "synthetic"
    for entry in manifest["files"]:
        data = (TESTDATA / entry["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["file"]
    listed = {e["file"] for e in manifest["files"]} | {"MANIFEST.json"}
    assert listed == {p.name for p in TESTDATA.iterdir()}
