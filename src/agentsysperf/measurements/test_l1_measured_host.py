#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Both L1 layers must name the box they sampled.

Neither can ever name the *executing* node — l1_subspan reads the harness
process's own psutil counters and l1_system reads the local /proc — so the point
of the tag is that a reader of the store can tell "the driver" from "the sampler
forgot", which an untagged row cannot express.
"""
from __future__ import annotations

import socket

from agentsysperf.measurements.l1_system import L1SystemMeasurement
from agentsysperf.measurements.l1_subspan import L1SubSpanMeasurement
from agentsysperf.runner import RunContext, track_span


def test_l1_system_records_the_sampling_host_and_its_scope(tmp_path):
    probe = L1SystemMeasurement(sample_interval_s=0.02)
    with RunContext(measurements=[probe], output_dir=tmp_path) as ctx:
        with track_span(ctx, "task/cell", kind="synthetic_cpu", node_id="linalg"):
            import time
            time.sleep(0.15)  # must outlast one sample interval or no record
    records = [r for r in ctx.records if r.layer == "l1_system"]
    assert records, "sampler produced no window"
    for rec in records:
        assert rec.payload["measured_host"] == socket.gethostname()
        assert rec.payload["measured_scope"] == "node"


def test_l1_subspan_records_the_harness_process_scope(tmp_path):
    probe = L1SubSpanMeasurement()
    with RunContext(measurements=[probe], output_dir=tmp_path) as ctx:
        with track_span(ctx, "task/one", kind="synthetic_cpu", node_id="linalg"):
            sum(range(10_000))
    (rec,) = [r for r in ctx.records if r.layer == "l1"]
    assert rec.payload["measured_host"] == socket.gethostname()
    # Named distinctly from l1_system's "node": these are one process's counters,
    # so they are not the node's load even though they were sampled on it.
    assert rec.payload["measured_scope"] == "harness_process"


def test_a_lone_span_reports_one_span_thread(tmp_path):
    """"harness_process" scope is only as good as the process being one task's."""
    import time

    with RunContext(measurements=[L1SubSpanMeasurement()], output_dir=tmp_path) as ctx:
        with track_span(ctx, "task/alone", kind="synthetic_cpu", node_id="linalg"):
            time.sleep(0.15)  # must outlast a sampler tick or nothing is recorded
    (rec,) = [r for r in ctx.records if r.layer == "l1"]
    assert rec.payload["peak_concurrent_span_threads"] == 1


def test_sibling_task_spans_are_marked_as_sharing_the_process(tmp_path, caplog):
    """Two concurrent tasks get ONE process CPU number, credited in full to each.

    This is the defect the count exists to expose: `PsutilSampler` folds
    `proc.cpu_percent()` into every active span, so with two tasks in flight both
    l1 records report the union of both tasks' work. Nothing in the payload said
    so, and `attribution_refusal` now reads this field.
    """
    import threading
    import time

    both_open = threading.Barrier(2, timeout=10)

    def task(name: str) -> None:
        with track_span(ctx, f"task/{name}", kind="synthetic_cpu", node_id=name):
            both_open.wait()          # neither span closes before the other opens
            time.sleep(0.15)

    with caplog.at_level("WARNING", logger="agentsysperf.runner"):
        with RunContext(measurements=[L1SubSpanMeasurement()], output_dir=tmp_path) as ctx:
            threads = [threading.Thread(target=task, args=(n,)) for n in ("a", "b")]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)

    recs = [r for r in ctx.records if r.layer == "l1"]
    assert len(recs) == 2
    for rec in recs:
        assert rec.payload["peak_concurrent_span_threads"] == 2
    # Said at run time too: the analysis that reads the refusal may be days later.
    warnings = [
        r for r in caplog.records if "hold an open span at once" in r.getMessage()
    ]
    assert len(warnings) == 1, "expected exactly one warning, not one per tick"
