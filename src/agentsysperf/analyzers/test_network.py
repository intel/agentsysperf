#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""NetworkLatencyAnalyzer: the four limiters, and the claims it refuses to make.

The load-bearing tests here are the ones that pin *restraint*: the same 40 MB in
the same 30-second phase is a bandwidth finding, a CPU finding, or a latency
finding depending on the wire-busy fraction, the packet shape and the CPU time —
and with no peak-rate basis in the run it must say "unknown" rather than pick.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agentsysperf.analyzers.network import (
    NEGLIGIBLE_TASK_BYTES,
    NetworkLatencyAnalyzer,
)
from agentsysperf.protocols import MeasurementRecord

TASK = "terminal-bench/demo"


def _net(
    phase: str,
    *,
    task: str = TASK,
    rx: int = 0,
    tx: int = 0,
    rx_packets: int = 0,
    tx_packets: int = 0,
    duration_s: float = 1.0,
    baseline: str = "span_open",
    dropped: int = 0,
    errors: int = 0,
) -> MeasurementRecord:
    return MeasurementRecord(
        span_id=f"{task}/{phase}",
        layer="net",
        payload={
            "kind": "governance",
            "node_id": phase,
            "duration_s": duration_s,
            "scope": "environment",
            "baseline": baseline,
            "interfaces": "eth0",
            "rx_bytes": rx,
            "tx_bytes": tx,
            "rx_packets": rx_packets,
            "tx_packets": tx_packets,
            "rx_errors": errors,
            "tx_errors": 0,
            "rx_dropped": dropped,
            "tx_dropped": 0,
        },
    )


def _l1(span: str, *, cpu_time_s: float, duration_us: int, phase: Optional[str] = None):
    payload: Dict[str, Any] = {"cpu_time_s": cpu_time_s, "duration_us": duration_us}
    if phase:
        payload["phase"] = phase
    return MeasurementRecord(span_id=span, layer="l1", payload=payload)


def _bulk(num_bytes: int, duration_s: float, *, phase: str = "admit", **kw):
    """A near-MTU transfer: bytes/1500 packets."""
    return _net(phase, rx=num_bytes, rx_packets=max(1, num_bytes // 1500),
                duration_s=duration_s, **kw)


def _peak(*, phase: str = "commit", **kw):
    """A phase that qualifies as the run's peak-rate basis: 2 MB in 0.5 s = 4 MB/s.

    Deliberately small in *volume* while fast in *rate* — the verdict names the
    phase with the most bytes, so a fat peak-setter would win `dominant` and
    every test below would read as bandwidth-bound.
    """
    return _bulk(2 * 1024 * 1024, 0.5, phase=phase, **kw)


def _one(records: List[MeasurementRecord], analyzer=None):
    results = list((analyzer or NetworkLatencyAnalyzer()).analyze(records))
    assert len(results) == 1, f"expected one verdict, got {[r.verdict for r in results]}"
    return results[0]


# ── Nothing to say ──────────────────────────────────────────────────────────

def test_no_net_records_yields_nothing():
    """A run without the net layer must not produce an empty-ish verdict."""
    assert list(NetworkLatencyAnalyzer().analyze([
        _l1(TASK, cpu_time_s=1.0, duration_us=1_000_000, phase="admit"),
    ])) == []


def test_a_quiet_task_exonerates_the_network():
    r = _one([
        _net("admit", rx=4_000, rx_packets=40, duration_s=12.0),
        _net("commit", rx=2_000, rx_packets=20, duration_s=3.0),
    ])
    assert r.verdict == "network_light"
    assert r.evidence["total_bytes"] == 6_000
    assert any("not a factor" in rec for rec in r.recommendations)


# ── The peak-rate basis, and its absence ────────────────────────────────────

def test_a_short_tiny_read_cannot_set_the_peak_rate():
    """2 KB in 3 ms would 'demonstrate' 5 Gbit/s and make everything look idle."""
    r = _one([
        _net("commit", rx=2_048, rx_packets=2, duration_s=0.003),
        _bulk(40 * 1024 * 1024, 30.0),
    ])
    basis = r.evidence["peak_basis"]
    assert basis is not None
    assert basis["phase"] == "admit", "the qualifying phase must set the basis"


def test_with_no_qualifying_phase_the_split_is_unavailable_not_guessed():
    r = _one([_net("admit", rx=400_000, rx_packets=300, duration_s=20.0)])
    assert r.evidence["peak_basis"] is None
    assert r.evidence["phases"]["admit"]["wire_busy_pct"] is None
    assert r.evidence["phases"]["admit"]["limiter"] == "unknown"
    assert r.verdict.startswith("network_unclassified")
    assert any("no demonstrated rate" in rec for rec in r.recommendations)


def test_the_peak_is_taken_run_wide_across_tasks():
    """One task rarely has enough phases to establish a rate; the link is shared."""
    fast = _bulk(80 * 1024 * 1024, 8.0, task="tb/fast", phase="admit")
    slow = _bulk(20 * 1024 * 1024, 60.0, task="tb/slow", phase="admit")
    results = {r.evidence["task_id"]: r for r in NetworkLatencyAnalyzer().analyze([fast, slow])}
    assert results["tb/fast"].evidence["peak_basis"]["task_id"] == "tb/fast"
    # The slow task is judged against the fast one's demonstrated rate.
    assert results["tb/slow"].evidence["phases"]["admit"]["wire_busy_pct"] < 10


# ── The four limiters ───────────────────────────────────────────────────────

def test_a_phase_that_kept_the_wire_busy_is_bandwidth_bound():
    r = _one([
        _bulk(200 * 1024 * 1024, 20.0, phase="admit"),
        _bulk(190 * 1024 * 1024, 20.0, phase="commit"),
    ])
    assert r.verdict == "network_bandwidth_bound_admit"
    assert r.evidence["phases"]["admit"]["traffic_shape"] == "bulk"
    assert r.evidence["phases"]["admit"]["wire_busy_pct"] >= 60
    assert any("bandwidth-bound" in rec for rec in r.recommendations)


def test_the_peak_setting_phase_does_not_self_certify_at_full_confidence():
    """A run with one qualifying phase makes that phase its own denominator: 100%
    wire-busy is then arithmetic. The finding stands, its confidence must not."""
    r = _one([_bulk(200 * 1024 * 1024, 20.0, phase="commit")])
    assert r.verdict == "network_bandwidth_bound_commit"
    assert r.evidence["phases"]["commit"]["is_peak_basis"] is True
    assert r.evidence["phases"]["commit"]["wire_busy_pct"] == 100.0
    assert r.confidence == 0.6
    assert any("arithmetic, not evidence" in rec for rec in r.recommendations)


def test_a_phase_judged_against_another_phases_rate_keeps_full_confidence():
    """The non-circular case: commit holds the bytes, admit demonstrated the rate
    (60 MB in 2 s = 30 MB/s), so commit's 67% busy is a real comparison."""
    r = _one([
        _bulk(60 * 1024 * 1024, 2.0, phase="admit"),
        _bulk(400 * 1024 * 1024, 20.0, phase="commit"),
    ])
    assert r.evidence["phases"]["commit"]["is_peak_basis"] is False
    assert r.evidence["phases"]["commit"]["wire_busy_pct"] >= 60
    assert r.verdict == "network_bandwidth_bound_commit"
    assert r.confidence == 0.8


def test_an_idle_wire_with_a_busy_harness_is_named_as_harness_overhead():
    """L1's cpu_time_s is the harness process', never the pod's — so the busy-cores
    branch must claim harness overhead, not "the container unpacked the bytes"."""
    records = [
        _peak(),
        _bulk(40 * 1024 * 1024, 60.0, phase="admit"),
        _l1(f"{TASK}/admit", cpu_time_s=48.0, duration_us=60_000_000, phase="admit"),
        _l1(f"{TASK}/commit", cpu_time_s=0.2, duration_us=500_000, phase="commit"),
    ]
    r = _one(records)
    assert r.verdict == "network_harness_cpu_bound_admit"
    assert r.evidence["phases"]["admit"]["harness_cpu_pct_of_phase"] == 80.0
    assert r.evidence["cpu_scope"] == "harness_process"
    assert any("AgentSysPerf process itself" in rec for rec in r.recommendations)


def test_chatty_traffic_on_an_idle_wire_is_latency_limited():
    records = [
        _peak(),
        # 3 MB in 20k small packets: request/response chatter.
        _net("admit", rx=3 * 1024 * 1024, rx_packets=20_000, duration_s=40.0),
        _l1(f"{TASK}/admit", cpu_time_s=2.0, duration_us=40_000_000, phase="admit"),
        _l1(f"{TASK}/commit", cpu_time_s=0.2, duration_us=500_000, phase="commit"),
    ]
    r = _one(records)
    assert r.verdict == "network_latency_limited_admit"
    assert r.evidence["phases"]["admit"]["traffic_shape"] == "chatty"
    assert any("NetworkTelemetry" in rec for rec in r.recommendations), (
        "must point at the measurement that can quantify it, not invent an RTT"
    )


def test_an_idle_wire_and_an_idle_harness_points_inside_the_environment():
    """Bulk-shaped, wire idle, harness idle: the time went inside the pod, and the
    verdict must say that rather than claim a wait it cannot see."""
    records = [
        _peak(),
        _bulk(4 * 1024 * 1024, 60.0, phase="admit"),
        _l1(f"{TASK}/admit", cpu_time_s=1.0, duration_us=60_000_000, phase="admit"),
        _l1(f"{TASK}/commit", cpu_time_s=0.2, duration_us=500_000, phase="commit"),
    ]
    r = _one(records)
    assert r.verdict == "network_environment_bound_admit"
    assert any("inside the environment" in rec for rec in r.recommendations)


def test_without_l1_the_harness_case_cannot_be_distinguished():
    """No CPU time, bulk traffic, idle wire → unknown, not a guess.

    Same fixture as the environment-bound test minus L1: 'the harness was idle'
    and 'nobody watched the harness' must not produce the same verdict.
    """
    r = _one([_peak(), _bulk(4 * 1024 * 1024, 60.0, phase="admit")])
    assert r.evidence["phases"]["admit"]["harness_cpu_pct_of_phase"] is None
    assert r.evidence["phases"]["admit"]["limiter"] == "unknown"
    assert r.verdict == "network_unclassified_admit"


def test_an_l1_record_without_cpu_time_is_unknown_not_zero():
    """A zero-filled cpu_pct would fabricate the environment-bound finding above."""
    records = [
        _peak(),
        _bulk(4 * 1024 * 1024, 60.0, phase="admit"),
        # L1 present but no cpu_time_s (e.g. a system-layer-only payload).
        MeasurementRecord(span_id=f"{TASK}/admit", layer="l1",
                          payload={"duration_us": 60_000_000, "phase": "admit"}),
    ]
    r = _one(records)
    assert r.evidence["phases"]["admit"]["harness_cpu_time_s"] is None
    assert r.evidence["phases"]["admit"]["harness_cpu_pct_of_phase"] is None
    assert r.evidence["phases"]["admit"]["limiter"] == "unknown"
    # The phase is still listed as network-measured — only the CPU cross-check is
    # missing, so it must not land in phases_time_only.
    assert r.evidence["phases_time_only"] == []


# ── Loss outranks everything — once it is real loss ─────────────────────────

def test_real_loss_is_reported_before_any_characterization():
    r = _one([
        _bulk(200 * 1024 * 1024, 20.0, phase="admit"),
        _net("commit", rx=1_000_000, rx_packets=800, duration_s=5.0, dropped=600),
    ])
    assert r.verdict == "network_lossy"
    assert r.confidence == 0.9
    assert r.evidence["total_dropped"] == 600
    assert r.evidence["lossy"] is True
    assert "commit" in r.recommendations[0]
    assert "unreliable" in r.recommendations[0]


def test_a_single_stray_drop_does_not_outrank_the_real_finding():
    """The first hardware run's exact shape: 1 dropped packet in ~9.9k, alongside a
    genuinely bandwidth-bound commit. `network_lossy` on that is a false alarm that
    hides the finding, so both the count floor and the rate floor must hold."""
    r = _one([
        _net("admit", rx=5_700_359, tx=85_427, rx_packets=1_038, tx_packets=835,
             duration_s=6.95, baseline="environment_start", dropped=1),
        _net("commit", rx=34_281_786, tx=252_003, rx_packets=4_831, tx_packets=3_230,
             duration_s=5.10),
    ])
    assert r.verdict == "network_bandwidth_bound_commit"
    assert r.evidence["lossy"] is False
    assert r.evidence["total_dropped"] == 1
    assert r.evidence["loss_rate_pct"] < 0.02
    # Still visible — suppressed from the verdict, not from the report.
    assert any("Trace loss" in rec for rec in r.recommendations)


def test_many_drops_at_a_negligible_rate_are_still_not_a_finding():
    """40 drops sounds alarming; 40 in 4 million packets is a clean link."""
    r = _one([
        _net("admit", rx=6 * 1024 ** 3, rx_packets=4_000_000, duration_s=60.0, dropped=40),
    ])
    assert r.evidence["lossy"] is False
    assert r.verdict != "network_lossy"


# ── Honesty of the report ───────────────────────────────────────────────────

def test_phases_measured_for_time_but_not_for_network_are_named():
    """The reason/act gap is the one a reader would otherwise misread as silence."""
    records = [
        _bulk(200 * 1024 * 1024, 20.0, phase="admit"),
        _l1(f"{TASK}/turn_0_llm", cpu_time_s=0.2, duration_us=8_000_000, phase="reason"),
        _l1(f"{TASK}/turn_0_cmd", cpu_time_s=0.4, duration_us=2_000_000, phase="act"),
    ]
    r = _one(records)
    assert r.evidence["phases_time_only"] == ["reason", "act"]
    assert any("LLM traffic leaves" in rec for rec in r.recommendations)


def test_a_cumulative_baseline_phase_is_flagged_as_not_a_delta():
    r = _one([_bulk(200 * 1024 * 1024, 20.0, phase="admit", baseline="environment_start")])
    assert r.evidence["cumulative_baseline_phases"] == ["admit"]
    assert r.evidence["phases"]["admit"]["baseline"] == "environment_start"


def test_the_scope_note_travels_with_the_evidence():
    """Whoever reads a stored verdict later must see what the bytes exclude."""
    r = _one([_bulk(200 * 1024 * 1024, 20.0)])
    assert "excludes the host-side" in r.evidence["scope_note"]
    assert r.evidence["thresholds"]["calibrated"] is False
    # Both scope caveats the first hardware run surfaced: post-GRO packet sizes
    # (3-4 KB "packets" above the 1500 B MTU) and harness-scoped CPU.
    assert "post-GRO" in r.evidence["packet_note"]
    assert r.evidence["cpu_scope"] == "harness_process"


def test_harness_overhead_is_called_amortizable():
    r = _one([_bulk(200 * 1024 * 1024, 20.0, phase="admit")])
    assert any("amortizable" in rec for rec in r.recommendations)


def test_a_high_packet_rate_is_called_out_as_a_core_cost():
    records = [
        _peak(),
        _net("admit", rx=20 * 1024 * 1024, rx_packets=300_000, duration_s=10.0),
    ]
    r = _one(records)
    assert r.evidence["phases"]["admit"]["packets_per_s"] == 30_000.0
    assert any("packets/s" in rec for rec in r.recommendations)


# ── Shape of the output ─────────────────────────────────────────────────────

def test_one_verdict_per_task_keyed_by_span_id():
    """analyzer_verdicts is unique on (run, task, analyzer): the key must differ."""
    results = list(NetworkLatencyAnalyzer().analyze([
        _bulk(200 * 1024 * 1024, 20.0, task="tb/a"),
        _bulk(200 * 1024 * 1024, 20.0, task="tb/b"),
    ]))
    assert sorted(r.span_id for r in results) == ["tb/a", "tb/b"]
    assert all(r.analyzer_name == "network_latency" for r in results)


def test_phases_are_reported_in_pipeline_order():
    r = _one([
        _bulk(10 * 1024 * 1024, 4.0, phase="commit"),
        _bulk(200 * 1024 * 1024, 20.0, phase="admit"),
    ])
    assert list(r.evidence["phases"]) == ["admit", "commit"]
    assert r.evidence["phases_measured"] == ["admit", "commit"]


def test_task_id_survives_a_slash_in_the_task_name():
    r = _one([_bulk(200 * 1024 * 1024, 20.0, task="terminal-bench/tricky/name")])
    assert r.evidence["task_id"] == "terminal-bench/tricky/name"
    assert r.evidence["dominant_phase"] == "admit"


def test_per_turn_spans_are_bucketed_by_node_id_not_dropped():
    """With phases_only=False the probe emits cmd_N spans; they must still count."""
    rec = MeasurementRecord(
        span_id=f"{TASK}/turn_0_cmd", layer="net",
        payload={"node_id": "cmd_0", "duration_s": 2.0, "baseline": "span_open",
                 "interfaces": "eth0", "rx_bytes": 5 * 1024 * 1024, "rx_packets": 4_000},
    )
    r = _one([rec])
    assert r.evidence["task_id"] == TASK
    assert "cmd_0" in r.evidence["phases"]


def test_missing_payload_keys_do_not_raise():
    """Analyzers must be defensive, not brittle, about payload shape."""
    rec = MeasurementRecord(span_id=f"{TASK}/admit", layer="net", payload={"node_id": "admit"})
    r = _one([rec])
    assert r.evidence["total_bytes"] == 0
    assert r.verdict == "network_light"


def test_the_negligible_threshold_is_the_documented_one():
    """Guards against a silent threshold drift changing published verdicts."""
    r = _one([_net("admit", rx=NEGLIGIBLE_TASK_BYTES - 1, rx_packets=200, duration_s=5.0)])
    assert r.verdict == "network_light"


# ── Persistence: the net layer and its verdicts need no schema change ───────

def test_net_records_and_verdicts_persist_without_a_migration(store):
    """The whole feature rides the existing tables with no schema change.

    ``measurements.layer`` is free text beside a JSON payload, and
    ``analyzer_verdicts`` stores evidence/recommendations as JSON — so a new
    layer and a new analyzer add rows, not columns. This test is the claim: if
    someone later promotes a net column, it fails here first.
    """
    records = [_peak(), _bulk(40 * 1024 * 1024, 60.0, phase="admit")]
    verdicts = list(NetworkLatencyAnalyzer().analyze(records))
    store.persist_run(
        run_id="run", metadata={"start_time": 0}, records=records, verdicts=verdicts,
    )

    stored = {(m["span_id"], m["layer"]): m for m in store.query_measurements("run")}
    assert len(stored) == 2
    admit = stored[(f"{TASK}/admit", "net")]
    assert admit["payload"] == records[1].payload, "payload must round-trip byte-equal"
    assert admit["task_id"] == f"{TASK}/admit"
    # duration_s, not duration_us: the promoted timing column belongs to L1, which
    # already times these spans. A net row must leave every promoted column NULL.
    promoted = store._get_connection().execute(
        "SELECT duration_us, cpu_time_s, cpu_pct_mean FROM measurements "
        "WHERE run_id='run' AND layer='net'"
    ).fetchall()
    cols = ("duration_us", "cpu_time_s", "cpu_pct_mean")  # by key: sqlite3.Row and dict_row agree
    assert all(all(row[c] is None for c in cols) for row in promoted), promoted

    (row,) = store.query_verdicts("run", analyzer_name="network_latency")
    assert row["task_id"] == TASK, "task_id comes from AnalysisResult.span_id"
    assert row["verdict"] == verdicts[0].verdict
    assert row["evidence"]["phases"]["admit"]["total_bytes"] == 40 * 1024 * 1024
    assert row["evidence"]["scope_note"] == verdicts[0].evidence["scope_note"]
    assert row["recommendations"] == list(verdicts[0].recommendations)


def test_two_tasks_persist_as_two_verdict_rows(store):
    """(run_id, task_id, analyzer_name) is UNIQUE: a run-scoped verdict would
    have upserted the second task on top of the first."""
    records = [
        _bulk(200 * 1024 * 1024, 20.0, task="tb/a"),
        _bulk(8 * 1024 * 1024, 20.0, task="tb/b"),
    ]
    store.persist_run(
        run_id="run", metadata={"start_time": 0}, records=records,
        verdicts=list(NetworkLatencyAnalyzer().analyze(records)),
    )
    rows = store.query_verdicts("run", analyzer_name="network_latency")
    assert sorted(r["task_id"] for r in rows) == ["tb/a", "tb/b"]
