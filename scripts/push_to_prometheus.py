#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Push AgentSysPerf measurements to the Pushgateway and emit the Grafana dashboard.

Two outputs:
  1. POST metrics from a run's measurement_records.json to the Pushgateway.
  2. Write the Grafana dashboard JSON (raw `generate()` form, which is what
     Grafana *file provisioning* expects -- NOT save()'s API envelope) into
     monitoring/grafana/dashboards/ so the stack auto-loads it.

Usage:
    python scripts/push_to_prometheus.py \
        [--records /tmp/agentsysperf_results/measurement_records.json] \
        [--run-id simple_demo] \
        [--pushgateway http://localhost:9091]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from agentsysperf.exporters import GrafanaDashboardGenerator, PrometheusExporter
import tempfile

# Scratch root for run artifacts. gettempdir() honours TMPDIR and falls
# back to "/tmp", so this resolves to the same paths as the hardcoded
# /tmp literals it replaced while no longer pinning output to a
# world-writable directory on systems that configure TMPDIR elsewhere.
_TMP = tempfile.gettempdir()

DASHBOARD_DIR = REPO / "monitoring" / "grafana" / "dashboards"


def local_sku() -> str:
    """CPU model of THIS box, for the `sku` label.

    This was hardcoded to "Xeon-EMR-8592+" and stamped onto every series, so on
    the GNR cluster every panel advertised the wrong part. Read it instead —
    a label nobody can verify is worse than no label. Override with --sku when
    the measured node is not the one running this script.
    """
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def emit_dashboard() -> Path:
    """Write the dashboard in the bare form Grafana file-provisioning loads."""
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    out = DASHBOARD_DIR / "agentsysperf_dashboard.json"
    dashboard = GrafanaDashboardGenerator(
        datasource="Prometheus",
        title="AgentSysPerf Benchmark Dashboard",
    ).generate()
    out.write_text(json.dumps(dashboard, indent=2))
    print(f"[dashboard] wrote {out.relative_to(REPO)} ({out.stat().st_size} bytes)")
    return out


def push_from_store(run_id: str, pushgateway: str, dsn: str | None, sku: str) -> int:
    """Push a run's metrics by reading the canonical ResultStore (opt-in).

    Reuses export_run_from_store, so the exposition text is byte-identical to the
    JSON path — same metric names, labels, task_id/workload derivation, and the
    phase rollup from verdicts/spans. The legacy --records JSON path stays the
    DEFAULT; this is opt-in via --from-store until the parity gate
    (scripts/verify_backfill_parity.py) passes and start.sh flips.
    """
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store
    store = open_store(dsn or store_dsn(), read_only=True)
    exporter = PrometheusExporter(
        mode="push",
        pushgateway_url=pushgateway,
        extra_labels={"sku": sku},
    )
    exporter.export_run_from_store(store, run_id)
    store.close()
    text = exporter.get_metrics_text()
    print(f"[push] store run {run_id!r} -> {len(text.splitlines())} metric lines "
          f"({len(text)} bytes) -> {pushgateway} (job=agentsysperf)")
    return 0


def push(records_path: Path, run_id: str, pushgateway: str, sku: str) -> int:
    if not records_path.exists():
        print(f"[push] ERROR: records file not found: {records_path}", file=sys.stderr)
        print("       Generate one with: python run_simple_benchmark.py", file=sys.stderr)
        return 1

    n = len(json.loads(records_path.read_text()))
    exporter = PrometheusExporter(
        mode="push",
        pushgateway_url=pushgateway,
        extra_labels={"sku": sku},
    )
    exporter.export_from_file(records_path, run_id=run_id)

    # If the run's SQLite store sits alongside the records file — or, failing
    # that, a store is configured — also export the per-phase rollup (time
    # breakdown + execution_hw) and per-step tokens/cost that live in
    # analyzer_verdicts / spans — not in measurement_records.json. The run's own
    # file first: a configured DSN does not hold a run that wrote beside itself.
    from agentsysperf.home import store_dsn
    sidecar = records_path.parent / "agentsysperf_results.db"
    dsn = str(sidecar) if sidecar.exists() else store_dsn()
    phase_note = ""
    if dsn:
        try:
            from agentsysperf.storage import open_store
            store = open_store(dsn, read_only=True)
            verdicts = store.query_verdicts(run_id, analyzer_name="breakdown")
            spans = store.query_spans(run_id)
            store.close()
            exporter.export_phase_metrics(
                run_id=run_id, breakdown_verdicts=verdicts, spans=spans,
            )
            phase_note = f", +phase metrics ({len(verdicts)} verdicts, {len(spans)} spans)"
        except Exception as e:  # phase metrics are best-effort
            phase_note = f", phase metrics skipped ({type(e).__name__})"

    text = exporter.get_metrics_text()
    print(f"[push] {n} records -> {len(text.splitlines())} metric lines "
          f"({len(text)} bytes) -> {pushgateway} (job=agentsysperf, run_id={run_id}){phase_note}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path,
                    default=Path(f"{_TMP}/agentsysperf_results/measurement_records.json"))
    ap.add_argument("--run-id", default="simple_demo")
    ap.add_argument("--pushgateway", default="http://localhost:9091")
    ap.add_argument("--dashboard-only", action="store_true",
                    help="Only emit the dashboard JSON, skip pushing metrics.")
    ap.add_argument("--from-store", action="store_true",
                    help="Read metrics from the canonical ResultStore instead of "
                         "the --records JSON file (opt-in; JSON is still the default).")
    ap.add_argument("--store-dsn", default=None,
                    help="Optional store DSN/URL for --from-store (else $AGENTSYSPERF_HOME).")
    ap.add_argument("--sku", default=None,
                    help="Value for the `sku` label (default: this host's CPU model).")
    args = ap.parse_args()

    sku = args.sku or local_sku()
    emit_dashboard()
    if args.dashboard_only:
        return 0
    if args.from_store:
        return push_from_store(args.run_id, args.pushgateway, args.store_dsn, sku)
    return push(args.records, args.run_id, args.pushgateway, sku)


if __name__ == "__main__":
    raise SystemExit(main())
