#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# (Re)create the ConfigMaps the toolkit Grafana's dashboard sidecar loads the
# agentsysperf dashboards from:
#   asp-grafana-dashboard  agentsysperf_dashboard.json (uid agentsysperf-main) — per-run
#                          metrics `agentsysperf run` pushes when AGENTSYSPERF_PUSHGATEWAY
#                          is set; the Streamlit UI's Grafana link opens this one.
#   asp-grafana-streams    asp_streams_compare.json — run-streams Docker-vs-Kubernetes
#                          aggregates from scripts/run-streams/push_ladder_aggregates.py.
#
# The kube-prometheus-stack sidecar (observability-grafana, container
# grafana-sc-dashboard) watches ConfigMaps labelled grafana_dashboard=1 in ALL
# namespaces, so the map lives next to the Pushgateway in agent-sysperf.
# create --dry-run | apply makes this idempotent: a rerun replaces the JSON.
#
#   deploy/observability/asp-grafana-dashboards.sh
#
set -euo pipefail
cd "$(dirname "$0")/../.."

for pair in asp-grafana-dashboard:agentsysperf_dashboard.json asp-grafana-streams:asp_streams_compare.json; do
  kubectl -n agent-sysperf create configmap "${pair%%:*}" \
      --from-file="${pair#*:}=monitoring/grafana/dashboards/${pair#*:}" \
      --dry-run=client -o yaml \
    | kubectl label --local -f - grafana_dashboard=1 -o yaml \
    | kubectl apply -f -
done
