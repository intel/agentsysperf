{{- /*
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
*/ -}}

{{- define "agentsysperf.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "agentsysperf.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name (include "agentsysperf.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{/*
The run Job's name, <fullname>-<revision>: a Job's spec is immutable, so each revision
needs its own. The Job controller copies the name into its pods' job-name label, whose
value may hold 63 characters, so fullname gives up what the revision needs.
*/}}
{{- define "agentsysperf.jobName" -}}
{{- $rev := printf "-%d" (int .Release.Revision) -}}
{{- printf "%s%s" (include "agentsysperf.fullname" . | trunc (int (sub 63 (len $rev))) | trimSuffix "-") $rev -}}
{{- end -}}

{{/*
`managed-by: agentsysperf` rather than Helm: the hand-written manifests all carry it and
some tooling selects on it, so the chart keeps the same selector working.
*/}}
{{- define "agentsysperf.labels" -}}
app.kubernetes.io/name: {{ include "agentsysperf.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
app.kubernetes.io/managed-by: agentsysperf
{{- end -}}

{{/*
The name of an object this release creates OUTSIDE its own namespace: the node-reader
ClusterRole and ClusterRoleBinding, and the balloon-reader Role and RoleBinding in
rbac.balloonPolicy.namespace. Only the namespace and the release name are unique there,
so it is built from them, never from fullnameOverride: <namespace>-<release>-driver-<suffix>,
as the dashboard chart's asp-dashboard.crossNamespaceName. Kept to 63 characters: a longer
name keeps the suffix and as much of the rest as fits, and a hash of the whole name keeps
two long names that share a prefix apart. Call with (list . "<suffix>").
*/}}
{{- define "agentsysperf.crossNamespaceName" -}}
{{- $ctx := index . 0 -}}
{{- $suffix := index . 1 -}}
{{- $base := printf "%s-%s-driver" $ctx.Release.Namespace $ctx.Release.Name -}}
{{- $name := printf "%s-%s" $base $suffix -}}
{{- if le (len $name) 63 -}}
{{- $name -}}
{{- else -}}
{{- $keep := int (sub 63 (add (len $suffix) 10)) -}}
{{- printf "%s-%s-%s" ($base | trunc $keep | trimSuffix "-") (sha256sum $name | trunc 8) $suffix -}}
{{- end -}}
{{- end -}}

{{- define "agentsysperf.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "agentsysperf.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{/*
The results claim name, so the Job and the PVC template cannot disagree about it.
*/}}
{{- define "agentsysperf.resultsClaim" -}}
{{- if .Values.persistence.results.existingClaim -}}
{{- .Values.persistence.results.existingClaim -}}
{{- else -}}
{{- printf "%s-results" (include "agentsysperf.fullname" .) -}}
{{- end -}}
{{- end -}}

{{- define "agentsysperf.harborCacheClaim" -}}
{{- if .Values.persistence.harborCache.existingClaim -}}
{{- .Values.persistence.harborCache.existingClaim -}}
{{- else -}}
{{- printf "%s-harbor-cache" (include "agentsysperf.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
Name of the bundled PostgreSQL objects (StatefulSet, Service, Secret). Only rendered
when postgresql.deploy is true.
*/}}
{{- define "agentsysperf.postgresName" -}}
{{- printf "%s-postgresql" (include "agentsysperf.fullname" .) -}}
{{- end -}}

{{/*
Resolve the PostgreSQL result-store URL — what the driver's AGENTSYSPERF_STORE_URL is
set to when one is configured:
  * postgresql.deploy=true  -> the Postgres this chart brings up (standalone, no
    toolkit); the URL is derived from the bundled service + auth so the two cannot
    drift apart. It carries no password: job.yaml sets PGPASSWORD from the bundled
    server's Secret, which libpq reads, so the password stays out of the pod spec.
  * postgresql.deploy=false -> postgresql.url verbatim (point it at an existing
    server such as the toolkit's pgvector).
Empty output means neither was provided; job.yaml then sets no URL and the driver
writes its local SQLite store.
*/}}
{{- define "agentsysperf.postgresUrl" -}}
{{- if .Values.postgresql.deploy -}}
{{- $pg := .Values.postgresql -}}
postgresql://{{ $pg.auth.username }}@{{ include "agentsysperf.postgresName" . }}:5432/{{ $pg.auth.database }}
{{- else -}}
{{- .Values.postgresql.url -}}
{{- end -}}
{{- end -}}

{{/*
Task-pod placement: {"nodes", "placement", "pool", "source"} from `streams` and the
contract's data. streams.nodes wins, else AGENTSYSPERF_SANDBOX_NODES, else none (the
driver's own node); placement is derived from the node count unless set; the gate's
pool likewise. One definition, so the Job and its NOTES cannot describe different runs.
Call with (dict "streams" .Values.streams "cluster" <contract data or dict>).
*/}}
{{- define "agentsysperf.taskPlacement" -}}
{{- $s := .streams -}}
{{- $nodes := $s.nodes | default list -}}
{{- $src := "streams.nodes" -}}
{{- if not $nodes -}}
{{- $nodes = fromJsonArray (get .cluster "AGENTSYSPERF_SANDBOX_NODES" | default "[]") -}}
{{- $src = ternary "the contract's AGENTSYSPERF_SANDBOX_NODES" "" (gt (len $nodes) 0) -}}
{{- end -}}
{{- $placement := $s.placement | default (ternary "spread" "pinned" (gt (len $nodes) 1)) -}}
{{- $pool := $s.pool | default (get .cluster "AGENTSYSPERF_SANDBOX_POOL") | default "" -}}
{{- toJson (dict "nodes" $nodes "placement" $placement "pool" $pool "source" $src) -}}
{{- end -}}

{{/*
A `run` Job's args: run.args, and the model a preset falls back to. When run.defaultModel
is set and run.args names no --model, `--model` is appended with the contract's
AGENTSYSPERF_LLM_MODEL (the model the cluster's gateway serves) when it has one, else
run.defaultModel. One definition, so the Job and its NOTES cannot run different commands.
Call with (dict "run" .Values.run "cluster" <contract data or dict>).
*/}}
{{- define "agentsysperf.runArgs" -}}
{{- $args := .run.args | default list -}}
{{- $named := false -}}
{{- range $args -}}
{{- if or (eq (toString .) "--model") (hasPrefix "--model=" (toString .)) -}}{{- $named = true -}}{{- end -}}
{{- end -}}
{{- if and .run.defaultModel (not $named) -}}
{{- $args = concat $args (list "--model" (get .cluster "AGENTSYSPERF_LLM_MODEL" | default .run.defaultModel)) -}}
{{- end -}}
{{- toJson $args -}}
{{- end -}}
