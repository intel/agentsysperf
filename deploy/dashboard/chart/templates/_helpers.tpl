{{- /*
Copyright (C) 2025-2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
*/}}
{{- define "asp-dashboard.name" -}}
{{- default "agentsysperf-dashboard" .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "asp-dashboard.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name (include "asp-dashboard.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{/*
The name of what this release creates OUTSIDE its own namespace: the node-reader
ClusterRole and ClusterRoleBinding, and the launch Role in launch.jobs.namespace. Only the
namespace and release name are unique there, so it is built from them and never from
fullnameOverride, which a deploy may fix: a fixed name made a second dashboard's install
fail on objects the first one owned.
*/}}
{{- define "asp-dashboard.crossNamespaceName" -}}
{{- printf "%s-%s-dashboard" .Release.Namespace .Release.Name -}}
{{- end -}}

{{- define "asp-dashboard.labels" -}}
app.kubernetes.io/name: {{ include "asp-dashboard.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{- define "asp-dashboard.selectorLabels" -}}
app.kubernetes.io/name: {{ include "asp-dashboard.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* The store claim: the existing one if given, else the one this chart creates. */}}
{{- define "asp-dashboard.claimName" -}}
{{- .Values.persistence.existingClaim | default (printf "%s-store" (include "asp-dashboard.fullname" .)) -}}
{{- end -}}
