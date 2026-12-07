{{/* The chart's short name. */}}
{{- define "qix.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/* The name of every object: the release name, or release-chart when the release name does not hold the chart's. */}}
{{- define "qix.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "qix.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "qix.selectorLabels" -}}
app.kubernetes.io/name: {{ include "qix.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/* Labels without the Service's selector: for objects the Service must not select. */}}
{{- define "qix.commonLabels" -}}
helm.sh/chart: {{ include "qix.chart" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "qix.labels" -}}
{{ include "qix.commonLabels" . }}
{{ include "qix.selectorLabels" . }}
{{- end }}

{{/* The image reference: the tag defaults to "<appVersion>-cu12", the tag the release workflow pushes. */}}
{{- define "qix.image" -}}
{{- $tag := .Values.image.tag | default (printf "%s-cu12" .Chart.AppVersion) }}
{{- printf "%s:%s" .Values.image.repository $tag }}
{{- end }}

{{/* The claim the pod mounts at /cache. */}}
{{- define "qix.cacheClaim" -}}
{{- .Values.cache.persistence.existingClaim | default (printf "%s-cache" (include "qix.fullname" .)) }}
{{- end }}

{{/* Stop at render time on values that cannot work. */}}
{{- define "qix.validate" -}}
{{- if not .Values.model }}
{{- fail "Set the model to serve: --set model=<Hugging Face id or path>, for example --set model=Qwen/Qwen2.5-7B-Instruct" }}
{{- end }}
{{- if lt (int .Values.gpus) 0 }}
{{- fail "gpus must be 0 or more" }}
{{- end }}
{{- if and (gt (int .Values.replicaCount) 1) .Values.cache.persistence.enabled (not .Values.cache.persistence.existingClaim) (has "ReadWriteOnce" .Values.cache.persistence.accessModes) (not (has "ReadWriteMany" .Values.cache.persistence.accessModes)) }}
{{- fail "replicaCount > 1 needs a cache claim every pod can mount: set cache.persistence.accessModes to [ReadWriteMany] with a StorageClass that supports it, or cache.persistence.enabled=false" }}
{{- end }}
{{- end }}
