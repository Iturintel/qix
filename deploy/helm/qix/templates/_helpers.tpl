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

{{/* The pod's RuntimeClass. "auto" (the default) takes the cluster's RuntimeClass "nvidia" when it has one and the pod
asks for a GPU: k3s and the GPU Operator create it, and on k3s a GPU pod without it starts with no GPU. k3s creates the
object even on a node with no NVIDIA runtime, so a pod with gpus=0 (which may land on such a node) gets none. "" sets
none; any other value is used as given. `helm template` cannot read the cluster, so it renders none for "auto". */}}
{{- define "qix.runtimeClassName" -}}
{{- if eq (toString .Values.runtimeClassName) "auto" }}
{{- if and .Values.clusterChecks (gt (int .Values.gpus) 0) }}
{{- if lookup "node.k8s.io/v1" "RuntimeClass" "" "nvidia" }}nvidia{{ end }}
{{- end }}
{{- else }}
{{- .Values.runtimeClassName | default "" }}
{{- end }}
{{- end }}

{{/* How many nodes offer at least `gpus` allocatable nvidia.com/gpu: a number, or "unknown" when the chart cannot
read the cluster (helm template, a client dry run, or clusterChecks=false). */}}
{{- define "qix.gpuNodes" -}}
{{- $nodes := dict }}
{{- if .Values.clusterChecks }}
{{- $nodes = lookup "v1" "Node" "" "" }}
{{- end }}
{{- if not $nodes.items }}unknown
{{- else }}
{{- $n := 0 }}
{{- range $nodes.items }}
{{- $alloc := toString (index (default dict .status.allocatable) "nvidia.com/gpu" | default "0") }}
{{- /* A quantity that is not a plain integer ("1k" for 1000 time-sliced GPUs) is not parsed: such a node counts. */}}
{{- if or (not (regexMatch "^[0-9]+$" $alloc)) (ge (atoi $alloc) (int $.Values.gpus)) }}{{ $n = add1 $n }}{{ end }}
{{- end }}
{{- $n }}
{{- end }}
{{- end }}
