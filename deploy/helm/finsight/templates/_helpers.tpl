{{- define "finsight.labels" -}}
app.kubernetes.io/name: finsight
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/* Usage: include "finsight.selector" (dict "root" . "component" "backend") */}}
{{- define "finsight.selector" -}}
app.kubernetes.io/name: finsight
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end }}
