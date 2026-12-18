import { useState, useMemo } from "react"
import { getBaseUrl, type EvalMetricMetadata } from "@/lib/api-client"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"
import { EditableTitle } from "@/components/editable-title"
import { useEntityNamesStore } from "@/stores/entity-names-store"
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible"
import { ChevronDown, XCircle, AlertCircle, ArrowRight, X, Database, ExternalLink, Trash2, GraduationCap, RotateCcw } from "lucide-react"
import { Link, useNavigate } from "react-router"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { LogViewer } from "@/components/log-viewer"
import { JsonTreeViewer } from "@/components/json-tree-viewer"
import { ModelCheckWarnings } from "@/components/model-check-warnings"
import { StatusBadge } from "./status-badge"
import { JobTypeBadge } from "./job-type-badge"
import { TrainingMetricsChart } from "./training-metrics-chart"
import { BenchmarkResults } from "./benchmark-results"
import { formatDuration } from "../lib/format"
import { formatDate } from "@/lib/utils"
import { useCancelJob, useDeleteJob, useRetryJob, useJobLogs, useJobMlflowMetrics, useEvalResults } from "../api/use-jobs"
import { useDatasets } from "@/features/datasets/api/use-datasets"
import { useModels } from "@/features/models/api/use-models"
import { DeleteEntityDialog } from "@/components/delete-entity-dialog"
import type { Job } from "@/types/api"
import { useResolvedConfig } from "@/lib/use-resolved-config"
import { useEvalHubUrl } from "@/lib/eval-hub-link"

function formatJobError(raw: string): { summary: string; isTruncated: boolean } {
  if (raw.length > 200) {
    return { summary: raw.slice(0, 200) + "…", isTruncated: true }
  }
  return { summary: raw, isTruncated: false }
}

function NoScoresCard({ detail }: { detail: string }) {
  return (
    <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm">
      <p className="font-medium">No scores</p>
      <p className="text-muted-foreground mt-1">{detail}</p>
    </div>
  )
}

interface JobDetailPanelProps {
  job: Job | null
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function JobDetailPanel({ job, open, onOpenChange }: JobDetailPanelProps) {
  const cancelMutation = useCancelJob()
  const deleteMutation = useDeleteJob()
  const retryMutation = useRetryJob()
  const [cancelDialogOpen, setCancelDialogOpen] = useState(false)
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false)
  const [retryDialogOpen, setRetryDialogOpen] = useState(false)
  const { getName, setName } = useEntityNamesStore()
  // Same query (and cache entry) as the Eval Results tab.
  const hubDone =
    job?.execution_owner === "evalhub" && ["succeeded", "failed", "cancelled"].includes(job.status)
  const { data: hubResults } = useEvalResults(job?.id ?? null, open && hubDone)
  const evalHubUrl = useEvalHubUrl()(hubResults?.evalhub)

  if (!open) return null

  const canCancel = job ? ["queued", "provisioning", "running"].includes(job.status) && !job.cancel_requested : false
  const canDelete = job ? ["succeeded", "failed", "cancelled"].includes(job.status) : false
  // Retry/rerun is available for every job type that can be mirrored forward
  // (SDG, training, eval — not serve), always behind a confirmation step.
  const canRetry =
    job != null &&
    ["sdg", "training", "eval"].includes(job.type) &&
    ["failed", "cancelled"].includes(job.status)

  function handleCancel() {
    cancelMutation.mutate(job!.id)
    setCancelDialogOpen(false)
  }

  function handleRetry() {
    retryMutation.mutate(job!.id, { onSuccess: () => setRetryDialogOpen(false) })
  }

  function handleDelete() {
    deleteMutation.mutate(job!.id, {
      onSuccess: () => {
        setDeleteDialogOpen(false)
        onOpenChange(false)
      },
    })
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent variant="panel" showCloseButton={false} className="!max-w-[900px] !w-[900px] !h-[80vh] flex flex-col !gap-0 p-0 overflow-hidden rounded-xl">
        {!job ? (
          <div className="flex flex-1 items-center justify-center">
            <div className="flex flex-col items-center gap-3 text-muted-foreground">
              <div className="h-5 w-5 animate-spin rounded-full border-2 border-current border-t-transparent" />
              <span className="text-sm">Loading job details...</span>
            </div>
          </div>
        ) : (<>
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <DialogTitle asChild>
              <EditableTitle
                value={getName(job.id) || (job.metadata?.name as string) || job.id}
                className="text-base font-semibold"
                onSave={(newName) => setName(job.id, newName)}
              />
            </DialogTitle>
            <div className="flex items-center gap-2 shrink-0">
              <JobTypeBadge type={job.type} />
              <StatusBadge status={job.status} />
              {job.cancel_requested && ["queued", "provisioning", "running"].includes(job.status) && (
                <span className="text-xs text-muted-foreground">Cancellation requested</span>
              )}
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {job.mlflow_run_id && (
              <Button variant="outline" size="sm" asChild>
                <a
                  href={`${getBaseUrl()}/mlflow/#/runs/${job.mlflow_run_id}`}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <ExternalLink className="mr-1 h-3.5 w-3.5" />
                  View in MLflow
                </a>
              </Button>
            )}
            {evalHubUrl && (
              <Button variant="outline" size="sm" asChild>
                <a href={evalHubUrl} target="_blank" rel="noopener noreferrer">
                  <ExternalLink className="mr-1 h-3.5 w-3.5" />
                  View in Eval Hub
                </a>
              </Button>
            )}
            {canCancel && (
              <Dialog open={cancelDialogOpen} onOpenChange={setCancelDialogOpen}>
                <DialogTrigger asChild>
                  <Button variant="destructive" size="sm">
                    <XCircle className="mr-1 h-4 w-4" />
                    Cancel Job
                  </Button>
                </DialogTrigger>
                <DialogContent>
                  <DialogHeader>
                    <DialogTitle>Cancel Job</DialogTitle>
                    <DialogDescription>
                      Are you sure you want to cancel this job? This action cannot be undone.
                    </DialogDescription>
                  </DialogHeader>
                  <DialogFooter>
                    <Button variant="outline" onClick={() => setCancelDialogOpen(false)}>
                      Keep Running
                    </Button>
                    <Button variant="destructive" onClick={handleCancel}>
                      Cancel Job
                    </Button>
                  </DialogFooter>
                </DialogContent>
              </Dialog>
            )}
            {canDelete && (
              <>
                {canRetry && (
                  <Dialog open={retryDialogOpen} onOpenChange={setRetryDialogOpen}>
                    <DialogTrigger asChild>
                      <Button
                        variant="outline"
                        size="sm"
                        title="Re-run this job with its original config"
                        disabled={retryMutation.isPending}
                      >
                        <RotateCcw className="mr-1 h-4 w-4" />
                        Retry
                      </Button>
                    </DialogTrigger>
                    <DialogContent>
                      <DialogHeader>
                        <DialogTitle>Rerun {job.type} job</DialogTitle>
                        <DialogDescription>
                          This clones the job's original config into a new run
                          {job.type === "eval"
                            ? " — the new scores land in the same comparison group."
                            : job.type === "training"
                              ? " and consumes GPU for the full training run."
                              : " and regenerates the dataset."}{" "}
                          Continue?
                        </DialogDescription>
                      </DialogHeader>
                      <DialogFooter>
                        <Button
                          variant="outline"
                          onClick={() => setRetryDialogOpen(false)}
                        >
                          Cancel
                        </Button>
                        <Button onClick={handleRetry} disabled={retryMutation.isPending}>
                          Rerun
                        </Button>
                      </DialogFooter>
                    </DialogContent>
                  </Dialog>
                )}
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setDeleteDialogOpen(true)}
                >
                  <Trash2 className="h-4 w-4" />
                </Button>
                <DeleteEntityDialog
                  open={deleteDialogOpen}
                  entityType="job"
                  entityName={getName(job!.id) || (job!.metadata?.name as string) || job!.id.slice(0, 8)}
                  onConfirm={handleDelete}
                  onCancel={() => setDeleteDialogOpen(false)}
                  isPending={deleteMutation.isPending}
                />
              </>
            )}
            <Button
              variant="ghost"
              size="sm"
              className="h-8 w-8 p-0 opacity-70 hover:opacity-100"
              onClick={() => onOpenChange(false)}
            >
              <X className="h-4 w-4" />
              <span className="sr-only">Close</span>
            </Button>
          </div>
        </div>

        {/* Tabs — fill remaining space */}
        <Tabs defaultValue="overview" className="flex flex-col flex-1 min-h-0">
          <div className="px-6 pt-3 shrink-0">
            <TabsList className="w-full">
              <TabsTrigger value="overview" className="flex-1 transition-all duration-200">Overview</TabsTrigger>
              <TabsTrigger value="logs" className="flex-1 transition-all duration-200">Logs</TabsTrigger>
              {job.type === "training" && <TabsTrigger value="metrics" className="flex-1 transition-all duration-200">Metrics</TabsTrigger>}
              {job.type === "eval" && <TabsTrigger value="results" className="flex-1 transition-all duration-200">Results</TabsTrigger>}
              <TabsTrigger value="config" className="flex-1 transition-all duration-200">Config</TabsTrigger>
            </TabsList>
          </div>

          {/* Each tab content is a direct flex child so the "logs" tab can
              fill the remaining height without a double scrollbar.
              Non-logs tabs use overflow-y-auto for their own scrolling. */}
          <TabsContent value="overview" className="mt-0 flex-1 min-h-0 overflow-y-auto px-6 py-4">
            {/* Only while the job is active, like the chat card: after it ends, the text is at
                most a cleanup retry, which isn't the user's concern. */}
            {job.execution_sync_error && ["queued", "provisioning", "running"].includes(job.status) && (
              <p className="text-sm text-muted-foreground mb-3">{job.execution_sync_error}</p>
            )}
            <OverviewTab job={job} onClose={() => onOpenChange(false)} />
          </TabsContent>

          <TabsContent value="logs" className="mt-0 flex-1 min-h-0 flex flex-col px-6 py-4">
            <LogsTab job={job} />
          </TabsContent>

          {job.type === "training" && (
            <TabsContent value="metrics" className="mt-0 flex-1 min-h-0 overflow-y-auto px-6 py-4">
              <MetricsTab job={job} />
            </TabsContent>
          )}

          {job.type === "eval" && (
            <TabsContent value="results" className="mt-0 flex-1 min-h-0 overflow-y-auto px-6 py-4">
              <EvalResultsTab job={job} />
            </TabsContent>
          )}

          <TabsContent value="config" className="mt-0 flex-1 min-h-0 overflow-y-auto px-6 py-4">
            <ConfigTab job={job} />
          </TabsContent>
        </Tabs>
        </>)}
      </DialogContent>
    </Dialog>
  )
}

function OverviewTab({ job, onClose }: { job: Job; onClose: () => void }) {
  const navigate = useNavigate()
  const isEval = job.type === "eval"
  const { data: datasets } = useDatasets()
  const { data: models } = useModels()
  const evalModel = isEval
    ? String((job.config?.endpoint as { model?: unknown } | undefined)?.model ?? "")
    : ""
  const evalDatasetRunId = isEval ? String(job.config?.eval_data_run_id ?? "") : ""
  const evalDataset = evalDatasetRunId
    ? datasets?.find((d) => d.run_id === evalDatasetRunId)
    : undefined
  // Models are displayed under mdl-* names but registered as *-osft-* —
  // only hyperlink when the Models tab can actually resolve the model.
  const evalModelResolvable =
    evalModel !== "" &&
    !!models?.find(
      (m) => m.name === evalModel || m.tags?.model_display_name === evalModel,
    )

  return (
    <div className="space-y-0">
      {job.type === "sdg" && job.status === "succeeded" && job.mlflow_run_id && (
        <button
          type="button"
          onClick={() => {
            onClose()
            setTimeout(() => navigate(`/datasets?run=${encodeURIComponent(job.mlflow_run_id!)}`), 200)
          }}
          className="group flex w-full items-center gap-3 rounded-xl border bg-card p-3.5 mb-4 text-left transition-all duration-200 hover:border-[#d0c5f4] hover:shadow-sm cursor-pointer dark:hover:border-[#21134d]"
        >
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#ece6ff] text-[#5e40be] transition-colors duration-200 group-hover:bg-[#d0c5f4] dark:bg-[#1b0d33]/40 dark:text-[#876fd4]">
            <Database className="h-4 w-4" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-semibold">View Generated Dataset</p>
            <p className="text-xs text-muted-foreground">Browse the synthetic training samples</p>
          </div>
          <ArrowRight className="h-4 w-4 text-muted-foreground/0 transition-all duration-200 group-hover:text-muted-foreground group-hover:translate-x-0.5" />
        </button>
      )}
      {job.type === "training" && job.status === "succeeded" && job.mlflow_run_id && (
        <button
          type="button"
          onClick={() => {
            onClose()
            setTimeout(() => navigate(`/models?run=${encodeURIComponent(job.mlflow_run_id!)}`), 200)
          }}
          className="group flex w-full items-center gap-3 rounded-xl border bg-card p-3.5 mb-4 text-left transition-all duration-200 hover:border-[#e0f0ff] hover:shadow-sm cursor-pointer dark:hover:border-[#003366]"
        >
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#e0f0ff] text-[#0066cc] transition-colors duration-200 group-hover:bg-[#c5dfff] dark:bg-[#003366]/40 dark:text-[#4394e5]">
            <GraduationCap className="h-4 w-4" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-semibold">View Trained Model</p>
            <p className="text-xs text-muted-foreground">See model details, metrics, and config</p>
          </div>
          <ArrowRight className="h-4 w-4 text-muted-foreground/0 transition-all duration-200 group-hover:text-muted-foreground group-hover:translate-x-0.5" />
        </button>
      )}
      <MetadataRow label="ID" value={job.id} mono />
      <MetadataRow label="Type" value={job.type} />
      {evalModel !== "" && (
        <MetadataRow
          label="Model"
          value={
            evalModelResolvable ? (
              <button
                type="button"
                onClick={() => {
                  onClose()
                  setTimeout(() => navigate(`/models?name=${encodeURIComponent(evalModel)}`), 200)
                }}
                className="inline-flex items-center gap-1 text-sm text-primary hover:underline"
              >
                {evalModel}
                <ArrowRight className="h-3 w-3" />
              </button>
            ) : (
              <span title={`${evalModel} (not in the Models tab)`}>{evalModel}</span>
            )
          }
        />
      )}
      {evalDatasetRunId !== "" && (
        <MetadataRow
          label="Dataset"
          value={
            <button
              type="button"
              onClick={() => {
                onClose()
                setTimeout(() => navigate(`/datasets?run=${encodeURIComponent(evalDatasetRunId)}`), 200)
              }}
              className="inline-flex items-center gap-1 text-sm text-primary hover:underline"
            >
              {evalDataset?.name ?? evalDatasetRunId}
              <ArrowRight className="h-3 w-3" />
            </button>
          }
        />
      )}
      <MetadataRow label="Status" value={job.status} />
      <MetadataRow label="Created" value={formatDate(job.created_at, { includeTime: true })} />
      {job.started_at && (
        <MetadataRow label="Started" value={formatDate(job.started_at, { includeTime: true })} />
      )}
      {job.completed_at && (
        <MetadataRow label="Completed" value={formatDate(job.completed_at, { includeTime: true })} />
      )}
      <MetadataRow
        label="Duration"
        value={formatDuration(job.started_at, job.completed_at)}
      />
      {job.recipe && <MetadataRow label="Recipe" value={job.recipe} />}
      {job.mlflow_run_id && <MetadataRow label="MLflow Run" value={job.mlflow_run_id} mono />}
      {job.parent_job_id && <MetadataRow label="Parent Job" value={job.parent_job_id} mono />}
      {job.k8s_namespace && <MetadataRow label="Namespace" value={job.k8s_namespace} />}
      {/* Endpoints the job calls that couldn't be verified when it was created */}
      <ModelCheckWarnings checks={job.model_checks} />
      {job.error && <ErrorSection job={job} />}
    </div>
  )
}

function ErrorSection({ job }: { job: Job }) {
  const [showFull, setShowFull] = useState(false)
  const { summary, isTruncated } = formatJobError(job.error ?? "")

  return (
    <div className="space-y-3 pt-3">
      <Alert variant="destructive">
        <AlertDescription>
          {showFull ? job.error : summary}
          {isTruncated && (
            <button
              className="ml-2 text-xs underline underline-offset-2 opacity-70 hover:opacity-100 transition-opacity"
              onClick={() => setShowFull(!showFull)}
            >
              {showFull ? "Show less" : "Show full error"}
            </button>
          )}
        </AlertDescription>
      </Alert>
      <FailureDiagnosis job={job} />
    </div>
  )
}

function FailureDiagnosis({ job }: { job: Job }) {
  const hints: { label: string; detail: string; link?: { to: string; text: string } }[] = []
  const error = (job.error ?? '').toLowerCase()
  const duration = job.started_at && job.completed_at
    ? new Date(job.completed_at).getTime() - new Date(job.started_at).getTime()
    : null

  const isFast = duration !== null && duration < 10000

  if (job.type === 'sdg') {
    if (!job.mlflow_run_id) {
      hints.push({
        label: 'No MLflow connection',
        detail: 'SDG jobs need MLflow to track experiments. Start MLflow or set the tracking URI in backend config.',
        link: { to: '/settings', text: 'Check Settings' }
      })
    }
    hints.push({
      label: 'AI Gateway or local model required',
      detail: 'SDG needs an LLM to generate data. Point it at a local model (via api_base) or add a cloud provider gateway route.',
      link: { to: '/settings', text: 'Configure AI Gateway' }
    })
    if (isFast) {
      hints.push({
        label: 'Job failed instantly',
        detail: 'A 2-second failure usually means a missing dependency or configuration error, not a data issue.'
      })
    }
  }

  if (job.type === 'training') {
    if (isFast) {
      hints.push({
        label: 'No GPU detected',
        detail: 'Training requires a GPU. Check that CUDA is available or configure an SSH backend with GPU access.',
        link: { to: '/settings', text: 'Check Settings' }
      })
    }
    if (!job.mlflow_run_id) {
      hints.push({
        label: 'No MLflow connection',
        detail: 'Training jobs log metrics to MLflow. Ensure MLflow is running and the tracking URI is configured.'
      })
    }
  }

  if (error.includes('exit') && error.includes('code 1') && hints.length === 0) {
    hints.push({
      label: 'Process crashed',
      detail: 'The job exited with an error. Check the Logs tab for details, or ensure all dependencies (MLflow, GPU, AI Gateway) are configured.'
    })
  }

  if (hints.length === 0) return null

  return (
    <div className="rounded-lg border bg-card p-4 space-y-3">
      <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider">Possible causes</p>
      {hints.map((hint, i) => (
        <div key={i} className="flex items-start gap-2.5 rounded-lg p-2 -mx-2 transition-colors duration-150 hover:bg-muted/40">
          <div className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-rh-yellow-light/50 text-rh-yellow dark:bg-rh-yellow-dark/40 dark:text-rh-yellow mt-px">
            <AlertCircle className="h-3 w-3" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-medium">{hint.label}</p>
            <p className="text-xs text-muted-foreground mt-0.5">{hint.detail}</p>
            {hint.link && (
              <Link to={hint.link.to} className="inline-flex items-center gap-0.5 text-xs font-medium underline underline-offset-2 hover:text-foreground transition-colors mt-1">
                {hint.link.text} <ArrowRight className="h-2.5 w-2.5" />
              </Link>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}

function MetadataRow({
  label,
  value,
  mono,
}: {
  label: string
  value: React.ReactNode
  mono?: boolean
}) {
  return (
    <div className="flex items-start justify-between gap-4 px-2 py-2.5 -mx-2 rounded-lg transition-colors duration-150 hover:bg-muted/30 border-b border-border/30 last:border-0">
      <span className="text-sm text-muted-foreground shrink-0">{label}</span>
      <span className={`text-sm text-right ${mono ? "font-mono text-xs" : ""}`}>
        {value}
      </span>
    </div>
  )
}

function LogsTab({ job }: { job: Job }) {
  const isActive = ["running", "provisioning", "queued"].includes(job.status)
  const { data: lines, isLoading } = useJobLogs(job.id, isActive)

  if (isLoading) {
    return (
      <div className="flex-1 flex items-center justify-center text-sm text-muted-foreground">
        Loading logs...
      </div>
    )
  }

  if (!lines || lines.length === 0) {
    return (
      <div className="flex-1 flex items-center justify-center text-sm text-muted-foreground">
        No logs available for this job.
      </div>
    )
  }

  return (
    <LogViewer lines={lines} isStreaming={isActive} className="flex-1 min-h-0" />
  )
}

function MetricsTab({ job }: { job: Job }) {
  const runId = job.type === "training" ? job.mlflow_run_id : null
  const { data, isLoading } = useJobMlflowMetrics(runId)

  const metricsData = useMemo(() => {
    if (!data) return data
    if (data.finalValues["train_runtime"] || !job.started_at || !job.completed_at) return data
    return {
      ...data,
      finalValues: {
        ...data.finalValues,
        train_runtime:
          (new Date(job.completed_at).getTime() - new Date(job.started_at).getTime()) / 1000,
      },
    }
  }, [data, job.started_at, job.completed_at])

  if (job.type !== "training") {
    return (
      <div className="pt-4 text-sm text-muted-foreground text-center">
        Metrics are only available for training jobs.
      </div>
    )
  }

  if (!job.mlflow_run_id) {
    return (
      <div className="pt-4 text-sm text-muted-foreground text-center">
        No MLflow run associated with this job yet.
      </div>
    )
  }

  return (
    <div className="pt-2">
      <TrainingMetricsChart
        data={metricsData}
        isLoading={isLoading}
        algorithm={job.config?.algorithm}
      />
    </div>
  )
}

function formatMetric(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—"
  return `${(value * 100).toFixed(1)}%`
}

function formatEvalScore(value: number | null | undefined, metadata?: EvalMetricMetadata): string {
  if (value == null) return "—"
  if (!metadata || metadata.unit === "fraction") return formatMetric(value)
  const unit = metadata.unit === "value" ? "" : ` ${metadata.unit}`
  return `${Number(value.toPrecision(6))}${unit}`
}

function EvalResultsTab({ job }: { job: Job }) {
  const isDone = job.status === "succeeded" || (job.execution_owner === "evalhub" && ["failed", "cancelled"].includes(job.status))
  const { data, isLoading } = useEvalResults(job.id, isDone)
  const results = data?.results ?? null

  if (!isDone) {
    return (
      <div className="pt-4 text-sm text-muted-foreground text-center">
        Results are available once the eval job succeeds (current status: {job.status}).
      </div>
    )
  }

  if (isLoading) {
    return (
      <div className="pt-4 text-sm text-muted-foreground text-center">
        Loading eval results...
      </div>
    )
  }

  if (!results) {
    return (
      <div className="pt-4 text-sm text-muted-foreground text-center">
        No eval results found on the MLflow run.
      </div>
    )
  }

  // Metric selection: structural metrics come from job.config.metrics, judge
  // scores from job.config.rubric. When neither is set (older jobs) show all.
  const configMetrics = Array.isArray(job.config?.metrics)
    ? (job.config?.metrics as string[])
    : []
  const rubricNames = new Set(
    (Array.isArray(job.config?.rubric) ? (job.config?.rubric as { name?: string }[]) : [])
      .map((r) => r?.name)
      .filter((n): n is string => !!n),
  )
  const showAllStructural = configMetrics.length === 0 && rubricNames.size === 0
  const wantMetric = (key: string) => showAllStructural || configMetrics.includes(key)

  const modelName =
    (job.config?.endpoint as Record<string, unknown> | undefined)?.model ??
    (job.config?.endpoint_tuned as Record<string, unknown> | undefined)?.model ??
    (job.config?.endpoint_base as Record<string, unknown> | undefined)?.model

  if (results.kind === "benchmark") {
    return <BenchmarkResults results={results} modelName={modelName ? String(modelName) : undefined} />
  }

  // ---- New single-model schema (one model per eval job, absolute scores) ----
  if (results.model) {
    const isClassification =
      job.config?.eval_mode === "classification" || !!results.confusion
    const structural: { label: string; value: string }[] = isClassification
      ? []
      : [
          ...(wantMetric("error_rate") ? [{ label: "Error rate", value: formatMetric(results.model.error_rate) }] : []),
          ...(wantMetric("empty_rate") ? [{ label: "Empty rate", value: formatMetric(results.model.empty_rate) }] : []),
        ]
    const scoreEntries = Object.entries(results.scores ?? {}).filter(
      ([name]) => results.metric_metadata !== undefined || rubricNames.size === 0 || rubricNames.has(name),
    )
    // A succeeded eval can still yield nothing usable (judge errored on every
    // sample, empty output, etc.). Say so plainly rather than render a blank
    // table or a misleading "0 scored" footer — never imply a score exists.
    const hasUsableScore = scoreEntries.some(([, s]) => s !== null && s !== undefined)
    // A classification eval reports accuracy/macro_f1/confusion instead of per-rubric scores
    // (rendered separately below), so the score-specific "no scores" notice doesn't apply.
    const noScores = !isClassification && !hasUsableScore
    return (
      <div className="space-y-4 pt-2">
        {modelName ? (
          <p className="text-sm text-muted-foreground">
            Model: <span className="font-mono text-foreground">{String(modelName)}</span>
          </p>
        ) : null}

        {noScores && (
          <NoScoresCard
            detail={`This evaluation ${job.status} but produced no usable scores${
              results.num_scored === 0 ? " (0 samples scored)" : ""
            }. Check invalid-output counts and job logs for the cause.`}
          />
        )}

        {scoreEntries.length > 0 && (
          <div className="rounded-xl border bg-card overflow-hidden">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b bg-muted/40">
                  <th className="px-4 py-2.5 text-left font-medium">Criterion</th>
                  <th className="px-4 py-2.5 text-right font-medium">Score</th>
                  <th className="px-4 py-2.5 text-right font-medium">Scored</th>
                  {results.metric_metadata && (
                    <th className="px-4 py-2.5 text-right font-medium">Invalid</th>
                  )}
                </tr>
              </thead>
              <tbody>
                {scoreEntries.map(([name, score]) => (
                  <tr key={name} className="border-b last:border-0 border-border/40">
                    <td className="px-4 py-2.5 font-mono text-xs">
                      {name}
                      {results.metric_metadata?.[name]?.direction && (
                        <span className="block text-muted-foreground">
                          {results.metric_metadata[name]!.direction} is better
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-xs">
                      {formatEvalScore(score, results.metric_metadata?.[name])}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-xs">
                      {results.scores_n?.[name] ?? "—"}
                    </td>
                    {results.metric_metadata && (
                      <td className="px-4 py-2.5 text-right font-mono text-xs">
                        {results.metric_metadata[name]?.num_invalid ?? "—"}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {structural.length > 0 && (
          <div className="rounded-xl border bg-card overflow-hidden">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b bg-muted/40">
                  <th className="px-4 py-2.5 text-left font-medium">Metric</th>
                  <th className="px-4 py-2.5 text-right font-medium">Value</th>
                </tr>
              </thead>
              <tbody>
                {structural.map((row) => (
                  <tr key={row.label} className="border-b last:border-0 border-border/40">
                    <td className="px-4 py-2.5">{row.label}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-xs">{row.value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {isClassification && results.per_class_f1 && (
          <PerClassF1Table perClassF1={results.per_class_f1} />
        )}
        {isClassification && results.confusion && (
          <ConfusionMatrix confusion={results.confusion} />
        )}

        <p className="text-xs text-muted-foreground">
          {results.num_records == null ? "Sample count unavailable" : `${results.num_records} records (${results.num_skipped ?? 0} skipped)`}
          {results.num_scored !== undefined ? `, ${results.num_scored} scored` : ""}. Per-sample
          outputs are in the MLflow run under eval_results/.
        </p>
      </div>
    )
  }

  // ---- Legacy pairwise schema (older eval jobs: base vs tuned, win rate) ----
  const baseModel = (job.config?.endpoint_base as Record<string, unknown> | undefined)?.model
  const tunedModel = (job.config?.endpoint_tuned as Record<string, unknown> | undefined)?.model
  const rows: { label: string; base: string; tuned: string }[] = [
    ...(wantMetric("error_rate") ? [{ label: "Error rate", base: formatMetric(results.base?.error_rate), tuned: formatMetric(results.tuned?.error_rate) }] : []),
    ...(wantMetric("empty_rate") ? [{ label: "Empty rate", base: formatMetric(results.base?.empty_rate), tuned: formatMetric(results.tuned?.empty_rate) }] : []),
  ]

  const legacyNoScores =
    !results.judge || results.judge.num_judged === 0 || results.judge.win_rate === null
  return (
    <div className="space-y-4 pt-2">
      {legacyNoScores && (
        <NoScoresCard
          detail={`This eval succeeded but produced no usable judge scores${
            results.judge?.num_judged === 0 ? " (0 samples judged)" : ""
          }. Check the job logs for the cause.`}
        />
      )}
      {results.judge && (
        <div className="rounded-xl border bg-card p-4">
          <div className="flex items-baseline justify-between">
            <p className="text-sm font-medium">
              {results.judge.criteria ? "Judge win rate (avg across criteria)" : "Judge win rate"}
            </p>
            <p className={`text-2xl font-bold ${
              results.judge.win_rate === null ? "" :
              results.judge.win_rate > 0.5 ? "text-green-600 dark:text-green-400" :
              results.judge.win_rate < 0.5 ? "text-rh-danger" : ""
            }`}>
              {results.judge.win_rate === null ? "—" : `${(results.judge.win_rate * 100).toFixed(1)}%`}
            </p>
          </div>
          <p className="text-xs text-muted-foreground mt-1">
            {results.judge.num_judged} judged
            {!results.judge.criteria && results.judge.tuned_wins !== undefined && (
              <> — tuned won {results.judge.tuned_wins}, base won {results.judge.base_wins}, {results.judge.ties} tie{results.judge.ties === 1 ? "" : "s"}.</>
            )}
            {results.judge.win_rate !== null && results.judge.win_rate > 0.5 && " Fine-tuning helped."}
            {results.judge.win_rate !== null && results.judge.win_rate < 0.5 && " Fine-tuning regressed the task."}
          </p>
        </div>
      )}

      {results.judge?.criteria && Object.keys(results.judge.criteria).length > 0 && (
        <div className="rounded-xl border bg-card overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b bg-muted/40">
                <th className="px-4 py-2.5 text-left font-medium">Criterion</th>
                <th className="px-4 py-2.5 text-right font-medium">Tuned wins</th>
                <th className="px-4 py-2.5 text-right font-medium">Base wins</th>
                <th className="px-4 py-2.5 text-right font-medium">Ties</th>
                <th className="px-4 py-2.5 text-right font-medium">Win rate</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(results.judge.criteria).filter(([name]) => rubricNames.size === 0 || rubricNames.has(name)).map(([name, c]) => (
                <tr key={name} className="border-b last:border-0 border-border/40">
                  <td className="px-4 py-2.5 font-mono text-xs">{name}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-xs">{c.tuned_wins}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-xs">{c.base_wins}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-xs">{c.ties}</td>
                  <td className={`px-4 py-2.5 text-right font-mono text-xs ${
                    c.win_rate === null ? "" :
                    c.win_rate > 0.5 ? "text-green-600 dark:text-green-400" :
                    c.win_rate < 0.5 ? "text-rh-danger" : ""
                  }`}>
                    {c.win_rate === null ? "—" : `${(c.win_rate * 100).toFixed(1)}%`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {rows.length > 0 && (
      <div className="rounded-xl border bg-card overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b bg-muted/40">
              <th className="px-4 py-2.5 text-left font-medium">Metric</th>
              <th className="px-4 py-2.5 text-right font-medium">
                Base{baseModel ? ` (${String(baseModel)})` : ""}
              </th>
              <th className="px-4 py-2.5 text-right font-medium">
                Tuned{tunedModel ? ` (${String(tunedModel)})` : ""}
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.label} className="border-b last:border-0 border-border/40">
                <td className="px-4 py-2.5">{row.label}</td>
                <td className="px-4 py-2.5 text-right font-mono text-xs">{row.base}</td>
                <td className="px-4 py-2.5 text-right font-mono text-xs">{row.tuned}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      )}

      <p className="text-xs text-muted-foreground">
        {results.num_records} records ({results.num_skipped} skipped). Per-sample outputs are in
        the MLflow run under eval_results/.
      </p>
    </div>
  )
}

function PerClassF1Table({ perClassF1 }: { perClassF1: Record<string, number> }) {
  const rows = Object.entries(perClassF1)
  if (rows.length === 0) return null
  return (
    <div className="rounded-xl border bg-card overflow-hidden">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b bg-muted/40">
            <th className="px-4 py-2.5 text-left font-medium">Class</th>
            <th className="px-4 py-2.5 text-right font-medium">F1</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([cls, f1]) => (
            <tr key={cls} className="border-b last:border-0 border-border/40">
              <td className="px-4 py-2.5 font-mono text-xs">{cls}</td>
              <td className="px-4 py-2.5 text-right font-mono text-xs">
                {(f1 * 100).toFixed(1)}%
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ConfusionMatrix({ confusion }: { confusion: Record<string, Record<string, number>> }) {
  const rowClasses = Object.keys(confusion)
  if (rowClasses.length === 0) return null
  // Columns = union of every predicted key across rows, so an abstain/FALLBACK
  // column (present in each row but with no matching row when tau > 0) still
  // renders — otherwise the abstained counts silently drop. Row classes keep
  // their order; any extra predicted-only columns (the abstain bucket) append.
  const extraCols = Array.from(
    new Set(rowClasses.flatMap((r) => Object.keys(confusion[r] ?? {}))),
  ).filter((c) => !rowClasses.includes(c))
  const columns = [...rowClasses, ...extraCols]
  return (
    <div className="space-y-1">
      <p className="text-xs font-medium text-muted-foreground">
        Confusion matrix (rows = actual, columns = predicted)
      </p>
      <div className="rounded-xl border bg-card overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b bg-muted/40">
              <th className="px-3 py-2 text-left font-medium">actual \ pred</th>
              {columns.map((c) => (
                <th key={c} className="px-3 py-2 text-right font-mono text-xs font-medium">{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rowClasses.map((actual) => (
              <tr key={actual} className="border-b last:border-0 border-border/40">
                <td className="px-3 py-2 font-mono text-xs font-medium">{actual}</td>
                {columns.map((pred) => {
                  const count = confusion[actual]?.[pred] ?? 0
                  const onDiagonal = actual === pred
                  return (
                    <td
                      key={pred}
                      className={`px-3 py-2 text-right font-mono text-xs ${
                        count === 0
                          ? "text-muted-foreground/40"
                          : onDiagonal
                            ? "font-semibold text-emerald-600 dark:text-emerald-400"
                            : "text-rh-danger"
                      }`}
                    >
                      {count}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function ConfigTab({ job }: { job: Job }) {
  const [configOpen, setConfigOpen] = useState(true)
  const [metadataOpen, setMetadataOpen] = useState(false)
  // Prompt store (#541): render resolved prompt text, never raw <prompt:...> tokens.
  const resolvedConfig = useResolvedConfig(job.config)

  return (
    <div className="space-y-2 pt-2">
      <Collapsible open={configOpen} onOpenChange={setConfigOpen}>
        <CollapsibleTrigger className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm font-medium hover:bg-muted transition-colors duration-150">
          Config
          <ChevronDown
            className={`h-4 w-4 transition-transform duration-200 ${configOpen ? "rotate-180" : ""}`}
          />
        </CollapsibleTrigger>
        <CollapsibleContent>
          <div className="mt-1 rounded-lg bg-muted/50 p-4 overflow-x-auto">
            <JsonTreeViewer data={resolvedConfig} collapsed={2} />
          </div>
        </CollapsibleContent>
      </Collapsible>

      {job.metadata && Object.keys(job.metadata).length > 0 && (
        <Collapsible open={metadataOpen} onOpenChange={setMetadataOpen}>
          <CollapsibleTrigger className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm font-medium hover:bg-muted transition-colors duration-150">
            Metadata
            <ChevronDown
              className={`h-4 w-4 transition-transform duration-200 ${metadataOpen ? "rotate-180" : ""}`}
            />
          </CollapsibleTrigger>
          <CollapsibleContent>
            <div className="mt-1 rounded-lg bg-muted/50 p-4 overflow-x-auto">
              <JsonTreeViewer data={job.metadata} collapsed={2} />
            </div>
          </CollapsibleContent>
        </Collapsible>
      )}
    </div>
  )
}
