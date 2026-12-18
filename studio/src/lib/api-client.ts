import { useSettingsStore } from "@/stores/settings-store"
import { getLogger } from "@/lib/logger"

const logger = getLogger("api-client")
import type {
  ConfigResponse,
  HealthResponse,
  Job,
  JobFilters,
  JobLogsResponse,
  MlflowGatewayRoute,
  MlflowMetricHistoryEntry,
  MlflowModelVersionsResponse,
  MlflowRegisteredModelsResponse,
  MlflowRun,
  MlflowRunsSearchResponse,
  PaginationParams,
} from "@/types/api"

// Pull a human-readable message out of an API error body. Handles the app's
// canonical envelope ({ message, details: [{ field, error }] }), FastAPI's
// { detail } (a string, or a validation array of { loc, msg }), and a short
// plain-text body. Returns undefined when nothing useful can be extracted.
function formatErrorBody(body: unknown): string | undefined {
  if (typeof body === "string") {
    return body.length > 0 && body.length < 2000 && !body.includes("<html") ? body : undefined
  }
  if (typeof body !== "object" || body === null) return undefined
  const o = body as Record<string, unknown>

  let base: string | undefined
  if (typeof o.message === "string" && o.message) base = o.message
  else if (typeof o.detail === "string" && o.detail) base = o.detail

  const rawItems = Array.isArray(o.details)
    ? o.details
    : Array.isArray(o.detail)
      ? o.detail
      : []
  const items = rawItems
    .map((item): string | undefined => {
      if (!item || typeof item !== "object") return undefined
      const it = item as Record<string, unknown>
      // app envelope: { field, error }
      if ("field" in it || "error" in it) {
        const field = it.field != null ? String(it.field) : ""
        const msg = it.error != null ? String(it.error) : ""
        return field && msg ? `${field}: ${msg}` : msg || field || undefined
      }
      // pydantic / FastAPI: { loc, msg, type }
      if ("loc" in it || "msg" in it) {
        const loc = Array.isArray(it.loc)
          ? it.loc.filter((p) => p !== "body").join(".")
          : it.loc != null ? String(it.loc) : ""
        const msg = it.msg != null ? String(it.msg) : ""
        return loc && msg ? `${loc}: ${msg}` : msg || loc || undefined
      }
      return undefined
    })
    .filter((x): x is string => Boolean(x))

  if (base && items.length) return `${base}\n${items.map((i) => `- ${i}`).join("\n")}`
  if (base) return base
  if (items.length) return items.map((i) => `- ${i}`).join("\n")
  return undefined
}

class ApiError extends Error {
  declare status: number
  declare statusText: string
  declare body: unknown
  // Stable provider-error classifier from the agent proxy (see _classify_provider_error):
  // "model_unavailable" | "auth" | "tool_calling" | "rate_limit" | "unknown". From the API:
  // the error envelope's `code` (e.g. "model_check_failed", "http_422").
  declare code?: string

  constructor(status: number, statusText: string, body: unknown, code?: string) {
    const friendly = formatErrorBody(body) ?? `API error: ${status} ${statusText}`
    super(friendly)
    this.name = "ApiError"
    this.status = status
    this.statusText = statusText
    this.body = body
    this.code = code
  }
}

// Prefix API/agent/mlflow/gateway calls with the app base (vite `base`) so they route
// through the dashboard proxy under /amortized-studio-embed when embedded; "" standalone.
// Exported so feature fetches that bypass request() (streaming chat, provider, gateway)
// can prefix their paths too.
export function getBaseUrl(): string {
  return import.meta.env.VITE_API_URL ?? import.meta.env.BASE_URL.replace(/\/+$/, "")
}

function getAuthHeaders(): Record<string, string> {
  const { apiKey } = useSettingsStore.getState()
  if (apiKey) {
    return { Authorization: `Bearer ${apiKey}` }
  }
  return {}
}

function friendlyServiceError(path: string, status: number): string | null {
  if (status === 413) return "File too large. Maximum upload size is 500 MB."
  if (status !== 502 && status !== 503) return null
  if (path.startsWith("/api/")) return "Cannot reach the backend server. Make sure it's running."
  if (path.startsWith("/mlflow/")) return "Cannot reach MLflow. Check the MLflow tracking server."
  if (path.startsWith("/agent/")) return "Cannot reach the agent service. Make sure OpenCode is running."
  return null
}

// The API's error envelope carries a stable `code` (e.g. "model_check_failed") clients branch on.
function envelopeCode(body: unknown): string | undefined {
  if (typeof body !== "object" || body === null) return undefined
  const code = (body as Record<string, unknown>).code
  return typeof code === "string" && code ? code : undefined
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const method = init?.method ?? "GET"
  const requestId = crypto.randomUUID()
  const start = performance.now()
  logger.debug("request start", { method, path, requestId })

  const headers: Record<string, string> = {
    "X-Request-ID": requestId,
    ...getAuthHeaders(),
    ...(init?.headers as Record<string, string> | undefined),
  }
  if (!(init?.body instanceof FormData)) {
    headers["Content-Type"] = "application/json"
  }

  let response: Response
  try {
    response = await fetch(`${getBaseUrl()}${path}`, {
      ...init,
      headers,
    })
  } catch {
    const friendly = friendlyServiceError(path, 502)
    throw new ApiError(0, "Network Error", friendly ?? "Network request failed. Check your connection.")
  }

  const duration = Math.round(performance.now() - start)

  if (!response.ok) {
    const raw = await response.text()
    let body: unknown = raw
    try {
      body = JSON.parse(raw)
    } catch { /* ignore parse errors */ }
    logger.error("request failed", { method, path, status: response.status, duration, requestId })
    const friendly = friendlyServiceError(path, response.status)
    if (friendly) {
      throw new ApiError(response.status, response.statusText, friendly)
    }
    throw new ApiError(response.status, response.statusText, body, envelopeCode(body))
  }

  logger.info("request complete", { method, path, status: response.status, duration, requestId })

  const text = await response.text()
  if (!text) return undefined as T
  return JSON.parse(text) as T
}

function get<T>(path: string): Promise<T> {
  return request<T>(path)
}

function post<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    body: body != null ? JSON.stringify(body) : undefined,
  })
}

function del<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: "DELETE",
    body: body != null ? JSON.stringify(body) : undefined,
  })
}

function buildQuery(params: Record<string, string | undefined>): string {
  const entries = Object.entries(params).filter(
    (pair): pair is [string, string] => pair[1] != null,
  )
  if (entries.length === 0) return ""
  return `?${new URLSearchParams(entries).toString()}`
}

// --- Jobs ---

export function getJobs(filters?: JobFilters, pagination?: PaginationParams): Promise<Job[]> {
  logger.debug("getJobs", { filters, pagination })
  const query = buildQuery({
    type: filters?.type,
    status: filters?.status,
    page: pagination?.page?.toString(),
    per_page: pagination?.per_page?.toString(),
    sort: pagination?.sort,
    order: pagination?.order,
  })
  return get<Job[]>(`/api/v1/jobs${query}`)
}

export function getJob(id: string): Promise<Job> {
  logger.debug("getJob", { id })
  return get<Job>(`/api/v1/jobs/${id}`)
}

export function getJobDurationStats(): Promise<Record<string, number>> {
  return get<Record<string, number>>("/api/v1/jobs/stats/duration")
}

export function cancelJob(id: string): Promise<Job> {
  logger.info("cancelJob", { id })
  return del<Job>(`/api/v1/jobs/${id}`)
}

export function deleteJob(id: string): Promise<void> {
  return post<void>(`/api/v1/jobs/${id}/delete`)
}

export async function getJobLogs(id: string, tail = 2000): Promise<string[]> {
  logger.debug("getJobLogs", { id, tail })
  const resp = await get<JobLogsResponse>(`/api/v1/jobs/${id}/logs?tail=${tail}`)
  return resp.logs
}

export interface EvalModelMetrics {
  num_samples: number
  num_succeeded: number
  error_rate: number
  empty_rate: number
}

export interface EvalCriterionResult {
  tuned_wins: number
  base_wins: number
  ties: number
  win_rate: number | null
}

export interface EvalJudgeMetrics {
  num_judged: number
  tuned_wins?: number
  base_wins?: number
  ties?: number
  win_rate: number | null
  criteria?: Record<string, EvalCriterionResult>
}

export interface EvalResults {
  num_records: number | null
  num_skipped: number | null
  // Benchmark jobs (kind="benchmark"): the score the contract names, display-ready.
  kind?: string
  stderr?: Record<string, number>
  primary_metric?: string | null
  primary_score?: number | null
  primary_lower_is_better?: boolean | null
  no_score_reason?: string | null
  // New single-model schema (one model per eval job, absolute scores):
  model?: Partial<EvalModelMetrics>
  scores?: Record<string, number | null>
  scores_n?: Record<string, number>
  metric_metadata?: Record<string, EvalMetricMetadata>
  num_scored?: number
  // Classification eval (eval_mode="classification"):
  eval_mode?: string
  accuracy?: number
  macro_f1?: number
  per_class_f1?: Record<string, number>
  confusion?: Record<string, Record<string, number>>
  num_queries?: number
  // Legacy pairwise schema (older eval jobs):
  base?: EvalModelMetrics
  tuned?: EvalModelMetrics
  judge?: EvalJudgeMetrics
}

/** A Hub job's id and tenant (the user's namespace). */
export interface EvalHubLink {
  job_id: string
  tenant: string
}

export interface EvalResultsResponse {
  results: EvalResults | null
  // Jobs run by Eval Hub: where the job is in the dashboard's Evaluations page. Kept apart
  // from results so a Hub job that failed before reporting still links there.
  evalhub: EvalHubLink | null
}

export async function getEvalResults(id: string): Promise<EvalResultsResponse> {
  logger.debug("getEvalResults", { id })
  const resp = await get<{
    job_id: string
    results: EvalResults | null
    message?: string
    evalhub?: EvalHubLink | null
  }>(`/api/v1/jobs/${id}/eval-results`)
  return { results: resp.results ?? null, evalhub: resp.evalhub ?? null }
}

// --- Evaluations (cross-model comparison groups) ---

export interface EvalSemanticConfig {
  temperature: number
  max_samples: number
  judge_max_samples: number
  judge_model: string
}

export interface EvaluationEntry {
  job_id: string
  model: string
  status: string
  created_at: string | null
  mlflow_run_id: string
  evalhub?: EvalHubLink | null
  scores: Record<string, number>
  num_samples: number | null
  topic: string
  config?: EvalSemanticConfig
}

export interface EvaluationGroup {
  id: string
  dataset: { run_id: string; name: string }
  metric_names: string[]
  metric_metadata?: Record<string, EvalMetricMetadata>
  primary_metric?: string | null
  /** Classification evals only: "head" = held-out accuracy, "router" = separability proxy. */
  classifier_kind?: "head" | "router" | null
  evals: EvaluationEntry[]
  latest_created_at: string | null
}

export interface EvalMetricMetadata {
  unit: string
  direction: "higher" | "lower" | null
  range?: [number, number] | null
  num_samples?: number
  num_invalid?: number
}

export async function getEvaluations(): Promise<EvaluationGroup[]> {
  logger.debug("getEvaluations")
  const resp = await get<{ groups: EvaluationGroup[] }>("/api/v1/evaluations")
  return resp.groups
}

// --- Retry (clone a failed eval job verbatim) ---

export async function retryJob(jobId: string): Promise<Job> {
  logger.debug("retryJob", jobId)
  return await post<Job>(`/api/v1/jobs/${jobId}/retry`, {})
}

// --- Recipes ---

export function createJob(endpoint: string, body: Record<string, unknown>): Promise<Job> {
  logger.info("createJob", { endpoint })
  return post<Job>(endpoint, body)
}

// --- Direct job creation (for recipe re-execution) ---

export function getStarterTemplates(): Promise<Record<string, unknown>[]> {
  return get<Record<string, unknown>[]>("/api/v1/recipes/starter-templates")
}

export function getConfigSchemas(): Promise<Record<string, unknown>> {
  return get<Record<string, unknown>>("/api/v1/schemas")
}

export function createTrainingJob(config: Record<string, unknown>): Promise<Job> {
  logger.info("createTrainingJob")
  return post<Job>("/api/v1/jobs/training", config)
}

export function createSdgJob(config: Record<string, unknown>): Promise<Job> {
  logger.info("createSdgJob")
  return post<Job>("/api/v1/jobs/sdg", config)
}

// Prompt store (#541): resolve <prompt:...> reference ids in a ref-form config
// back to their stored text, so the recipe editor shows real prompts, not tokens.
export function resolvePrompts(
  promptIds: string[],
): Promise<{ prompts: Record<string, string> }> {
  return post<{ prompts: Record<string, string> }>("/api/v1/prompts/resolve", {
    prompt_ids: promptIds,
  })
}

export function createServeJob(config: Record<string, unknown>): Promise<Job> {
  logger.info("createServeJob")
  return post<Job>("/api/v1/jobs/serve", config)
}

// --- Agent Chat (OpenCode) ---

import type { OpenCodeResponse } from "@/features/chat/types"
import { useChatStore } from "@/stores/chat-store"

let activeConversationId: string | null = null

async function getOrCreateSession(conversationId: string): Promise<string> {
  const existing = useChatStore.getState().getSessionId(conversationId)
  if (existing) return existing

  logger.info("creating OpenCode session", { conversationId })
  const resp = await fetch(`${getBaseUrl()}/agent/session`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  })
  if (!resp.ok) {
    const friendly = friendlyServiceError("/agent/", resp.status)
    throw new ApiError(resp.status, resp.statusText, friendly)
  }
  const data = await resp.json()
  const sessionId = data.id as string
  useChatStore.getState().setSessionId(conversationId, sessionId)
  logger.info("OpenCode session created", { conversationId, sessionId })
  return sessionId
}

export function setActiveConversation(conversationId: string | null): void {
  activeConversationId = conversationId
}

export function clearConversationSession(conversationId: string): void {
  useChatStore.getState().clearSessionId(conversationId)
}

export function resetOpenCodeSession(): void {
  if (activeConversationId) {
    useChatStore.getState().clearSessionId(activeConversationId)
  }
}

const MAX_RETRIES = 2
const TURN_POLL_INTERVAL_MS = 1500
const TURN_POLL_TIMEOUT_MS = 290_000

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

interface TurnOutcome {
  ok: boolean
  result?: OpenCodeResponse
  status?: number
  error?: string
  code?: string
}

/**
 * Poll a background agent turn to completion. The POST that starts a turn returns
 * immediately with a turn_id (so no single request is long enough to hit an
 * intermediate proxy timeout / 504); the result arrives via short GETs here.
 */
async function pollTurn(sessionId: string, turnId: string): Promise<TurnOutcome> {
  const deadline = Date.now() + TURN_POLL_TIMEOUT_MS
  while (Date.now() < deadline) {
    let resp: Response
    try {
      resp = await fetch(`${getBaseUrl()}/agent/session/${sessionId}/turn/${turnId}`)
    } catch {
      await sleep(TURN_POLL_INTERVAL_MS)
      continue
    }
    if (resp.status === 404) return { ok: false, status: 404 }
    if (!resp.ok) {
      await sleep(TURN_POLL_INTERVAL_MS)
      continue
    }
    const data = await resp.json()
    if (data?.active) {
      await sleep(TURN_POLL_INTERVAL_MS)
      continue
    }
    if (data?.error) return { ok: false, status: (data.error_status as number) ?? 500, error: data.error as string, code: data.error_code as string | undefined }
    return { ok: true, result: data.result as OpenCodeResponse }
  }
  return { ok: false, status: 504 }
}

/**
 * Whether a failed send should KEEP the opencode session rather than reset it. A provider/model
 * error (400 — the chosen model was rejected) or a busy session (429) leaves the session itself
 * healthy, so keeping it lets the user switch back to a working model and resume the same
 * conversation. Anything else (session gone, server/upstream error, network) may have left the
 * session unusable, so it is reset.
 */
export function shouldKeepSessionOnError(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 400 || error.status === 429)
}

// Thrown by sendOpenCodeMessage when a resent event (same eventId) already completed on the
// server. The event is delivered; `messages` is that turn's own reply when the server kept it
// (null otherwise) — never the session's latest messages, which may belong to later turns.
export class EventAlreadyDeliveredError extends Error {
  readonly eventId: string
  readonly messages: OpenCodeResponse[] | null

  constructor(eventId: string, messages: OpenCodeResponse[] | null = null) {
    super(`event ${eventId} was already delivered`)
    this.name = "EventAlreadyDeliveredError"
    this.eventId = eventId
    this.messages = messages
  }
}

export interface SendOptions {
  // Stable id for a system event that may be resent (e.g. "confirmation_blocked:<message id>").
  // The server returns the turn it already started for a repeat, so retries are idempotent — and
  // so a retry keeps the same session rather than resetting to one that never saw the event.
  eventId?: string
}

export async function sendOpenCodeMessage(conversationId: string, text: string, modelSelection?: string, event?: string, outcome?: string, jobType?: string, jobMode?: string, options: SendOptions = {}): Promise<OpenCodeResponse> {
  if (!conversationId) {
    throw new ApiError(400, "No active conversation", null)
  }
  let sessionId = await getOrCreateSession(conversationId)
  logger.info("sendOpenCodeMessage", { conversationId, sessionId, modelSelection, event })
  const body: Record<string, unknown> = {
    agent: "morty",
    parts: [{ type: "text", text }],
  }
  // Tag a system-generated turn (e.g. the job_complete continuation fired when a job
  // finishes) so the server can steer it — notably, tell an active subagent to hand
  // back instead of looping.
  if (event) {
    body.event = event
  }
  // Structured outcome for the event (e.g. the job's status), so the server reads
  // it directly instead of sniffing the display text for a "status: succeeded"
  // substring that breaks if the wording changes.
  if (outcome) {
    body.outcome = outcome
  }
  // The finished job's canonical type + run mode, so the server can tell a subagent's own
  // deliverable (hand back) from an intermediate preview/split (keep working) on a job_complete.
  if (jobType) {
    body.job_type = jobType
  }
  if (jobMode) {
    body.job_mode = jobMode
  }
  if (options.eventId) {
    body.event_id = options.eventId
  }
  if (modelSelection) {
    const { parseModelSelection } = await import("@/features/chat/models")
    body.model = parseModelSelection(modelSelection)
  }

  let lastError: Error | null = null
  // For an idempotent event the session is the server's dedup scope, so it is abandoned only when
  // the server no longer knows it: a 404 on the POST — not on a poll, where it means only that
  // the turn record was evicted.
  let sessionMissing = false
  for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
    let resp: Response
    try {
      resp = await fetch(`${getBaseUrl()}/agent/session/${sessionId}/message`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      })
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err))
      // The POST may have reached the server even though its response was lost. An idempotent
      // event retries the SAME session (which dedupes it); a fresh session would run it again.
      if (options.eventId) {
        logger.warn("network error, retrying event on the same session", { attempt, error: lastError.message })
        continue
      }
      logger.warn("network error, resetting session", { attempt, error: lastError.message })
      useChatStore.getState().clearSessionId(conversationId)
      sessionId = await getOrCreateSession(conversationId)
      sessionMissing = false  // a new session: the old one's 404 doesn't apply
      continue
    }
    let status: number
    if (resp.ok) {
      const data = await resp.json()
      if (options.eventId && data?.replayed === true && data.status === "done") {
        throw new EventAlreadyDeliveredError(
          options.eventId,
          Array.isArray(data.messages) ? (data.messages as OpenCodeResponse[]) : null,
        )
      }
      // Backward-compatible: a synchronous server returns the full result directly.
      if (!data || typeof data.turn_id !== "string") {
        return data as OpenCodeResponse
      }
      const outcome = await pollTurn(sessionId, data.turn_id)
      if (outcome.ok) {
        // A resend that joined the event's still-running turn is a replay too: the hook applies
        // the same rules (e.g. no card once the conversation has moved on).
        if (options.eventId && data.replayed === true) {
          const result = outcome.result as OpenCodeResponse
          throw new EventAlreadyDeliveredError(options.eventId, result.event_messages ?? null)
        }
        return outcome.result as OpenCodeResponse
      }
      // The turn record was evicted, not necessarily the session: resend to the same session,
      // which returns the event's stored reply (a gone session answers the resend with 404).
      if (options.eventId && outcome.status === 404 && attempt < MAX_RETRIES) {
        logger.warn("event turn record gone, resending to the same session", { sessionId, attempt: attempt + 1 })
        continue
      }
      status = outcome.status ?? 500
      // Surface the server's mapped provider-error message (shown in the chat Alert) instead of a
      // generic one; a short string becomes the ApiError detail (see ApiError).
      lastError = new ApiError(status, "Agent turn failed", outcome.error ?? null, outcome.code)
    } else {
      status = resp.status
      if (status === 404) sessionMissing = true
      lastError = new ApiError(status, resp.statusText, null)
    }
    if (status === 500 && options.eventId && attempt < MAX_RETRIES) {
      logger.warn("turn failed, retrying event on the same session", { sessionId, attempt: attempt + 1 })
      continue
    }
    if ((status === 404 || status === 500) && attempt < MAX_RETRIES) {
      logger.warn("session error, creating new session with context replay", { conversationId, sessionId, status })
      useChatStore.getState().clearSessionId(conversationId)
      useChatStore.getState().setSessionStatus(conversationId, "reconnecting")
      sessionId = await getOrCreateSession(conversationId)
      sessionMissing = false  // a new session: the old one's 404 doesn't apply

      const messages = useChatStore.getState().getConversationMessages(conversationId)
      if (messages.length > 0) {
        const { summarizeConversation } = await import("@/lib/context-summarizer")
        const summary = summarizeConversation(messages)
        if (summary) {
          try {
            await fetch(`${getBaseUrl()}/agent/session/${sessionId}/message`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ agent: "morty", parts: [{ type: "text", text: summary }] }),
            })
            logger.info("context replayed to new session", { conversationId, sessionId })
          } catch {
            logger.warn("failed to replay context", { conversationId })
          }
        }
        useChatStore.getState().setSessionStatus(conversationId, "restored")
      }
      continue
    }
    if (status === 502 && attempt < MAX_RETRIES) {
      // A gateway error can also hide a request that reached the server: keep the session for an
      // idempotent event so the retry is deduplicated.
      if (options.eventId) {
        logger.warn("transient error, retrying event on the same session", { sessionId, status, attempt: attempt + 1 })
        continue
      }
      logger.warn("transient error, resetting session", {
        sessionId, status, attempt: attempt + 1,
      })
      useChatStore.getState().clearSessionId(conversationId)
      sessionId = await getOrCreateSession(conversationId)
      sessionMissing = false  // a new session: the old one's 404 doesn't apply
      continue
    }
    break
  }
  // A provider/model error (400) means only the chosen model was rejected — the opencode session
  // is still healthy, so keep it: switching back to a working model then resumes this conversation
  // instead of starting a fresh one. Reset only when the session/upstream may be unusable.
  const keepForEvent = !!options.eventId && !sessionMissing
  if (!keepForEvent && !shouldKeepSessionOnError(lastError)) {
    useChatStore.getState().clearSessionId(conversationId)
  }
  if (lastError instanceof ApiError && (lastError.status === 502 || lastError.status === 503)) {
    throw new ApiError(lastError.status, lastError.statusText, "Cannot reach Morty. Make sure the agent service is running.")
  }
  if (lastError instanceof TypeError || (lastError instanceof Error && lastError.message.includes("fetch"))) {
    throw new ApiError(0, "Network Error", "Cannot reach Morty. Make sure the agent service is running.")
  }
  throw lastError!
}

export async function sendOpenCodeMessageWithContext(
  conversationId: string,
  contextSummary: string,
  userMessage: string,
  modelSelection?: string,
): Promise<OpenCodeResponse> {
  await sendOpenCodeMessage(conversationId, contextSummary, modelSelection)
  return sendOpenCodeMessage(conversationId, userMessage, modelSelection)
}

export async function fetchSessionMessages(
  conversationId: string,
): Promise<OpenCodeResponse[]> {
  const sessionId = useChatStore.getState().getSessionId(conversationId)
  if (!sessionId) return []
  try {
    const resp = await fetch(`${getBaseUrl()}/agent/session/${sessionId}/message`)
    if (!resp.ok) {
      logger.warn("fetchSessionMessages failed", { sessionId, status: resp.status })
      return []
    }
    return await resp.json()
  } catch (err) {
    logger.warn("fetchSessionMessages error", { sessionId, error: err instanceof Error ? err.message : String(err) })
    return []
  }
}

export async function fetchPendingMessages(
  conversationId: string,
): Promise<OpenCodeResponse[]> {
  const sessionId = useChatStore.getState().getSessionId(conversationId)
  if (!sessionId) return []
  try {
    const resp = await fetch(`${getBaseUrl()}/agent/session/${sessionId}/pending`)
    if (!resp.ok) return []
    const data = await resp.json()
    return data.messages ?? []
  } catch {
    return []
  }
}

export async function generateChatTitle(message: string): Promise<string> {
  const resp = await fetch(`${getBaseUrl()}/agent/title`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  })
  if (!resp.ok) return message.slice(0, 40) + (message.length > 40 ? "..." : "")
  const data = await resp.json()
  return data.title || message.slice(0, 40)
}

// --- System ---

export function getHealth(): Promise<HealthResponse> {
  logger.debug("getHealth")
  return get<HealthResponse>("/api/v1/health")
}

export function getConfig(): Promise<ConfigResponse> {
  logger.debug("getConfig")
  return get<ConfigResponse>("/api/v1/config")
}

// --- MLflow: Experiments ---

export function searchMlflowExperiments(): Promise<{
  experiments: { experiment_id: string; name: string }[]
}> {
  return post<{ experiments: { experiment_id: string; name: string }[] }>(
    "/mlflow/api/2.0/mlflow/experiments/search",
    { max_results: 200 },
  )
}

// --- MLflow: Runs ---

export function searchMlflowRuns(body: {
  experiment_ids?: string[]
  filter_string?: string
  max_results?: number
  order_by?: string[]
  page_token?: string
}): Promise<MlflowRunsSearchResponse> {
  return post<MlflowRunsSearchResponse>("/mlflow/api/2.0/mlflow/runs/search", body)
}

export function deleteDataset(runId: string): Promise<void> {
  return post<void>("/mlflow/api/2.0/mlflow/runs/delete", { run_id: runId })
}

export function getMlflowRun(runId: string): Promise<{ run: MlflowRun }> {
  return get<{ run: MlflowRun }>(`/mlflow/api/2.0/mlflow/runs/get${buildQuery({ run_id: runId })}`)
}

export function getMlflowMetricHistory(
  runId: string,
  metricKey: string,
): Promise<{ metrics: MlflowMetricHistoryEntry[] }> {
  return get<{ metrics: MlflowMetricHistoryEntry[] }>(
    `/mlflow/api/2.0/mlflow/metrics/get-history${buildQuery({ run_id: runId, metric_key: metricKey })}`,
  )
}

// --- MLflow: Model Registry ---

export function searchMlflowRegisteredModels(
  filter?: string,
  maxResults?: number,
): Promise<MlflowRegisteredModelsResponse> {
  const query = buildQuery({ filter, max_results: maxResults?.toString() })
  return get<MlflowRegisteredModelsResponse>(`/mlflow/api/2.0/mlflow/registered-models/search${query}`)
}

export function searchMlflowModelVersions(filter: string): Promise<MlflowModelVersionsResponse> {
  const query = buildQuery({ filter })
  return get<MlflowModelVersionsResponse>(`/mlflow/api/2.0/mlflow/model-versions/search${query}`)
}

export function deleteMlflowRegisteredModel(name: string): Promise<void> {
  return del<void>("/mlflow/api/2.0/mlflow/registered-models/delete", { name })
}

export function setMlflowRunTag(runId: string, key: string, value: string): Promise<void> {
  return post<void>("/mlflow/api/2.0/mlflow/runs/set-tag", { run_id: runId, key, value })
}

export function updateMlflowRunName(runId: string, name: string): Promise<void> {
  return post<void>("/mlflow/api/2.0/mlflow/runs/update", { run_id: runId, run_name: name })
}

export function renameMlflowRegisteredModel(name: string, newName: string): Promise<void> {
  return post<void>("/mlflow/api/2.0/mlflow/registered-models/rename", { name, new_name: newName })
}

export function setMlflowRegisteredModelTag(name: string, key: string, value: string): Promise<void> {
  return post<void>("/mlflow/api/2.0/mlflow/registered-models/set-tag", { name, key, value })
}

// --- MLflow: AI Gateway (v3 endpoints API) ---

import type { MlflowGatewayEndpoint } from "@/types/api"

export async function getMlflowGatewayRoutes(): Promise<{ routes: MlflowGatewayRoute[] }> {
  const data = await get<{ endpoints: MlflowGatewayEndpoint[] }>(
    "/mlflow/api/3.0/mlflow/gateway/endpoints/list"
  )
  const routes: MlflowGatewayRoute[] = (data.endpoints ?? []).map((ep) => {
    const primary = ep.model_mappings?.find((m) => m.linkage_type === "PRIMARY")
    return {
      name: ep.name,
      route_type: "llm/v1/chat",
      model: {
        name: primary?.model_definition?.model_name ?? "",
        provider: primary?.model_definition?.provider ?? "",
      },
      endpoint_id: ep.endpoint_id,
    }
  })
  return { routes }
}

// --- Models (gateway / teacher-model catalog) ---

export interface GatewayModel {
  name: string
  provider: string
  model_name: string
}

export interface ModelsResponse {
  models: GatewayModel[]
  gateway_url: string
}

// The teacher-model catalog (MLflow AI Gateway, or direct providers via dropped-in
// keys) — this is what the SDG agent's `list_models` tool returns. Distinct from
// the OpenCode chat providers (/agent/provider) and from MLflow registered models.
export function listGatewayModels(): Promise<ModelsResponse> {
  return get<ModelsResponse>("/api/v1/models")
}

// --- Datasets ---

export interface DatasetListItem {
  run_id: string
  name: string
  topic: string
  source: string
  samples: string
  teacher_model: string
  job_id: string
  experiment_id: string
  created_at: number
}

export function listDatasets(search = ""): Promise<DatasetListItem[]> {
  const query = search ? buildQuery({ search }) : ""
  return get<DatasetListItem[]>(`/api/v1/datasets${query}`)
}

export interface DatasetDetailItem extends DatasetListItem {
  eval_metric_set: { metrics: string[]; rubric: { name: string; description: string }[] } | null
  artifacts: { path: string; file_size: number }[]
}

export function getDatasetByRun(runId: string): Promise<DatasetDetailItem> {
  return get<DatasetDetailItem>(`/api/v1/datasets/${encodeURIComponent(runId)}`)
}

export function uploadDataset(file: File): Promise<Job> {
  const formData = new FormData()
  formData.append("file", file)
  return request<Job>("/api/v1/datasets/upload", {
    method: "POST",
    body: formData,
  })
}

// --- Documents ---

import type { DocumentChunksResponse, DocumentRecord, DocumentUploadAccepted, DocumentUploadResponse } from "@/types/api"

export function getDocuments(): Promise<DocumentRecord[]> {
  return get<DocumentRecord[]>("/api/v1/documents")
}

export function getDocumentContent(id: string): Promise<DocumentUploadResponse> {
  return get<DocumentUploadResponse>(`/api/v1/documents/${id}/content`)
}

export function getDocumentChunks(id: string): Promise<DocumentChunksResponse> {
  return get<DocumentChunksResponse>(`/api/v1/documents/${id}/chunks`)
}

export function deleteDocument(id: string): Promise<void> {
  return del<void>(`/api/v1/documents/${id}`)
}

export interface ChunkOptions {
  output_format?: string
  chunker_type?: string
  chunk_size?: number
  chunk_overlap?: number
}

export async function uploadDocument(
  file: File,
  options: ChunkOptions = {},
): Promise<DocumentUploadAccepted> {
  const formData = new FormData()
  formData.append("file", file)
  const params = new URLSearchParams()
  if (options.output_format) params.set("output_format", options.output_format)
  if (options.chunker_type) params.set("chunker_type", options.chunker_type)
  if (options.chunk_size != null) params.set("chunk_size", String(options.chunk_size))
  if (options.chunk_overlap != null) params.set("chunk_overlap", String(options.chunk_overlap))
  const qs = params.toString()
  return request<DocumentUploadAccepted>(`/api/v1/documents/convert${qs ? `?${qs}` : ""}`, {
    method: "POST",
    body: formData,
  })
}

export function convertDocumentUrl(
  url: string,
  options: ChunkOptions = {},
): Promise<DocumentUploadAccepted> {
  return post<DocumentUploadAccepted>("/api/v1/documents/convert/url", {
    url,
    options: {
      output_format: options.output_format ?? "md",
      chunker_type: options.chunker_type ?? "sentence",
      chunk_size: options.chunk_size ?? 2048,
      chunk_overlap: options.chunk_overlap ?? 200,
    },
  })
}

// --- MLflow: Artifacts ---

/**
 * Fetch raw artifact content (e.g. a JSONL file) from the MLflow artifacts API.
 * Returns the raw text — caller is responsible for parsing.
 */
export async function getMlflowArtifactContent(
  experimentId: string,
  runId: string,
  artifactPath: string,
): Promise<string> {
  const url = `/api/v1/artifacts/${encodeURIComponent(experimentId)}/${encodeURIComponent(runId)}/${artifactPath}`
  logger.debug("getMlflowArtifactContent", { experimentId, runId, artifactPath })

  const response = await fetch(`${getBaseUrl()}${url}`, {
    headers: {
      "X-Request-ID": crypto.randomUUID(),
      ...getAuthHeaders(),
    },
  })

  if (!response.ok) {
    const raw = await response.text()
    let body: unknown = raw
    try { body = JSON.parse(raw) } catch { /* ignore parse errors */ }
    throw new ApiError(response.status, response.statusText, body)
  }

  return response.text()
}

export async function listArtifacts(
  experimentId: string,
  runId: string,
  path = "",
): Promise<{ files: { path: string; file_size: number }[] }> {
  const query = path ? `?path=${encodeURIComponent(path)}` : ""
  return get<{ files: { path: string; file_size: number }[] }>(
    `/api/v1/artifacts/${encodeURIComponent(experimentId)}/${encodeURIComponent(runId)}${query}`,
  )
}

export async function getArtifactJson(
  experimentId: string,
  runId: string,
  artifactPath: string,
): Promise<Record<string, unknown>[]> {
  const url = `/api/v1/artifacts/${encodeURIComponent(experimentId)}/${encodeURIComponent(runId)}/${artifactPath}`
  const response = await fetch(`${getBaseUrl()}${url}`, {
    headers: {
      "X-Request-ID": crypto.randomUUID(),
      ...getAuthHeaders(),
    },
  })
  if (!response.ok) {
    throw new ApiError(response.status, response.statusText, null)
  }
  return response.json()
}

export { ApiError }
