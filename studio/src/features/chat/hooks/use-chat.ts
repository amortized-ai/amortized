import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { sendOpenCodeMessage, fetchSessionMessages, fetchPendingMessages, generateChatTitle, createJob, getJob, getBaseUrl, ApiError, EventAlreadyDeliveredError } from "@/lib/api-client"
import { useChatStore, type PersistedMessage } from "@/stores/chat-store"
import { useSettingsStore } from "@/stores/settings-store"
import { jobTypeLabel } from "@/features/jobs/lib/format"
import { modelDisplayName } from "../models"
import { getLogger } from "@/lib/logger"

const logger = getLogger("use-chat")
import type {
  ActionBlocked,
  ChatMessage,
  ChatState,
  ProposedAction,
  ToolResult,
  OpenCodeResponse,
} from "../types"
import { unwrapToolResult, extractValidatedJobConfig, confirmEndpoint, VALIDATE_TO_CREATE_ENDPOINT } from "../utils/parse-tool-result"

function generateId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`
}

// Map a persisted message (the single source of truth) to the ChatMessage the UI renders.
function toChatMessage(m: PersistedMessage): ChatMessage {
  return {
    id: m.id,
    role: m.role,
    content: m.content,
    timestamp: m.timestamp,
    toolResults: m.toolResults ?? [],
    proposedAction: m.proposedAction ?? null,
    optionCards: m.optionCards ?? [],
    selectedOptionValue: m.selectedOptionValue,
    phase: m.phase,
    streamStartedAt: m.streamStartedAt,
    model: m.model,
    actionBlocked: m.actionBlocked,
  }
}

// Message for a model/auth turn failure, else null. Both model_unavailable and auth map to
// one abstracted message — we deliberately don't surface auth/key specifics (chat users
// don't own the server-side provider keys; leaking auth state is a security smell). Keyed on
// the proxy's exact code; rate_limit (transient) and tool_calling (picker-filtered) → null.
function modelFailureMessage(err: unknown, modelName: string): string | null {
  if (!(err instanceof ApiError)) return null
  if (err.code === "model_unavailable" || err.code === "auth") {
    return `Model "${modelName}" could not be reached. Check your provider or model configuration.`
  }
  return null
}

// Blocked-confirmation notices being delivered right now, by message id. Module-level so
// every mounted useChat (page, panel, sidebar) shares it: one delivery per message at a time, and
// a remount can tell an in-flight delivery from one a reload interrupted.
const blockedNoticeInFlight = new Set<string>()

// A conversation's running job, kept until it is known to be terminal. Only that job's own
// completion releases it (an older job's late completion must not), and the composer lock
// (jobInFlight) goes with it. With no job id recorded, any completion releases the lock.
function markJobRunning(convId: string, jobId: string): void {
  useChatStore.getState().setRunningJob(convId, jobId)
  useChatStore.getState().setJobInFlight(convId, true)
}

function releaseRunningJob(convId: string, jobId: string): void {
  const running = useChatStore.getState().runningJob[convId]
  if (running && running !== jobId) return
  useChatStore.getState().setRunningJob(convId, null)
  useChatStore.getState().setJobInFlight(convId, false)
}

function jobRunning(convId: string): boolean {
  const { runningJob, jobInFlight } = useChatStore.getState()
  return !!runningJob[convId] || !!jobInFlight[convId]
}

function anotherJobRunning(convId: string, jobId: string): boolean {
  const running = useChatStore.getState().runningJob[convId]
  return !!running && running !== jobId
}

const TERMINAL_JOB_STATUSES = new Set(["succeeded", "failed", "cancelled"])

const REQUEST_LOCK_TIMEOUT_MS = 15_000

// The event id is derived from the blocked message, so every send of the same notice — automatic
// or a user Retry — is the same event to the server, which runs it at most once.
function blockedNoticeEventId(messageId: string): string {
  return `confirmation_blocked:${messageId}`
}

// A 4xx from create rejects the job itself. Auth, timeouts, size and rate limits don't, and
// network errors / 5xx may be transient: those keep the error banner.
const NOT_A_JOB_REJECTION = new Set([401, 403, 408, 413, 429])
function isCreateRejection(err: unknown): err is ApiError {
  return err instanceof ApiError && err.status >= 400 && err.status < 500 && !NOT_A_JOB_REJECTION.has(err.status)
}

// The envelope's message plus its field details (a schema 422's message alone gives nothing to
// repair); model_check_failed messages already name each endpoint.
const MAX_REJECTION_DETAILS = 10

function rejectionDetail(item: unknown): string | null {
  if (typeof item === "string") return item
  if (!item || typeof item !== "object") return null
  const d = item as Record<string, unknown>
  const loc = Array.isArray(d.loc) ? d.loc.filter((p) => p !== "body").join(".") : ""
  const field = typeof d.field === "string" ? d.field : loc
  const message = typeof d.error === "string" ? d.error : typeof d.msg === "string" ? d.msg : ""
  if (!message) return null
  return field ? `${field}: ${message}` : message
}

function blockedMessage(err: ApiError): string {
  const body = err.body && typeof err.body === "object" ? (err.body as Record<string, unknown>) : {}
  const message = typeof body.message === "string" && body.message ? body.message : err.message
  if (err.code === "model_check_failed" || !Array.isArray(body.details)) return message
  const details = body.details.map(rejectionDetail).filter((d): d is string => !!d)
  if (details.length === 0) return message
  const shown = details.slice(0, MAX_REJECTION_DETAILS).map((d) => `- ${d}`)
  if (details.length > MAX_REJECTION_DETAILS) shown.push(`- … and ${details.length - MAX_REJECTION_DETAILS} more`)
  return [message, ...shown].join("\n")
}

function hasLaterUserTurn(convId: string, messageId: string): boolean {
  const msgs = useChatStore.getState().getConversationMessages(convId)
  const index = msgs.findIndex((m) => m.id === messageId)
  return index >= 0 && msgs.slice(index + 1).some((m) => m.role === "user")
}

function hasNewerPendingCard(convId: string, messageId: string): boolean {
  const msgs = useChatStore.getState().getConversationMessages(convId)
  const index = msgs.findIndex((m) => m.id === messageId)
  return index >= 0 && msgs.slice(index + 1).some((m) => m.proposedAction)
}

// A notice's Morty turn waits while a newer card is pending (it could re-validate into a second
// live card) or a job is running (it would wake Morty mid-job).
function noticeMayRun(convId: string, messageId: string): boolean {
  return !hasNewerPendingCard(convId, messageId) && !jobRunning(convId)
}

// Wait (bounded) until this conversation's request lock is free, then take it.
async function acquireRequestLock(convId: string, timeoutMs = REQUEST_LOCK_TIMEOUT_MS): Promise<boolean> {
  const deadline = Date.now() + timeoutMs
  while (!useChatStore.getState().tryStartRequest(convId)) {
    const remaining = deadline - Date.now()
    if (remaining <= 0) return false
    await new Promise<void>((resolve) => {
      let unsubscribe = () => {}
      const timer = setTimeout(() => { unsubscribe(); resolve() }, remaining)
      unsubscribe = useChatStore.subscribe(() => { clearTimeout(timer); unsubscribe(); resolve() })
    })
  }
  return true
}

// Resolve the model for a send and pin it: use the conversation's own model if set,
// else the global default. Stamps the assistant message (so its label is correct
// immediately, even mid-stream) and seeds the conversation's model on first send.
// Must be called BEFORE any await in the send flow so a later picker change cannot
// retroactively alter the model of an already-submitted turn.
function resolveAndPinModel(convId: string, assistantMessageId: string): string {
  const conv = useChatStore.getState().conversations.find((c) => c.id === convId)
  const model = conv?.model ?? useSettingsStore.getState().chatModelSelection
  useChatStore.getState().updateMessageFields(convId, assistantMessageId, { model })
  if (!conv?.model) useChatStore.getState().setConversationModel(convId, model)
  return model
}

const TOOL_BLOCK_RE =
  /<function_(?:calls|details|response|returns)>[\s\S]*?<\/function_(?:calls|details|response|returns)>/g
const INVOKE_NAME_RE = /<invoke name="([^"]+)">/g
const STRAY_TAG_RE = /<\/?(?:invoke|parameter|summary)[^>]*>[^<]*/g

function extractToolCalls(text: string): {
  cleanText: string
  tools: ToolResult[]
} {
  const seen = new Set<string>()
  for (const m of text.matchAll(INVOKE_NAME_RE)) {
    seen.add(normalizeToolName(m[1]!))
  }
  const tools: ToolResult[] = [...seen].map((name) => ({
    name,
    result: "",
    collapsed: true,
  }))
  const cleaned = text
    .replace(TOOL_BLOCK_RE, "")
    .replace(STRAY_TAG_RE, "")
    .replace(/<phase>[\w:_-]+<\/phase>/g, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
  return { cleanText: cleaned, tools }
}

function parseOpenCodeResponse(response: OpenCodeResponse): {
  content: string
  toolResults: ToolResult[]
} {
  let rawText = ""
  const toolResults: ToolResult[] = []

  for (const part of response.parts) {
    if (part.type === "text") {
      rawText += part.text ?? ""
    } else if (part.type === "tool") {
      toolResults.push({
        name: normalizeToolName(part.tool),
        result: serializeToolOutput(part.output ?? part.state ?? ""),
        collapsed: true,
      })
    }
  }

  const { cleanText, tools } = extractToolCalls(rawText)
  const seen = new Set(toolResults.map((t) => t.name.toLowerCase()))
  for (const t of tools) {
    const key = t.name.toLowerCase()
    if (!seen.has(key)) {
      seen.add(key)
      toolResults.push(t)
    }
  }

  return { content: cleanText, toolResults }
}

const UI_TOOLS = new Set([
  "present_options",
  "signal_phase",
  "get_model_pricing",
  "show_model_pricing",
  "show_prompt",
  "estimate_training_resources",
  "estimate_training_resources_batch",
  "show_vram_estimate",
  "submit_recipe_job",
  "create_sdg_job",
  "create_training_job",
  "validate_sdg_job",
  "validate_training_job",
  "validate_eval_job",
  "validate_recipe_job",
  "validate_retry_job",
  "create_job",
  "retry_job",
  "split_dataset",
  "merge_datasets",
])

const ALL_TURN_TOOLS = new Set(["signal_phase"])

const JOB_CREATION_TOOLS = new Set([
  "create_sdg_job",
  "create_training_job",
  "create_eval_job",
  "submit_recipe_job",
  "create_job",
  "retry_job",
  "split_dataset",
  "merge_datasets",
])

function normalizeToolName(raw: string): string {
  return raw.replace(/^(?:mcp_amortized__|amortized_)/, "")
}

function serializeToolOutput(value: unknown): string {
  if (typeof value === "string") return value
  return JSON.stringify(value)
}

function extractSessionData(
  sessionMessages: OpenCodeResponse[],
  existingTools: ToolResult[],
): { tools: ToolResult[]; text: string } {
  const seen = new Set(existingTools.map((t) => t.name.toLowerCase()))
  const tools = [...existingTools]
  const textParts: string[] = []

  let lastUserIdx = -1
  for (let i = sessionMessages.length - 1; i >= 0; i--) {
    const info = (sessionMessages[i] as unknown as Record<string, unknown>).info as Record<string, unknown> | undefined
    if (info?.role === "user") { lastUserIdx = i; break }
  }
  const currentTurnMessages = lastUserIdx >= 0
    ? sessionMessages.slice(lastUserIdx + 1)
    : sessionMessages

  // signal_phase drives the progress bar, so only collect it from the CURRENT
  // turn — not the whole session history. Each get_session_messages fetch builds
  // one assistant message; scanning all history re-attributes a session's first
  // phase signal to its latest turn. When control returns to the orchestrator
  // after the subagents finish, that would re-emit the orchestrator's stale
  // opening phase (e.g. training) as the last signal, snapping the bar back from
  // Evaluation. The turn's own phase is the one it signalled this turn.
  for (const msg of currentTurnMessages) {
    const info = (msg as unknown as Record<string, unknown>).info as Record<string, unknown> | undefined
    if (info?.role !== "assistant") continue

    for (const part of msg.parts) {
      if (part.type === "tool") {
        const name = normalizeToolName(part.tool ?? "")
        if (ALL_TURN_TOOLS.has(name)) {
          const stateObj = part.state as Record<string, unknown> | undefined
          const rawOutput = part.output ?? stateObj?.output ?? ""
          const output = typeof rawOutput === "string" ? rawOutput : JSON.stringify(rawOutput)
          tools.push({ name, result: output, collapsed: true })
        }
      }
    }
  }

  for (const msg of currentTurnMessages) {
    const info = (msg as unknown as Record<string, unknown>).info as Record<string, unknown> | undefined
    if (info?.role !== "assistant") continue

    for (const part of msg.parts) {
      if (part.type === "text" && part.text) {
        textParts.push(part.text)
      } else if (part.type === "tool") {
        const name = normalizeToolName(part.tool ?? "")
        // Some tools legitimately fire multiple times in one turn, so the
        // default by-name dedup would wrongly drop a result:
        //  - validate/create retries: the agent fixes a validation error and
        //    re-validates; keeping only the ERRORED result kills the card
        //    (the card builder below picks the last result that parses).
        //  - show_prompt: the agent may review several DISTINCT prompts in one
        //    turn (e.g. a ticket prompt and an output prompt); each must be
        //    rendered, not collapsed to the first.
        //  - present_options: same retry pattern as validate — a corrupted-args
        //    error (weak models emit stray XML in the JSON) then a clean retry;
        //    keeping only the errored result drops the options card.
        const allowDuplicates = name === "create_sdg_job" || name === "create_training_job" || name === "submit_recipe_job" || name === "create_job" || name === "retry_job" || name === "split_dataset" || name === "merge_datasets" || name === "show_prompt" || name === "present_options" || name.startsWith("validate_")
        if (UI_TOOLS.has(name) && !ALL_TURN_TOOLS.has(name) && (allowDuplicates || !seen.has(name.toLowerCase()))) {
          if (!allowDuplicates) seen.add(name.toLowerCase())
          const stateObj = part.state as Record<string, unknown> | undefined
          const rawOutput = part.output ?? stateObj?.output ?? ""
          const output = typeof rawOutput === "string" ? rawOutput : JSON.stringify(rawOutput)
          tools.push({ name, result: output, collapsed: true })
        }
      }
    }
  }

  const { cleanText } = extractToolCalls(textParts.join("\n"))
  return { tools, text: cleanText }
}

// Build the job-confirmation card from a turn's tool results. The agent may
// validate several times in one turn (fix an error, re-validate), so walk
// backwards and use the most recent result that parses as a valid config — an
// earlier ERRORED result must not shadow a later successful one. Shared by every
// path that renders an assistant turn (user send, async poll, job-finished
// notify) so the card is never dropped depending on how the turn was triggered.
function buildProposedAction(toolResults: ToolResult[]): ProposedAction | null {
  for (let i = toolResults.length - 1; i >= 0; i--) {
    const t = toolResults[i]!
    if (!(t.name in VALIDATE_TO_CREATE_ENDPOINT)) continue
    const validated = extractValidatedJobConfig(t.result)
    const endpoint = validated && confirmEndpoint(t.name, validated)
    if (validated && endpoint) {
      const retry = t.name === "validate_retry_job"
      return {
        action: `${retry ? "Retry" : "Create"} ${validated.jobType.toUpperCase()} Job`,
        description: retry ? `Run this ${validated.jobType} job again?` : `Submit this ${validated.jobType} job?`,
        params: validated.config,
        jobType: validated.jobType as "sdg" | "training" | "eval" | "serve",
        endpoint,
        config: validated.config,
        parentJobId: validated.parentJobId,
        recipe: validated.recipe,
        dataRecordCount: validated.dataRecordCount,
        outputPrompt: validated.outputPrompt,
        prompts: validated.prompts,
        benchmark: validated.benchmark,
        modelChecks: validated.modelChecks,
        ...(retry ? { retryOverrides: validated.retryOverrides } : {}),
      }
    }
  }
  return null
}

// Derive the current phase label (`phase` or `phase:step`) from a turn's signal_phase
// tool result. Extracted so the four render paths (send, async poll, job-notify,
// mount reconcile) stay in sync.
function extractPhase(toolResults: ToolResult[]): string | undefined {
  const phaseTool = [...toolResults].reverse().find((t) => t.name === "signal_phase")
  if (!phaseTool?.result) return undefined
  try {
    const p = typeof phaseTool.result === "string" ? JSON.parse(phaseTool.result) : phaseTool.result
    if (p?.phase) return p.step ? `${p.phase}:${p.step}` : p.phase
  } catch { /* ignore */ }
  return undefined
}

// Stable signature of a turn's present_options card: the question plus its option
// click-values, lowercased and order-independent. null when the turn has no
// present_options. Lets us tell "the model re-asked the exact same thing" apart
// from a legitimately different prompt.
function presentOptionsSignature(toolResults: ToolResult[]): string | null {
  // Walk backwards: a turn may carry an errored present_options (empty result)
  // followed by a clean retry, so the signature must come from the last result
  // that parses with options — not the leading error.
  for (let i = toolResults.length - 1; i >= 0; i--) {
    const tool = toolResults[i]!
    if (tool.name !== "present_options" || !tool.result) continue
    try {
      const parsed = typeof tool.result === "string" ? JSON.parse(tool.result) : tool.result
      if (!parsed?.options || !Array.isArray(parsed.options)) continue
      const values = (parsed.options as { title?: string; value?: string }[])
        .map((o) => (o.value ?? o.title ?? "").trim().toLowerCase())
        .filter(Boolean)
        .sort()
      if (values.length === 0) continue
      const question = typeof parsed.question === "string" ? parsed.question.trim().toLowerCase() : ""
      return `${question}||${values.join("|")}`
    } catch {
      continue
    }
  }
  return null
}

// Morty under protocol stress sometimes re-asks a question it just asked, with the
// same options, rendering a duplicate card. If this turn's present_options is
// identical to the previous populated assistant turn's, drop it — the earlier card
// is still on screen and clickable. Only consecutive repeats are suppressed (a
// later context change may legitimately re-surface the same choice), and every
// other tool result (job cards, phase signals) is kept intact.
function dedupeConsecutiveOptions(convId: string, toolResults: ToolResult[]): ToolResult[] {
  const sig = presentOptionsSignature(toolResults)
  if (!sig) return toolResults
  const msgs = useChatStore.getState().getConversationMessages(convId)
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i]!
    // A user response between the two cards breaks consecutiveness: a re-ask after the user
    // answered is legitimate, not a stutter — keep the new card.
    if (m.role === "user") return toolResults
    if (m.role !== "assistant") continue
    // Skip the current turn's empty placeholder assistant message.
    if (!m.content && (m.toolResults?.length ?? 0) === 0) continue
    const prevSig = presentOptionsSignature(m.toolResults ?? [])
    return prevSig === sig ? toolResults.filter((t) => t.name !== "present_options") : toolResults
  }
  return toolResults
}

function startThinkingTimer(
  convId: string,
  setStep: (s: string | null) => void,
  startTime?: number,
): () => void {
  const start = startTime ?? Date.now()
  let acting = false
  let pollDone = false

  const elapsed = (Date.now() - start) / 1000
  if (elapsed > 15) {
    setStep("Still working...")
  } else {
    setStep("Thinking...")
  }

  const timerId = setInterval(() => {
    const elapsed = (Date.now() - start) / 1000
    if (elapsed > 15) {
      setStep("Still working...")
    } else if (acting) {
      setStep("Acting...")
    }
  }, 1000)

  const pollId = setInterval(async () => {
    if (pollDone || acting) return
    try {
      const msgs = await fetchSessionMessages(convId)
      if (pollDone) return
      for (const msg of msgs) {
        if (msg.parts?.some((p: { type: string }) => p.type === "tool")) {
          acting = true
          setStep("Acting...")
          break
        }
      }
    } catch { /* ignore */ }
  }, 3000)

  return () => {
    pollDone = true
    clearInterval(timerId)
    clearInterval(pollId)
    setStep(null)
  }
}

/**
 * Chat hook. `messages` is derived directly from the zustand store (the single source
 * of truth), so unmounting mid-stream loses nothing: the in-flight send closure keeps
 * writing to the store and the remounted hook re-derives from it. Mounted inside a
 * component keyed by conversation id, so React handles conversation switching via
 * unmount/remount.
 */
export function useChat() {
  const currentConversationId = useChatStore((s) => s.currentConversationId)
  const setCurrentConversationId = useChatStore((s) => s.setCurrentConversationId)
  const addConversation = useChatStore((s) => s.addConversation)
  const addMessage = useChatStore((s) => s.addMessage)
  const updateConversationTitle = useChatStore((s) => s.updateConversationTitle)

  // Single source of truth: select the raw persisted array (a stable reference that only
  // changes when THIS conversation's messages change), then map to ChatMessage. No local
  // copy, no manual store<->local sync.
  const persisted = useChatStore((s) => {
    const conv = s.conversations.find((c) => c.id === s.currentConversationId)
    return conv?.messages
  })
  const messages = useMemo<ChatMessage[]>(
    () => (persisted ? persisted.map(toChatMessage) : []),
    [persisted],
  )
  const transcriptRevision = useChatStore(
    (s) => s.transcriptRevisions[s.currentConversationId ?? ""] ?? 0,
  )

  const [thinkingStep, setThinkingStep] = useState<string | null>(null)

  const requestInFlight = useChatStore(
    (s) => s.activeRequests[s.currentConversationId ?? ""] ?? false,
  )
  const requestError = useChatStore((s) => s.requestErrors[s.currentConversationId ?? ""])
  const lastMessage = persisted?.[persisted.length - 1]
  // Busy state follows the request, not the lifetime of a particular chat view.
  // Read the stored result on completion so a remounted view settles immediately too.
  // Only transient request errors drive the banner; persisted message.error excludes
  // failed turns from context replay, including job-completion fallback messages.
  const chatState: ChatState = requestInFlight
    ? "streaming"
    : requestError
      ? "error"
      : lastMessage?.proposedAction
        ? "action_pending"
        : messages.length > 0 ? "done" : "idle"
  const error = requestError ?? null
  const [currentToolCall, setCurrentToolCall] = useState<ToolResult | null>(null)

  // Every mounted view follows the same live request. Navigation only stops its
  // display timer; the detached request keeps its lock until its finally block.
  useEffect(() => {
    if (!requestInFlight || !currentConversationId) return
    const stored = useChatStore.getState().getConversationMessages(currentConversationId)
    return startThinkingTimer(currentConversationId, setThinkingStep, stored.at(-1)?.streamStartedAt)
  }, [currentConversationId, requestInFlight])

  const warmupPromiseRef = useRef<Promise<void> | null>(null)
  // resumeDeferredNotices is defined after sendMessage, which calls it.
  const resumeDeferredRef = useRef<((convId: string) => Promise<void>) | null>(null)

  // On mount, reconcile a conversation that was mid-stream.
  useEffect(() => {
    const convId = currentConversationId
    if (!convId || useChatStore.getState().activeRequests[convId]) return

    // No in-flight send, but the last turn is an empty assistant placeholder with
    // no tool output: an orphan from a send whose in-memory continuation was lost (a full
    // page reload). Mark it interrupted so the turn reads honestly and the user can resend.
    // A completed tool-only turn has toolResults, so it is left untouched.
    const stored = useChatStore.getState().getConversationMessages(convId)
    const last = stored[stored.length - 1]
    if (last && last.role === "assistant" && !last.content && (last.toolResults?.length ?? 0) === 0) {
      useChatStore.getState().updateMessageFields(convId, last.id, {
        content: "Response was interrupted. Send a new message to continue.",
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount-only reconciliation
  }, [])

  // Session warmup: verify the OpenCode session is still live, else rebuild it and replay
  // context. Recorded in a ref so a send awaits it before firing. A detached request
  // already owns its session; returning to that chat must not rebuild it mid-turn.
  useEffect(() => {
    if (!currentConversationId || useChatStore.getState().activeRequests[currentConversationId]) return
    const sessionId = useChatStore.getState().getSessionId(currentConversationId)
    if (!sessionId) return
    const msgs = useChatStore.getState().getConversationMessages(currentConversationId)
    if (msgs.length === 0) return

    const convId = currentConversationId
    let cancelled = false

    async function warmup() {
      try {
        const resp = await fetch(`${getBaseUrl()}/agent/session/${sessionId}/message`)
        if (resp.ok) {
          if (!cancelled) useChatStore.getState().setSessionStatus(convId, "connected")
          return
        }
        // Only a 404 means the session is gone. Keep it through transient errors: it also holds
        // the server's record of delivered events.
        if (resp.status !== 404) {
          if (!cancelled) useChatStore.getState().setSessionStatus(convId, "unknown")
          return
        }
      } catch {
        if (!cancelled) useChatStore.getState().setSessionStatus(convId, "unknown")
        return
      }

      if (cancelled) return
      useChatStore.getState().setSessionStatus(convId, "reconnecting")
      useChatStore.getState().clearSessionId(convId)

      try {
        const createResp = await fetch(`${getBaseUrl()}/agent/session`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        })
        if (!createResp.ok) throw new Error("Failed to create session")
        const { id: newSessionId } = await createResp.json()
        useChatStore.getState().setSessionId(convId, newSessionId)

        const { summarizeConversation } = await import("@/lib/context-summarizer")
        const summary = summarizeConversation(msgs)
        if (summary) {
          const replayResp = await fetch(`${getBaseUrl()}/agent/session/${newSessionId}/message`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ agent: "morty", parts: [{ type: "text", text: summary }] }),
          })
          if (!replayResp.ok) {
            logger.warn("session context replay failed", { convId, status: replayResp.status })
          }
        }
        if (!cancelled) {
          useChatStore.getState().setSessionStatus(convId, "restored")
          logger.info("session warmup complete", { convId, newSessionId })
        }
      } catch (err) {
        if (!cancelled) {
          useChatStore.getState().clearSessionId(convId)
          useChatStore.getState().setSessionStatus(convId, "unknown")
          logger.warn("session warmup failed", { convId, error: err instanceof Error ? err.message : String(err) })
        }
      }
    }

    warmupPromiseRef.current = warmup()
    return () => { cancelled = true }
  }, [currentConversationId])

  // Poll for asynchronous follow-up turns the agent produced out of band, appending them
  // to the store (the derived selector renders them).
  useEffect(() => {
    if (!currentConversationId) return
    const convId = currentConversationId

    const pollPending = async () => {
      if (useChatStore.getState().activeRequests[convId]) return

      try {
        const pending = await fetchPendingMessages(convId)
        if (pending.length === 0) return

        for (const response of pending) {
          const parsed = parseOpenCodeResponse(response)
          const session = extractSessionData([response], parsed.toolResults)
          const pendingToolResults = dedupeConsecutiveOptions(convId, session.tools)
          const proposedAction = buildProposedAction(pendingToolResults)

          addMessage(convId, {
            id: generateId(),
            role: "assistant",
            content: session.text || parsed.content,
            timestamp: new Date().toISOString(),
            toolResults: pendingToolResults,
            proposedAction,
            phase: extractPhase(pendingToolResults),
          })
        }
      } catch {
        // Silently continue polling
      }
    }

    const interval = setInterval(pollPending, 5000)
    return () => clearInterval(interval)
  }, [currentConversationId, addMessage])

  const clearProposedActions = useCallback(() => {
    const convId = currentConversationId
    if (!convId) return
    const store = useChatStore.getState()
    for (const m of store.getConversationMessages(convId)) {
      if (m.proposedAction) {
        store.updateMessageFields(convId, m.id, { proposedAction: null })
      }
    }
  }, [currentConversationId])

  const selectOption = useCallback((messageId: string, value: string) => {
    if (currentConversationId) {
      useChatStore.getState().updateMessageFields(currentConversationId, messageId, { selectedOptionValue: value })
    }
  }, [currentConversationId])

  const sendMessage = useCallback(
    async (content: string): Promise<boolean> => {
      // Resolve the conversation id synchronously up front (generate one for a new
      // conversation) so the lock is keyed consistently and acquired BEFORE any await —
      // no check-then-act gap, and the same key is released in `finally`.
      const existingConvId = currentConversationId ?? useChatStore.getState().currentConversationId
      const convId = existingConvId ?? `conv-${Date.now()}`
      const isNewConversation = !existingConvId

      // Sequential model: while a job is running (its monitor card is progressing),
      // block all new user input — typed messages and option picks (which route
      // through here) alike. The input is visually disabled too, but guard the logic
      // so no raced/programmatic send reaches Morty mid-job. The job_complete
      // continuation uses its own path and stays exempt, so it can clear the lock.
      if (
        useChatStore.getState().getJobInFlight(convId) ||
        !useChatStore.getState().tryStartRequest(convId)
      ) {
        return false
      }

      const assistantId = generateId()
      try {
        setCurrentToolCall(null)
        if (chatState === "action_pending") clearProposedActions()

        let needsAutoTitle = false
        if (isNewConversation) {
          addConversation({
            id: convId,
            title: "New conversation",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
            messages: [],
          })
          needsAutoTitle = true
        } else {
          const conv = useChatStore.getState().conversations.find((c) => c.id === convId)
          const userMessageCount = conv?.messages.filter((m) => m.role === "user").length || 0
          if (conv && conv.title === "New conversation" && userMessageCount === 0) {
            needsAutoTitle = true
          }
        }

        // Count history BEFORE this turn's messages so the "rebuilt" status below can tell a
        // real session rebuild (existing history, no live session) from a new conversation's
        // first send (no history) — the latter must not be flagged as rebuilt.
        const priorMessageCount = useChatStore.getState().getConversationMessages(convId).length

        const streamStart = Date.now()
        addMessage(convId, {
          id: generateId(),
          role: "user",
          content,
          timestamp: new Date().toISOString(),
        })
        addMessage(convId, {
          id: assistantId,
          role: "assistant",
          content: "",
          timestamp: new Date().toISOString(),
          streamStartedAt: streamStart,
        })

        // Capture and pin the model BEFORE warmup — if the user changes the picker
        // while warmup is pending, this already-submitted turn must keep its model.
        const modelToSend = resolveAndPinModel(convId, assistantId)

        // Make this conversation current now so the keyed view shows the new turn
        // immediately (the messages selector keys off currentConversationId).
        if (isNewConversation) setCurrentConversationId(convId)

        if (warmupPromiseRef.current) {
          await warmupPromiseRef.current
          warmupPromiseRef.current = null
        }

        try {
          const hadPriorSession = !!useChatStore.getState().getSessionId(convId)
          logger.info("sending to OpenCode", { conversationId: convId })
          const response = await sendOpenCodeMessage(convId, content, modelToSend)
          logger.info("OpenCode response received", {
            provider: response.info?.providerID,
            model: response.info?.modelID,
            parts: response.parts?.length,
          })

          const parsed = parseOpenCodeResponse(response)
          const sessionMessages = await fetchSessionMessages(convId)
          const session = extractSessionData(sessionMessages, parsed.toolResults)
          const toolResults = dedupeConsecutiveOptions(convId, session.tools)
          const responseContent = session.text || parsed.content

          if (toolResults.length > 0) {
            setCurrentToolCall(toolResults[toolResults.length - 1]!)
          }

          const proposedAction = buildProposedAction(toolResults)

          useChatStore.getState().updateMessageFields(convId, assistantId, {
            content: responseContent,
            toolResults,
            proposedAction,
            phase: extractPhase(toolResults),
          })

          const createdJobIds = toolResults.flatMap((t) => {
            if (!JOB_CREATION_TOOLS.has(t.name)) return []
            const parsed = unwrapToolResult(t.result) as { id?: unknown } | null
            return typeof parsed?.id === "string" && parsed.id.length > 0 ? [parsed.id] : []
          })
          if (createdJobIds.length > 0) markJobRunning(convId, createdJobIds.at(-1)!)

          useChatStore.getState().setSessionStatus(convId, "connected")

          if (!hadPriorSession && priorMessageCount > 0) {
            useChatStore.getState().setSessionStatus(convId, "rebuilt")
          }

          if (needsAutoTitle) {
            generateChatTitle(content).then((title) => {
              updateConversationTitle(convId, title)
            }).catch(() => {
              updateConversationTitle(convId, content.slice(0, 40) + (content.length > 40 ? "..." : ""))
            })
          }
        } catch (err) {
          const rawMsg = err instanceof Error ? err.message : "Unknown error"
          logger.error("OpenCode error", { error: rawMsg, code: err instanceof ApiError ? err.code : undefined })
          // A model/auth failure shows an abstracted message instead of a raw "Error: …" (the
          // composer block can't catch this — the model passed the picker's static checks but
          // failed at runtime).
          const errMsg = modelFailureMessage(err, modelDisplayName(modelToSend))
          // Keep the assistant placeholder and persist the message into it, so the failed
          // turn survives navigation instead of vanishing. Flag it as an error so context
          // replay skips it (a failed turn is not something the assistant actually said).
          useChatStore.getState().updateMessageFields(convId, assistantId, {
            content: errMsg ?? `Error: ${rawMsg}`,
            error: true,
          })
          useChatStore.getState().setRequestError(convId, errMsg ?? rawMsg)
        }
      } finally {
        useChatStore.getState().finishRequest(convId)
      }
      // The turn may have dismissed the card a notice was deferred behind.
      void resumeDeferredRef.current?.(convId)
      // Reached only when the message was accepted (the guard above returns false
      // instead). A caught turn error still counts as sent — the user turn was posted.
      return true
    },
    [
      chatState,
      currentConversationId,
      addConversation,
      addMessage,
      updateConversationTitle,
      setCurrentConversationId,
      clearProposedActions,
    ],
  )

  // One automatic (system-event) turn: a job-completion wake-up, or a blocked confirmation. The
  // caller holds the conversation's request lock. Renders Morty's reply — including a fresh
  // confirmation card if it re-validates — and returns whether Morty answered.
  const runSystemEventTurn = useCallback(async (
    convId: string,
    text: string,
    opts: {
      event: string
      outcome?: string
      jobType?: string
      mode?: string
      terminal?: boolean
      fallbackError: string
      // false: on failure drop the placeholder instead of persisting an error turn (the caller
      // reports the failure itself and may retry).
      keepFailedTurn?: boolean
      // Stable id making the send idempotent server-side (see SendOptions.eventId).
      eventId?: string
      // false: no card from a replayed reply (the conversation has moved on).
      allowReplayCard?: boolean
    },
  ): Promise<boolean> => {
    const placeholderId = generateId()
    addMessage(convId, {
      id: placeholderId,
      role: "assistant",
      content: "",
      timestamp: new Date().toISOString(),
    })
    // Automatic turns belong to the conversation — use (and stamp) its model too, so they don't
    // silently run on a different model or render unlabeled.
    const modelToSend = resolveAndPinModel(convId, placeholderId)
    try {
      const args = [convId, text, modelToSend, opts.event, opts.outcome, opts.jobType, opts.mode] as const
      const response = opts.eventId
        ? await sendOpenCodeMessage(...args, { eventId: opts.eventId })
        : await sendOpenCodeMessage(...args)
      const parsed = parseOpenCodeResponse(response)
      // Render an event turn from its own messages only; the session's latest may be another
      // turn's.
      const ownMessages = response.event_messages ?? (opts.eventId ? [] : undefined)
      const boundary = { info: { role: "user" }, parts: [] } as unknown as OpenCodeResponse
      const sessionMessages = ownMessages ? [boundary, ...ownMessages] : await fetchSessionMessages(convId)
      const session = extractSessionData(sessionMessages, parsed.toolResults)
      const toolResults = dedupeConsecutiveOptions(convId, session.tools)
      // An automatic turn may re-validate (a failed job whose config the agent then fixes, or
      // a blocked confirmation's corrected endpoint), so it can carry a confirmation card.
      const proposedAction = buildProposedAction(toolResults)
      useChatStore.getState().updateMessageFields(convId, placeholderId, {
        content: session.text || parsed.content,
        toolResults,
        proposedAction,
        phase: extractPhase(toolResults),
        ...(opts.terminal ? { terminal: true } : {}),
      })
      return true
    } catch (err) {
      if (err instanceof EventAlreadyDeliveredError) {
        // An earlier send got through: show that turn's own reply if the server kept it.
        if (err.messages?.length) {
          const boundary = { info: { role: "user" }, parts: [] } as unknown as OpenCodeResponse
          const session = extractSessionData([boundary, ...err.messages], [])
          const toolResults = dedupeConsecutiveOptions(convId, session.tools)
          useChatStore.getState().updateMessageFields(convId, placeholderId, {
            content: session.text,
            toolResults,
            proposedAction: opts.allowReplayCard === false ? null : buildProposedAction(toolResults),
            phase: extractPhase(toolResults),
          })
        } else {
          useChatStore.getState().removeMessage(convId, placeholderId)
        }
        return true
      }
      const rawMsg = err instanceof Error ? err.message : String(err)
      if (opts.keepFailedTurn === false) {
        useChatStore.getState().removeMessage(convId, placeholderId)
      } else {
        // An automatic turn bypasses the composer's unavailable-model block. A model/auth failure
        // shows the abstracted message; otherwise the caller's fallback. (We never silently
        // switch the model here.)
        const errMsg = modelFailureMessage(err, modelDisplayName(modelToSend))
        useChatStore.getState().updateMessageFields(convId, placeholderId, {
          content: errMsg ?? opts.fallbackError,
          // Flag as an error so context replay skips it (a failed turn isn't assistant output),
          // while the chat still shows the persisted text.
          error: true,
        })
      }
      logger.error("system event turn failed", { event: opts.event, error: rawMsg })
      return false
    }
  }, [addMessage])

  // Tell Morty the server rejected a confirmed job (e.g. the model check). No job was created, so no
  // job_complete will ever wake Morty — this is the only signal it gets. One automatic delivery
  // (sendOpenCodeMessage retries the transport, idempotently via the event id); if it fails the
  // bubble offers Retry, which resends the same event. The "Not submitted" explanation stays
  // visible either way. Always delivered to the conversation the card was confirmed in.
  const deliverBlockedNotice = useCallback(async (
    convId: string, messageId: string,
  ): Promise<ActionBlocked["notify"] | undefined> => {
    if (blockedNoticeInFlight.has(messageId)) return undefined
    const findBlocked = () =>
      useChatStore.getState().getConversationMessages(convId).find((m) => m.id === messageId)?.actionBlocked
    const blocked = findBlocked()
    if (!blocked) return undefined
    const setNotify = (notify: ActionBlocked["notify"]) => {
      const current = findBlocked()
      if (current) useChatStore.getState().updateMessageFields(convId, messageId, { actionBlocked: { ...current, notify } })
      return notify
    }
    if (!noticeMayRun(convId, messageId)) {
      return setNotify("deferred") // resumed by resumeDeferredNotices once it may run
    }
    blockedNoticeInFlight.add(messageId)
    setNotify("sending")
    try {
      if (!useChatStore.getState().conversations.some((c) => c.id === convId)) return undefined
      // Like sendMessage: let a pending session warmup settle first, so a warmup that replaces
      // the session can't swap it out mid-delivery (the server dedups events per session).
      if (warmupPromiseRef.current) await warmupPromiseRef.current
      if (!(await acquireRequestLock(convId))) {
        return setNotify("failed")
      }
      // A card or job may have appeared while waiting for the lock.
      if (!noticeMayRun(convId, messageId)) {
        useChatStore.getState().finishRequest(convId)
        return setNotify("deferred")
      }
      let delivered = false
      try {
        delivered = await runSystemEventTurn(
          convId,
          `${jobTypeLabel(blocked.jobType)} submission was rejected before a job was created. ${blocked.message}`,
          {
            event: "confirmation_blocked",
            jobType: blocked.jobType,
            fallbackError: "",
            keepFailedTurn: false,
            eventId: blockedNoticeEventId(messageId),
            allowReplayCard: !hasLaterUserTurn(convId, messageId),
          },
        )
      } finally {
        useChatStore.getState().finishRequest(convId)
      }
      return setNotify(delivered ? "delivered" : "failed")
    } finally {
      blockedNoticeInFlight.delete(messageId)
    }
  }, [runSystemEventTurn])

  // One at a time, oldest first: each turn may produce a card that defers the rest.
  const resumeDeferredNotices = useCallback(async (convId: string) => {
    for (;;) {
      const next = useChatStore.getState().getConversationMessages(convId)
        .find((m) => m.actionBlocked?.notify === "deferred")
      if (!next) return
      if ((await deliverBlockedNotice(convId, next.id)) !== "delivered") return
    }
  }, [deliverBlockedNotice])

  resumeDeferredRef.current = resumeDeferredNotices

  const retryBlockedNotice = useCallback((messageId: string) => {
    const convId = currentConversationId ?? useChatStore.getState().currentConversationId
    if (convId) void deliverBlockedNotice(convId, messageId)
  }, [currentConversationId, deliverBlockedNotice])

  // A notice still "sending" after a reload or remount was interrupted (deliveries are tracked in
  // memory): show Retry instead of resending automatically, so it's never delivered twice.
  const hasHydrated = useChatStore((s) => s._hasHydrated)
  useEffect(() => {
    if (!hasHydrated) return
    const store = useChatStore.getState()
    for (const conv of store.conversations) {
      for (const m of store.getConversationMessages(conv.id)) {
        const blocked = m.actionBlocked
        const interrupted = blocked?.notify === "sending" || blocked?.notify === "deferred"
        if (blocked && interrupted && !blockedNoticeInFlight.has(m.id)) {
          store.updateMessageFields(conv.id, m.id, { actionBlocked: { ...blocked, notify: "failed" } })
        }
      }
    }
  }, [hasHydrated])

  // Two live cards can coexist, so Confirm submits the clicked one (newest when no id is given).
  const confirmAction = useCallback(async (messageId?: string) => {
    const convId = currentConversationId ?? useChatStore.getState().currentConversationId
    if (!convId) return
    const msgs = useChatStore.getState().getConversationMessages(convId)
    const actionMsg = messageId
      ? msgs.find((m) => m.id === messageId)
      : [...msgs].reverse().find((m) => m.proposedAction)
    if (!actionMsg?.proposedAction) return

    const { endpoint, config, parentJobId, recipe, jobType, retryOverrides } = actionMsg.proposedAction as ProposedAction
    if (!endpoint) return

    let body: Record<string, unknown>
    if (endpoint === "/api/v1/jobs/recipe") {
      body = { recipe, overrides: {}, parent_job_id: parentJobId }
    } else if (retryOverrides) {
      // The retry endpoint clones the retried job's config again with the same overrides.
      body = { ...retryOverrides }
    } else {
      body = { ...config }
      if (parentJobId) body.parent_job_id = parentJobId
    }

    // One job at a time per conversation; the card stays.
    if (jobRunning(convId)) {
      useChatStore.getState().setRequestError(
        convId, "A job is already running in this conversation. Confirm this one once it finishes.",
      )
      return
    }
    if (!useChatStore.getState().tryStartRequest(convId)) return

    let blockedMessageId: string | null = null
    try {
      const job = await createJob(endpoint, body)

      const jobToolResult: ToolResult = {
        name: `create_${jobType}_job`,
        result: JSON.stringify(job),
        collapsed: true,
      }

      const store = useChatStore.getState()
      markJobRunning(convId, job.id)
      store.updateMessageFields(convId, actionMsg.id, {
        proposedAction: null,
        toolResults: [...(actionMsg.toolResults ?? []), jobToolResult],
      })

      // Sequential model: do NOT notify Morty that the job was submitted. Any message
      // here wakes Morty mid-job and it chatters ("I'll monitor… nothing needed from
      // you until then") — a promise pull-based continuation can't keep. Leave Morty
      // idle; the user sees the submission via the job-monitor card. The lineage this
      // POST used to carry (the real job id) is folded into the single job_complete
      // wake (processJobNotifyQueue), which is the only point Morty needs it.
    } catch (err) {
      if (isCreateRejection(err)) {
        // Replace the card with the server's reason and tell Morty in this conversation.
        useChatStore.getState().updateMessageFields(convId, actionMsg.id, {
          proposedAction: null,
          actionBlocked: { message: blockedMessage(err), jobType: jobType ?? "", notify: "sending" },
        })
        blockedMessageId = actionMsg.id
      } else {
        useChatStore.getState().setRequestError(convId, err instanceof Error ? err.message : "Failed to submit job")
      }
    } finally {
      useChatStore.getState().finishRequest(convId)
    }
    // A created job defers notices until it completes.
    if (blockedMessageId) {
      void deliverBlockedNotice(convId, blockedMessageId).then(() => resumeDeferredNotices(convId))
    }
  }, [currentConversationId, deliverBlockedNotice, resumeDeferredNotices])

  const rejectAction = useCallback(async () => {
    const convId = currentConversationId ?? useChatStore.getState().currentConversationId
    if (!convId) return
    const hasAction = useChatStore.getState().getConversationMessages(convId).some((m) => m.proposedAction)
    if (!hasAction || useChatStore.getState().activeRequests[convId]) return

    clearProposedActions()
    useChatStore.getState().setRequestError(convId, null)

    const sessionId = useChatStore.getState().getSessionId(convId)
    if (sessionId) {
      try {
        const resp = await fetch(`${getBaseUrl()}/agent/session/${sessionId}/message`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            agent: "morty",
            parts: [{ type: "text", text: "Job submission was cancelled by the user. Ask what they'd like to change." }],
          }),
        })
        if (!resp.ok) {
          logger.warn("morty rejection notification failed", { status: resp.status })
        }
      } catch (notifyErr) {
        logger.warn("morty rejection notification error", { error: notifyErr instanceof Error ? notifyErr.message : String(notifyErr) })
      }
    }
    void resumeDeferredNotices(convId) // the pending card is dismissed; older notices may go now
  }, [currentConversationId, clearProposedActions, resumeDeferredNotices])

  const jobNotifyQueueRef = useRef<Array<{ jobId: string; jobType: string; status: string; convId: string; mode?: string }>>([])
  const jobNotifyRunningRef = useRef(false)
  // Per-job attempt count that PERSISTS across notify calls (the in-loop
  // consecutiveFailures resets each drain). A continuation that keeps failing is
  // capped here so a re-fired notification can't retry the same job forever.
  const jobNotifyAttemptsRef = useRef<Map<string, number>>(new Map())
  const MAX_JOB_ATTEMPTS = 3

  const processJobNotifyQueue = useCallback(async () => {
    if (jobNotifyRunningRef.current) return
    jobNotifyRunningRef.current = true

    const MAX_FAILURES = 3
    let consecutiveFailures = 0

    try {
      while (jobNotifyQueueRef.current.length > 0) {
        const { convId: nextConvId, jobId: nextJobId } = jobNotifyQueueRef.current[0]!
        const store = useChatStore.getState()
        // Another mounted view may have delivered the same notification while we waited.
        if (!store.conversations.some((c) => c.id === nextConvId) || store.getNotifiedJobs(nextConvId).includes(nextJobId)) {
          jobNotifyQueueRef.current.shift()
          continue
        }
        const nextMessages = store.getConversationMessages(nextConvId)
        // Also wait while a different job runs here: its completion turn would wake Morty mid-job.
        if (
          store.activeRequests[nextConvId]
          || nextMessages.at(-1)?.proposedAction
          || anotherJobRunning(nextConvId, nextJobId)
        ) {
          // Keep the entry until the blocker clears, even after this view unmounts or
          // jobInFlight resets. Store changes wake the queue without a polling timeout.
          await new Promise<void>((resolve) => {
            const unsubscribe = useChatStore.subscribe(() => {
              unsubscribe()
              resolve()
            })
          })
          continue
        }

        if (consecutiveFailures >= MAX_FAILURES) {
          logger.warn("job notify queue circuit breaker tripped", { failures: consecutiveFailures })
          jobNotifyQueueRef.current.length = 0
          break
        }

        if (!useChatStore.getState().tryStartRequest(nextConvId)) continue
        const { jobId, jobType, status, convId, mode } = jobNotifyQueueRef.current.shift()!

        try {
          releaseRunningJob(convId, jobId)
          const answered = await runSystemEventTurn(
            convId,
            // Neutral FACT only. The behaviour (orchestrator → present next steps; subagent →
            // hand back on its deliverable) lives in the resident prompts, not in this shared
            // user-text — which reaches whoever is active, so an orchestrator-worded routing
            // instruction here reaches subagents too and countermands their hand-back. status /
            // jobType / mode ride the structured fields below; the proxy reads those, not this text.
            `Job ${jobId} (${jobType}) finished with status: ${status}.`,
            {
              event: "job_complete",
              outcome: status,
              jobType,
              mode,
              terminal: true,
              fallbackError: "I wasn't able to suggest next steps. You can ask me what to do next.",
            },
          )
          if (answered) {
            useChatStore.getState().addNotifiedJob(convId, jobId)
            jobNotifyAttemptsRef.current.delete(jobId)
            consecutiveFailures = 0
          } else {
            consecutiveFailures++
            const attempts = (jobNotifyAttemptsRef.current.get(jobId) ?? 0) + 1
            jobNotifyAttemptsRef.current.set(jobId, attempts)
            // Give up on a persistently-failing job: mark it notified so a re-fired
            // notification (watcher or poll) doesn't re-enqueue and retry it forever.
            if (attempts >= MAX_JOB_ATTEMPTS) {
              useChatStore.getState().addNotifiedJob(convId, jobId)
              jobNotifyAttemptsRef.current.delete(jobId)
            }
            logger.error("job completion notification failed", { jobId, attempts, consecutiveFailures })
          }
        } finally {
          useChatStore.getState().finishRequest(convId)
        }
        void resumeDeferredNotices(convId)
      }
    } finally {
      jobNotifyRunningRef.current = false
    }
  }, [runSystemEventTurn, resumeDeferredNotices])

  const notifyJobComplete = useCallback(async (jobId: string, jobType: string, status: string, mode?: string) => {
    const convId = currentConversationId ?? useChatStore.getState().currentConversationId
    if (!convId) return

    const notified = useChatStore.getState().getNotifiedJobs(convId)
    if (notified.includes(jobId)) return

    // The job is terminal now, even if Morty's notification has to wait for the request lock.
    releaseRunningJob(convId, jobId)
    jobNotifyQueueRef.current.push({ jobId, jobType, status, convId, mode })
    await processJobNotifyQueue()
  }, [currentConversationId, processJobNotifyQueue])

  const jobInFlight = useChatStore(
    (s) => s.jobInFlight[s.currentConversationId ?? ""] ?? false,
  )
  const runningJobId = useChatStore(
    (s) => s.runningJob[s.currentConversationId ?? ""] ?? null,
  )

  useEffect(() => {
    if ((!jobInFlight && !runningJobId) || !currentConversationId) return
    const convId = currentConversationId
    // Unlocks the composer at once, but releases the running job only once its status is verified
    // terminal (or it no longer exists): until then Confirm and other jobs' completion turns wait.
    const recover = (reason: string) => {
      if (useChatStore.getState().jobInFlight[convId]) {
        logger.warn(`jobInFlight cleared (${reason})`, { convId })
        useChatStore.getState().setJobInFlight(convId, false)
      }
      const jobId = useChatStore.getState().runningJob[convId]
      if (!jobId) return
      getJob(jobId)
        .then((job) => {
          if (TERMINAL_JOB_STATUSES.has(job.status)) releaseRunningJob(convId, jobId)
        })
        .catch((err: unknown) => {
          if (err instanceof ApiError && err.status === 404) releaseRunningJob(convId, jobId)
        })
    }
    // A returning user may have missed the completion notification (tab closed, server
    // restarted): unlock the composer rather than make them wait out the fallback. The agent
    // proxy's stage gate still blocks a premature forward step.
    const onFocus = () => recover("window focus")
    window.addEventListener("focus", onFocus)
    const interval = setInterval(() => recover("timeout"), 5 * 60 * 1000)
    return () => {
      window.removeEventListener("focus", onFocus)
      clearInterval(interval)
    }
  }, [jobInFlight, runningJobId, currentConversationId])

  const isStreaming = requestInFlight || jobInFlight

  const latestAction = [...messages].reverse().find((m) => m.proposedAction !== null)?.proposedAction ?? null

  return {
    messages,
    transcriptRevision,
    sendMessage,
    selectOption,
    isStreaming,
    jobInFlight,
    error,
    chatState,
    currentToolCall,
    thinkingStep,
    proposedAction: latestAction,
    confirmAction,
    rejectAction,
    retryBlockedNotice,
    notifyJobComplete,
  }
}
