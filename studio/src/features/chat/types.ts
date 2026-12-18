import type { ModelCheckResult } from "@/types/api"

export interface OptionCard {
  title: string
  description: string
  value: string
}

// One reviewable system prompt in an SDG recipe, resolved by the backend. A recipe
// carries more than one (e.g. a ticket-generation prompt and an output prompt).
export interface PromptView {
  role: string
  label: string
  column: string
  text: string
}

// The pinned benchmark the eval card shows, from the server's catalog (not Morty's wording).
export interface BenchmarkView {
  id: string
  name: string
  metric: string
  noScore: string
  numFewShot: number | null
  maxSamples: number | null
  recipeFingerprint: string
}

export interface ProposedAction {
  action: string
  description: string
  params: Record<string, unknown>
  jobType?: "sdg" | "training" | "eval" | "serve"
  endpoint?: string
  config?: Record<string, unknown>
  parentJobId?: string
  recipe?: string
  dataRecordCount?: number | null
  // Backend-resolved output/system prompt for an SDG job (null when none was
  // confidently identified). Rendered verbatim instead of the client guessing it.
  // Mirrors the "output"-role entry in `prompts`; kept for back-compat.
  outputPrompt?: string | null
  // Every reviewable system prompt in the recipe (input generators + output),
  // rendered verbatim so the user reviews all of them, not just the output.
  prompts?: PromptView[]
  // Eval benchmark jobs: the pinned benchmark as the server resolved it.
  benchmark?: BenchmarkView | null
  // Model-liveness results for the endpoints the job will call. Definite failures never
  // reach a card, so these are passed or unverified; unverified ones render as warnings.
  modelChecks?: ModelCheckResult[]
  // Set on a retry card (validate_retry_job): Confirm posts these overrides to `endpoint`, the
  // retried job's retry endpoint, which clones the same config the card shows.
  retryOverrides?: Record<string, unknown>
}

// A confirmed card whose job creation the server rejected (e.g. the model check). Kept on the message
// (persisted) so the explanation shows whether or not Morty could be told about it.
export interface ActionBlocked {
  message: string
  jobType: string
  // Delivery of the blocked notice to Morty: "sending" while in flight, "failed" after the
  // automatic attempts (the bubble offers Retry), "delivered" once Morty has it, "deferred"
  // while a newer confirmation card is pending (sent once that card is confirmed or dismissed).
  notify: "sending" | "delivered" | "failed" | "deferred"
}

export interface ToolResult {
  name: string
  result: string
  collapsed: boolean
}

export interface ChatMessage {
  id: string
  role: "user" | "assistant"
  content: string
  timestamp: string
  toolResults: ToolResult[]
  proposedAction: ProposedAction | null
  optionCards: OptionCard[]
  selectedOptionValue?: string
  phase?: string
  streamStartedAt?: number
  model?: string
  // Set on a job-completion continuation turn, so the plan deriver can mark the
  // current phase terminal even when the driver never emits a "complete" signal_phase
  // (observed with GLM) — otherwise the progress bar strands on the last step.
  terminal?: boolean
  // Set when the user confirmed this message's card but the server rejected the job.
  actionBlocked?: ActionBlocked
}

export type ChatState =
  | "idle"
  | "streaming"
  | "tool_call"
  | "action_pending"
  | "done"
  | "error"

export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
}

export interface PlanStep {
  label: string
  status: "pending" | "active" | "completed"
}

export type PlanPhase = "sdg" | "training" | "eval"

export interface PhasePlan {
  phase: PlanPhase
  label: string
  steps: PlanStep[]
}

export interface OpenCodePartText {
  type: "text"
  text: string
}

export interface OpenCodePartToolInvocation {
  type: "tool-invocation"
  toolName: string
  input: Record<string, unknown>
}

export interface OpenCodePartToolResult {
  type: "tool-result"
  result: unknown
}

export interface OpenCodePartStepStart {
  type: "step-start"
}

export interface OpenCodePartStepFinish {
  type: "step-finish"
}

export interface OpenCodePartReasoning {
  type: "reasoning"
  text: string
}

export interface OpenCodePartTool {
  type: "tool"
  tool: string
  callID: string
  state: string | Record<string, unknown>
  input?: Record<string, unknown>
  output?: unknown
}

export type OpenCodePart =
  | OpenCodePartText
  | OpenCodePartToolInvocation
  | OpenCodePartToolResult
  | OpenCodePartStepStart
  | OpenCodePartStepFinish
  | OpenCodePartReasoning
  | OpenCodePartTool

export interface OpenCodeResponse {
  // On an event turn's result: the messages that turn itself produced.
  event_messages?: OpenCodeResponse[]
  info: {
    providerID: string
    modelID: string
    cost: number
    tokens: {
      input: number
      output: number
      reasoning: number
    }
    finish: string
    id: string
    sessionID: string
  }
  parts: OpenCodePart[]
}
