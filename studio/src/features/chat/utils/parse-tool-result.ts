import type { ModelCheckResult } from "@/types/api"
import type { BenchmarkView, PromptView } from "../types"

interface McpContentBlock {
  type: string
  text?: string
}

function extractPromptViews(raw: unknown): PromptView[] {
  if (!Array.isArray(raw)) return []
  const out: PromptView[] = []
  for (const item of raw) {
    if (!item || typeof item !== "object") continue
    const o = item as Record<string, unknown>
    if (typeof o.text === "string" && o.text.trim()) {
      out.push({
        role: typeof o.role === "string" ? o.role : "",
        label: typeof o.label === "string" ? o.label : "",
        column: typeof o.column === "string" ? o.column : "",
        text: o.text,
      })
    }
  }
  return out
}

export function unwrapToolResult(raw: string): unknown {
  if (!raw) return null

  let parsed: unknown
  try {
    parsed = typeof raw === "string" ? JSON.parse(raw) : raw
  } catch {
    return null
  }

  if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
    return parsed
  }

  if (Array.isArray(parsed)) {
    const textBlock = parsed.find(
      (b: unknown): b is McpContentBlock =>
        typeof b === "object" && b !== null && (b as McpContentBlock).type === "text" && typeof (b as McpContentBlock).text === "string",
    )
    if (textBlock?.text) {
      try {
        return JSON.parse(textBlock.text)
      } catch {
        return null
      }
    }
  }

  return null
}

const UUID_RE = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i

export function extractJobInfo(result: string): { jobId: string | null; jobType: string } {
  const parsed = unwrapToolResult(result)

  if (parsed && typeof parsed === "object") {
    const obj = parsed as Record<string, unknown>
    if (obj.dry_run) return { jobId: null, jobType: "SDG" }
    const id = typeof obj.id === "string" ? obj.id : null
    const type = typeof obj.type === "string" ? obj.type.toUpperCase() : "SDG"
    if (id) return { jobId: id, jobType: type }
  }

  const match = result.match(UUID_RE)
  if (match) return { jobId: match[0], jobType: "SDG" }

  return { jobId: null, jobType: "SDG" }
}

export function extractBenchmarkView(value: unknown): BenchmarkView | null {
  if (!value || typeof value !== "object") return null
  const obj = value as Record<string, unknown>
  if (typeof obj.id !== "string") return null
  return {
    id: obj.id,
    name: typeof obj.name === "string" ? obj.name : obj.id,
    metric: typeof obj.metric === "string" ? obj.metric : "",
    noScore: typeof obj.no_score === "string" ? obj.no_score : "",
    numFewShot: typeof obj.num_few_shot === "number" ? obj.num_few_shot : null,
    maxSamples: typeof obj.max_samples === "number" ? obj.max_samples : null,
    recipeFingerprint: typeof obj.recipe_fingerprint === "string" ? obj.recipe_fingerprint : "",
  }
}

export interface ValidatedJobConfig {
  valid: boolean
  jobType: string
  config: Record<string, unknown>
  parentJobId: string
  recipe: string
  warnings: string[]
  dataRecordCount: number | null
  outputPrompt: string | null
  prompts: PromptView[]
  benchmark: BenchmarkView | null
  modelChecks: ModelCheckResult[]
  // validate_retry_job: the failed or cancelled job the card retries, and the overrides its
  // config was cloned with. Confirm sends these to that job's retry endpoint.
  retryOf: string
  retryOverrides: Record<string, unknown>
}

const MODEL_CHECK_OUTCOMES = new Set(["passed", "failed", "unverified"])

// Model-liveness results from a validate_* result; malformed entries are dropped.
export function extractModelChecks(raw: unknown): ModelCheckResult[] {
  if (!Array.isArray(raw)) return []
  return raw.flatMap((item): ModelCheckResult[] => {
    if (!item || typeof item !== "object") return []
    const o = item as Record<string, unknown>
    if (typeof o.label !== "string" || typeof o.outcome !== "string" || !MODEL_CHECK_OUTCOMES.has(o.outcome)) {
      return []
    }
    return [{
      label: o.label,
      model: typeof o.model === "string" ? o.model : "",
      base_url: typeof o.base_url === "string" ? o.base_url : "",
      outcome: o.outcome as ModelCheckResult["outcome"],
      reason: typeof o.reason === "string" ? o.reason : "",
      detail: typeof o.detail === "string" ? o.detail : "",
    }]
  })
}

export function extractValidatedJobConfig(result: string): ValidatedJobConfig | null {
  const parsed = unwrapToolResult(result)
  if (!parsed || typeof parsed !== "object") return null
  const obj = parsed as Record<string, unknown>
  if (obj.valid === true && typeof obj.job_type === "string" && !obj.id) {
    return {
      valid: true,
      jobType: obj.job_type as string,
      config: (obj.config as Record<string, unknown>) ?? {},
      parentJobId: (obj.parent_job_id as string) ?? "",
      recipe: (obj.recipe as string) ?? "",
      warnings: (obj.warnings as string[]) ?? [],
      dataRecordCount:
        typeof obj.data_record_count === "number" ? obj.data_record_count : null,
      outputPrompt:
        typeof obj.output_prompt === "string" ? obj.output_prompt : null,
      prompts: extractPromptViews(obj.prompts),
      benchmark: extractBenchmarkView(obj.benchmark),
      modelChecks: extractModelChecks(obj.model_checks),
      retryOf: typeof obj.retry_of === "string" ? obj.retry_of : "",
      retryOverrides:
        obj.retry_overrides && typeof obj.retry_overrides === "object" && !Array.isArray(obj.retry_overrides)
          ? (obj.retry_overrides as Record<string, unknown>)
          : {},
    }
  }
  return null
}

export const VALIDATE_TO_CREATE_ENDPOINT: Record<string, string> = {
  validate_sdg_job: "/api/v1/jobs/sdg",
  validate_training_job: "/api/v1/jobs/training",
  validate_eval_job: "/api/v1/jobs/eval",
  validate_recipe_job: "/api/v1/jobs/recipe",
  // The retried job's own endpoint, filled in from the result's retry_of (confirmEndpoint).
  validate_retry_job: "/api/v1/jobs/{job_id}/retry",
}

// Where Confirm sends a validated card: a retry card goes to the retried job's retry endpoint.
export function confirmEndpoint(tool: string, validated: ValidatedJobConfig): string | null {
  const endpoint = VALIDATE_TO_CREATE_ENDPOINT[tool]
  if (!endpoint) return null
  if (tool !== "validate_retry_job") return endpoint
  return validated.retryOf ? endpoint.replace("{job_id}", encodeURIComponent(validated.retryOf)) : null
}
