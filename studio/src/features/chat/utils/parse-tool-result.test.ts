import { describe, it, expect } from "vitest"
import {
  unwrapToolResult,
  extractJobInfo,
  extractValidatedJobConfig,
  confirmEndpoint,
} from "./parse-tool-result"

describe("unwrapToolResult", () => {
  it("parses a plain JSON object string", () => {
    const result = unwrapToolResult(JSON.stringify({ id: "abc-123", type: "training" }))
    expect(result).toEqual({ id: "abc-123", type: "training" })
  })

  it("unwraps MCP content block array", () => {
    const mcp = JSON.stringify([{ type: "text", text: JSON.stringify({ id: "abc-123", type: "sdg" }) }])
    const result = unwrapToolResult(mcp)
    expect(result).toEqual({ id: "abc-123", type: "sdg" })
  })

  it("returns null for empty string", () => {
    expect(unwrapToolResult("")).toBeNull()
  })

  it("returns null for invalid JSON", () => {
    expect(unwrapToolResult("not json")).toBeNull()
  })

  it("returns null for MCP array with no text block", () => {
    const mcp = JSON.stringify([{ type: "image", data: "..." }])
    expect(unwrapToolResult(mcp)).toBeNull()
  })

  it("returns null for MCP array with unparseable text", () => {
    const mcp = JSON.stringify([{ type: "text", text: "not json" }])
    expect(unwrapToolResult(mcp)).toBeNull()
  })
})

describe("extractJobInfo", () => {
  const JOB_UUID = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"

  it("extracts id and type from plain JSON object", () => {
    const result = extractJobInfo(JSON.stringify({ id: JOB_UUID, type: "training" }))
    expect(result).toEqual({ jobId: JOB_UUID, jobType: "TRAINING" })
  })

  it("defaults type to SDG when not present", () => {
    const result = extractJobInfo(JSON.stringify({ id: JOB_UUID }))
    expect(result).toEqual({ jobId: JOB_UUID, jobType: "SDG" })
  })

  it("extracts from MCP content block array", () => {
    const mcp = JSON.stringify([{ type: "text", text: JSON.stringify({ id: JOB_UUID, type: "sdg" }) }])
    const result = extractJobInfo(mcp)
    expect(result).toEqual({ jobId: JOB_UUID, jobType: "SDG" })
  })

  it("falls back to UUID regex scan", () => {
    const result = extractJobInfo(`Job created: ${JOB_UUID} successfully`)
    expect(result).toEqual({ jobId: JOB_UUID, jobType: "SDG" })
  })

  it("skips dry_run results", () => {
    const result = extractJobInfo(JSON.stringify({ dry_run: true, valid: true, type: "sdg", config: {} }))
    expect(result).toEqual({ jobId: null, jobType: "SDG" })
  })

  it("returns null jobId for empty string", () => {
    expect(extractJobInfo("")).toEqual({ jobId: null, jobType: "SDG" })
  })

  it("returns null jobId when no UUID found", () => {
    expect(extractJobInfo("some random text")).toEqual({ jobId: null, jobType: "SDG" })
  })
})

describe("extractValidatedJobConfig", () => {
  it("extracts all reviewable prompts (ticket + output), not just the output", () => {
    const validated = extractValidatedJobConfig(
      JSON.stringify({
        valid: true,
        job_type: "sdg",
        config: { columns: [] },
        output_prompt: "ASSESS",
        prompts: [
          { role: "input", label: "Ticket prompt", column: "generated_input", text: "TICKET" },
          { role: "output", label: "Output prompt", column: "output", text: "ASSESS" },
        ],
      }),
    )
    expect(validated?.prompts.map((p) => [p.role, p.text])).toEqual([
      ["input", "TICKET"],
      ["output", "ASSESS"],
    ])
    expect(validated?.outputPrompt).toBe("ASSESS")
  })

  it("defaults prompts to an empty array when the field is absent", () => {
    const validated = extractValidatedJobConfig(
      JSON.stringify({ valid: true, job_type: "sdg", config: {}, output_prompt: "X" }),
    )
    expect(validated?.prompts).toEqual([])
  })

  it("drops prompt entries that carry no text", () => {
    const validated = extractValidatedJobConfig(
      JSON.stringify({
        valid: true,
        job_type: "sdg",
        config: {},
        prompts: [{ role: "input", text: "" }, { role: "output", text: "ASSESS" }],
      }),
    )
    expect(validated?.prompts.map((p) => p.text)).toEqual(["ASSESS"])
  })

  it("carries the server's pinned benchmark for the eval card", () => {
    const validated = extractValidatedJobConfig(
      JSON.stringify({
        valid: true,
        job_type: "eval",
        config: { evaluation: { kind: "benchmark" } },
        benchmark: {
          id: "gsm8k",
          name: "GSM8K",
          metric: "gsm8k.extractive_match",
          num_few_shot: 8,
          max_samples: null,
          recipe_fingerprint: "215799b4e6da",
        },
      }),
    )
    expect(validated?.benchmark).toEqual({
      id: "gsm8k",
      name: "GSM8K",
      metric: "gsm8k.extractive_match",
      noScore: "",
      numFewShot: 8,
      maxSamples: null,
      recipeFingerprint: "215799b4e6da",
    })
  })

  it("carries why a benchmark has no score", () => {
    const validated = extractValidatedJobConfig(
      JSON.stringify({
        valid: true,
        job_type: "eval",
        config: { evaluation: { kind: "benchmark" } },
        benchmark: { id: "pile_arxiv", metric: "", no_score: "reports only perplexities" },
      }),
    )
    expect(validated?.benchmark?.metric).toBe("")
    expect(validated?.benchmark?.noScore).toBe("reports only perplexities")
  })

  it("has no benchmark for task evaluations", () => {
    const validated = extractValidatedJobConfig(
      JSON.stringify({ valid: true, job_type: "eval", config: {} }),
    )
    expect(validated?.benchmark).toBeNull()
  })
})

describe("extractValidatedJobConfig — model checks", () => {
  it("carries model_checks onto the validated config and drops malformed entries", () => {
    const validated = extractValidatedJobConfig(JSON.stringify({
      valid: true,
      job_type: "eval",
      config: {},
      model_checks: [
        { label: "judge", model: "gpt-oss", base_url: "http://gw/v1", outcome: "unverified", reason: "rate_limited", detail: "" },
        { label: "bad", outcome: "maybe" },
        "nonsense",
      ],
    }))
    expect(validated?.modelChecks).toEqual([
      { label: "judge", model: "gpt-oss", base_url: "http://gw/v1", outcome: "unverified", reason: "rate_limited", detail: "" },
    ])
  })

  it("defaults to no model checks", () => {
    const validated = extractValidatedJobConfig(JSON.stringify({ valid: true, job_type: "sdg", config: {} }))
    expect(validated?.modelChecks).toEqual([])
  })
})

describe("retry cards", () => {
  const retryResult = (extra: Record<string, unknown>) => JSON.stringify({
    valid: true, job_type: "training", config: { num_train_epochs: 5 }, ...extra,
  })

  it("carries the retried job and its overrides", () => {
    const validated = extractValidatedJobConfig(retryResult({ retry_of: "job-old", retry_overrides: { num_train_epochs: 5 } }))
    expect(validated?.retryOf).toBe("job-old")
    expect(validated?.retryOverrides).toEqual({ num_train_epochs: 5 })
  })

  it("confirms a retry card at the retried job's retry endpoint", () => {
    const validated = extractValidatedJobConfig(retryResult({ retry_of: "job-old", retry_overrides: {} }))!
    expect(confirmEndpoint("validate_retry_job", validated)).toBe("/api/v1/jobs/job-old/retry")
    expect(confirmEndpoint("validate_training_job", validated)).toBe("/api/v1/jobs/training")
  })

  it("has no endpoint for a retry card that doesn't name the retried job", () => {
    const validated = extractValidatedJobConfig(retryResult({}))!
    expect(validated.retryOf).toBe("")
    expect(validated.retryOverrides).toEqual({})
    expect(confirmEndpoint("validate_retry_job", validated)).toBeNull()
  })
})
