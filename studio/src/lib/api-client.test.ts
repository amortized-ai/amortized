import { describe, it, expect, vi, beforeEach, afterEach } from "vitest"

vi.mock("@/stores/settings-store", () => ({
  useSettingsStore: {
    getState: () => ({ apiKey: "test-key-123" }),
  },
}))

vi.mock("@/stores/chat-store", () => ({
  useChatStore: {
    getState: () => ({
      getSessionId: vi.fn(() => undefined),
      setSessionId: vi.fn(),
      clearSessionId: vi.fn(),
      setSessionStatus: vi.fn(),
      getSessionStatus: vi.fn(() => "unknown"),
      getConversationMessages: vi.fn(() => []),
    }),
  },
}))

import {
  getJobs,
  getJob,
  cancelJob,
  createSdgJob,
  getHealth,
  getConfig,
  getJobLogs,
  getEvalResults,
  searchMlflowRuns,
  getMlflowGatewayRoutes,
  shouldKeepSessionOnError,
  ApiError,
  sendOpenCodeMessage,
} from "@/lib/api-client"

const mockFetch = vi.fn()
const originalFetch = globalThis.fetch

beforeEach(() => {
  globalThis.fetch = mockFetch
  mockFetch.mockReset()
})

afterEach(() => {
  globalThis.fetch = originalFetch
})

function jsonResponse(data: unknown, status = 200) {
  return Promise.resolve(
    new Response(JSON.stringify(data), {
      status,
      statusText: status === 200 ? "OK" : "Error",
      headers: { "Content-Type": "application/json" },
    }),
  )
}

function errorResponse(status: number, body: unknown) {
  return Promise.resolve(
    new Response(JSON.stringify(body), {
      status,
      statusText: "Bad Request",
      headers: { "Content-Type": "application/json" },
    }),
  )
}

describe("API Client", () => {
  describe("request formatting", () => {
    it("includes auth header when apiKey is set", async () => {
      mockFetch.mockReturnValue(jsonResponse([]))
      await getJobs()

      const [, init] = mockFetch.mock.calls[0]!
      expect(init.headers).toHaveProperty("Authorization", "Bearer test-key-123")
    })

    it("sets Content-Type to application/json", async () => {
      mockFetch.mockReturnValue(jsonResponse([]))
      await getJobs()

      const [, init] = mockFetch.mock.calls[0]!
      expect(init.headers).toHaveProperty("Content-Type", "application/json")
    })

    it("sends GET requests to the correct URL", async () => {
      mockFetch.mockReturnValue(jsonResponse([]))
      await getJobs()

      const [url] = mockFetch.mock.calls[0]!
      expect(url).toBe("/api/v1/jobs")
    })

    it("appends query params for filters", async () => {
      mockFetch.mockReturnValue(jsonResponse([]))
      await getJobs({ type: "training", status: "running" })

      const [url] = mockFetch.mock.calls[0]!
      expect(url).toContain("type=training")
      expect(url).toContain("status=running")
    })
  })

  describe("GET endpoints", () => {
    it("getJob fetches a single job", async () => {
      const job = { id: "j1", type: "training", status: "running" }
      mockFetch.mockReturnValue(jsonResponse(job))

      const result = await getJob("j1")
      expect(result).toEqual(job)
      expect(mockFetch.mock.calls[0]![0]).toBe("/api/v1/jobs/j1")
    })

    it("getHealth returns health data", async () => {
      const health = { status: "ok", timestamp: "2026-06-10T12:00:00Z" }
      mockFetch.mockReturnValue(jsonResponse(health))

      const result = await getHealth()
      expect(result).toEqual(health)
    })

    it("getConfig returns config data", async () => {
      const config = { mlflow_tracking_uri: "http://mlflow:5000", version: "0.3.0" }
      mockFetch.mockReturnValue(jsonResponse(config))

      const result = await getConfig()
      expect(result).toEqual(config)
    })

    it("getJobLogs returns log lines", async () => {
      const logs = ["line 1", "line 2", "line 3"]
      mockFetch.mockReturnValue(jsonResponse({ job_id: "j1", logs, message: "ok" }))

      const result = await getJobLogs("j1")
      expect(result).toEqual(logs)
      expect(mockFetch.mock.calls[0]![0]).toBe("/api/v1/jobs/j1/logs?tail=2000")
    })
  })

  describe("POST endpoints", () => {
    it("cancelJob sends DELETE", async () => {
      const cancelled = { id: "j1", status: "cancelled" }
      mockFetch.mockReturnValue(jsonResponse(cancelled))

      await cancelJob("j1")

      const [url, init] = mockFetch.mock.calls[0]!
      expect(url).toBe("/api/v1/jobs/j1")
      expect(init.method).toBe("DELETE")
    })

    it("searchMlflowRuns sends POST to MLflow API", async () => {
      const body = { experiment_ids: ["1"], max_results: 10 }
      const response = { runs: [] }
      mockFetch.mockReturnValue(jsonResponse(response))

      const result = await searchMlflowRuns(body)
      expect(result).toEqual(response)

      const [url, init] = mockFetch.mock.calls[0]!
      expect(url).toBe("/mlflow/api/2.0/mlflow/runs/search")
      expect(init.method).toBe("POST")
      expect(JSON.parse(init.body as string)).toEqual(body)
    })
  })

  describe("MLflow gateway endpoints", () => {
    it("getMlflowGatewayRoutes fetches routes", async () => {
      const endpointsResponse = {
        endpoints: [{
          name: "gpt-4o",
          endpoint_id: "ep-1",
          model_mappings: [{
            linkage_type: "PRIMARY",
            model_definition: { model_name: "gpt-4o", provider: "openai" },
          }],
        }],
      }
      mockFetch.mockReturnValue(jsonResponse(endpointsResponse))

      const result = await getMlflowGatewayRoutes()
      expect(result).toEqual({
        routes: [{
          name: "gpt-4o",
          route_type: "llm/v1/chat",
          model: { name: "gpt-4o", provider: "openai" },
          endpoint_id: "ep-1",
        }],
      })
      expect(mockFetch.mock.calls[0]![0]).toBe("/mlflow/api/3.0/mlflow/gateway/endpoints/list")
    })
  })

  describe("error handling", () => {
    it("throws ApiError on non-2xx response", async () => {
      mockFetch.mockReturnValue(errorResponse(400, { detail: "bad request" }))
      await expect(getJobs()).rejects.toThrow(ApiError)
    })

    it("includes status and body in ApiError", async () => {
      mockFetch.mockReturnValue(
        errorResponse(404, { detail: "not found" }),
      )

      try {
        await getJob("nonexistent")
        expect.fail("should have thrown")
      } catch (err) {
        expect(err).toBeInstanceOf(ApiError)
        const apiErr = err as InstanceType<typeof ApiError>
        expect(apiErr.status).toBe(404)
        expect(apiErr.body).toEqual({ detail: "not found" })
      }
    })

    it("surfaces the server message and field details on a 422 (app envelope)", async () => {
      mockFetch.mockReturnValue(
        errorResponse(422, {
          code: "validation_error",
          message: "Validation failed with 1 error(s)",
          details: [{ field: "columns", error: "Field required" }],
        }),
      )
      const err = (await createSdgJob({}).catch((e) => e)) as InstanceType<typeof ApiError>
      expect(err).toBeInstanceOf(ApiError)
      expect(err.message).toContain("Validation failed with 1 error(s)")
      expect(err.message).toContain("columns: Field required")
    })

    it("formats FastAPI validation errors (loc/msg)", async () => {
      mockFetch.mockReturnValue(
        errorResponse(422, {
          detail: [
            { loc: ["body", "num_records"], msg: "Input should be a valid integer", type: "int_parsing" },
          ],
        }),
      )
      const err = (await getJobs().catch((e) => e)) as InstanceType<typeof ApiError>
      expect(err.message).toContain("num_records: Input should be a valid integer")
    })
  })

  describe("shouldKeepSessionOnError", () => {
    it("keeps the session on a provider/model error (400) or a busy session (429)", () => {
      // The chosen model was rejected but the opencode session is intact, so switching back to a
      // working model should resume the same conversation rather than start a fresh one.
      expect(
        shouldKeepSessionOnError(new ApiError(400, "Agent turn failed", "That model isn't available.")),
      ).toBe(true)
      expect(shouldKeepSessionOnError(new ApiError(429, "Too Many Requests", null))).toBe(true)
    })

    it("resets the session on session/upstream failures and non-ApiError errors", () => {
      for (const status of [404, 500, 502, 503]) {
        expect(shouldKeepSessionOnError(new ApiError(status, "x", null))).toBe(false)
      }
      expect(shouldKeepSessionOnError(new TypeError("fetch failed"))).toBe(false)
      expect(shouldKeepSessionOnError(null)).toBe(false)
    })
  })
})

describe("ApiError — error envelope code", () => {
  it("keeps the API's stable code so callers can branch on it", async () => {
    mockFetch.mockReturnValue(errorResponse(422, {
      code: "model_check_failed",
      message: "judge model 'x' at 'http://gw/v1' did not answer a test request (unreachable)",
      details: [{ field: "judge", error: "x at http://gw/v1: unreachable" }],
    }))
    const err = await createSdgJob({} as never).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect((err as ApiError).code).toBe("model_check_failed")
    expect((err as ApiError).status).toBe(422)
  })

  it("leaves code unset when the body has none", async () => {
    mockFetch.mockReturnValue(errorResponse(400, { detail: "bad" }))
    const err = await createSdgJob({} as never).catch((e: unknown) => e)
    expect((err as ApiError).code).toBeUndefined()
  })
})


describe("sendOpenCodeMessage — idempotent events", () => {
  function route(handler: (url: string, init?: RequestInit) => Promise<Response>) {
    mockFetch.mockImplementation((url: string, init?: RequestInit) => handler(url, init))
  }

  it("retries a lost-response event on the same session with the same event_id", async () => {
    const sessionsCreated: string[] = []
    const messageBodies: Array<{ url: string; body: Record<string, unknown> }> = []
    let posts = 0
    route(async (url, init) => {
      if (url.endsWith("/agent/session") && init?.method === "POST") {
        sessionsCreated.push(url)
        return new Response(JSON.stringify({ id: "ses-1" }), { status: 200 })
      }
      if (url.includes("/message")) {
        messageBodies.push({ url, body: JSON.parse(String(init?.body)) })
        posts++
        if (posts === 1) throw new TypeError("fetch failed") // reached the server, response lost
        return new Response(JSON.stringify({ turn_id: "t1" }), { status: 200 })
      }
      if (url.includes("/turn/t1")) {
        return new Response(JSON.stringify({ active: false, result: { info: {}, parts: [] } }), { status: 200 })
      }
      throw new Error(`unexpected ${url}`)
    })

    await sendOpenCodeMessage("conv-1", "blocked", undefined, "confirmation_blocked", undefined, "eval", undefined,
      { eventId: "confirmation_blocked:m1" })

    expect(sessionsCreated).toHaveLength(1) // no fresh session that never saw the first POST
    expect(messageBodies).toHaveLength(2)
    expect(new Set(messageBodies.map((m) => m.url)).size).toBe(1)
    expect(messageBodies.map((m) => m.body.event_id)).toEqual(["confirmation_blocked:m1", "confirmation_blocked:m1"])
  })
})

describe("getEvalResults", () => {
  const hub = { job_id: "hub-1", tenant: "amz-alice" }

  it("keeps the Hub link of a job that reported no results", async () => {
    mockFetch.mockReturnValue(jsonResponse({ job_id: "eval-1", results: null, evalhub: hub }))
    expect(await getEvalResults("eval-1")).toEqual({ results: null, evalhub: hub })
  })

  it("returns results and link side by side", async () => {
    const results = { num_records: 3, num_skipped: 0 }
    mockFetch.mockReturnValue(jsonResponse({ job_id: "eval-1", results, evalhub: hub }))
    expect(await getEvalResults("eval-1")).toEqual({ results, evalhub: hub })
  })

  it("has no link for a job Eval Hub didn't run", async () => {
    mockFetch.mockReturnValue(jsonResponse({ job_id: "eval-1", results: null, message: "not yet" }))
    expect(await getEvalResults("eval-1")).toEqual({ results: null, evalhub: null })
  })
})
