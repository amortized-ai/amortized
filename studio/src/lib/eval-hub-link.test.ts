import { createElement, type ReactNode } from "react"
import { renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { describe, expect, it, vi } from "vitest"
import {
  evalHubResultsUrl,
  evaluationsPageOn,
  fetchEvaluationsPageOn,
  useEvalHubUrl,
} from "./eval-hub-link"
import { dashboardConfigPageOff, dashboardConfigPageOn, dscStatus } from "./eval-hub-link.fixtures"

const link = { job_id: "hub-123", tenant: "amz-alice-1a2b3c4d" }
const dashboard = { location: { origin: "https://dashboard.example.com" } }
const embedded = { top: dashboard, self: {} }
const resultsUrl = "https://dashboard.example.com/evaluation/amz-alice-1a2b3c4d/results/hub-123"

function respond(body: unknown, status = 200): Response {
  const text = typeof body === "string" ? body : JSON.stringify(body)
  return new Response(text, { status, headers: { "Content-Type": "application/json" } })
}

/** Answers like the dashboard: /api/config and /api/dsc/status. */
function dashboardFetcher(config: unknown, dsc: unknown = dscStatus) {
  return vi.fn<(path: string, init?: RequestInit) => Promise<Response>>(async (path) => {
    if (path === "/api/config") return respond(config)
    if (path === "/api/dsc/status") return respond(dsc)
    return respond({ error: "not found" }, 404)
  })
}

describe("evalHubResultsUrl", () => {
  it("points at the dashboard's results page when embedded", () => {
    expect(evalHubResultsUrl(link, embedded)).toBe(resultsUrl)
  })

  it("has no link without a Hub job", () => {
    expect(evalHubResultsUrl(null, embedded)).toBeNull()
    expect(evalHubResultsUrl(undefined, embedded)).toBeNull()
  })

  it("has no link when Studio is the top window", () => {
    expect(evalHubResultsUrl(link, { top: dashboard, self: dashboard })).toBeNull()
  })

  it("has no link inside a cross-origin parent", () => {
    const crossOrigin = {
      get location(): { origin: string } {
        throw new DOMException("Blocked a frame", "SecurityError")
      },
    }
    expect(evalHubResultsUrl(link, { top: crossOrigin, self: {} })).toBeNull()
  })
})

describe("evaluationsPageOn", () => {
  it("is on for the dashboard's answers with the page turned on", () => {
    expect(evaluationsPageOn(dashboardConfigPageOn, dscStatus)).toBe(true)
  })

  it("is off at the dashboard's default", () => {
    expect(evaluationsPageOn(dashboardConfigPageOff, dscStatus)).toBe(false)
  })

  it("is off when the flag is missing, as the dashboard treats an unknown flag", () => {
    const config = { ...dashboardConfigPageOn, spec: { dashboardConfig: {} } }
    expect(evaluationsPageOn(config, dscStatus)).toBe(false)
  })

  it("needs TrustyAI managed or unmanaged", () => {
    const withTrustyai = (managementState: string) => ({
      ...dscStatus,
      components: { ...dscStatus.components, trustyai: { managementState } },
    })
    expect(evaluationsPageOn(dashboardConfigPageOn, withTrustyai("Unmanaged"))).toBe(true)
    expect(evaluationsPageOn(dashboardConfigPageOn, withTrustyai("Removed"))).toBe(false)
    expect(evaluationsPageOn(dashboardConfigPageOn, { ...dscStatus, components: {} })).toBe(false)
  })

  it("is off for answers that are not the dashboard's", () => {
    expect(evaluationsPageOn(null, dscStatus)).toBe(false)
    expect(evaluationsPageOn("<html>", dscStatus)).toBe(false)
    expect(evaluationsPageOn(dashboardConfigPageOn, null)).toBe(false)
  })
})

describe("fetchEvaluationsPageOn", () => {
  it("asks the dashboard for its settings and component status", async () => {
    const fetcher = dashboardFetcher(dashboardConfigPageOn)
    await expect(fetchEvaluationsPageOn(fetcher)).resolves.toBe(true)
    expect(fetcher.mock.calls.map(([path]) => path).sort()).toEqual(["/api/config", "/api/dsc/status"])
    for (const [, init] of fetcher.mock.calls) {
      expect(init).toMatchObject({ credentials: "same-origin" })
    }
  })

  it("is off when the page is off", async () => {
    await expect(fetchEvaluationsPageOn(dashboardFetcher(dashboardConfigPageOff))).resolves.toBe(false)
  })

  it("is off when the dashboard refuses or fails", async () => {
    const refused = vi.fn(async () => respond({ error: "forbidden" }, 403))
    await expect(fetchEvaluationsPageOn(refused)).resolves.toBe(false)
    const offline = vi.fn(async () => {
      throw new TypeError("Failed to fetch")
    })
    await expect(fetchEvaluationsPageOn(offline)).resolves.toBe(false)
  })

  it("is off when the answer is not JSON", async () => {
    const html = vi.fn(async () => new Response("<!doctype html>", { status: 200 }))
    await expect(fetchEvaluationsPageOn(html)).resolves.toBe(false)
  })
})

describe("useEvalHubUrl", () => {
  function wrapper({ children }: { children: ReactNode }) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    return createElement(QueryClientProvider, { client }, children)
  }

  it("links when embedded and the Evaluations page is on", async () => {
    const fetcher = dashboardFetcher(dashboardConfigPageOn)
    const { result } = renderHook(() => useEvalHubUrl(embedded, fetcher), { wrapper })
    await waitFor(() => expect(result.current(link)).toBe(resultsUrl))
    expect(result.current(null)).toBeNull()
  })

  it("does not link when the Evaluations page is off", async () => {
    const fetcher = dashboardFetcher(dashboardConfigPageOff)
    const { result } = renderHook(() => useEvalHubUrl(embedded, fetcher), { wrapper })
    await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(result.current(link)).toBeNull())
  })

  it("neither asks nor links when Studio is the top window", () => {
    const fetcher = dashboardFetcher(dashboardConfigPageOn)
    const { result } = renderHook(() => useEvalHubUrl({ top: dashboard, self: dashboard }, fetcher), {
      wrapper,
    })
    expect(result.current(link)).toBeNull()
    expect(fetcher).not.toHaveBeenCalled()
  })
})
