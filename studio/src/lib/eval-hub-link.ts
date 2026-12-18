import { useQuery } from "@tanstack/react-query"
import type { EvalHubLink } from "@/lib/api-client"

/**
 * Links to a Hub evaluation's page in the RHOAI dashboard's Evaluations (Eval Hub) UI.
 *
 * In RHOAI, Studio is a same-origin iframe inside the dashboard, and the Evaluations page lives
 * on that parent origin. Standalone Studio (top-level, or a cross-origin parent) has no such page.
 */
interface Frame {
  readonly top: { readonly location: { readonly origin: string } } | null
  readonly self: unknown
}

type Fetcher = (input: string, init?: RequestInit) => Promise<Response>

const browserFetch: Fetcher = (input, init) => fetch(input, init)

/** The dashboard's origin when Studio runs inside it, else null. */
export function dashboardOrigin(frame: Frame = window): string | null {
  try {
    if (!frame.top || frame.top === frame.self) return null
    const origin = frame.top.location.origin
    return origin && origin !== "null" ? origin : null
  } catch {
    return null
  }
}

export function evalHubResultsUrl(
  link: EvalHubLink | null | undefined,
  frame: Frame = window,
): string | null {
  if (!link) return null
  const origin = dashboardOrigin(frame)
  if (!origin) return null
  return `${origin}/evaluation/${encodeURIComponent(link.tenant)}/results/${encodeURIComponent(link.job_id)}`
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null
}

/**
 * Whether the dashboard shows its Evaluations page, by the dashboard's own rule for that page
 * (odh-dashboard rhoai-3.5/3.6, the LM_EVAL area): the `disableLMEval` flag is false in the
 * settings it serves at /api/config, which carry its defaults (true, so off unless an admin turns
 * it on), and the TrustyAI component in /api/dsc/status is Managed or Unmanaged.
 */
export function evaluationsPageOn(config: unknown, dscStatus: unknown): boolean {
  const flags = record(record(record(config)?.spec)?.dashboardConfig)
  if (flags?.disableLMEval !== false) return false
  const trustyai = record(record(record(dscStatus)?.components)?.trustyai)
  return trustyai?.managementState === "Managed" || trustyai?.managementState === "Unmanaged"
}

async function dashboardJson(fetcher: Fetcher, path: string): Promise<unknown> {
  const resp = await fetcher(path, {
    credentials: "same-origin",
    headers: { Accept: "application/json" },
  })
  if (!resp.ok) throw new Error(`${path}: ${resp.status}`)
  return resp.json()
}

/** Asks the dashboard (Studio's parent, same origin) whether its Evaluations page is on.
 * Any failure counts as off: a link Studio can't vouch for would open "page does not exist". */
export async function fetchEvaluationsPageOn(fetcher: Fetcher = browserFetch): Promise<boolean> {
  try {
    const [config, dscStatus] = await Promise.all([
      dashboardJson(fetcher, "/api/config"),
      dashboardJson(fetcher, "/api/dsc/status"),
    ])
    return evaluationsPageOn(config, dscStatus)
  } catch {
    return false
  }
}

/** Resolves a Hub job to its dashboard Evaluations page, or null when Studio is not inside the
 * dashboard or the dashboard's Evaluations page is off. */
export function useEvalHubUrl(
  frame: Frame = window,
  fetcher: Fetcher = browserFetch,
): (link: EvalHubLink | null | undefined) => string | null {
  const embedded = dashboardOrigin(frame) !== null
  const { data: pageOn } = useQuery({
    queryKey: ["dashboard", "evaluations-page-on"],
    queryFn: () => fetchEvaluationsPageOn(fetcher),
    enabled: embedded,
    staleTime: 5 * 60_000,
    retry: false,
  })
  return (link) => (embedded && pageOn === true ? evalHubResultsUrl(link, frame) : null)
}
