import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { MemoryRouter } from "react-router"
import { describe, expect, it, vi } from "vitest"
import type { EvalHubLink, EvalResults } from "@/lib/api-client"
import type { Job } from "@/types/api"
import { JobDetailPanel } from "./job-detail-panel"

const evalResults = vi.hoisted(() => ({ current: null as EvalResults | null }))
const evalHubLink = vi.hoisted(() => ({ current: null as EvalHubLink | null }))

vi.mock("../api/use-jobs", () => {
  const mutation = () => ({ mutate: vi.fn(), isPending: false })
  return {
    useCancelJob: mutation,
    useDeleteJob: mutation,
    useRetryJob: mutation,
    useJobLogs: () => ({ data: undefined, isLoading: false }),
    useJobMlflowMetrics: () => ({ data: undefined, isLoading: false }),
    useEvalResults: () => ({
      data: { results: evalResults.current, evalhub: evalHubLink.current },
      isLoading: false,
    }),
  }
})
vi.mock("@/features/datasets/api/use-datasets", () => ({ useDatasets: () => ({ data: [] }) }))
vi.mock("@/features/models/api/use-models", () => ({ useModels: () => ({ data: [] }) }))
vi.mock("@/lib/use-resolved-config", () => ({ useResolvedConfig: <T,>(config: T) => config }))
// The real hook links only inside the dashboard with its Evaluations page on (eval-hub-link.test.ts);
// tests choose its answer, null standing for the page being off.
const hubUrl = vi.hoisted(() => ({ current: null as string | null }))
vi.mock("@/lib/eval-hub-link", () => ({
  useEvalHubUrl: () => (link: unknown) => (link ? hubUrl.current : null),
}))

const job: Job = {
  id: "eval-1",
  type: "eval",
  status: "succeeded",
  config: {},
  metadata: {},
  recipe: "",
  user_id: null,
  k8s_job_name: null,
  k8s_namespace: null,
  mlflow_run_id: null,
  mlflow_experiment: null,
  parent_job_id: null,
  error: null,
  created_at: "2026-11-18T09:00:00Z",
  started_at: null,
  completed_at: null,
}

async function scoreTable(results: EvalResults) {
  evalResults.current = results
  render(
    <MemoryRouter>
      <JobDetailPanel job={job} open onOpenChange={() => {}} />
    </MemoryRouter>,
  )
  await userEvent.setup().click(screen.getByRole("tab", { name: "Results" }))
  return screen.getByRole("columnheader", { name: "Criterion" }).closest("table")!
}

const base = { num_records: 10, num_skipped: 0, model: {}, scores: { match: 0.8 }, scores_n: { match: 10 } }

describe("EvalResultsTab score table", () => {
  it("has no Invalid column for results without metric metadata", async () => {
    const table = await scoreTable(base)

    expect(within(table).queryByRole("columnheader", { name: "Invalid" })).toBeNull()
    expect(within(table).getAllByRole("cell")).toHaveLength(3)
  })

  it("shows invalid counts when results carry metric metadata", async () => {
    const table = await scoreTable({
      ...base,
      metric_metadata: { match: { unit: "fraction", direction: "higher", num_invalid: 2 } },
    })

    expect(within(table).getByRole("columnheader", { name: "Invalid" })).toBeInTheDocument()
    expect(within(table).getAllByRole("cell").at(-1)).toHaveTextContent("2")
  })
})

describe("Overview sync error", () => {
  const syncError = "Execution synchronization pending; retrying"

  it.each(["queued", "provisioning", "running"] as const)("shows it while the job is %s", (status) => {
    render(
      <MemoryRouter>
        <JobDetailPanel job={{ ...job, status, execution_sync_error: syncError }} open onOpenChange={() => {}} />
      </MemoryRouter>,
    )
    expect(screen.getByText(syncError)).toBeInTheDocument()
  })

  it.each(["succeeded", "failed", "cancelled"] as const)("hides it once the job is %s", (status) => {
    render(
      <MemoryRouter>
        <JobDetailPanel job={{ ...job, status, execution_sync_error: syncError }} open onOpenChange={() => {}} />
      </MemoryRouter>,
    )
    expect(screen.queryByText(syncError)).not.toBeInTheDocument()
  })
})

describe("View in Eval Hub", () => {
  const hubJob: Job = { ...job, execution_owner: "evalhub" }
  const url = "https://dashboard.example.com/evaluation/amz-alice/results/hub-1"
  const link: EvalHubLink = { job_id: "hub-1", tenant: "amz-alice" }

  it("links a Hub job to the dashboard's Evaluations page", () => {
    evalResults.current = base
    evalHubLink.current = link
    hubUrl.current = url
    try {
      render(
        <MemoryRouter>
          <JobDetailPanel job={hubJob} open onOpenChange={() => {}} />
        </MemoryRouter>,
      )
      const link = screen.getByRole("link", { name: "View in Eval Hub" })
      expect(link).toHaveAttribute("href", url)
      expect(link).toHaveAttribute("target", "_blank")
    } finally {
      hubUrl.current = null
      evalResults.current = null
      evalHubLink.current = null
    }
  })

  it("links a failed Hub job that reported no results", () => {
    evalHubLink.current = link
    hubUrl.current = url
    try {
      render(
        <MemoryRouter>
          <JobDetailPanel job={{ ...hubJob, status: "failed" }} open onOpenChange={() => {}} />
        </MemoryRouter>,
      )
      expect(screen.getByRole("link", { name: "View in Eval Hub" })).toHaveAttribute("href", url)
    } finally {
      hubUrl.current = null
      evalHubLink.current = null
    }
  })

  it("has no link when the dashboard's Evaluations page is off", () => {
    evalResults.current = base
    evalHubLink.current = link
    try {
      render(
        <MemoryRouter>
          <JobDetailPanel job={hubJob} open onOpenChange={() => {}} />
        </MemoryRouter>,
      )
      expect(screen.queryByRole("link", { name: "View in Eval Hub" })).toBeNull()
    } finally {
      evalResults.current = null
      evalHubLink.current = null
    }
  })

  it("has no link without a Hub job", () => {
    evalResults.current = base
    hubUrl.current = url
    try {
      render(
        <MemoryRouter>
          <JobDetailPanel job={hubJob} open onOpenChange={() => {}} />
        </MemoryRouter>,
      )
      expect(screen.queryByRole("link", { name: "View in Eval Hub" })).toBeNull()
    } finally {
      hubUrl.current = null
      evalResults.current = null
    }
  })
})
