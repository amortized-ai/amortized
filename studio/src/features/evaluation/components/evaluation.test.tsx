import { render, screen, fireEvent } from "@testing-library/react"
import { describe, it, expect, vi } from "vitest"
import { MemoryRouter } from "react-router"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { EvaluationTable } from "./evaluation-table"
import { EvaluationDetailPanel } from "./evaluation-detail-panel"
import type { EvaluationGroup, EvaluationEntry } from "@/lib/api-client"
import type { ModelRecord } from "@/types/api"

// The real hook links only inside the dashboard with its Evaluations page on (eval-hub-link.test.ts);
// tests choose its answer, null standing for the page being off.
const hubUrl = vi.hoisted(() => ({ current: null as string | null }))
vi.mock("@/lib/eval-hub-link", () => ({
  useEvalHubUrl: () => (link: unknown) => (link ? hubUrl.current : null),
}))

vi.mock("@/features/models/api/use-models", () => ({
  useModels: () => ({
    data: [
      {
        name: "base-osft-1",
        version: "1",
        run_id: "run-1",
        source: "runs:/run-1/model",
        created_at: 0,
        description: "",
        aliases: [],
        tags: { model_display_name: "base-model" },
      } satisfies ModelRecord,
    ],
  }),
}))

function makeEntry(overrides: Partial<EvaluationEntry> = {}): EvaluationEntry {
  return {
    job_id: "11111111-2222-3333-4444-555555555555",
    model: "base-model",
    status: "succeeded",
    created_at: "2026-09-10T00:00:00Z",
    mlflow_run_id: "run-1",
    scores: { factual_accuracy: 0.5 },
    num_samples: 100,
    topic: "test",
    ...overrides,
  }
}

function makeGroup(overrides: Partial<EvaluationGroup> = {}): EvaluationGroup {
  return {
    id: "g1",
    dataset: { run_id: "ds-run", name: "Eval Dataset" },
    metric_names: ["factual_accuracy"],
    evals: [makeEntry()],
    latest_created_at: "2026-09-10T00:00:00Z",
    ...overrides,
  }
}

function wrapper({ children }: { children: React.ReactNode }) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return (
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>{children}</MemoryRouter>
    </QueryClientProvider>
  )
}

describe("EvaluationTable", () => {
  it("renders evaluation group rows", () => {
    const groups = [makeGroup(), makeGroup({ id: "g2", dataset: { run_id: "r2", name: "Other" } })]
    render(
      <EvaluationTable groups={groups} page={0} onPageChange={vi.fn()} onSelectGroup={vi.fn()} />,
      { wrapper },
    )
    expect(screen.getByText("Eval Dataset")).toBeInTheDocument()
    expect(screen.getByText("Other")).toBeInTheDocument()
  })

  it("shows empty state when no evaluations", () => {
    render(
      <EvaluationTable groups={[]} page={0} onPageChange={vi.fn()} onSelectGroup={vi.fn()} />,
      { wrapper },
    )
    expect(screen.getByText("No evaluations yet")).toBeInTheDocument()
  })

  it("calls onSelectGroup on row click", () => {
    const onSelect = vi.fn()
    render(
      <EvaluationTable groups={[makeGroup()]} page={0} onPageChange={vi.fn()} onSelectGroup={onSelect} />,
      { wrapper },
    )
    fireEvent.click(screen.getByText("Eval Dataset"))
    expect(onSelect).toHaveBeenCalled()
  })
})

describe("EvaluationDetailPanel", () => {
  it("keeps MAE in raw units and disables dataset navigation for framework-owned data", () => {
    const group = makeGroup({
      dataset: {run_id: "", name: "GSM8K"},
      metric_names: ["mae"],
      metric_metadata: {mae: {unit: "reference units", direction: "lower"}},
      evals: [makeEntry({scores: {mae: 3.5}})],
    })
    render(<EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />, {wrapper})
    expect(screen.getByText("3.5")).toBeInTheDocument()
    expect(screen.queryByText("350%")).not.toBeInTheDocument()
    expect(screen.getByText(/lower is better/)).toBeInTheDocument()
    expect(screen.getByTestId("eval-dataset-link")).toBeDisabled()
  })

  it("renders the model comparison table with scores (one row per model)", () => {
    const group = makeGroup({
      evals: [
        makeEntry({ model: "tuned-model", scores: { accuracy: 0.9 }, job_id: "aaaaaaaa-1111" }),
        makeEntry({ model: "base-model", scores: { accuracy: 0.6 }, job_id: "bbbbbbbb-2222" }),
      ],
      metric_names: ["accuracy"],
    })
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    expect(screen.getByText("tuned-model")).toBeInTheDocument()
    expect(screen.getByText("base-model")).toBeInTheDocument()
    expect(screen.getByText("90%")).toBeInTheDocument()
    expect(screen.getByText("60%")).toBeInTheDocument()
    // metric is a row, models are column headers
    expect(screen.getByText("accuracy")).toBeInTheDocument()
  })

  it("links each model column to its job", () => {
    const group = makeGroup()
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    const link = screen.getByTestId("eval-job-link-11111111-2222-3333-4444-555555555555")
    expect(link).toBeInTheDocument()
  })

  it("links a Hub run to the dashboard's Evaluations page", () => {
    hubUrl.current = "https://dashboard.example.com/evaluation/amz-alice/results/hub-1"
    try {
      const entry = makeEntry({ evalhub: { job_id: "hub-1", tenant: "amz-alice" } })
      render(
        <EvaluationDetailPanel group={makeGroup({ evals: [entry] })} open={true} onOpenChange={vi.fn()} />,
        { wrapper },
      )
      const link = screen.getByTestId(`eval-hub-link-${entry.job_id}`)
      expect(link).toHaveAttribute("href", hubUrl.current)
      expect(link).toHaveAttribute("target", "_blank")
    } finally {
      hubUrl.current = null
    }
  })

  it("has no Eval Hub link when the dashboard's Evaluations page is off", () => {
    const entry = makeEntry({ evalhub: { job_id: "hub-1", tenant: "amz-alice" } })
    render(
      <EvaluationDetailPanel group={makeGroup({ evals: [entry] })} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    expect(screen.queryByTestId(`eval-hub-link-${entry.job_id}`)).toBeNull()
  })

  it("has no Eval Hub link for runs Hub did not run", () => {
    hubUrl.current = "https://dashboard.example.com/evaluation/amz-alice/results/hub-1"
    try {
      const entry = makeEntry()
      render(
        <EvaluationDetailPanel group={makeGroup({ evals: [entry] })} open={true} onOpenChange={vi.fn()} />,
        { wrapper },
      )
      expect(screen.queryByTestId(`eval-hub-link-${entry.job_id}`)).toBeNull()
    } finally {
      hubUrl.current = null
    }
  })

  it("shows the dataset info card with a link to the Datasets tab", () => {
    const group = makeGroup()
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    expect(screen.getByText("Dataset", { selector: "span" })).toBeInTheDocument()
    expect(screen.getByTestId("eval-dataset-link")).toHaveTextContent("Eval Dataset")
  })

  it("links model names to the Models tab", () => {
    const group = makeGroup()
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    expect(screen.getByTestId("eval-model-link-base-model")).toBeInTheDocument()
  })

  it("merges duplicate model evals into one column with mean ± std", () => {
    const group = makeGroup({
      evals: [
        makeEntry({ model: "tuned-model", scores: { accuracy: 0.8 }, job_id: "aaaaaaaa-1111" }),
        makeEntry({ model: "tuned-model", scores: { accuracy: 0.6 }, job_id: "bbbbbbbb-2222" }),
        makeEntry({ model: "base-model", scores: { accuracy: 0.4 }, job_id: "cccccccc-3333" }),
      ],
      metric_names: ["accuracy"],
    })
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    // one column per model, not per run
    expect(screen.getAllByText("tuned-model").length).toBe(1)
    // mean of 0.8/0.6 = 0.7, sample std of two values = 0.1
    expect(screen.getByText("70%")).toBeInTheDocument()
    expect(screen.getByText("±14.1%")).toBeInTheDocument()
    // base model single run shows its own score without std
    expect(screen.getByText("40%")).toBeInTheDocument()
    expect(screen.queryByText("±0%")).not.toBeInTheDocument()
    // both job links of the merged runs remain
    expect(screen.getByTestId("eval-job-link-aaaaaaaa-1111")).toBeInTheDocument()
    expect(screen.getByTestId("eval-job-link-bbbbbbbb-2222")).toBeInTheDocument()
  })

  it("splits same model with different configs into separate columns", () => {
    const group = makeGroup({
      evals: [
        makeEntry({
          model: "tuned-model",
          scores: { accuracy: 0.8 },
          job_id: "aaaaaaaa-1111",
          config: { temperature: 0, max_samples: 0, judge_max_samples: 0, judge_model: "gpt-oss" },
        }),
        makeEntry({
          model: "tuned-model",
          scores: { accuracy: 0.5 },
          job_id: "bbbbbbbb-2222",
          config: { temperature: 0.7, max_samples: 0, judge_max_samples: 0, judge_model: "gpt-oss" },
        }),
        // same config as the first run -> merges with it (mean of 0.8, 0.6)
        makeEntry({
          model: "tuned-model",
          scores: { accuracy: 0.6 },
          job_id: "cccccccc-3333",
          config: { temperature: 0, max_samples: 0, judge_max_samples: 0, judge_model: "gpt-oss" },
        }),
      ],
      metric_names: ["accuracy"],
    })
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    // two columns for the same model (temp 0 merged x2, temp 0.7 alone)
    expect(screen.getAllByText("tuned-model").length).toBe(2)
    // merged column: mean of 0.8 and 0.6
    expect(screen.getByText("70%")).toBeInTheDocument()
    // separate column: its own score
    expect(screen.getByText("50%")).toBeInTheDocument()
    // config hint only on multi-config models, showing what differs
    expect(screen.getByText("temp 0")).toBeInTheDocument()
    expect(screen.getByText("temp 0.7")).toBeInTheDocument()
    // all three job links present
    expect(screen.getByTestId("eval-job-link-aaaaaaaa-1111")).toBeInTheDocument()
    expect(screen.getByTestId("eval-job-link-bbbbbbbb-2222")).toBeInTheDocument()
    expect(screen.getByTestId("eval-job-link-cccccccc-3333")).toBeInTheDocument()
  })

  it("renders unresolvable models as plain text, not links", () => {
    const group = makeGroup({
      evals: [makeEntry({ model: "some/hf-base-model" })],
    })
    render(
      <EvaluationDetailPanel group={group} open={true} onOpenChange={vi.fn()} />,
      { wrapper },
    )
    expect(screen.getByText("some/hf-base-model")).toBeInTheDocument()
    expect(
      screen.queryByTestId("eval-model-link-some/hf-base-model"),
    ).not.toBeInTheDocument()
  })
})
