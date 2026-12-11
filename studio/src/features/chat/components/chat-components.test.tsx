import { act, render, screen, fireEvent, waitFor } from "@testing-library/react"
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
function Wrapper({ children }: { children: React.ReactNode }) {
  return <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
}
import { OptionCards } from "./option-cards"
import { ToolBadge } from "./tool-badge"
import { ActionCard } from "./action-card"
import { PlanProgress } from "./plan-progress"
import { ChatInput } from "./chat-input"
import { MessageList } from "./message-list"
import { MessageBubble } from "./message-bubble"
import { useChat } from "../hooks/use-chat"
import type { ChatMessage, PhasePlan } from "../types"
import { useChatStore } from "@/stores/chat-store"
import { encodeModelSelection } from "../models"

const getJob = vi.fn()

vi.mock("@/lib/api-client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api-client")>()
  return {
    ...actual,
    getJob: (...args: unknown[]) => getJob(...args),
    getJobDurationStats: () => Promise.resolve({}),
  }
})

describe("OptionCards", () => {
  const cards = [
    { title: "Customer support", description: "Classify tickets", value: "support" },
    { title: "IT helpdesk", description: "Route requests", value: "it" },
  ]

  it("renders all cards", () => {
    render(<OptionCards cards={cards} onSelect={vi.fn()} />)
    expect(screen.getByText("Customer support")).toBeInTheDocument()
    expect(screen.getByText("IT helpdesk")).toBeInTheDocument()
  })

  it("calls onSelect with correct value when clicked", () => {
    const onSelect = vi.fn()
    render(<OptionCards cards={cards} onSelect={onSelect} />)

    fireEvent.click(screen.getByText("Customer support"))
    expect(onSelect).toHaveBeenCalledWith("support")
  })

  it("calls onSelect on Enter key", () => {
    const onSelect = vi.fn()
    render(<OptionCards cards={cards} onSelect={onSelect} />)

    const card = screen.getByText("IT helpdesk").closest("button")!
    fireEvent.keyDown(card, { key: "Enter" })
    expect(onSelect).toHaveBeenCalledWith("it")
  })
})

describe("ToolBadge", () => {
  const toolResult = {
    name: "search_docs",
    result: "Found 3 documents",
    collapsed: true,
  }

  it("renders tool name in badge", () => {
    render(<ToolBadge toolResult={toolResult} />)
    expect(screen.getByText("search docs")).toBeInTheDocument()
  })

  it("starts collapsed and does not show result", () => {
    render(<ToolBadge toolResult={toolResult} />)
    expect(screen.queryByText("Found 3 documents")).not.toBeInTheDocument()
  })

  it("expands on click to show result", () => {
    render(<ToolBadge toolResult={toolResult} />)
    fireEvent.click(screen.getByText("search docs"))
    fireEvent.click(screen.getByText("search_docs"))
    expect(screen.getByText("Found 3 documents")).toBeInTheDocument()
  })

  it("collapses again on second click", () => {
    render(<ToolBadge toolResult={toolResult} />)
    fireEvent.click(screen.getByText("search docs"))
    const detailButton = screen.getByText("search_docs")
    fireEvent.click(detailButton)
    expect(screen.getByText("Found 3 documents")).toBeInTheDocument()

    fireEvent.click(detailButton)
    expect(screen.queryByText("Found 3 documents")).not.toBeInTheDocument()
  })
})

describe("ActionCard", () => {
  const action = {
    action: "Submit training job",
    description: "Train llama-3 on customer_tickets dataset",
    params: {},
  }

  it("renders action title and description", () => {
    render(
      <ActionCard action={action} onConfirm={vi.fn()} onReject={vi.fn()} />,
      { wrapper: Wrapper },
    )
    expect(screen.getByText("Submit training job")).toBeInTheDocument()
    expect(screen.getByText(/Train llama-3/)).toBeInTheDocument()
  })

  it("calls onConfirm when confirm button is clicked", () => {
    const onConfirm = vi.fn()
    render(
      <ActionCard action={action} onConfirm={onConfirm} onReject={vi.fn()} />,
      { wrapper: Wrapper },
    )
    fireEvent.click(screen.getByText("Confirm"))
    expect(onConfirm).toHaveBeenCalledOnce()
  })

  it("re-enables Confirm and Cancel when Confirm settles without removing the card", async () => {
    // e.g. Confirm refused because a job is already running.
    render(
      <ActionCard action={action} onConfirm={vi.fn(async () => {})} onReject={vi.fn()} />,
      { wrapper: Wrapper },
    )
    fireEvent.click(screen.getByText("Confirm"))
    await waitFor(() => expect(screen.getByRole("button", { name: /Confirm/ })).toBeEnabled())
    expect(screen.getByRole("button", { name: /Cancel/ })).toBeEnabled()
  })

  it("calls onReject when reject button is clicked", () => {
    const onReject = vi.fn()
    render(
      <ActionCard action={action} onConfirm={vi.fn()} onReject={onReject} />,
      { wrapper: Wrapper },
    )
    fireEvent.click(screen.getByText("Cancel"))
    expect(onReject).toHaveBeenCalledOnce()
  })

  it("shows Device: CPU (default) for an embedding classifier job", () => {
    const embAction = {
      action: "Submit training job",
      description: "Train embedding classifier",
      params: {},
      jobType: "training" as const,
      config: {
        algorithm: "embedding_sft",
        model_name_or_path: "sentence-transformers/all-MiniLM-L6-v2",
        num_train_epochs: 25,
      },
    }
    render(<ActionCard action={embAction} onConfirm={vi.fn()} onReject={vi.fn()} />, {
      wrapper: Wrapper,
    })
    expect(screen.getByText("Device")).toBeInTheDocument()
    expect(screen.getByText("CPU (default)")).toBeInTheDocument()
  })

  it("shows Device: CPU (default) for a head classifier job", () => {
    const clsAction = {
      action: "Submit training job",
      description: "Train classifier",
      params: {},
      jobType: "training" as const,
      config: {
        algorithm: "classifier_sft",
        model_name_or_path: "answerdotai/ModernBERT-base",
        num_train_epochs: 10,
      },
    }
    render(<ActionCard action={clsAction} onConfirm={vi.fn()} onReject={vi.fn()} />, {
      wrapper: Wrapper,
    })
    expect(screen.getByText("Device")).toBeInTheDocument()
    expect(screen.getByText("CPU (default)")).toBeInTheDocument()
  })

  it("shows Device: GPU when an embedding classifier opts into train_on_gpu", () => {
    const embAction = {
      action: "Submit training job",
      description: "Train embedding classifier",
      params: {},
      jobType: "training" as const,
      config: { algorithm: "embedding_sft", num_train_epochs: 25, train_on_gpu: true },
    }
    render(<ActionCard action={embAction} onConfirm={vi.fn()} onReject={vi.fn()} />, {
      wrapper: Wrapper,
    })
    expect(screen.getByText("Device")).toBeInTheDocument()
    expect(screen.getByText("GPU (1)")).toBeInTheDocument()
  })

  it("shows Device: GPU for a decoder head classifier with use_peft, CPU for a router", () => {
    const mk = (algorithm: string) => ({
      action: "Submit training job",
      description: "Train",
      params: {},
      jobType: "training" as const,
      config: { algorithm, model_name_or_path: "Qwen/Qwen3-0.6B", use_peft: true },
    })
    const { unmount } = render(
      <ActionCard action={mk("classifier_sft")} onConfirm={vi.fn()} onReject={vi.fn()} />,
      { wrapper: Wrapper },
    )
    expect(screen.getByText("GPU (1, required for LoRA)")).toBeInTheDocument()
    unmount()
    // embedding_sft ignores use_peft, so it still trains on CPU.
    render(<ActionCard action={mk("embedding_sft")} onConfirm={vi.fn()} onReject={vi.fn()} />, {
      wrapper: Wrapper,
    })
    expect(screen.getByText("CPU (default)")).toBeInTheDocument()
  })

  it("does not add a Device row for a generative (non-embedding) training job", () => {
    const sftAction = {
      action: "Submit training job",
      description: "Train sft",
      params: {},
      jobType: "training" as const,
      config: { algorithm: "sft", model_name_or_path: "Qwen/Qwen3.5-0.8B", nproc_per_node: 1 },
    }
    render(<ActionCard action={sftAction} onConfirm={vi.fn()} onReject={vi.fn()} />, {
      wrapper: Wrapper,
    })
    expect(screen.queryByText("Device")).not.toBeInTheDocument()
  })

  const evalAction = {
    action: "Create EVAL Job",
    description: "Submit this eval job?",
    params: {},
    jobType: "eval" as const,
    config: {
      training_job_id: "62d4af6b-0000-0000-0000-000000000000",
      judge: { base_url: "http://gateway:5000/gateway", model: "gpt-oss" },
      rubric: [{ name: "what" }, { name: "why" }],
    },
    dataRecordCount: 150,
  }

  it("shows the judge model and eval dataset size on an eval card", () => {
    render(<ActionCard action={evalAction} onConfirm={vi.fn()} onReject={vi.fn()} />, {
      wrapper: Wrapper,
    })
    expect(screen.getByText("Judge model")).toBeInTheDocument()
    expect(screen.getByText("gpt-oss")).toBeInTheDocument()
    expect(screen.getByText("Eval dataset size")).toBeInTheDocument()
    expect(screen.getByText("150")).toBeInTheDocument()
  })

  it("shows max_samples alongside the dataset size when it caps the eval", () => {
    render(
      <ActionCard
        action={{ ...evalAction, config: { ...evalAction.config, max_samples: 10 } }}
        onConfirm={vi.fn()}
        onReject={vi.fn()}
      />,
      { wrapper: Wrapper },
    )
    expect(screen.getByText("Eval dataset size")).toBeInTheDocument()
    expect(screen.getByText("Max samples")).toBeInTheDocument()
    expect(screen.getByText("10")).toBeInTheDocument()
  })

  it("omits the judge model row when the eval config has no judge", () => {
    const noJudge = { ...evalAction.config, judge: undefined }
    render(
      <ActionCard
        action={{ ...evalAction, config: noJudge }}
        onConfirm={vi.fn()}
        onReject={vi.fn()}
      />,
      { wrapper: Wrapper },
    )
    expect(screen.queryByText("Judge model")).not.toBeInTheDocument()
  })
})

describe("PlanProgress", () => {
  const plan: PhasePlan = {
    phase: "sdg",
    label: "Data Generation",
    steps: [
      { label: "Gather requirements", status: "completed" },
      { label: "Load recipe", status: "active" },
      { label: "Estimate cost", status: "pending" },
      { label: "Generate data", status: "pending" },
    ],
  }

  it("renders nothing when no plan", () => {
    const { container } = render(<PlanProgress plan={null} />)
    expect(container.firstChild).toBeNull()
  })

  it("shows phase label and active step in header", () => {
    render(<PlanProgress plan={plan} />)
    expect(screen.getByText("Data Generation")).toBeInTheDocument()
    expect(screen.getAllByText("Load recipe").length).toBeGreaterThanOrEqual(1)
  })

  it("renders correct number of progress dots", () => {
    const { container } = render(<PlanProgress plan={plan} />)
    const dots = container.querySelectorAll(".h-2.w-2.rounded-full")
    expect(dots).toHaveLength(4)
  })
})

describe("ChatInput", () => {
  beforeEach(() => {
    useChatStore.setState({ currentConversationId: "test-conv", conversations: [], drafts: {} })
  })

  it("calls onSend with trimmed value on Enter", () => {
    const onSend = vi.fn()
    render(<ChatInput onSend={onSend} />)

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "  hello  " } })
    fireEvent.keyDown(textarea, { key: "Enter" })

    expect(onSend).toHaveBeenCalledWith("hello")
  })

  it("does not send on Shift+Enter", () => {
    const onSend = vi.fn()
    render(<ChatInput onSend={onSend} />)

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "hello" } })
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true })

    expect(onSend).not.toHaveBeenCalled()
  })

  it("is disabled when disabled prop is true", () => {
    render(<ChatInput onSend={vi.fn()} disabled />)
    const textarea = screen.getByPlaceholderText("Type a message...")
    expect(textarea).toBeDisabled()
  })

  it("does not send empty messages", () => {
    const onSend = vi.fn()
    render(<ChatInput onSend={onSend} />)

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "   " } })
    fireEvent.keyDown(textarea, { key: "Enter" })

    expect(onSend).not.toHaveBeenCalled()
  })

  it("clears input after sending", () => {
    const onSend = vi.fn()
    render(<ChatInput onSend={onSend} />)

    const textarea = screen.getByPlaceholderText("Type a message...") as HTMLTextAreaElement
    fireEvent.change(textarea, { target: { value: "hello" } })
    fireEvent.keyDown(textarea, { key: "Enter" })

    expect(textarea.value).toBe("")
  })
})

describe("MessageList", () => {
  const originalScrollTo = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTo")
  const smoothScroll = vi.fn()

  beforeEach(() => {
    smoothScroll.mockClear()
    // jsdom does not implement the container's smooth scroll.
    Object.defineProperty(Element.prototype, "scrollTo", {
      configurable: true,
      value: smoothScroll,
    })
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
    if (originalScrollTo) Object.defineProperty(Element.prototype, "scrollTo", originalScrollTo)
    else Reflect.deleteProperty(Element.prototype, "scrollTo")
  })

  it("shows welcome screen when no messages", () => {
    render(<MessageList messages={[]} transcriptRevision={0} />, { wrapper: Wrapper })
    expect(
      screen.getByText("Welcome to Amortized Studio"),
    ).toBeInTheDocument()
  })

  it("renders user and assistant messages", () => {
    const messages: ChatMessage[] = [
      {
        id: "1",
        role: "user",
        content: "Hello",
        timestamp: new Date().toISOString(),
        toolResults: [],
        proposedAction: null,
        optionCards: [],
      },
      {
        id: "2",
        role: "assistant",
        content: "Hi there!",
        timestamp: new Date().toISOString(),
        toolResults: [],
        proposedAction: null,
        optionCards: [],
      },
    ]

    render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
    expect(screen.getByText("Hello")).toBeInTheDocument()
    expect(screen.getByText("Hi there!")).toBeInTheDocument()
  })

  function msg(id: string, role: ChatMessage["role"], content: string): ChatMessage {
    return {
      id,
      role,
      content,
      timestamp: new Date().toISOString(),
      toolResults: [],
      proposedAction: null,
      optionCards: [],
    }
  }

  function mockScrollGeometry(scrollHeight: number, clientHeight: number) {
    const height = vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(scrollHeight)
    vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(clientHeight)
    const { set: setScrollTop } = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTop")!
    vi.spyOn(Element.prototype, "scrollTop", "set").mockImplementation(function (this: Element, top) {
      // jsdom has no layout. Clamp writes to the scrollable range as the browser does.
      setScrollTop!.call(this, Math.max(0, Math.min(top, this.scrollHeight - this.clientHeight)))
    })
    return height
  }

  function scrollTo(el: HTMLElement, top: number) {
    el.scrollTop = top
    fireEvent.scroll(el)
  }

  function ActiveConversation({
    messagesById,
    transcriptRevision,
    thinkingStep,
  }: {
    messagesById: Record<string, ChatMessage[]>
    transcriptRevision: number
    thinkingStep?: string
  }) {
    const id = useChatStore((s) => s.currentConversationId)
    if (!id) return null
    const messages = messagesById[id]
    return (
      <MessageList
        key={id}
        messages={messages ?? []}
        transcriptRevision={messages ? transcriptRevision : 0}
        thinkingStep={thinkingStep}
      />
    )
  }

  it("auto-scrolls to bottom on new messages", () => {
    vi.useFakeTimers()
    useChatStore.setState({ currentConversationId: "conv-autoscroll" })
    const scrollHeight = mockScrollGeometry(1000, 200)

    const first = [msg("1", "user", "test")]
    const { rerender } = render(<MessageList messages={first} transcriptRevision={0} />, { wrapper: Wrapper })
    scrollHeight.mockReturnValue(1200)
    rerender(<MessageList messages={[...first, msg("2", "assistant", "reply")]} transcriptRevision={1} />)
    vi.advanceTimersByTime(300)
    expect(smoothScroll).toHaveBeenCalledWith({ top: 1000, behavior: "smooth" })
  })

  it.each([
    { position: "at the bottom", scrollTop: 800, expectedTop: 1200 },
    { position: "scrolled up", scrollTop: 300, expectedTop: 300 },
    {
      position: "just sent a message while scrolled up",
      scrollTop: 300,
      expectedTop: 1200,
      sendBeforeSwitch: true,
    },
  ])(
    "restores the scroll position after a reply arrives while away ($position)",
    ({ position, scrollTop, expectedTop, sendBeforeSwitch }) => {
      vi.useFakeTimers()
      const scrollHeight = mockScrollGeometry(1000, 200)
      const id = `conv-restore-${position}`
      useChatStore.setState({ currentConversationId: id })
      let messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]

      const { rerender } = render(<ActiveConversation messagesById={{ [id]: messages }} transcriptRevision={0} />, {
        wrapper: Wrapper,
      })
      const el = screen.getByTestId("message-list-scroll")
      expect(el.scrollTop).toBe(800)
      scrollTo(el, scrollTop)

      if (sendBeforeSwitch) {
        messages = [...messages, msg("3", "user", "next")]
        rerender(
          <ActiveConversation
            messagesById={{ [id]: [...messages, msg("4", "assistant", "")] }}
            transcriptRevision={1}
          />,
        )
      }
      act(() => useChatStore.setState({ currentConversationId: "conv-other" }))
      const reply = msg("4", "assistant", "reply while away")
      rerender(<ActiveConversation messagesById={{ [id]: [...messages, reply] }} transcriptRevision={2} />)
      scrollHeight.mockReturnValue(1400)
      act(() => useChatStore.setState({ currentConversationId: id }))

      expect(screen.getByText(reply.content)).toBeInTheDocument()
      expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(expectedTop)
      vi.advanceTimersByTime(300)
      expect(smoothScroll).not.toHaveBeenCalled()
    },
  )

  it("follows an earlier reply that completes while away", () => {
    function ConversationContent() {
      const { messages, transcriptRevision } = useChat()
      return <MessageList messages={messages} transcriptRevision={transcriptRevision} />
    }

    function StoreConversation() {
      const id = useChatStore((s) => s.currentConversationId)
      return <ConversationContent key={id} />
    }

    vi.useFakeTimers()
    const scrollHeight = mockScrollGeometry(1000, 200)
    const id = "conv-earlier-reply"
    const otherId = "conv-earlier-reply-other"
    const now = new Date().toISOString()
    const messages = [
      msg("1", "user", "hello"),
      msg("pending", "assistant", ""),
      msg("3", "assistant", "An independent follow-up"),
    ]
    useChatStore.setState({
      currentConversationId: id,
      conversations: [
        { id, title: "Original", created_at: now, updated_at: now, messages },
        { id: otherId, title: "Other", created_at: now, updated_at: now, messages: [] },
      ],
    })
    const { unmount } = render(<StoreConversation />, { wrapper: Wrapper })
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(800)

    act(() => useChatStore.getState().setCurrentConversationId(otherId))
    act(() => {
      useChatStore.getState().updateMessageFields(id, "pending", { content: "Earlier reply completed" })
    })
    scrollHeight.mockReturnValue(1400)
    act(() => useChatStore.getState().setCurrentConversationId(id))

    expect(screen.getByText("Earlier reply completed")).toBeInTheDocument()
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(1200)
    unmount()
    useChatStore.getState().deleteConversation(id)
    useChatStore.getState().deleteConversation(otherId)
  })

  it("restores the initial position without a scroll event", () => {
    useChatStore.setState({ currentConversationId: "conv-initial-position" })
    const scrollHeight = mockScrollGeometry(200, 200)
    const messages = [msg("1", "user", "hi")]
    const first = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(0)
    first.unmount()

    // The same transcript overflows in the new layout.
    scrollHeight.mockReturnValue(1000)
    render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(0)
  })

  it.each([
    { scenario: "before a larger scroll starts", replyHeight: 1400, expectedTop: 1200 },
    { scenario: "before a 30 px scroll starts", replyHeight: 1030, expectedTop: 830 },
    { scenario: "during a 30 px scroll", replyHeight: 1030, observedTop: 815, expectedTop: 830 },
    {
      scenario: "after a scroll reaches its target with CSS rounding",
      replyHeight: 1030,
      observedTop: 829.5,
      restoredHeight: 1100,
      expectedTop: 829.5,
    },
  ])(
    "restores the reply position after switching $scenario",
    ({ scenario, replyHeight, observedTop, restoredHeight, expectedTop }) => {
      vi.useFakeTimers()
      const scrollHeight = mockScrollGeometry(1000, 200)
      const id = `conv-queued-follow-${scenario}`
      useChatStore.setState({ currentConversationId: id })
      const messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]
      const { rerender } = render(<ActiveConversation messagesById={{ [id]: messages }} transcriptRevision={0} />, {
        wrapper: Wrapper,
      })

      const sent = [...messages, msg("3", "user", "next")]
      const placeholder = msg("4", "assistant", "")
      scrollHeight.mockReturnValue(replyHeight - 10)
      rerender(<ActiveConversation messagesById={{ [id]: [...sent, placeholder] }} transcriptRevision={1} />)
      scrollHeight.mockReturnValue(replyHeight)
      const reply = { ...placeholder, content: "The reply is ready." }
      rerender(<ActiveConversation messagesById={{ [id]: [...sent, reply] }} transcriptRevision={2} />)
      const el = screen.getByTestId("message-list-scroll")
      expect(el.scrollTop).toBe(800)

      if (observedTop !== undefined) {
        vi.advanceTimersByTime(300)
        expect(smoothScroll).toHaveBeenCalledWith({ top: replyHeight - 200, behavior: "smooth" })
        scrollTo(el, observedTop)
        smoothScroll.mockClear()
      }

      act(() => useChatStore.setState({ currentConversationId: "conv-other" }))
      scrollHeight.mockReturnValue(restoredHeight ?? replyHeight)
      act(() => useChatStore.setState({ currentConversationId: id }))

      expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(expectedTop)
      vi.advanceTimersByTime(300)
      expect(smoothScroll).not.toHaveBeenCalled()
    },
  )

  it("shows a shorter reply that arrives after switching away during auto-scroll", () => {
    vi.useFakeTimers()
    const scrollHeight = mockScrollGeometry(1000, 200)
    const id = "conv-short-reply"
    useChatStore.setState({ currentConversationId: id })
    const messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]
    const { rerender } = render(<ActiveConversation messagesById={{ [id]: messages }} transcriptRevision={0} />, {
      wrapper: Wrapper,
    })

    const sent = [...messages, msg("3", "user", "next")]
    const placeholder = msg("4", "assistant", "")
    scrollHeight.mockReturnValue(1250)
    rerender(
      <ActiveConversation
        messagesById={{ [id]: [...sent, placeholder] }}
        transcriptRevision={1}
        thinkingStep="Preparing a response"
      />,
    )
    vi.advanceTimersByTime(300)
    expect(smoothScroll).toHaveBeenCalledWith({ top: 1050, behavior: "smooth" })
    // The browser has begun the smooth scroll but has not reached the bottom.
    scrollTo(screen.getByTestId("message-list-scroll"), 900)

    act(() => useChatStore.setState({ currentConversationId: "conv-other" }))
    const reply = { ...placeholder, content: "Done." }
    rerender(<ActiveConversation messagesById={{ [id]: [...sent, reply] }} transcriptRevision={2} />)
    // The finished reply is shorter than the thinking placeholder it replaces.
    scrollHeight.mockReturnValue(1200)
    act(() => useChatStore.setState({ currentConversationId: id }))

    expect(screen.getByText(reply.content)).toBeInTheDocument()
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(1000)
  })

  it("remembers an automatic jump to the bottom even without a scroll event", () => {
    useChatStore.setState({ currentConversationId: "conv-automatic-jump" })
    const scrollHeight = mockScrollGeometry(1000, 200)
    const messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]

    const first = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
    scrollTo(screen.getByTestId("message-list-scroll"), 770)
    first.unmount()

    const updatedMessages = [...messages, msg("3", "assistant", "reply while away")]
    scrollHeight.mockReturnValue(1400)
    const second = render(<MessageList messages={updatedMessages} transcriptRevision={1} />, { wrapper: Wrapper })
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(1200)
    second.unmount()

    // With a wider viewport the same messages occupy less space.
    scrollHeight.mockReturnValue(1000)
    render(<MessageList messages={updatedMessages} transcriptRevision={1} />, { wrapper: Wrapper })
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(800)
  })

  it.each([
    { temporaryHeight: 200, clampedTop: 0 },
    { temporaryHeight: 400, clampedTop: 200 },
  ])(
    "preserves the reading position after layout temporarily clamps it to $clampedTop",
    ({ temporaryHeight, clampedTop }) => {
      useChatStore.setState({ currentConversationId: `conv-temporary-clamp-${temporaryHeight}` })
      const scrollHeight = mockScrollGeometry(1000, 200)
      const messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]

      const first = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
      scrollTo(screen.getByTestId("message-list-scroll"), 300)
      first.unmount()

      scrollHeight.mockReturnValue(temporaryHeight)
      const second = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
      const el = screen.getByTestId("message-list-scroll")
      expect(el.scrollTop).toBe(clampedTop)
      // An actual movement on mount also fires a browser scroll event.
      if (clampedTop > 0) fireEvent.scroll(el)
      second.unmount()

      scrollHeight.mockReturnValue(1000)
      render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
      expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(300)
    },
  )

  it("does not pull the user down on new content after they scrolled up", () => {
    vi.useFakeTimers()
    useChatStore.setState({ currentConversationId: "conv-scrolled-up" })
    mockScrollGeometry(1000, 200)
    const messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]

    const { rerender } = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
    const el = screen.getByTestId("message-list-scroll")
    scrollTo(el, 300)

    rerender(<MessageList messages={[...messages, msg("3", "assistant", "more")]} transcriptRevision={1} />)
    vi.advanceTimersByTime(300)
    expect(smoothScroll).not.toHaveBeenCalled()

    // A send appends the user message and the assistant placeholder in the same render.
    rerender(
      <MessageList
        transcriptRevision={2}
        messages={[
          ...messages,
          msg("3", "assistant", "more"),
          msg("4", "user", "next"),
          msg("5", "assistant", ""),
        ]}
      />,
    )
    vi.advanceTimersByTime(300)
    expect(smoothScroll).toHaveBeenCalledWith({ top: 800, behavior: "smooth" })
  })

  it.each([
    { layout: "the same viewport", restoredHeight: 1000 },
    { layout: "a narrower viewport", restoredHeight: 1200 },
  ])(
    "restores the exact near-bottom position in Strict Mode with $layout and keeps following",
    ({ restoredHeight }) => {
      vi.useFakeTimers()
      useChatStore.setState({ currentConversationId: `conv-near-bottom-${restoredHeight}` })
      const scrollHeight = mockScrollGeometry(1000, 200)
      const messages = [msg("1", "user", "hi"), msg("2", "assistant", "hello")]

      const first = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
      scrollTo(screen.getByTestId("message-list-scroll"), 770)
      first.unmount()

      scrollHeight.mockReturnValue(restoredHeight)
      const restoredMessages = messages.map((message) => ({ ...message }))
      const { rerender } = render(<MessageList messages={restoredMessages} transcriptRevision={0} />, {
        wrapper: Wrapper,
        reactStrictMode: true,
      })
      vi.advanceTimersByTime(300)
      expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(770)
      expect(smoothScroll).not.toHaveBeenCalled()

      rerender(<MessageList messages={[...messages, msg("3", "assistant", "more")]} transcriptRevision={1} />)
      vi.advanceTimersByTime(300)
      expect(smoothScroll).toHaveBeenCalledWith({ top: restoredHeight - 200, behavior: "smooth" })
    },
  )

  it("cancels a pending auto-scroll when the user scrolls up during the delay", () => {
    vi.useFakeTimers()
    useChatStore.setState({ currentConversationId: "conv-cancel-pending" })
    mockScrollGeometry(1000, 200)
    const messages = [msg("1", "user", "hi")]

    const { rerender } = render(<MessageList messages={messages} transcriptRevision={0} />, { wrapper: Wrapper })
    const el = screen.getByTestId("message-list-scroll")

    rerender(<MessageList messages={[...messages, msg("2", "assistant", "reply")]} transcriptRevision={1} />)
    vi.advanceTimersByTime(100)
    scrollTo(el, 300)
    vi.advanceTimersByTime(300)
    expect(smoothScroll).not.toHaveBeenCalled()
  })

  it("opens an unvisited conversation at the bottom", () => {
    useChatStore.setState({ currentConversationId: "conv-unvisited" })
    mockScrollGeometry(1000, 200)
    render(<MessageList messages={[msg("1", "user", "hi")]} transcriptRevision={0} />, { wrapper: Wrapper })
    expect(screen.getByTestId("message-list-scroll").scrollTop).toBe(800)
  })
})

describe("MessageBubble — structured option cards", () => {
  function makeMsg(content: string, toolResults: ChatMessage["toolResults"] = []): ChatMessage {
    return {
      id: "1",
      role: "assistant",
      content,
      timestamp: new Date().toISOString(),
      toolResults,
      proposedAction: null,
      optionCards: [],
    }
  }

  it("renders option cards from present_options tool result", () => {
    const onSelect = vi.fn()
    const toolResults = [{
      name: "present_options",
      result: JSON.stringify({
        options: [
          { title: "80/20 split", description: "Standard split", value: "80/20 split" },
          { title: "70/30 split", description: "More validation data", value: "70/30 split" },
        ],
      }),
      collapsed: true,
    }]
    render(
      <MessageBubble
        message={makeMsg("Pick one:", toolResults)}
        onOptionSelect={onSelect}
      />,
      { wrapper: Wrapper },
    )
    const cards = screen.getAllByRole("button")
    expect(cards).toHaveLength(3) // 2 options + "Other"
    expect(cards[0]).toHaveTextContent("80/20 split")
    expect(cards[1]).toHaveTextContent("70/30 split")

    fireEvent.click(cards[0]!)
    expect(onSelect).toHaveBeenCalledWith("80/20 split", "1")
  })

  it("renders the present_options question and no thinking dots when text is empty", () => {
    const toolResults = [{
      name: "present_options",
      result: JSON.stringify({
        question: "How would you like to add your documentation?",
        options: [
          { title: "Upload file", description: "PDF, DOCX, ...", value: "upload" },
          { title: "Import URL", description: "A direct URL", value: "url" },
        ],
      }),
      collapsed: true,
    }]
    // Empty content mirrors the empty final-answer text some models (e.g. gpt-5.x) return
    // after a tool call — the prose lives in the tool's `question` field instead.
    render(
      <MessageBubble message={makeMsg("", toolResults)} onOptionSelect={vi.fn()} />,
      { wrapper: Wrapper },
    )
    expect(screen.getByText("How would you like to add your documentation?")).toBeInTheDocument()
    expect(screen.getByText("Upload file")).toBeInTheDocument()
    expect(screen.getByText("Import URL")).toBeInTheDocument()
    // Completed turn with tool output must not show the perpetual "thinking" dots.
    expect(document.querySelector(".thinking-dot")).toBeNull()
  })

  it("does not render option cards for user messages", () => {
    const userMsg: ChatMessage = {
      ...makeMsg("Some text"),
      role: "user",
    }
    render(<MessageBubble message={userMsg} onOptionSelect={vi.fn()} />, { wrapper: Wrapper })
    expect(screen.queryAllByRole("button")).toHaveLength(0)
  })

  it("does not render options when message has explicit optionCards", () => {
    const msg: ChatMessage = {
      ...makeMsg("Pick one:", [{
        name: "present_options",
        result: JSON.stringify({
          options: [
            { title: "A", description: "First", value: "a" },
          ],
        }),
        collapsed: true,
      }]),
      optionCards: [{ title: "Explicit", description: "Card", value: "explicit" }],
    }
    render(<MessageBubble message={msg} onOptionSelect={vi.fn()} />)
    expect(screen.getByText("Explicit")).toBeInTheDocument()
  })

  it("falls back to thinking dots when options can't render (no onOptionSelect)", () => {
    // present_options with options but no question, and no onOptionSelect: the cards can't
    // render and the tool result is hidden, so hasRenderableBody must not suppress the dots.
    const toolResults = [{
      name: "present_options",
      result: JSON.stringify({
        options: [{ title: "A", description: "First", value: "a" }],
      }),
      collapsed: true,
    }]
    render(<MessageBubble message={makeMsg("", toolResults)} />, { wrapper: Wrapper })
    expect(screen.queryAllByRole("button")).toHaveLength(0)
    expect(document.querySelector(".thinking-dot")).not.toBeNull()
  })

  it("renders every show_prompt review card in a turn, not just the first", () => {
    // The agent may review two distinct prompts in one turn (e.g. a ticket prompt and
    // an output prompt). Both must render — not collapse to the first by tool name.
    const toolResults = [
      {
        name: "show_prompt",
        result: JSON.stringify({ title: "Ticket prompt", prompt: "Generate a support ticket." }),
        collapsed: true,
      },
      {
        name: "show_prompt",
        result: JSON.stringify({ title: "Output prompt", prompt: "Score the ticket 0-10." }),
        collapsed: true,
      },
    ]
    render(<MessageBubble message={makeMsg("Review these:", toolResults)} />, { wrapper: Wrapper })
    expect(screen.getByText("Ticket prompt")).toBeInTheDocument()
    expect(screen.getByText("Output prompt")).toBeInTheDocument()
    expect(screen.getByText("Generate a support ticket.")).toBeInTheDocument()
    expect(screen.getByText("Score the ticket 0-10.")).toBeInTheDocument()
  })
})

describe("MessageBubble — split_dataset monitor card", () => {
  function makeMsg(content: string, toolResults: ChatMessage["toolResults"] = []): ChatMessage {
    return {
      id: "1",
      role: "assistant",
      content,
      timestamp: new Date().toISOString(),
      toolResults,
      proposedAction: null,
      optionCards: [],
    }
  }

  it("renders a monitor card labelled SPLIT for a split_dataset tool result", async () => {
    getJob.mockResolvedValue({
      id: "9e2c1f70-1111-4222-8333-444455556666",
      status: "running",
      type: "upload",
      config: {},
    })
    const toolResults = [{
      name: "split_dataset",
      result: JSON.stringify({
        id: "9e2c1f70-1111-4222-8333-444455556666",
        type: "upload",
        status: "queued",
        config: {},
      }),
      collapsed: true,
    }]
    render(
      <MessageBubble message={makeMsg("Splitting the dataset now.", toolResults)} />,
      { wrapper: Wrapper },
    )
    await waitFor(() =>
      expect(screen.getByText("Splitting dataset (Stage 3/4)")).toBeInTheDocument(),
    )
    expect(screen.getByText(/Monitoring SPLIT job #9e2c1f70/)).toBeInTheDocument()
  })
})

describe("MessageBubble — model label", () => {
  function makeAssistant(model?: string): ChatMessage {
    return {
      id: "m1",
      role: "assistant",
      content: "Here you go.",
      timestamp: new Date().toISOString(),
      toolResults: [],
      proposedAction: null,
      optionCards: [],
      ...(model ? { model } : {}),
    }
  }

  it("shows the model label for an assistant message with a model", () => {
    render(
      <MessageBubble message={makeAssistant(encodeModelSelection("google-vertex-anthropic", "claude-sonnet-5@default"))} />,
      { wrapper: Wrapper },
    )
    expect(screen.getByTestId("message-model")).toHaveTextContent("Claude Sonnet 5")
  })

  it("hides the model label when the message has no model", () => {
    render(<MessageBubble message={makeAssistant()} />, { wrapper: Wrapper })
    expect(screen.queryByTestId("message-model")).toBeNull()
  })

  it("does not show a model label on user messages", () => {
    const userMsg: ChatMessage = {
      id: "u1",
      role: "user",
      content: "hello",
      timestamp: new Date().toISOString(),
      toolResults: [],
      proposedAction: null,
      optionCards: [],
      model: encodeModelSelection("openai", "gpt-5.6-sol"),
    }
    render(<MessageBubble message={userMsg} />, { wrapper: Wrapper })
    expect(screen.queryByTestId("message-model")).toBeNull()
  })
})

describe("model-check warnings and blocked confirmations", () => {
  const unverified = {
    label: "judge", model: "gpt-oss", base_url: "http://gw/v1",
    outcome: "unverified" as const, reason: "checker_unavailable", detail: "",
  }
  const passed = { ...unverified, label: "model under test", model: "qwen", outcome: "passed" as const, reason: "ok" }

  function blockedMsg(notify: "sending" | "delivered" | "failed"): ChatMessage {
    return {
      id: "action-1",
      role: "assistant",
      content: "",
      timestamp: new Date().toISOString(),
      toolResults: [],
      proposedAction: null,
      optionCards: [],
      actionBlocked: { message: "judge model 'gpt-oss' did not answer a test request", jobType: "eval", notify },
    }
  }

  it("ActionCard shows unverified endpoints as warnings, not passed ones", () => {
    render(
      <ActionCard
        action={{ action: "Create EVAL Job", description: "Submit?", params: {}, modelChecks: [unverified, passed] }}
        onConfirm={vi.fn()}
        onReject={vi.fn()}
      />,
      { wrapper: Wrapper },
    )
    expect(screen.getByText(/Judge gpt-oss not verified: the model check service was unavailable/)).toBeInTheDocument()
    expect(screen.queryByText(/qwen not verified/)).not.toBeInTheDocument()
  })

  it("MessageBubble always explains a blocked submission, even with no text or card", () => {
    render(<MessageBubble message={blockedMsg("sending")} />, { wrapper: Wrapper })
    expect(screen.getByText("Not submitted")).toBeInTheDocument()
    expect(screen.getByText(/did not answer a test request/)).toBeInTheDocument()
    expect(screen.getByText(/Letting Morty know/)).toBeInTheDocument()
  })

  it("offers Retry once automatic delivery to Morty has failed", () => {
    const onRetry = vi.fn()
    render(<MessageBubble message={blockedMsg("failed")} onRetryBlockedNotice={onRetry} />, { wrapper: Wrapper })
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(onRetry).toHaveBeenCalledWith("action-1")
  })

  it("shows no delivery status once Morty has the notice", () => {
    render(<MessageBubble message={blockedMsg("delivered")} onRetryBlockedNotice={vi.fn()} />, { wrapper: Wrapper })
    expect(screen.getByText("Not submitted")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
    expect(screen.queryByText(/Letting Morty know/)).not.toBeInTheDocument()
  })
})
