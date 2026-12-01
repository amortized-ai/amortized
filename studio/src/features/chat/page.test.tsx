import { render, screen, waitFor } from "@testing-library/react"
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest"
import { toast } from "sonner"
import { MemoryRouter, Route, Routes, useLocation } from "react-router"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { TooltipProvider } from "@/components/ui/tooltip"
import ChatPage from "./page"
import { useChatStore } from "@/stores/chat-store"

vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

function LocationProbe() {
  const location = useLocation()
  return <div data-testid="location">{location.pathname + location.search}</div>
}

function renderChat(route: string) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <MemoryRouter initialEntries={[route]}>
          <Routes>
            <Route
              path="chat"
              element={
                <>
                  <ChatPage />
                  <LocationProbe />
                </>
              }
            />
          </Routes>
        </MemoryRouter>
      </TooltipProvider>
    </QueryClientProvider>,
  )
}

describe("ChatPage — ?new", () => {
  beforeEach(() => {
    useChatStore.setState({
      _hasHydrated: true,
      conversations: [
        {
          id: "conv-draft",
          title: "Draft only",
          created_at: "2026-01-01T00:00:00.000Z",
          updated_at: "2026-01-01T00:00:00.000Z",
          messages: [],
        },
      ],
      currentConversationId: "conv-draft",
      drafts: { "conv-draft": "half-typed question" },
    })
  })

  it("starts a fresh conversation, keeps the draft on the old one, and strips ?new", async () => {
    renderChat("/chat?new=1")
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent(/^\/chat$/))

    const s = useChatStore.getState()
    expect(s.conversations).toHaveLength(2)
    expect(s.currentConversationId).not.toBe("conv-draft")
    expect(s.conversations.find((c) => c.id === s.currentConversationId)?.messages).toEqual([])
    expect(s.drafts["conv-draft"]).toBe("half-typed question")
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("stays on the current chat with a toast when storage is full", async () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Storage quota exceeded", "QuotaExceededError")
    })
    renderChat("/chat?new=1")
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent(/^\/chat$/))

    const s = useChatStore.getState()
    expect(s.conversations.map((c) => c.id)).toEqual(["conv-draft"])
    expect(s.currentConversationId).toBe("conv-draft")
    expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("browser storage is full"))
    expect(screen.getByRole("button", { name: "New conversation" })).toBeInTheDocument()
  })

  it("resumes the current conversation on plain /chat", () => {
    renderChat("/chat")
    const s = useChatStore.getState()
    expect(s.conversations).toHaveLength(1)
    expect(s.currentConversationId).toBe("conv-draft")
  })
})
