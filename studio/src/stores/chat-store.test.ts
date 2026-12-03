import { describe, it, expect, beforeEach, afterEach, vi } from "vitest"
import { useChatStore, DEFAULT_CONVERSATION_TITLE, type PersistedConversation } from "./chat-store"
import { useSettingsStore } from "./settings-store"

type StoreState = ReturnType<typeof useChatStore.getState>

const DEFAULT_MODEL = "openai::gpt-test"

function conversation(
  id: string,
  { withMessage = false, ...overrides }: { withMessage?: boolean } & Partial<PersistedConversation> = {},
): PersistedConversation {
  return {
    id,
    title: withMessage ? id : DEFAULT_CONVERSATION_TITLE,
    created_at: "2026-01-01T00:00:00.000Z",
    updated_at: "2026-01-01T00:00:00.000Z",
    messages: withMessage
      ? [{ id: `${id}-m1`, role: "user", content: "hi", timestamp: "2026-01-01T00:00:00.000Z" }]
      : [],
    ...overrides,
  }
}

describe("chat-store — startNewConversation", () => {
  beforeEach(() => {
    useSettingsStore.setState({ chatModelSelection: DEFAULT_MODEL })
    useChatStore.setState({ drafts: {}, attachStatuses: {}, pendingReferences: {} })
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("creates an empty conversation when every conversation has messages", () => {
    useChatStore.setState({
      conversations: [conversation("conv-a", { withMessage: true })],
      currentConversationId: "conv-a",
    })
    const id = useChatStore.getState().startNewConversation()
    const s = useChatStore.getState()
    expect(id).not.toBe("conv-a")
    expect(s.currentConversationId).toBe(id)
    expect(s.conversations.map((c) => c.id)).toEqual([id, "conv-a"])
    expect(s.conversations[0]).toMatchObject({
      title: DEFAULT_CONVERSATION_TITLE,
      messages: [],
      model: DEFAULT_MODEL,
    })
  })

  it("reuses an untouched placeholder conversation, moving it to the top", () => {
    useChatStore.setState({
      conversations: [conversation("conv-a", { withMessage: true }), conversation("conv-blank")],
      currentConversationId: "conv-a",
    })
    const id = useChatStore.getState().startNewConversation()
    const s = useChatStore.getState()
    expect(id).toBe("conv-blank")
    expect(s.currentConversationId).toBe("conv-blank")
    expect(s.conversations.map((c) => c.id)).toEqual(["conv-blank", "conv-a"])
    expect(s.conversations[0]!.model).toBe(DEFAULT_MODEL)
  })

  it("always creates a conversation with reusePlaceholder: false, even on an empty current one", () => {
    const placeholder = conversation("conv-blank")
    useChatStore.setState({ conversations: [placeholder], currentConversationId: "conv-blank" })
    const id = useChatStore.getState().startNewConversation({ reusePlaceholder: false })
    const s = useChatStore.getState()
    expect(id).not.toBe("conv-blank")
    expect(s.currentConversationId).toBe(id)
    expect(s.conversations.map((c) => c.id)).toEqual([id, "conv-blank"])
    expect(s.conversations[1]).toEqual(placeholder)
  })

  it.each<[string, Partial<StoreState>]>([
    ["an unsent draft", { drafts: { "conv-blank": "half-typed" } }],
    ["an upload in flight", { attachStatuses: { "conv-blank": [{ id: 1, message: "Uploading…" }] } }],
    ["a queued file reference", { pendingReferences: { "conv-blank": ["@file data.jsonl"] } }],
  ])("does not reuse an empty conversation holding %s", (_label, extra) => {
    useChatStore.setState({
      conversations: [conversation("conv-blank")],
      currentConversationId: "conv-blank",
      ...extra,
    })
    const id = useChatStore.getState().startNewConversation()
    const s = useChatStore.getState()
    expect(id).not.toBe("conv-blank")
    expect(s.currentConversationId).toBe(id)
    expect(s.conversations.map((c) => c.id)).toEqual([id, "conv-blank"])
    expect(s.drafts).toEqual(extra.drafts ?? {})
  })

  it.each<[string, Partial<PersistedConversation>]>([
    ["a custom title", { title: "Training run" }],
    ["a model the user picked", { model: "anthropic::other-model" }],
  ])("does not reuse or modify an empty conversation with %s", (_label, overrides) => {
    const original = conversation("conv-blank", overrides)
    useChatStore.setState({ conversations: [original], currentConversationId: "conv-blank" })
    const id = useChatStore.getState().startNewConversation()
    const s = useChatStore.getState()
    expect(id).not.toBe("conv-blank")
    expect(s.conversations.find((c) => c.id === "conv-blank")).toEqual(original)
  })

  it("restores the previous in-memory state and rethrows when persisting fails", () => {
    const conversations = [conversation("conv-a", { withMessage: true })]
    useChatStore.setState({ conversations, currentConversationId: "conv-a" })
    const error = new DOMException("Storage quota exceeded", "QuotaExceededError")
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw error
    })

    expect(() => useChatStore.getState().startNewConversation()).toThrow(error.message)
    const s = useChatStore.getState()
    expect(s.conversations).toEqual(conversations)
    expect(s.currentConversationId).toBe("conv-a")
  })
})
