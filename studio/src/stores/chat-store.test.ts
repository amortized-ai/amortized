import { describe, it, expect, beforeEach, afterEach, vi } from "vitest"
import { scrollMemory } from "./chat-scroll-memory"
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

describe("chat-store — scroll memory", () => {
  function visitedConversation(id: string, scrollTop: number) {
    const chat = conversation(id, { withMessage: true })
    scrollMemory.set(id, {
      scrollTop,
      atBottom: false,
      followPending: false,
      transcriptRevision: 1,
    })
    return chat
  }

  afterEach(() => {
    scrollMemory.clear()
    useChatStore.setState({ conversations: [], currentConversationId: null, transcriptRevisions: {} })
  })

  it("deletes only the removed conversation's scroll entry", () => {
    const removed = visitedConversation("removed", 100)
    const remaining = visitedConversation("remaining", 200)
    useChatStore.setState({
      conversations: [removed, remaining],
      currentConversationId: removed.id,
      transcriptRevisions: { removed: 1, remaining: 1 },
    })

    useChatStore.getState().deleteConversation(removed.id)

    expect(scrollMemory.has(removed.id)).toBe(false)
    expect(scrollMemory.get(remaining.id)?.scrollTop).toBe(200)
    expect(useChatStore.getState().transcriptRevisions).toEqual({ remaining: 1 })
  })

  it.each([false, true])("evicts removed entries on replacement (keeps existing chat: %s)", (retainChat) => {
    const removed = visitedConversation("removed", 100)
    const replacement = retainChat ? visitedConversation("remaining", 200) : conversation("blank")
    const conversations = retainChat ? [removed, replacement] : [removed]
    useChatStore.setState({
      conversations,
      currentConversationId: removed.id,
      transcriptRevisions: retainChat ? { removed: 1, remaining: 1 } : { removed: 1 },
    })

    useChatStore.getState().replaceAllConversations(replacement)

    expect(scrollMemory.has(removed.id)).toBe(false)
    expect(scrollMemory.get(replacement.id)?.scrollTop).toBe(retainChat ? 200 : undefined)
    expect(useChatStore.getState().transcriptRevisions).toEqual(retainChat ? { remaining: 1 } : {})
  })

  it("advances the retained chat's revision when replacement changes its transcript", () => {
    const chat = visitedConversation("retained", 100)
    useChatStore.setState({ conversations: [chat], transcriptRevisions: { retained: 1 } })

    useChatStore.getState().replaceAllConversations({ ...chat, messages: [] })

    expect(useChatStore.getState().transcriptRevisions).toEqual({ retained: 2 })
    expect(scrollMemory.get(chat.id)?.transcriptRevision).toBe(1)
  })
})

describe("chat-store — transcript revisions", () => {
  beforeEach(() => {
    useChatStore.setState({
      conversations: [conversation("chat", { withMessage: true })],
      transcriptRevisions: {},
    })
  })

  afterEach(() => {
    useChatStore.setState({ conversations: [], transcriptRevisions: {} })
  })

  it("advances for appended messages, edited replies and removed messages", () => {
    const { addMessage, updateMessage, updateMessageFields, removeMessage } = useChatStore.getState()
    const revision = () => useChatStore.getState().transcriptRevisions.chat
    const tool = { name: "list_jobs", result: "queued", collapsed: true }
    addMessage("chat", { id: "reply", role: "assistant", content: "", timestamp: "" })
    expect(revision()).toBe(1)

    updateMessage("chat", "reply", "Job status")
    expect(revision()).toBe(2)
    updateMessageFields("chat", "reply", { toolResults: [tool] })
    expect(revision()).toBe(3)
    updateMessageFields("chat", "reply", { toolResults: [{ ...tool, result: "running" }] })
    expect(revision()).toBe(4)

    removeMessage("chat", "reply")
    expect(revision()).toBe(5)
  })

  it("keeps the revision stable for metadata edits and updates to missing chats or messages", () => {
    const { updateMessageFields } = useChatStore.getState()
    updateMessageFields("chat", "chat-m1", { content: "hi", toolResults: [], model: DEFAULT_MODEL })
    updateMessageFields("chat", "missing", { content: "late reply" })
    updateMessageFields("deleted", "chat-m1", { content: "late reply" })

    expect(useChatStore.getState().transcriptRevisions).toEqual({})
  })
})
