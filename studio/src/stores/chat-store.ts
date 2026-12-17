import { create } from "zustand"
import { persist } from "zustand/middleware"
import type { ActionBlocked } from "@/features/chat/types"
import { useSettingsStore } from "@/stores/settings-store"
import { scrollMemory } from "./chat-scroll-memory"

export interface PersistedMessage {
  id: string
  role: "user" | "assistant"
  content: string
  timestamp: string
  // A failed turn: `content` holds the user-facing error text (shown in the chat). Marked so it is
  // excluded from context replay — a restored session must not be told the assistant "said" an
  // error (see summarizeConversation).
  error?: boolean
  toolResults?: { name: string; result: string; collapsed: boolean }[]
  proposedAction?: {
    action: string
    description: string
    params: Record<string, unknown>
    jobType?: "sdg" | "training" | "eval" | "serve"
    endpoint?: string
    config?: Record<string, unknown>
    parentJobId?: string
    recipe?: string
    retryOverrides?: Record<string, unknown>
  } | null
  optionCards?: { title: string; description: string; value: string }[]
  selectedOptionValue?: string
  phase?: string
  streamStartedAt?: number
  // Encoded model selection (provider::modelID) that produced this assistant turn,
  // captured from the send-time selection. Absent on legacy messages and user turns.
  model?: string
  // Set on a job-completion continuation turn so the plan deriver can mark the phase
  // terminal even when the driver never emits a "complete" signal_phase (see ChatMessage).
  terminal?: boolean
  // The user confirmed this message's card but the server rejected the job.
  actionBlocked?: ActionBlocked
}

export interface PersistedConversation {
  id: string
  title: string
  created_at: string
  updated_at: string
  messages: PersistedMessage[]
  // Encoded model selection this conversation currently uses (what the next send
  // uses, shown in the header). Set on first send; editable mid-conversation.
  // Absent on legacy conversations (falls back to the global default).
  model?: string
}

export const DEFAULT_CONVERSATION_TITLE = "New conversation"

export interface StartNewConversationOptions {
  reusePlaceholder?: boolean
}

export type SessionStatus = "unknown" | "connected" | "reconnecting" | "rebuilt" | "restored"

// Transient in-flight attach progress, keyed by conversation so it survives the keyed
// ChatContent remount on conversation switch (not persisted — it reflects live uploads).
export interface AttachStatus {
  id: number
  message: string
}

interface ChatStoreState {
  currentConversationId: string | null
  panelOpen: boolean
  panelWidth: number
  conversations: PersistedConversation[]
  // Page-local versions of the message content that drives scroll restoration.
  transcriptRevisions: Record<string, number>
  sessionMap: Record<string, string>
  sessionStatus: Record<string, SessionStatus>
  notifiedJobs: Record<string, string[]>
  // Locks the composer while a job runs; recovery (refocus, timeout) may release it early.
  jobInFlight: Record<string, boolean>
  // The job running in a conversation, kept until it is known to be terminal: guards Confirm and
  // holds other jobs' completion turns back, independently of the composer lock.
  runningJob: Record<string, string>
  // Live requests only: shared by every chat view, but never persisted across reloads.
  activeRequests: Record<string, boolean>
  requestErrors: Record<string, string>
  drafts: Record<string, string>
  attachStatuses: Record<string, AttachStatus[]>
  pendingReferences: Record<string, string[]>
  _hasHydrated: boolean
  setCurrentConversationId: (id: string | null) => void
  setPanelOpen: (open: boolean) => void
  setPanelWidth: (width: number) => void
  togglePanel: () => void
  addConversation: (conv: PersistedConversation) => void
  // Makes an empty conversation current and returns its id. By default it reuses an existing
  // untouched one (moved to the top) so repeated "new chat" clicks don't pile up blank
  // conversations; `reusePlaceholder: false` always creates one (the explicit + buttons).
  // Throws if persisting fails, after restoring the previous in-memory state.
  startNewConversation: (options?: StartNewConversationOptions) => string
  deleteConversation: (id: string) => void
  replaceAllConversations: (conv: PersistedConversation) => void
  updateConversationTitle: (id: string, title: string) => void
  setConversationModel: (conversationId: string, model: string) => void
  addMessage: (conversationId: string, message: PersistedMessage) => void
  updateMessage: (conversationId: string, messageId: string, content: string) => void
  getConversationMessages: (conversationId: string) => PersistedMessage[]
  updateMessageFields: (conversationId: string, messageId: string, fields: Partial<PersistedMessage>) => void
  removeMessage: (conversationId: string, messageId: string) => void
  setSessionId: (conversationId: string, sessionId: string) => void
  getSessionId: (conversationId: string) => string | undefined
  clearSessionId: (conversationId: string) => void
  setSessionStatus: (conversationId: string, status: SessionStatus) => void
  getSessionStatus: (conversationId: string) => SessionStatus
  addNotifiedJob: (conversationId: string, jobId: string) => void
  getNotifiedJobs: (conversationId: string) => string[]
  setJobInFlight: (conversationId: string, inFlight: boolean) => void
  setRunningJob: (conversationId: string, jobId: string | null) => void
  getJobInFlight: (conversationId: string) => boolean
  tryStartRequest: (conversationId: string) => boolean
  finishRequest: (conversationId: string) => void
  setRequestError: (conversationId: string, error: string | null) => void
  setDraft: (conversationId: string, text: string) => void
  getDraft: (conversationId: string) => string
  addAttachStatus: (conversationId: string, status: AttachStatus) => void
  removeAttachStatus: (conversationId: string, id: number) => void
  enqueueReference: (conversationId: string, text: string) => void
  shiftReference: (conversationId: string) => void
}

function sameToolResults(a: PersistedMessage["toolResults"], b: PersistedMessage["toolResults"]) {
  if (a === b) return true
  return (a?.length ?? 0) === (b?.length ?? 0) && (a?.every((result, index) => {
    const other = b?.[index]
    return result.name === other?.name && result.result === other.result
  }) ?? true)
}

function transcriptChanged(previous: PersistedMessage[], next: PersistedMessage[]) {
  if (previous === next) return false
  return previous.length !== next.length || next.some((message, index) => {
    const before = previous[index]!
    return message !== before && (
      message.id !== before.id ||
      message.role !== before.role ||
      message.content !== before.content ||
      !sameToolResults(message.toolResults, before.toolResults)
    )
  })
}

function updateConversationMessages(
  state: ChatStoreState,
  conversationId: string,
  update: (conversation: PersistedConversation) => PersistedConversation,
) {
  let changed = false
  const conversations = state.conversations.map((conversation) => {
    if (conversation.id !== conversationId) return conversation
    const next = update(conversation)
    changed ||= transcriptChanged(conversation.messages, next.messages)
    return next
  })

  if (!changed) return { conversations }
  return {
    conversations,
    transcriptRevisions: {
      ...state.transcriptRevisions,
      [conversationId]: (state.transcriptRevisions[conversationId] ?? 0) + 1,
    },
  }
}

export const useChatStore = create<ChatStoreState>()(
  persist(
    (set, get) => ({
      currentConversationId: null,
      panelOpen: false,
      panelWidth: 360,
      conversations: [],
      transcriptRevisions: {},
      sessionMap: {},
      sessionStatus: {},
      notifiedJobs: {},
      jobInFlight: {},
      runningJob: {},
      activeRequests: {},
      requestErrors: {},
      drafts: {},
      attachStatuses: {},
      pendingReferences: {},
      _hasHydrated: false,
      setCurrentConversationId: (id) => set({ currentConversationId: id }),
      setPanelOpen: (open) => set({ panelOpen: open }),
      setPanelWidth: (width) => set({ panelWidth: width }),
      togglePanel: () => set((s) => ({ panelOpen: !s.panelOpen })),
      addConversation: (conv) =>
        set((s) => ({ conversations: [conv, ...s.conversations] })),
      startNewConversation: ({ reusePlaceholder = true } = {}) => {
        const now = new Date().toISOString()
        // Snapshot the global default so this chat doesn't drift when another chat later
        // changes the global selection.
        const model = useSettingsStore.getState().chatModelSelection
        const state = get()
        // Only an untouched placeholder is reusable. A typed draft, an upload in flight, a
        // queued file reference, a rename, or a model the user picked are all user intent:
        // reusing that conversation would reopen or overwrite it instead of starting fresh.
        const blank = reusePlaceholder && state.conversations.find(
          (c) =>
            c.messages.length === 0 &&
            c.title === DEFAULT_CONVERSATION_TITLE &&
            (!c.model || c.model === model) &&
            !state.drafts[c.id] &&
            !state.attachStatuses[c.id]?.length &&
            !state.pendingReferences[c.id]?.length,
        )
        const conv: PersistedConversation = blank
          ? { ...blank, created_at: now, updated_at: now, model }
          : {
              id: `conv-${Date.now()}`,
              title: DEFAULT_CONVERSATION_TITLE,
              created_at: now,
              updated_at: now,
              messages: [],
              model,
            }
        const previous = {
          conversations: state.conversations,
          currentConversationId: state.currentConversationId,
        }
        try {
          set((s) => ({
            conversations: [conv, ...s.conversations.filter((c) => c.id !== conv.id)],
            currentConversationId: conv.id,
          }))
        } catch (err) {
          // persist updates memory before writing storage, so a failed write (e.g. quota
          // exceeded) leaves an unsaved conversation selected. Put memory back; the restore's
          // own write can fail too and is ignored, since memory is what the UI shows.
          try {
            set(previous)
          } catch {
            // ignored: see above
          }
          throw err
        }
        return conv.id
      },
      deleteConversation: (id) =>
        set((s) => {
          scrollMemory.delete(id)
          const remaining = s.conversations.filter((c) => c.id !== id)
          const { [id]: _revision, ...remainingRevisions } = s.transcriptRevisions  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _sid, ...restSessionMap } = s.sessionMap  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _ss, ...restSessionStatus } = s.sessionStatus  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _sn, ...restNotifiedJobs } = s.notifiedJobs  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _jf, ...restJobInFlight } = s.jobInFlight  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _rj, ...restRunningJob } = s.runningJob  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _ar, ...restActiveRequests } = s.activeRequests  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _re, ...restRequestErrors } = s.requestErrors  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _sd, ...restDrafts } = s.drafts  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _as, ...restAttachStatuses } = s.attachStatuses  // eslint-disable-line @typescript-eslint/no-unused-vars
          const { [id]: _pr, ...restPendingReferences } = s.pendingReferences  // eslint-disable-line @typescript-eslint/no-unused-vars
          return {
            conversations: remaining,
            transcriptRevisions: remainingRevisions,
            sessionMap: restSessionMap,
            sessionStatus: restSessionStatus,
            notifiedJobs: restNotifiedJobs,
            jobInFlight: restJobInFlight,
            runningJob: restRunningJob,
            activeRequests: restActiveRequests,
            requestErrors: restRequestErrors,
            drafts: restDrafts,
            attachStatuses: restAttachStatuses,
            pendingReferences: restPendingReferences,
            currentConversationId:
              s.currentConversationId === id
                ? (remaining[0]?.id ?? null)
                : s.currentConversationId,
          }
        }),
      replaceAllConversations: (conv) => {
        for (const id of scrollMemory.keys()) {
          if (id !== conv.id) scrollMemory.delete(id)
        }
        set((s) => {
          const previous = s.conversations.find((c) => c.id === conv.id)
          const revision = s.transcriptRevisions[conv.id] ?? 0
          const nextRevision = previous && transcriptChanged(previous.messages, conv.messages)
            ? revision + 1
            : revision
          return {
            conversations: [conv],
            currentConversationId: conv.id,
            transcriptRevisions: nextRevision ? { [conv.id]: nextRevision } : {},
          }
        })
      },
      updateConversationTitle: (id, title) =>
        set((s) => ({
          conversations: s.conversations.map((c) =>
            c.id === id ? { ...c, title } : c,
          ),
        })),
      setConversationModel: (conversationId, model) =>
        set((s) => ({
          conversations: s.conversations.map((c) =>
            c.id === conversationId ? { ...c, model } : c,
          ),
        })),
      addMessage: (conversationId, message) =>
        set((s) => updateConversationMessages(s, conversationId, (conversation) => ({
          ...conversation,
          messages: [...conversation.messages, message],
          updated_at: new Date().toISOString(),
        }))),
      updateMessage: (conversationId, messageId, content) =>
        get().updateMessageFields(conversationId, messageId, { content }),
      getConversationMessages: (conversationId) => {
        const conv = get().conversations.find((c) => c.id === conversationId)
        return conv?.messages ?? []
      },
      updateMessageFields: (conversationId, messageId, fields) =>
        set((s) => updateConversationMessages(s, conversationId, (conversation) => ({
          ...conversation,
          messages: conversation.messages.map((m) =>
            m.id === messageId ? { ...m, ...fields } : m,
          ),
        }))),
      removeMessage: (conversationId, messageId) =>
        set((s) => updateConversationMessages(s, conversationId, (conversation) => ({
          ...conversation,
          messages: conversation.messages.filter((m) => m.id !== messageId),
        }))),
      setSessionId: (conversationId, sessionId) =>
        set((s) => ({
          sessionMap: { ...s.sessionMap, [conversationId]: sessionId },
        })),
      getSessionId: (conversationId) => get().sessionMap[conversationId],
      clearSessionId: (conversationId) =>
        set((s) => {
          const { [conversationId]: _removed, ...rest } = s.sessionMap  // eslint-disable-line @typescript-eslint/no-unused-vars
          return { sessionMap: rest }
        }),
      setSessionStatus: (conversationId, status) =>
        set((s) => ({
          sessionStatus: { ...s.sessionStatus, [conversationId]: status },
        })),
      getSessionStatus: (conversationId) =>
        get().sessionStatus[conversationId] ?? "unknown",
      addNotifiedJob: (conversationId, jobId) =>
        set((s) => ({
          notifiedJobs: {
            ...s.notifiedJobs,
            [conversationId]: [...(s.notifiedJobs[conversationId] ?? []), jobId],
          },
        })),
      getNotifiedJobs: (conversationId) =>
        get().notifiedJobs[conversationId] ?? [],
      setJobInFlight: (conversationId, inFlight) =>
        set((s) => ({
          jobInFlight: inFlight
            ? { ...s.jobInFlight, [conversationId]: true }
            : Object.fromEntries(Object.entries(s.jobInFlight).filter(([k]) => k !== conversationId)),
        })),
      setRunningJob: (conversationId, jobId) =>
        set((s) => {
          const others = Object.fromEntries(
            Object.entries(s.runningJob).filter(([k]) => k !== conversationId),
          )
          return { runningJob: jobId ? { ...others, [conversationId]: jobId } : others }
        }),
      getJobInFlight: (conversationId) =>
        get().jobInFlight[conversationId] ?? false,
      tryStartRequest: (conversationId) => {
        if (get().activeRequests[conversationId]) return false
        const previousError = get().requestErrors[conversationId]
        try {
          set((s) => {
            const { [conversationId]: _error, ...requestErrors } = s.requestErrors  // eslint-disable-line @typescript-eslint/no-unused-vars
            return { activeRequests: { ...s.activeRequests, [conversationId]: true }, requestErrors }
          })
        } catch (error) {
          // Persist updates memory before writing storage. Roll back this acquisition
          // even if saving the rollback also fails, and propagate the original error.
          try {
            set((s) => {
              const { [conversationId]: _active, ...activeRequests } = s.activeRequests  // eslint-disable-line @typescript-eslint/no-unused-vars
              const { [conversationId]: _error, ...requestErrors } = s.requestErrors  // eslint-disable-line @typescript-eslint/no-unused-vars
              if (previousError !== undefined) requestErrors[conversationId] = previousError
              return { activeRequests, requestErrors }
            })
          } catch { /* The in-memory rollback has already completed. */ }
          throw error
        }
        return true
      },
      finishRequest: (conversationId) =>
        set((s) => {
          const { [conversationId]: _removed, ...rest } = s.activeRequests  // eslint-disable-line @typescript-eslint/no-unused-vars
          return { activeRequests: rest }
        }),
      setRequestError: (conversationId, error) =>
        set((s) => {
          if (error !== null) return { requestErrors: { ...s.requestErrors, [conversationId]: error } }
          const { [conversationId]: _removed, ...requestErrors } = s.requestErrors  // eslint-disable-line @typescript-eslint/no-unused-vars
          return { requestErrors }
        }),
      setDraft: (conversationId, text) =>
        set((s) => ({
          drafts: text
            ? { ...s.drafts, [conversationId]: text }
            : Object.fromEntries(Object.entries(s.drafts).filter(([k]) => k !== conversationId)),
        })),
      getDraft: (conversationId) => get().drafts[conversationId] ?? "",
      addAttachStatus: (conversationId, status) =>
        set((s) => ({
          attachStatuses: {
            ...s.attachStatuses,
            [conversationId]: [...(s.attachStatuses[conversationId] ?? []), status],
          },
        })),
      removeAttachStatus: (conversationId, id) =>
        set((s) => {
          const next = (s.attachStatuses[conversationId] ?? []).filter((x) => x.id !== id)
          if (next.length === 0) {
            const { [conversationId]: _drop, ...rest } = s.attachStatuses  // eslint-disable-line @typescript-eslint/no-unused-vars
            return { attachStatuses: rest }
          }
          return { attachStatuses: { ...s.attachStatuses, [conversationId]: next } }
        }),
      enqueueReference: (conversationId, text) =>
        set((s) => ({
          pendingReferences: {
            ...s.pendingReferences,
            [conversationId]: [...(s.pendingReferences[conversationId] ?? []), text],
          },
        })),
      shiftReference: (conversationId) =>
        set((s) => {
          const next = (s.pendingReferences[conversationId] ?? []).slice(1)
          if (next.length === 0) {
            const { [conversationId]: _drop, ...rest } = s.pendingReferences  // eslint-disable-line @typescript-eslint/no-unused-vars
            return { pendingReferences: rest }
          }
          return { pendingReferences: { ...s.pendingReferences, [conversationId]: next } }
        }),
    }),
    {
      name: "amortized-chat",
      partialize: (state) => ({
        currentConversationId: state.currentConversationId,
        panelOpen: state.panelOpen,
        panelWidth: state.panelWidth,
        conversations: state.conversations,
        sessionMap: state.sessionMap,
        notifiedJobs: state.notifiedJobs,
        jobInFlight: state.jobInFlight,
        runningJob: state.runningJob,
        drafts: state.drafts,
      }),
    },
  ),
)

if (useChatStore.persist.hasHydrated()) {
  useChatStore.setState({ _hasHydrated: true })
} else {
  useChatStore.persist.onFinishHydration(() => {
    useChatStore.setState({ _hasHydrated: true })
  })
}
