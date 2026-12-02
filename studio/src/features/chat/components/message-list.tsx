import { useCallback, useEffect, useLayoutEffect, useRef } from "react"
import { useChatStore } from "@/stores/chat-store"
import type { ChatMessage } from "../types"
import { MessageBubble } from "./message-bubble"
import { ChatWelcome } from "./chat-welcome"

const AT_BOTTOM_THRESHOLD_PX = 40

// Every chat surface keys its content on the conversation id, so switching chats remounts this
// list. Remember where each conversation was left so coming back doesn't jump to the bottom.
const scrollMemory = new Map<string, { scrollTop: number; atBottom: boolean }>()

interface MessageListProps {
  messages: ChatMessage[]
  thinkingStep?: string | null
  isStreaming?: boolean
  onOptionSelect?: (value: string, messageId?: string) => void
  onConfirmAction?: (messageId: string) => void
  onRejectAction?: () => void
  onRetryBlockedNotice?: (messageId: string) => void
  onJobComplete?: (jobId: string, jobType: string, status: string, mode?: string) => void
}

export function MessageList({
  messages,
  thinkingStep,
  isStreaming,
  onOptionSelect,
  onConfirmAction,
  onRejectAction,
  onRetryBlockedNotice,
  onJobComplete,
}: MessageListProps) {
  // `messages` is already derived from the store by useChat (single source of truth), so
  // no separate store-read fallback is needed here.
  const conversationId = useChatStore((s) => s.currentConversationId)
  const containerRef = useRef<HTMLDivElement>(null)
  const endRef = useRef<HTMLDivElement>(null)
  const stickToBottomRef = useRef(true)
  const lastScrollTopRef = useRef(0)
  const prevLengthRef = useRef(messages.length)
  const mountedRef = useRef(false)

  const lastContent = messages[messages.length - 1]?.content ?? ""

  useLayoutEffect(() => {
    const el = containerRef.current
    if (!el) return
    const saved = conversationId ? scrollMemory.get(conversationId) : undefined
    if (saved) {
      el.scrollTop = saved.scrollTop
      stickToBottomRef.current = saved.atBottom
    } else {
      el.scrollTop = el.scrollHeight
      stickToBottomRef.current = true
    }
    lastScrollTopRef.current = el.scrollTop
    // Restore only once per mount; the parent remounts this list on conversation change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleScroll = useCallback(() => {
    const el = containerRef.current
    if (!el) return
    const { scrollTop, scrollHeight, clientHeight } = el
    // Only an upward scroll unsticks: content growth fires no scroll event, and our own smooth
    // auto-scroll only moves down, so its intermediate positions must not count as "left the bottom".
    if (scrollHeight - scrollTop - clientHeight < AT_BOTTOM_THRESHOLD_PX) {
      stickToBottomRef.current = true
    } else if (scrollTop < lastScrollTopRef.current) {
      stickToBottomRef.current = false
    }
    lastScrollTopRef.current = scrollTop
    if (conversationId) {
      scrollMemory.set(conversationId, { scrollTop, atBottom: stickToBottomRef.current })
    }
  }, [conversationId])

  useEffect(() => {
    const appended = messages.slice(prevLengthRef.current)
    prevLengthRef.current = messages.length
    if (!mountedRef.current) {
      mountedRef.current = true
      return
    }
    // A send appends the user message and an assistant placeholder in one render.
    if (appended.some((m) => m.role === "user")) stickToBottomRef.current = true
    if (!stickToBottomRef.current) return
    const t = setTimeout(() => {
      // The user may have scrolled up during the delay.
      if (!stickToBottomRef.current) return
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" })
    }, 300)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [messages.length, lastContent, thinkingStep])

  return (
    <div
      ref={containerRef}
      onScroll={handleScroll}
      className="flex-1 min-h-0 overflow-y-auto"
      data-testid="message-list-scroll"
    >
      {messages.length === 0 && !isStreaming ? (
        <ChatWelcome onPromptClick={onOptionSelect || (() => {})} />
      ) : (
        <div className="space-y-4 p-4">
          {messages.map((message, i) => (
            <MessageBubble
              key={message.id}
              message={message}
              isLatest={i === messages.length - 1}
              thinkingStep={i === messages.length - 1 ? thinkingStep : undefined}
              onOptionSelect={onOptionSelect}
              onConfirmAction={onConfirmAction}
              onRejectAction={onRejectAction}
              onRetryBlockedNotice={onRetryBlockedNotice}
              onJobComplete={onJobComplete}
            />
          ))}
          <div ref={endRef} />
        </div>
      )}
    </div>
  )
}
