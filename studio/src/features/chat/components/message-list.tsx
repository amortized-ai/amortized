import { useEffect, useEffectEvent, useLayoutEffect, useRef } from "react"
import { useChatStore } from "@/stores/chat-store"
import type { ChatMessage } from "../types"
import { MessageBubble } from "./message-bubble"
import { ChatWelcome } from "./chat-welcome"

const AT_BOTTOM_THRESHOLD_PX = 40
// Browser scroll offsets can be fractional even though scrollHeight and clientHeight are rounded.
const SCROLL_TARGET_TOLERANCE_PX = 1

interface TranscriptTail {
  messageCount: number
  lastMessageId: string | undefined
  lastContent: string
  lastToolResultCount: number
}

// Every chat surface keys its content on the conversation id, so switching chats remounts this
// list. Remember where each conversation was left and whether it was following new replies.
const scrollMemory = new Map<
  string,
  { scrollTop: number; atBottom: boolean; followPending: boolean; transcript: TranscriptTail }
>()

function sameTranscriptTail(a: TranscriptTail, b: TranscriptTail) {
  return (
    a.messageCount === b.messageCount &&
    a.lastMessageId === b.lastMessageId &&
    a.lastContent === b.lastContent &&
    a.lastToolResultCount === b.lastToolResultCount
  )
}

function bottomScrollTop({ scrollHeight, clientHeight }: HTMLDivElement) {
  return Math.max(0, scrollHeight - clientHeight)
}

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
  const stickToBottomRef = useRef(true)
  const lastScrollTopRef = useRef(0)

  const lastMessage = messages.at(-1)
  const messageCount = messages.length
  const lastMessageId = lastMessage?.id
  const lastContent = lastMessage?.content ?? ""
  const lastToolResultCount = lastMessage?.toolResults.length ?? 0
  const transcript = { messageCount, lastMessageId, lastContent, lastToolResultCount }
  const previousContentRef = useRef({ transcript, thinkingStep })

  function rememberScroll(scrollTop: number, followPending = false) {
    lastScrollTopRef.current = scrollTop
    if (conversationId) {
      scrollMemory.set(conversationId, {
        scrollTop,
        atBottom: stickToBottomRef.current,
        followPending,
        transcript,
      })
    }
  }

  const restoreScroll = useEffectEvent(() => {
    const el = containerRef.current
    if (!el) return
    const saved = conversationId ? scrollMemory.get(conversationId) : undefined
    stickToBottomRef.current = saved?.atBottom ?? true
    const followOnReturn =
      saved?.atBottom &&
      (saved.followPending || !sameTranscriptTail(saved.transcript, transcript))
    if (!saved || followOnReturn) {
      el.scrollTop = bottomScrollTop(el)
      // This can leave the element in place and fire no scroll event.
      rememberScroll(el.scrollTop)
    } else {
      el.scrollTop = saved.scrollTop
      // A shorter scroll range can clamp the displayed offset. Keep the saved position
      // available for the next visit.
      lastScrollTopRef.current = el.scrollTop
      saved.transcript = transcript
    }
  })

  useLayoutEffect(() => {
    restoreScroll()
  }, [conversationId])

  function handleScroll() {
    const el = containerRef.current
    if (!el) return
    const { scrollTop } = el
    // The browser may dispatch a scroll event after restoring a clamped offset.
    if (scrollTop === lastScrollTopRef.current) return
    const distanceFromBottom = bottomScrollTop(el) - scrollTop
    const scrollingUp = scrollTop < lastScrollTopRef.current
    // Only an upward scroll unsticks: content growth fires no scroll event, and our own smooth
    // auto-scroll only moves down, so its intermediate positions must not count as "left the bottom".
    if (distanceFromBottom < AT_BOTTOM_THRESHOLD_PX) {
      stickToBottomRef.current = true
    } else if (scrollingUp) {
      stickToBottomRef.current = false
    }
    const saved = conversationId ? scrollMemory.get(conversationId) : undefined
    const followPending =
      saved?.followPending &&
      !scrollingUp &&
      distanceFromBottom > SCROLL_TARGET_TOLERANCE_PX
    rememberScroll(scrollTop, followPending)
  }

  const followContentUpdates = useEffectEvent(() => {
    const previous = previousContentRef.current
    const transcriptChanged = !sameTranscriptTail(previous.transcript, transcript)
    if (!transcriptChanged && previous.thinkingStep === thinkingStep) return
    previousContentRef.current = { transcript, thinkingStep }

    // A send appends the user message and an assistant placeholder in one render.
    const appended = messages.slice(previous.transcript.messageCount)
    if (appended.some((m) => m.role === "user")) stickToBottomRef.current = true
    // Remember the transcript seen in this view and the follow intent even if the
    // user leaves before the queued scroll runs.
    const saved = conversationId ? scrollMemory.get(conversationId) : undefined
    if (saved) {
      saved.transcript = transcript
      saved.atBottom = stickToBottomRef.current
      if (transcriptChanged) {
        const el = containerRef.current
        saved.followPending =
          saved.atBottom &&
          el !== null &&
          bottomScrollTop(el) - el.scrollTop > SCROLL_TARGET_TOLERANCE_PX
      }
    }
    if (!stickToBottomRef.current) return
    const t = setTimeout(() => {
      // The user may have scrolled up during the delay.
      const el = containerRef.current
      if (el && stickToBottomRef.current) {
        el.scrollTo({ top: bottomScrollTop(el), behavior: "smooth" })
      }
    }, 300)
    return () => clearTimeout(t)
  })

  useEffect(() => {
    return followContentUpdates()
  }, [messageCount, lastMessageId, lastContent, lastToolResultCount, thinkingStep])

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
        <div className="space-y-4 p-4 pb-8">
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
        </div>
      )}
    </div>
  )
}
