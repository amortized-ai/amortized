import { toast } from "sonner"
import { getLogger } from "@/lib/logger"
import { useChatStore, type StartNewConversationOptions } from "@/stores/chat-store"

const logger = getLogger("start-new-conversation")

// Store writes throw when persisting fails (e.g. localStorage is full). Thrown from an effect
// that would replace the whole Chat route with the error screen, so new-chat entry points use
// this: the store has already restored the previous chat, and the user gets a toast instead.
export function tryStartNewConversation(options?: StartNewConversationOptions): string | null {
  try {
    return useChatStore.getState().startNewConversation(options)
  } catch (err) {
    const quotaExceeded = err instanceof DOMException && err.name === "QuotaExceededError"
    logger.error("startNewConversation failed", { quotaExceeded, err })
    toast.error(
      quotaExceeded
        ? "Couldn't start a new chat — browser storage is full. Delete old conversations to free up space."
        : "Couldn't start a new chat.",
    )
    return null
  }
}
