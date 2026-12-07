import { Link, type LinkProps } from "react-router"

// The chat page starts a fresh conversation when it sees `?new`, then strips it. Carrying the
// intent in the URL (not a click handler) makes it work the same for Cmd/Ctrl-click,
// middle-click, and "Open Link in New Tab": whichever tab opens the link does the work.
export const NEW_CHAT_PARAM = "new"
export const NEW_CHAT_PATH = `/chat?${NEW_CHAT_PARAM}=1`

// For "start something new" CTAs. Plain navigation to the chat (resume the last conversation)
// should keep using <Link to="/chat">.
export function NewChatLink(props: Omit<LinkProps, "to">) {
  return <Link {...props} to={NEW_CHAT_PATH} />
}
