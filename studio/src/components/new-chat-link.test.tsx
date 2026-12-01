import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, it, expect } from "vitest"
import { MemoryRouter, Route, Routes, useLocation } from "react-router"
import { NewChatLink } from "./new-chat-link"
import { useChatStore } from "@/stores/chat-store"

function LocationProbe() {
  const location = useLocation()
  return <div data-testid="location">{location.pathname + location.search}</div>
}

describe("NewChatLink", () => {
  it("carries the new-chat intent in its URL instead of changing the store on click", async () => {
    useChatStore.setState({ conversations: [], currentConversationId: null })
    const user = userEvent.setup()
    render(
      <MemoryRouter initialEntries={["/"]}>
        <NewChatLink>Chat with Morty</NewChatLink>
        <Routes>
          <Route path="*" element={<LocationProbe />} />
        </Routes>
      </MemoryRouter>,
    )

    const link = screen.getByRole("link", { name: "Chat with Morty" })
    expect(link).toHaveAttribute("href", "/chat?new=1")

    await user.click(link)
    expect(screen.getByTestId("location")).toHaveTextContent("/chat?new=1")
    expect(useChatStore.getState().conversations).toHaveLength(0)
  })
})
