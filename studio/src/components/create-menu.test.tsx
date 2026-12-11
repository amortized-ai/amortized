import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, it, expect, beforeEach } from "vitest"
import { MemoryRouter, Route, Routes, useLocation } from "react-router"
import { CreateMenu } from "./create-menu"
import { useChatStore } from "@/stores/chat-store"

function LocationProbe() {
  const location = useLocation()
  return <div data-testid="location">{location.pathname + location.search}</div>
}

function renderMenu() {
  return render(
    <MemoryRouter initialEntries={["/"]}>
      <CreateMenu />
      <Routes>
        <Route path="*" element={<LocationProbe />} />
      </Routes>
    </MemoryRouter>,
  )
}

describe("CreateMenu", () => {
  beforeEach(() => {
    useChatStore.setState({ conversations: [], currentConversationId: null })
  })

  it("New Chat links to the new-chat URL (the chat page creates the conversation)", async () => {
    const user = userEvent.setup()
    renderMenu()
    await user.click(screen.getByRole("button", { name: /create/i }))
    const item = await screen.findByRole("menuitem", { name: /new chat/i })
    expect(item).toHaveAttribute("href", "/chat?new=1")

    await user.click(item)
    expect(screen.getByTestId("location")).toHaveTextContent("/chat?new=1")
    expect(useChatStore.getState().conversations).toHaveLength(0)
  })

  it("Create Recipe links to the recipes page", async () => {
    const user = userEvent.setup()
    renderMenu()
    await user.click(screen.getByRole("button", { name: /create/i }))
    const item = await screen.findByRole("menuitem", { name: /create recipe/i })
    expect(item).toHaveAttribute("href", "/recipes")

    await user.click(item)
    expect(screen.getByTestId("location")).toHaveTextContent("/recipes")
  })
})
