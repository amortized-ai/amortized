import { Link } from "react-router"
import { Plus, MessageSquare, BookOpen } from "lucide-react"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuItem,
} from "@/components/ui/dropdown-menu"
import { NEW_CHAT_PATH } from "@/components/new-chat-link"

const CREATE_OPTIONS = [
  { label: "New Chat", icon: MessageSquare, to: NEW_CHAT_PATH },
  { label: "Create Recipe", icon: BookOpen, to: "/recipes" },
] as const

export function CreateMenu() {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button size="sm">
          <Plus className="h-4 w-4" />
          Create
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        {CREATE_OPTIONS.map((option) => (
          <DropdownMenuItem key={option.to} asChild>
            <Link to={option.to}>
              <option.icon className="h-4 w-4" />
              {option.label}
            </Link>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
