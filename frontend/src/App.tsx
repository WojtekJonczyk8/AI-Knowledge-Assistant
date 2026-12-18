import { ApiStatus } from "./components/ApiStatus";
import { ChatScreen } from "./components/ChatScreen";
import { useTheme } from "./hooks/useTheme";

export default function App() {
  const { theme, toggle } = useTheme();

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center justify-between border-b border-line px-4 py-3 sm:px-6">
        <span className="font-display text-lg font-semibold">Knowledge Assistant</span>
        <div className="flex items-center gap-4">
          <ApiStatus />
          <button
            type="button"
            onClick={toggle}
            className="rounded-xl border border-line bg-surface px-3 py-1.5 text-sm text-muted transition hover:border-accent hover:text-ink"
          >
            {theme === "dark" ? "Light mode" : "Dark mode"}
          </button>
        </div>
      </header>
      <ChatScreen />
    </div>
  );
}
