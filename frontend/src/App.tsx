import { useState } from "react";
import { ApiStatus } from "./components/ApiStatus";
import { ChatScreen } from "./components/ChatScreen";
import { DocumentSidebar } from "./components/DocumentSidebar";
import { useDocuments } from "./hooks/useDocuments";
import { useTheme } from "./hooks/useTheme";

export default function App() {
  const { theme, toggle } = useTheme();
  const docs = useDocuments();
  const [drawer, setDrawer] = useState(false); // the sidebar is a drawer on narrow screens

  // While the list is still loading we do not block: the server answers 409 if there really is nothing.
  const blockedReason = docs.loading
    ? undefined
    : docs.readyCount === 0
      ? "Add a document to start asking questions"
      : docs.inScopeCount === 0
        ? "Tick at least one document to search in"
        : undefined;

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center justify-between border-b border-line px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setDrawer((o) => !o)}
            aria-expanded={drawer}
            className="rounded-xl border border-line bg-surface px-3 py-1.5 text-sm text-muted lg:hidden"
          >
            Documents ({docs.documents.length})
          </button>
          <span className="font-display text-lg font-semibold">Knowledge Assistant</span>
        </div>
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
      <div className="flex min-h-0 flex-1">
        <DocumentSidebar
          docs={docs}
          className={drawer ? "fixed bottom-0 left-0 top-[3.8rem] z-30 shadow-card" : "hidden lg:flex"}
        />
        <ChatScreen documentIds={docs.documentIds} blockedReason={blockedReason} />
      </div>
    </div>
  );
}
