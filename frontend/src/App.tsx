import { ApiStatus } from "./components/ApiStatus";
import { useTheme } from "./hooks/useTheme";

// A placeholder page that proves the toolchain and the design system work: fonts, tokens, dark mode,
// the API connection. The real chat UI replaces it in the next steps.
const SWATCHES = [
  ["accent", "bg-accent"],
  ["accent-soft", "bg-accent-soft"],
  ["surface", "bg-surface"],
  ["surface-2", "bg-surface-2"],
  ["warn", "bg-warn-bg"],
  ["ok", "bg-ok"],
] as const;

export default function App() {
  const { theme, toggle } = useTheme();

  return (
    <main className="mx-auto flex min-h-full max-w-3xl flex-col gap-10 px-6 py-10">
      <header className="flex items-center justify-between">
        <span className="font-display text-lg font-semibold">Knowledge Assistant</span>
        <button
          type="button"
          onClick={toggle}
          className="rounded-xl border border-line bg-surface px-3 py-1.5 text-sm text-muted transition hover:border-accent hover:text-ink"
        >
          {theme === "dark" ? "Light mode" : "Dark mode"}
        </button>
      </header>

      <section className="text-center">
        <h1 className="font-display text-5xl font-semibold leading-tight tracking-tight">
          Ask your documents.{" "}
          <span className="bg-gradient-to-r from-[#7c7cf2] to-[#b07cf2] bg-clip-text text-transparent">See the proof.</span>
        </h1>
        <p className="mx-auto mt-4 max-w-md text-muted">
          Answers come only from your files, and every claim points to the passage it came from.
        </p>
      </section>

      <section className="grid gap-4 rounded-card border border-line bg-surface p-5 shadow-card">
        <p className="font-display text-lg">
          Approximately 17,000 parts, worth about $1.3 billion, had not been entered{" "}
          <span className="rounded-full bg-accent-soft px-2 py-0.5 font-mono text-xs font-semibold text-accent-strong">p. 11</span>
        </p>
        <div className="flex gap-3 rounded-card border border-warn-line bg-warn-bg p-3 text-sm text-warn-ink">
          <span aria-hidden>△</span>
          <span>This is how a notice looks. It stays neutral and amber, never alarming red.</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {SWATCHES.map(([name, cls]) => (
            <span key={name} className="flex items-center gap-2 text-xs text-muted">
              <span className={`size-5 rounded-md border border-line ${cls}`} />
              {name}
            </span>
          ))}
        </div>
      </section>

      <footer className="mt-auto">
        <ApiStatus />
      </footer>
    </main>
  );
}
