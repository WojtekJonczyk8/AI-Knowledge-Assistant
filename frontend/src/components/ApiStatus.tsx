import { useEffect, useState } from "react";

type Status = "checking" | "ready" | "loading" | "offline";

const TEXT: Record<Status, string> = {
  checking: "Checking the API…",
  ready: "API ready",
  loading: "API is loading its models…",
  offline: "API not reachable",
};

const DOT: Record<Status, string> = {
  checking: "bg-muted",
  ready: "bg-ok",
  loading: "bg-warn-ink animate-pulse",
  offline: "bg-muted",
};

/** Calls GET /api/health every few seconds. It proves the dev proxy works and tells the user at once
 *  when the backend is down or still loading, instead of failing later on the first question. */
export function ApiStatus({ intervalMs = 4000 }: { intervalMs?: number }) {
  const [status, setStatus] = useState<Status>("checking");

  useEffect(() => {
    let cancelled = false;
    async function check() {
      try {
        const response = await fetch("/api/health");
        const body: unknown = await response.json();
        const ready = typeof body === "object" && body !== null && "ready" in body && body.ready === true;
        if (!cancelled) setStatus(ready ? "ready" : "loading");
      } catch {
        if (!cancelled) setStatus("offline");
      }
    }
    void check();
    const timer = setInterval(() => void check(), intervalMs);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [intervalMs]);

  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-muted">
      <span aria-hidden className={`size-2 rounded-full ${DOT[status]}`} />
      {TEXT[status]}
    </span>
  );
}
