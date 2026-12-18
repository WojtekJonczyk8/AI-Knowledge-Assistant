// A tiny in-memory stand-in for the document endpoints. A document uploaded here stays "processing"
// for `polls` list requests, then becomes ready, so polling can be tested without timers.
import type { DocumentInfo } from "../api/schemas";

export function doc(over: Partial<DocumentInfo> & { id: string; name: string }): DocumentInfo {
  return {
    type: "pdf", size_bytes: 1000, pages: 3, chunks: 12, status: "ready", progress: 1, stage: null, error: null,
    added_at: "2026-12-18T09:30:00Z", ...over,
  };
}

export function fakeApi(initial: DocumentInfo[] = [], polls = 2) {
  let docs = [...initial];
  const waiting = new Map<string, number>(); // id -> list requests left until ready
  const calls: { method: string; url: string; body?: unknown }[] = [];
  const json = (data: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(data), { status }));
  const error = (code: string, message: string, status: number) => json({ error: { code, message } }, status);

  const fn = ((url: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET";
    calls.push({ method, url, body: init.body });

    if (url === "/api/documents" && method === "GET") {
      docs = docs.map((d) => {
        const left = waiting.get(d.id);
        if (left === undefined) return d;
        if (left <= 1) {
          waiting.delete(d.id);
          return { ...d, status: "ready", progress: 1, stage: null, pages: 3, chunks: 12 };
        }
        waiting.set(d.id, left - 1);
        return { ...d, progress: 0.5, stage: "embedding" };
      });
      return json({ documents: docs });
    }
    if (url === "/api/documents" && method === "POST") {
      const file = (init.body as FormData).get("file") as File;
      const existing = docs.find((d) => d.name === file.name);
      if (existing) return json(existing, 200); // same file again: the existing document
      if (file.name.startsWith("broken")) return error("unsupported_file_type", "Only PDF, TXT and MD files are supported.", 415);
      const created = doc({ id: `id-${docs.length + 1}`, name: file.name, status: "processing", progress: 0.1, stage: "extracting", pages: null, chunks: null });
      docs = [...docs, created];
      waiting.set(created.id, polls);
      return json(created, 202);
    }
    const del = /^\/api\/documents\/(.+)$/.exec(url);
    if (del && method === "DELETE") {
      const id = decodeURIComponent(del[1]!);
      if (!docs.some((d) => d.id === id)) return error("document_not_found", "No such document.", 404);
      docs = docs.filter((d) => d.id !== id);
      return Promise.resolve(new Response(null, { status: 204 }));
    }
    return error("not_found", "Not found.", 404);
  }) as unknown as typeof fetch;

  return { fn, calls, get docs() { return docs; } };
}

export const pdf = (name = "report.pdf", size = 1000) => new File([new Uint8Array(size)], name, { type: "application/pdf" });
