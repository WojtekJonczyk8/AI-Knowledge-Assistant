// The document list: loading, polling while something is processing, upload, delete, and which
// documents a question searches. The server is the source of truth; this hook only mirrors it.
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "../api/errors";
import { deleteDocument, listDocuments, uploadDocument } from "../api/documents";
import type { DocumentInfo } from "../api/schemas";

export interface Problem {
  id: number;
  text: string;
}

const messageOf = (e: unknown) => (e instanceof ApiError ? e.message : "Something went wrong.");

export function useDocuments(fetchFn: typeof fetch = fetch, pollMs = 1000) {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [problems, setProblems] = useState<Problem[]>([]);
  const [excluded, setExcluded] = useState<ReadonlySet<string>>(new Set()); // unchecked in "search in"
  const started = useRef(0); // numbers the list requests...
  const applied = useRef(0); // ...so an old answer can never overwrite a newer one
  const alive = useRef(true);
  const problemId = useRef(0);

  const addProblem = useCallback((text: string) => setProblems((p) => [...p, { id: ++problemId.current, text }]), []);

  const refresh = useCallback(async () => {
    const mine = ++started.current;
    try {
      const list = await listDocuments(fetchFn);
      if (alive.current && mine > applied.current) {
        applied.current = mine;
        setDocuments(list);
        setLoadError(null);
      }
    } catch (e) {
      if (alive.current) setLoadError(messageOf(e));
    } finally {
      if (alive.current) setLoading(false);
    }
  }, [fetchFn]);

  /** After we change something ourselves, any list request still in flight is out of date. */
  const invalidateInFlight = () => (applied.current = started.current);

  useEffect(() => {
    alive.current = true;
    void refresh();
    return () => {
      alive.current = false;
    };
  }, [refresh]);

  const processing = documents.some((d) => d.status === "processing");
  useEffect(() => {
    if (!processing) return; // nothing to wait for: no polling
    const timer = setInterval(() => void refresh(), pollMs);
    return () => clearInterval(timer);
  }, [processing, pollMs, refresh]);

  const upload = useCallback(
    async (files: File[]) => {
      for (const file of files) {
        try {
          const doc = await uploadDocument(file, fetchFn);
          invalidateInFlight();
          setDocuments((list) => (list.some((d) => d.id === doc.id) ? list.map((d) => (d.id === doc.id ? doc : d)) : [...list, doc]));
        } catch (e) {
          addProblem(`${file.name}: ${messageOf(e)}`);
        }
      }
      await refresh();
    },
    [fetchFn, refresh, addProblem],
  );

  const remove = useCallback(
    async (id: string) => {
      try {
        await deleteDocument(id, fetchFn);
      } catch (e) {
        if (!(e instanceof ApiError && e.code === "document_not_found")) return addProblem(messageOf(e)); // already gone is fine
      }
      invalidateInFlight();
      setDocuments((list) => list.filter((d) => d.id !== id));
      setExcluded((s) => new Set([...s].filter((x) => x !== id)));
    },
    [fetchFn, addProblem],
  );

  const toggleScope = useCallback(
    (id: string) =>
      setExcluded((s) => {
        const next = new Set(s);
        if (!next.delete(id)) next.add(id);
        return next;
      }),
    [],
  );

  const ready = documents.filter((d) => d.status === "ready");
  const inScope = ready.filter((d) => !excluded.has(d.id));
  // null means "every ready document", which is what the server does by default.
  const documentIds = inScope.length === ready.length ? null : inScope.map((d) => d.id);

  return {
    documents,
    loading,
    loadError,
    problems,
    dismissProblem: (id: number) => setProblems((p) => p.filter((x) => x.id !== id)),
    upload,
    remove,
    excluded,
    toggleScope,
    documentIds,
    readyCount: ready.length,
    inScopeCount: inScope.length,
  };
}
