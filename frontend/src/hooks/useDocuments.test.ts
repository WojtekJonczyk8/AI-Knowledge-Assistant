import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { doc, fakeApi, pdf } from "../test/fakeApi";
import { useDocuments } from "./useDocuments";

const FAST = 5; // poll every 5 ms in tests
const listCalls = (api: ReturnType<typeof fakeApi>) => api.calls.filter((c) => c.method === "GET").length;

describe("useDocuments", () => {
  it("loads the list", async () => {
    const api = fakeApi([doc({ id: "a", name: "a.pdf" })]);
    const { result } = renderHook(() => useDocuments(api.fn, FAST));
    expect(result.current.loading).toBe(true);
    await waitFor(() => expect(result.current.documents).toHaveLength(1));
    expect(result.current.loading).toBe(false);
  });

  it("shows a load error when the server cannot be reached", async () => {
    const dead = (() => Promise.reject(new TypeError("x"))) as unknown as typeof fetch;
    const { result } = renderHook(() => useDocuments(dead, FAST));
    await waitFor(() => expect(result.current.loadError).toBe("Could not reach the server."));
  });

  it("an upload appears at once, is polled until ready, and then polling stops", async () => {
    const api = fakeApi();
    const { result } = renderHook(() => useDocuments(api.fn, FAST));
    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(() => result.current.upload([pdf("new.pdf")]));
    expect(result.current.documents.map((d) => d.name)).toEqual(["new.pdf"]);

    await waitFor(() => expect(result.current.documents[0]!.status).toBe("ready"));
    const settled = listCalls(api);
    await new Promise((r) => setTimeout(r, FAST * 8));
    expect(listCalls(api)).toBe(settled); // nothing processing: no more requests
  });

  it("does not poll when nothing is processing", async () => {
    const api = fakeApi([doc({ id: "a", name: "a.pdf" })]);
    const { result } = renderHook(() => useDocuments(api.fn, FAST));
    await waitFor(() => expect(result.current.documents).toHaveLength(1));
    await new Promise((r) => setTimeout(r, FAST * 8));
    expect(listCalls(api)).toBe(1);
  });

  it("reports a rejected upload by file name and keeps the others", async () => {
    const api = fakeApi();
    const { result } = renderHook(() => useDocuments(api.fn, FAST));
    await act(() => result.current.upload([pdf("broken.pdf"), pdf("a.docx"), pdf("good.pdf")]));
    expect(result.current.problems.map((p) => p.text)).toEqual([
      "broken.pdf: Only PDF, TXT and MD files are supported.",
      "a.docx: Only PDF, TXT and MD files are supported.",
    ]);
    expect(result.current.documents.map((d) => d.name)).toEqual(["good.pdf"]);
    act(() => result.current.dismissProblem(result.current.problems[0]!.id));
    expect(result.current.problems).toHaveLength(1);
  });

  it("remove drops the document, and an already-deleted one is not an error", async () => {
    const api = fakeApi([doc({ id: "a", name: "a.pdf" }), doc({ id: "b", name: "b.pdf" })]);
    const { result } = renderHook(() => useDocuments(api.fn, FAST));
    await waitFor(() => expect(result.current.documents).toHaveLength(2));
    await act(() => result.current.remove("a"));
    expect(result.current.documents.map((d) => d.id)).toEqual(["b"]);
    await act(() => result.current.remove("a")); // the server now answers 404
    expect(result.current.problems).toHaveLength(0);
  });

  it("scope: null while everything is checked, an explicit list once one is unchecked", async () => {
    const api = fakeApi([
      doc({ id: "a", name: "a.pdf" }),
      doc({ id: "b", name: "b.pdf" }),
      doc({ id: "p", name: "p.pdf", status: "processing", progress: 0.5, stage: "embedding" }),
    ]);
    const { result } = renderHook(() => useDocuments(api.fn, 10_000));
    await waitFor(() => expect(result.current.documents).toHaveLength(3));
    expect(result.current.documentIds).toBeNull();
    expect(result.current.readyCount).toBe(2); // a document still processing is not searchable
    act(() => result.current.toggleScope("a"));
    expect(result.current.documentIds).toEqual(["b"]);
    expect(result.current.inScopeCount).toBe(1);
    act(() => result.current.toggleScope("a"));
    expect(result.current.documentIds).toBeNull();
  });

  it("removing an unchecked document clears it from the scope", async () => {
    const api = fakeApi([doc({ id: "a", name: "a.pdf" }), doc({ id: "b", name: "b.pdf" })]);
    const { result } = renderHook(() => useDocuments(api.fn, 10_000));
    await waitFor(() => expect(result.current.documents).toHaveLength(2));
    act(() => result.current.toggleScope("a"));
    await act(() => result.current.remove("a"));
    expect(result.current.documentIds).toBeNull();
  });

  it("a slow, old list response cannot wipe a document that was uploaded in the meantime", async () => {
    const api = fakeApi();
    let release!: () => void;
    let first = true;
    // The very first list request (on mount) is held back and answered with an empty list, which
    // is true for the moment it was asked and stale by the time it arrives.
    const slow = ((url: string, init?: RequestInit) => {
      if (first && url === "/api/documents" && !init?.method) {
        first = false;
        return new Promise<Response>((resolve) => {
          release = () => resolve(new Response(JSON.stringify({ documents: [] })));
        });
      }
      return api.fn(url, init);
    }) as unknown as typeof fetch;

    const { result } = renderHook(() => useDocuments(slow, 10_000));
    await act(() => result.current.upload([pdf("new.pdf")])); // its own refresh() answers with the new document
    expect(result.current.documents.map((d) => d.name)).toEqual(["new.pdf"]);
    await act(async () => release()); // now the stale empty list arrives
    expect(result.current.documents.map((d) => d.name)).toEqual(["new.pdf"]);
  });
});
