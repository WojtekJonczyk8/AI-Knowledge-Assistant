import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { bodyOf, encodeSse, fixtures } from "../test/fixtures";
import { answerText } from "./chatReducer";
import { useChat } from "./useChat";

const sse = (name: string) => encodeSse(fixtures[name]!.events);
const respond = (body: BodyInit, status = 200) => Promise.resolve(new Response(body, { status }));

/** A fake fetch that records its calls. */
function fakeFetch(handler: (init: RequestInit) => Promise<Response>) {
  const calls: RequestInit[] = [];
  const fn = ((_url: string, init: RequestInit) => (calls.push(init), handler(init))) as unknown as typeof fetch;
  return { fn, calls };
}

/** A response that sends the first events, then hangs until the request is aborted. */
function hanging(init: RequestInit, firstEvents: string) {
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      c.enqueue(new TextEncoder().encode(firstEvents));
      init.signal?.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
    },
  });
  return new Response(body);
}

describe("useChat", () => {
  it("sends the question and ends with a done turn", async () => {
    const f = fakeFetch(() => respond(bodyOf(sse("answer"), 50)));
    const { result } = renderHook(() => useChat(f.fn));
    await act(() => result.current.ask("  How many parts?  ", { mode: "vector", top_k: 3 }));

    expect(JSON.parse(f.calls[0]!.body as string)).toEqual({ question: "How many parts?", mode: "vector", top_k: 3 });
    expect(f.calls[0]!.method).toBe("POST");
    const turn = result.current.turns[0]!;
    expect(turn.phase).toBe("done");
    expect(answerText(turn)).toBe(turn.done!.answer);
    expect(result.current.busy).toBe(false);
  });

  it("ignores an empty question", async () => {
    const f = fakeFetch(() => respond(""));
    const { result } = renderHook(() => useChat(f.fn));
    await act(() => result.current.ask("   "));
    expect(f.calls).toHaveLength(0);
    expect(result.current.turns).toHaveLength(0);
  });

  it("turns an HTTP error body into an error turn", async () => {
    const body = JSON.stringify({ error: { code: "no_documents", message: "Upload a document first." } });
    const f = fakeFetch(() => respond(body, 409));
    const { result } = renderHook(() => useChat(f.fn));
    await act(() => result.current.ask("Q?"));
    expect(result.current.turns[0]).toMatchObject({ phase: "error", error: { code: "no_documents" } });
  });

  it("copes with a non-JSON error from a proxy", async () => {
    const f = fakeFetch(() => respond("<html>Bad gateway</html>", 502));
    const { result } = renderHook(() => useChat(f.fn));
    await act(() => result.current.ask("Q?"));
    expect(result.current.turns[0]).toMatchObject({ phase: "error", error: { code: "http_error" } });
  });

  it("reports a network failure", async () => {
    const f = fakeFetch(() => Promise.reject(new TypeError("Failed to fetch")));
    const { result } = renderHook(() => useChat(f.fn));
    await act(() => result.current.ask("Q?"));
    expect(result.current.turns[0]).toMatchObject({ phase: "error", error: { code: "network_error" } });
  });

  it("reports a stream that breaks midway, keeping the partial answer", async () => {
    const cut = sse("answer").slice(0, sse("answer").indexOf("event: done"));
    const f = fakeFetch(() => respond(bodyOf(cut, 100)));
    const { result } = renderHook(() => useChat(f.fn));
    await act(() => result.current.ask("Q?"));
    const turn = result.current.turns[0]!;
    expect(turn).toMatchObject({ phase: "error", error: { code: "stream_interrupted" } });
    expect(answerText(turn).length).toBeGreaterThan(0);
  });

  it("stop cancels the turn and aborts the request", async () => {
    const f = fakeFetch((init) => {
      const all = fixtures["answer"]!.events;
      const events = all.slice(0, all.findIndex((e) => e.event === "token") + 1); // up to the first token
      return Promise.resolve(hanging(init, encodeSse(events)));
    });
    const { result } = renderHook(() => useChat(f.fn));
    let pending: Promise<void>;
    act(() => {
      pending = result.current.ask("Q?");
    });
    await waitFor(() => expect(result.current.turns[0]?.parts.length).toBeGreaterThan(0));
    expect(result.current.busy).toBe(true);

    await act(async () => {
      result.current.stop();
      await pending;
    });
    expect(result.current.turns[0]!.phase).toBe("cancelled"); // not "error": a stop is not a failure
    expect(f.calls[0]!.signal!.aborted).toBe(true);
    expect(result.current.busy).toBe(false);
  });

  it("does not start a second question while one is running, but can after it ends", async () => {
    const f = fakeFetch((init) =>
      f.calls.length === 1
        ? Promise.resolve(hanging(init, encodeSse(fixtures["answer"]!.events.slice(0, 2))))
        : respond(bodyOf(sse("answer"), 100)),
    );
    const { result } = renderHook(() => useChat(f.fn));
    let first: Promise<void>;
    act(() => {
      first = result.current.ask("one");
    });
    await act(() => result.current.ask("two")); // dropped: "one" is still running
    expect(f.calls).toHaveLength(1);
    expect(result.current.turns).toHaveLength(1);

    await act(async () => {
      result.current.stop();
      await first;
    });
    await act(() => result.current.ask("three"));
    expect(f.calls).toHaveLength(2);
    expect(result.current.turns.map((t) => [t.question, t.phase])).toEqual([
      ["one", "cancelled"],
      ["three", "done"],
    ]);
  });

  it("aborts the request when the component unmounts", async () => {
    const f = fakeFetch((init) => Promise.resolve(hanging(init, encodeSse(fixtures["answer"]!.events.slice(0, 2)))));
    const { result, unmount } = renderHook(() => useChat(f.fn));
    act(() => void result.current.ask("Q?"));
    await waitFor(() => expect(f.calls).toHaveLength(1));
    unmount();
    expect(f.calls[0]!.signal!.aborted).toBe(true);
  });
});
