// Replays the recorded streams in stage7/fixtures/ (the same files the backend tests use) through
// the SSE parser and the zod schemas. If the backend or the contract changes shape, this fails.
import { describe, expect, it } from "vitest";
import { DocumentList, Health, ApiErrorBody, StreamEvent } from "./schemas";
import { readEvents, SseParser, StreamProtocolError, toEvent } from "./sse";

interface Fixture {
  name: string;
  events: { event: string; data: unknown }[];
  documents?: unknown[];
}
const files = import.meta.glob<Fixture>("../../../stage7/fixtures/*.json", { eager: true, import: "default" });
const fixtures = Object.fromEntries(Object.values(files).map((f) => [f.name, f]));
const STREAMS = ["answer", "abstain", "hedged_non_answer", "weak_match_ui", "error_midstream"];

const encode = (events: Fixture["events"]) =>
  events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");

/** A body that delivers `text` in pieces of `size` bytes, like a network would. */
function bodyOf(text: string, size: number) {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at + size));
      at += size;
    },
  });
}

async function collect(body: ReadableStream<Uint8Array>) {
  const out: StreamEvent[] = [];
  for await (const e of readEvents(body)) out.push(e);
  return out;
}

describe("fixtures", () => {
  it("finds all the fixtures", () => {
    expect(Object.keys(fixtures).sort()).toEqual([...STREAMS, "documents"].sort());
  });

  // Sizes 1 and 7 cut frames, JSON and multi-byte characters (the curly quotes) in the middle.
  for (const name of STREAMS) {
    for (const size of [1, 7, 64, 100_000]) {
      it(`${name}: parsed identically at ${size}-byte pieces`, async () => {
        const fx = fixtures[name]!;
        // toEqual means the schemas lose nothing: a field in the fixture but not in the schema fails here.
        expect(await collect(bodyOf(encode(fx.events), size))).toEqual(fx.events);
      });
    }
  }

  it("documents.json matches the schema", () => {
    const parsed = DocumentList.parse({ documents: fixtures["documents"]!.documents });
    expect(parsed.documents.map((d) => d.status)).toEqual(["ready", "processing", "failed"]);
    expect(parsed).toEqual({ documents: fixtures["documents"]!.documents });
  });
});

describe("SseParser", () => {
  it("handles CRLF, a split CRLF, comments and multi-line data", () => {
    const p = new SseParser();
    expect(p.push("event: a\r")).toEqual([]);
    expect(p.push("\ndata: x\r\n\r\n")).toEqual([{ event: "a", data: "x" }]);
    expect(p.push(": keep-alive\n\n")).toEqual([]);
    expect(p.push("data: 1\ndata: 2\n\n")).toEqual([{ event: "message", data: "1\n2" }]);
  });
});

describe("toEvent", () => {
  it("rejects invalid JSON, unknown events and wrong shapes", () => {
    expect(() => toEvent({ event: "token", data: "{nope" })).toThrow(StreamProtocolError);
    expect(() => toEvent({ event: "mystery", data: "{}" })).toThrow(StreamProtocolError);
    expect(() => toEvent({ event: "token", data: '{"text": 5}' })).toThrow(StreamProtocolError);
  });
});

describe("readEvents", () => {
  const status = { event: "status", data: { stage: "searching" } };

  it("reports a stream cut off before done as an error event", async () => {
    const events = await collect(bodyOf(encode([status]), 100));
    expect(events.at(-1)).toMatchObject({ event: "error", data: { code: "stream_interrupted" } });
  });

  it("does not turn a half-received frame into a parse error", async () => {
    const half = encode([status]) + 'event: token\ndata: {"te';
    const events = await collect(bodyOf(half, 100));
    expect(events.map((e) => e.event)).toEqual(["status", "error"]);
  });

  it("stops at the first error event and ignores what follows", async () => {
    const err = fixtures["error_midstream"]!.events.at(-1)!;
    const events = await collect(bodyOf(encode([err, status]), 100));
    expect(events.map((e) => e.event)).toEqual(["error"]);
  });

  it("cancels the body when the consumer stops early", async () => {
    let cancelled = false;
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(new TextEncoder().encode(encode([status, status])));
      },
      cancel() {
        cancelled = true;
      },
    });
    for await (const _ of readEvents(body)) break;
    expect(cancelled).toBe(true);
  });
});

describe("other schemas", () => {
  it("accepts the health and error shapes the backend sends", () => {
    expect(Health.parse({ status: "ok", ready: false, qdrant: "ok" }).ready).toBe(false);
    expect(ApiErrorBody.parse({ error: { code: "invalid_request", message: "x", details: [{ field: "question", message: "too short" }] } }).error.code).toBe("invalid_request");
    expect(() => Health.parse({ status: "ok", ready: "yes", qdrant: "ok" })).toThrow();
  });
});
