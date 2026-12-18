// The recorded streams in stage7/fixtures/, shared by the frontend tests and the backend tests.
export interface Fixture {
  name: string;
  events: { event: string; data: unknown }[];
  documents?: unknown[];
}

const files = import.meta.glob<Fixture>("../../../stage7/fixtures/*.json", { eager: true, import: "default" });
export const fixtures: Record<string, Fixture> = Object.fromEntries(Object.values(files).map((f) => [f.name, f]));
export const STREAMS = ["answer", "abstain", "hedged_non_answer", "weak_match_ui", "error_midstream"];

/** The wire form of a stream: what the server sends for these events. */
export const encodeSse = (events: Fixture["events"]) =>
  events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");

/** A body that delivers `text` in pieces of `size` bytes, like a network would. */
export function bodyOf(text: string, size: number) {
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
