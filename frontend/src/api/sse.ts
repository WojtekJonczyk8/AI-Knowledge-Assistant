// Server-Sent Events, read by hand. We cannot use the browser's EventSource because /api/ask is a
// POST with a JSON body, so we read the fetch response body and cut it into frames ourselves.
//
// A frame is a few "field: value" lines ended by a blank line:
//     event: token
//     data: {"text":"As "}
// Network chunks do not respect frame boundaries, so the parser buffers until a blank line.
import { StreamEvent } from "./schemas";

export interface Frame {
  event: string;
  data: string;
}

export class SseParser {
  private buffer = "";

  /** Feed a piece of text; returns the frames that became complete. */
  push(text: string): Frame[] {
    // A "\r\n" can be split between two chunks. A "\r" at the very end might be the first half
    // of one, so it is kept back (as "\r") until the next chunk shows what follows it.
    const all = this.buffer + text;
    const held = all.endsWith("\r");
    this.buffer = (held ? all.slice(0, -1) : all).replace(/\r\n?/g, "\n") + (held ? "\r" : "");
    const frames: Frame[] = [];
    let end: number;
    while ((end = this.buffer.indexOf("\n\n")) !== -1) {
      const frame = parseFrame(this.buffer.slice(0, end));
      this.buffer = this.buffer.slice(end + 2);
      if (frame) frames.push(frame);
    }
    return frames;
  }
}

function parseFrame(block: string): Frame | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line === "" || line.startsWith(":")) continue; // blank, or a comment (keep-alive)
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length === 0 ? null : { event, data: data.join("\n") };
}

export class StreamProtocolError extends Error {}

/** Turn a frame into a typed event. Throws if the frame breaks the contract. */
export function toEvent(frame: Frame): StreamEvent {
  let data: unknown;
  try {
    data = JSON.parse(frame.data);
  } catch {
    throw new StreamProtocolError(`Event "${frame.event}" carried invalid JSON`);
  }
  const parsed = StreamEvent.safeParse({ event: frame.event, data });
  if (!parsed.success) {
    throw new StreamProtocolError(`Event "${frame.event}" does not match the contract: ${parsed.error.message}`);
  }
  return parsed.data;
}

/**
 * Read a streaming response body and yield typed events. A stream that ends without `done` or
 * `error` (the connection dropped) is reported as an error event, so the UI always gets an ending.
 */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder(); // stream: true keeps a multi-byte character split across chunks intact
  const parser = new SseParser();
  let finished = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      const frames = parser.push(done ? decoder.decode() : decoder.decode(value, { stream: true }));
      for (const frame of frames) {
        const event = toEvent(frame);
        yield event;
        if (event.event === "done" || event.event === "error") {
          finished = true;
          return;
        }
      }
      if (done) break;
    }
  } finally {
    // Also runs when the consumer stops early: cancelling the reader aborts the request, which
    // is how the server learns that it can stop generating.
    await reader.cancel().catch(() => {});
  }
  if (!finished) {
    yield {
      event: "error",
      data: { code: "stream_interrupted", message: "The connection closed before the answer was complete." },
    };
  }
}
