// POST /api/ask as a stream of typed events. Whatever goes wrong (HTTP error, no network, a broken
// stream) comes out as an `error` event, so the caller has ONE way to learn how a request ended.
import { ApiErrorBody, type AskRequest, type StreamEvent } from "./schemas";
import { readEvents, StreamProtocolError } from "./sse";

const error = (code: string, message: string): StreamEvent => ({ event: "error", data: { code, message } });

export async function* askStream(
  request: AskRequest,
  signal: AbortSignal,
  fetchFn: typeof fetch = fetch,
): AsyncGenerator<StreamEvent> {
  let response: Response;
  try {
    response = await fetchFn("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(request),
      signal,
    });
  } catch (err) {
    if (signal.aborted) return; // the user pressed stop: not an error
    yield error("network_error", "Could not reach the server.");
    return;
  }

  if (!response.ok || !response.body) {
    // Before the stream starts, errors are normal JSON bodies. A proxy may send something else (HTML).
    const parsed = ApiErrorBody.safeParse(await response.json().catch(() => null));
    yield parsed.success
      ? { event: "error", data: parsed.data.error }
      : error("http_error", `The server answered with HTTP ${response.status}.`);
    return;
  }

  try {
    yield* readEvents(response.body);
  } catch (err) {
    if (signal.aborted) return;
    yield err instanceof StreamProtocolError
      ? error("protocol_error", "The server sent something the app does not understand.")
      : error("stream_interrupted", "The connection broke while the answer was being written.");
  }
}
