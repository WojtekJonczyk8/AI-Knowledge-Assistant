"""Stage 7, step 7a-1: turn the model's streamed text into `token` and `citation` events.

The model writes citation labels inside its answer, like [gao-f35.pdf, p. 14]. It streams text in
arbitrary pieces, so a label can arrive split ("[gao-f35", ".pdf, p. 1", "4]"). The contract says
the client never parses text for labels, so the server does it, here:

  * Plain text is passed on immediately as `token` events.
  * From a "[" we HOLD BACK text until the matching "]" (at most MAX_HOLD characters).
  * If the bracket content is the label of a chunk that was in the prompt, we emit one `citation`
    event (ranks = every chunk with that label). Otherwise the bracket goes out as plain text, and
    if it looks like a citation label (but names no chunk we sent) it is remembered as invented.

No models, no network, no dependencies: it only reads and writes strings, so it is easy to test.

Usage:
    parser = CitationParser(labels)        # labels: {"gao-f35.pdf, p. 14": [1, 2], ...}
    for piece in llm_stream:
        for event in parser.feed(piece):   # each event is {"event": ..., "data": {...}}
            send(event)
    for event in parser.finish():          # flush text still held back when the stream ended
        send(event)
    parser.invented                        # labels cited that were not in the prompt
"""
from contract_rules import CITATION

MAX_HOLD = 120  # longest bracketed text we wait for; real labels are well under this


def token(text):
    return {"event": "token", "data": {"text": text}}


class CitationParser:
    def __init__(self, labels):
        self.labels = labels      # label -> list of ranks that carry it
        self.invented = []        # labels that look like citations but name no chunk in the prompt
        self._held = ""           # text from an unclosed "[" onwards, waiting for its "]"

    def feed(self, text):
        data, self._held = self._held + text, ""
        events = []
        while data:
            start = data.find("[")
            if start == -1:
                events.append(token(data))
                break
            if start > 0:
                events.append(token(data[:start]))
            data = data[start:]                       # data now begins with "["
            end = data.find("]")
            nested = data.find("[", 1)
            if nested != -1 and (end == -1 or nested < end):
                events.append(token(data[:nested]))   # a second "[" first: the first one is plain text
                data = data[nested:]
            elif end == -1:
                if len(data) > MAX_HOLD:              # never closes: stop waiting
                    events.append(token(data[0]))
                    data = data[1:]
                else:
                    self._held = data                 # wait for more text
                    break
            else:
                events.append(self._bracket(data[1:end], data[:end + 1]))
                data = data[end + 1:]
        return events

    def finish(self):
        """The stream ended: whatever is still held back is ordinary text."""
        held, self._held = self._held, ""
        return [token(held)] if held else []

    def _bracket(self, inner, raw):
        if inner in self.labels:
            return {"event": "citation", "data": {"label": inner, "ranks": list(self.labels[inner])}}
        if CITATION.fullmatch(raw) and inner not in self.invented:
            self.invented.append(inner)
        return token(raw)


def merge_tokens(events):
    """Join neighbouring token events (how a stream was cut up must not matter when comparing)."""
    merged = []
    for e in events:
        if e["event"] == "token" and merged and merged[-1]["event"] == "token":
            merged[-1] = token(merged[-1]["data"]["text"] + e["data"]["text"])
        else:
            merged.append(e)
    return merged
