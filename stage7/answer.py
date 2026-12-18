"""Stage 7, step 7a-3: the answer stream. One question in, the contract's events out, in order.

    status(searching) -> [status(reranking)] -> sources -> status(generating)
        -> token | citation ... -> done            (or an `error` event, which ends the stream)

`answer_stream` is a plain generator of {"event": ..., "data": {...}} dicts. It knows nothing about
HTTP: step 7b only has to write each dict as a server-sent event. It is built from the parts we
already have:

    index.search_stages     retrieval (stage 5/6 logic on Qdrant)        stage7/index.py
    SYSTEM_PROMPT, context  the stage 3/6 prompt: answer only from the context, cite [label]
    llm(system, user)       any callable that yields text pieces (see below)
    CitationParser          raw text -> token and citation events         stage7/citations.py

The model is a parameter. `AnthropicLLM` calls Claude; `ReplayLLM` replays a fixed answer, for
tests and for running the app without an API key.

An `llm` is a callable `llm(system, user)` returning an iterator. It yields text pieces (str) and,
as its LAST item, one dict {"stop_reason", "input_tokens", "output_tokens"}.

Cancelling: if the caller stops iterating (the browser closed the connection), the generator is
closed at its next yield, which closes the `llm` iterator, which closes the open Anthropic stream.
"""
import logging
import time

from citations import CitationParser
from contract_rules import is_abstained, is_weak_match

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-5-5"   # the model the stage 6 numbers were measured with
MAX_TOKENS = 4000

# Identical to stage 3 and stage 6 (stage6/generate.py), so stage 6's results still describe it.
SYSTEM_PROMPT = (
    "Answer only using the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Every context block starts with a source label in square brackets, like "
    "[file.pdf, p. 7]. After each statement, cite the block(s) you used by copying "
    "its label exactly as written, for example [file.pdf, p. 7]."
)


def build_user_message(chunks, question):
    """The prompt body: one block per chunk, headed by its label, then the question."""
    blocks = [f"[{c['label']}]\n{c['text']}" for c in chunks]
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _event(name, **data):
    return {"event": name, "data": data}


def answer_stream(index, llm, question, mode="hybrid_rerank", top_k=5, pool=30, document_ids=None,
                  clock=time.monotonic):
    """Yield the contract's events for one question. Never raises for a model failure: that
    becomes an `error` event."""
    started = clock()
    yield _event("status", stage="searching")
    stages = index.search_stages(question, mode=mode, top_k=top_k, pool=pool, document_ids=document_ids)
    while True:
        try:
            yield _event("status", stage=next(stages))
        except StopIteration as finished:
            chunks = finished.value
            break
    retrieval_ms = round((clock() - started) * 1000)

    if not chunks:
        yield _event("error", code="no_documents", message="There are no searchable documents to answer from.")
        return
    yield _event("sources", chunks=chunks, timings_ms={"retrieval": retrieval_ms})
    yield _event("status", stage="generating")

    labels = {}
    for c in chunks:
        labels.setdefault(c["label"], []).append(c["rank"])
    parser = CitationParser(labels)
    pieces, cited, end = [], set(), {}
    generation_started = clock()
    pending = llm(SYSTEM_PROMPT, build_user_message(chunks, question))
    try:
        for item in pending:
            if isinstance(item, dict):
                end = item
                continue
            pieces.append(item)
            for event in parser.feed(item):
                if event["event"] == "citation":
                    cited.update(event["data"]["ranks"])
                yield event
        for event in parser.finish():
            yield event
    except Exception:  # the provider failed: tell the client, keep the details in the server log
        log.exception("answer stream failed")
        yield _event("error", code="upstream_error",
                     message="The language model service failed while the answer was being written.")
        return
    finally:
        close = getattr(pending, "close", None)
        if close:
            close()

    answer = "".join(pieces)
    yield _event(
        "done",
        answer=answer,
        cited_ranks=sorted(cited),
        invented_labels=parser.invented,
        abstained=is_abstained(answer),
        weak_match=is_weak_match(mode, chunks),  # step 7e: top cross-encoder score below a threshold
        highlights=None,    # always null in v0.1
        stop_reason=end.get("stop_reason"),
        model=getattr(llm, "model", MODEL),
        config={"mode": mode, "top_k": top_k, "pool": pool},
        timings_ms={"retrieval": retrieval_ms, "generation": round((clock() - generation_started) * 1000)},
        usage={"input_tokens": end.get("input_tokens"), "output_tokens": end.get("output_tokens")},
    )


class AnthropicLLM:
    """Claude, streamed. Same model and prompt as stage 6; the key comes from the environment
    (.env is loaded by whoever creates the client)."""

    def __init__(self, client=None, model=MODEL, max_tokens=MAX_TOKENS):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client, self.model, self.max_tokens = client, model, max_tokens

    def __call__(self, system, user):
        with self.client.messages.stream(model=self.model, max_tokens=self.max_tokens, system=system,
                                         messages=[{"role": "user", "content": user}]) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
        yield {"stop_reason": final.stop_reason, "input_tokens": final.usage.input_tokens,
               "output_tokens": final.usage.output_tokens}


class ReplayLLM:
    """A model that "writes" a fixed answer in pieces of `piece_size` characters. For tests and for
    running the app without an API key. `stopped_early` tells a test whether the stream was closed
    or broken before it finished (the caller cancelled, or the simulated failure fired)."""

    model = "replay"

    def __init__(self, answer, piece_size=4, stop_reason="end_turn", input_tokens=0, output_tokens=0,
                 fail_after=None):
        self.answer, self.piece_size, self.stop_reason = answer, piece_size, stop_reason
        self.input_tokens, self.output_tokens, self.fail_after = input_tokens, output_tokens, fail_after
        self.stopped_early = False
        self.last_call = None

    def __call__(self, system, user):
        self.last_call = (system, user)
        # Keep our own reference, so the stream is only stopped if the caller closes it explicitly
        # (not as a side effect of Python freeing an unreferenced generator).
        self.running = self._write()
        return self.running

    def _write(self):
        finished = False
        try:
            for n, i in enumerate(range(0, len(self.answer), self.piece_size)):
                if self.fail_after is not None and n >= self.fail_after:
                    raise RuntimeError("simulated provider failure")
                yield self.answer[i:i + self.piece_size]
            finished = True
            yield {"stop_reason": self.stop_reason, "input_tokens": self.input_tokens,
                   "output_tokens": self.output_tokens}
        finally:
            self.stopped_early = not finished
