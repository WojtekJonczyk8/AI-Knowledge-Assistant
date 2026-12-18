"""Tests for stage7/answer.py. No network, no model downloads, no cost.

The main test replays the recorded fixtures: it gives the generator the fixture's retrieved
chunks (through a stub index) and a fake model that "writes" the fixture's answer, and requires the
SAME events as the recording. The other tests check the plumbing around it: the prompt, the
contract's event order (with the same checker that validates the fixtures), cancelling, failures
and the Claude adapter (against a fake client).

Run from the project root:  .venv/bin/python stage7/test_answer.py
"""
import copy
import json
import logging
from pathlib import Path

from answer import SYSTEM_PROMPT, AnthropicLLM, ReplayLLM, answer_stream, build_user_message
from check_fixtures import check_stream
from citations import merge_tokens
from index import Index, connect
from test_index import A, B, FakeEmbedder, FakeReranker

logging.disable(logging.CRITICAL)  # the failure tests log an exception on purpose


class StubIndex:
    """Returns fixed chunks, announcing the given stages first (like Index.search_stages)."""

    def __init__(self, chunks, stages=("reranking",)):
        self.chunks, self.stages = chunks, stages

    def search_stages(self, *args, **kwargs):
        yield from self.stages
        return self.chunks


def fixtures_with_answers():
    for path in sorted(Path("stage7/fixtures").glob("*.json")):
        fx = json.loads(path.read_text(encoding="utf-8"))
        if fx.get("name") in ("answer", "abstain", "hedged_non_answer"):
            yield fx


def stripped(events):
    """Events without the timings (the fixtures hold made-up ones), tokens merged."""
    out = copy.deepcopy(merge_tokens(events))
    for e in out:
        e["data"].pop("timings_ms", None)
    return out


def test_replays_the_recorded_streams():
    count = 0
    for fx in fixtures_with_answers():
        recorded = fx["events"]
        chunks = next(e for e in recorded if e["event"] == "sources")["data"]["chunks"]
        done = recorded[-1]["data"]
        for size in (1, 3, 8, 1000):
            llm = ReplayLLM(done["answer"], piece_size=size, stop_reason=done["stop_reason"],
                            input_tokens=done["usage"]["input_tokens"], output_tokens=done["usage"]["output_tokens"])
            llm.model = done["model"]
            got = list(answer_stream(StubIndex(chunks), llm, fx["request"]["question"]))
            assert stripped(got) == stripped(recorded), f"{fx['name']}: events differ with pieces of {size}"
            count += 1
    assert count >= 12
    print(f"ok  {count} replays (3 fixtures x 4 piece sizes) give exactly the recorded events")


def test_stream_obeys_the_contract():
    index = Index(connect(), FakeEmbedder(), FakeReranker())
    index.add_document("doc_a", A)
    index.add_document("doc_b", B)
    answer = "Contractors hold spare parts overseas [a.pdf, p. 3]. Also see [a.pdf, p. 1]."
    for mode, expected_statuses in (("hybrid_rerank", ["searching", "reranking", "generating"]),
                                    ("hybrid", ["searching", "generating"]),
                                    ("vector", ["searching", "generating"])):
        events = list(answer_stream(index, ReplayLLM(answer, piece_size=5), "spare parts overseas", mode=mode, top_k=3))
        problems = check_stream({"events": events})
        assert problems == [], f"{mode}: {problems}"
        assert [e["data"]["stage"] for e in events if e["event"] == "status"] == expected_statuses, mode
        assert events[-1]["data"]["cited_ranks"], mode
    print("ok  a real Index + fake model gives a stream the contract checker accepts, in every mode")


def test_prompt_has_every_chunk_and_the_question():
    chunks = [{"rank": 1, "label": "a.pdf, p. 1", "text": "First passage.", "score": 2.0},
              {"rank": 2, "label": "b.pdf, pdf page 2", "text": "Second passage."}]
    message = build_user_message(chunks, "What is it?")
    assert message == ("Context:\n[a.pdf, p. 1]\nFirst passage.\n\n[b.pdf, pdf page 2]\nSecond passage."
                       "\n\nQuestion: What is it?")
    llm = ReplayLLM("ok")
    list(answer_stream(StubIndex(chunks), llm, "What is it?"))
    assert llm.last_call == (SYSTEM_PROMPT, message)
    print("ok  the model receives the stage 3 system prompt and the chunks in rank order, then the question")


def test_cancelling_closes_the_model_stream():
    chunks = [{"rank": 1, "label": "a.pdf, p. 1", "text": "x", "score": 2.0}]
    llm = ReplayLLM("a long answer that is still being written", piece_size=3)
    stream = answer_stream(StubIndex(chunks), llm, "q")
    for event in stream:
        if event["event"] == "token":
            break
    stream.close()  # what happens when the browser closes the connection
    assert llm.stopped_early
    print("ok  closing the answer stream stops the model stream (no tokens paid for after a cancel)")


def test_provider_failure_becomes_an_error_event():
    chunks = [{"rank": 1, "label": "a.pdf, p. 1", "text": "x", "score": 2.0}]
    events = list(answer_stream(StubIndex(chunks), ReplayLLM("some words here", piece_size=2, fail_after=2), "q"))
    names = [e["event"] for e in events]
    assert names[-1] == "error" and "done" not in names and "sources" in names
    assert events[-1]["data"]["code"] == "upstream_error"
    assert "simulated" not in events[-1]["data"]["message"], "internal details must not reach the client"
    print("ok  a failure while generating ends with an error event, and no details leak")


def test_no_documents():
    events = list(answer_stream(StubIndex([], stages=()), ReplayLLM("never used"), "q"))
    assert [e["event"] for e in events] == ["status", "error"] and events[-1]["data"]["code"] == "no_documents"
    empty = Index(connect(), FakeEmbedder(), FakeReranker())
    assert list(answer_stream(empty, ReplayLLM("never used"), "q"))[-1]["data"]["code"] == "no_documents"
    print("ok  nothing to search gives a no_documents error, and the model is never called")


def test_done_fields():
    chunks = [{"rank": 1, "label": "a.pdf, p. 1", "text": "x", "score": 2.0}]
    ticks = iter([0.0, 2.0, 2.0, 5.0])
    done = list(answer_stream(StubIndex(chunks), ReplayLLM("I don't know. [a.pdf, p. 1] [z.pdf, p. 9]", stop_reason="max_tokens",
                                                           input_tokens=7, output_tokens=3),
                              "q", clock=lambda: next(ticks)))[-1]["data"]
    assert done["abstained"] is True and done["weak_match"] is False and done["highlights"] is None
    assert done["stop_reason"] == "max_tokens" and done["usage"] == {"input_tokens": 7, "output_tokens": 3}
    assert done["cited_ranks"] == [1] and done["invented_labels"] == ["z.pdf, p. 9"]
    assert done["timings_ms"] == {"retrieval": 2000, "generation": 3000}
    assert done["config"] == {"mode": "hybrid_rerank", "top_k": 5, "pool": 30}
    print("ok  done: abstained rule, weak_match, null highlights, stop_reason, usage, timings, invented labels")


def test_weak_match_rule():
    from contract_rules import WEAK_MATCH_BELOW, is_weak_match
    chunk = lambda score: [{"rank": 1, "score": score}, {"rank": 2, "score": 99.0}]  # only the FIRST one counts
    assert is_weak_match("hybrid_rerank", chunk(WEAK_MATCH_BELOW - 0.01)) is True
    assert is_weak_match("hybrid_rerank", chunk(WEAK_MATCH_BELOW)) is False  # exactly at the threshold: not weak
    assert is_weak_match("hybrid_rerank", chunk(9.0)) is False
    # Other modes score on another scale (RRF, cosine), so the threshold means nothing there: unknown.
    assert is_weak_match("hybrid", chunk(-99.0)) is None and is_weak_match("vector", chunk(-99.0)) is None
    assert is_weak_match("hybrid_rerank", []) is None
    print("ok  weak_match: true below the threshold, false at or above it, null for other modes or no chunks")


def test_done_weak_match_follows_the_top_score_and_mode():
    def done_for(score, mode="hybrid_rerank"):
        chunks = [{"rank": 1, "label": "a.pdf, p. 1", "text": "x", "score": score}]
        return list(answer_stream(StubIndex(chunks), ReplayLLM("An answer. [a.pdf, p. 1]"), "q", mode=mode))[-1]["data"]
    assert done_for(-8.0)["weak_match"] is True
    assert done_for(4.0)["weak_match"] is False
    assert done_for(-8.0, mode="hybrid")["weak_match"] is None
    print("ok  the done event carries weak_match from the top score, and null outside hybrid_rerank")


def test_anthropic_adapter_with_a_fake_client():
    class FakeStream:
        text_stream = iter(["Hello ", "world"])
        entered = exited = False

        def __enter__(self):
            FakeStream.entered = True
            return self

        def __exit__(self, *exc):
            FakeStream.exited = True

        def get_final_message(self):
            usage = type("U", (), {"input_tokens": 11, "output_tokens": 5})
            return type("M", (), {"stop_reason": "end_turn", "usage": usage})

    class FakeMessages:
        def stream(self, **kwargs):
            FakeMessages.kwargs = kwargs
            return FakeStream()

    client = type("C", (), {"messages": FakeMessages()})
    items = list(AnthropicLLM(client=client)("SYS", "USER"))
    assert items == ["Hello ", "world", {"stop_reason": "end_turn", "input_tokens": 11, "output_tokens": 5}]
    assert FakeMessages.kwargs["system"] == "SYS" and FakeMessages.kwargs["messages"] == [{"role": "user", "content": "USER"}]
    assert FakeMessages.kwargs["model"] == "claude-sonnet-5-5" and FakeStream.entered and FakeStream.exited
    print("ok  the Claude adapter: model, system and messages passed, text then usage yielded, stream closed")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
