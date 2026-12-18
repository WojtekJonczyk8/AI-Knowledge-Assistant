"""Tests for stage7/index.py, with tiny fake models (no downloads) and Qdrant's in-memory mode.

The fakes copy only the two methods the index uses: SentenceTransformer.encode and
CrossEncoder.predict. They are crude word-overlap models: good enough to check the plumbing
(filters, modes, ordering, cache), not the quality of retrieval. Quality is checked separately in
stage7/verify_index.py against the stage 6 numbers.

Run from the project root:  .venv/bin/python stage7/test_index.py
"""
import math
import zlib

import numpy as np

from contract_rules import CHUNK_KEYS
from index import Index, connect

DIM = 64


class FakeEmbedder:
    """Bag of words hashed into 64 dimensions, normalized."""

    def encode(self, texts, normalize_embeddings=True):
        single = isinstance(texts, str)
        out = np.zeros((1 if single else len(texts), DIM))
        for row, text in enumerate([texts] if single else texts):
            for word in text.lower().split():
                out[row, zlib.crc32(word.encode()) % DIM] += 1.0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out[0] if single else out


class FakeReranker:
    """Score = number of shared words, minus 1 (so it can be negative like a real logit)."""

    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) - 1.0 for q, t in pairs]


def chunks(file, texts, labels=None):
    return [{"file": file, "page_index": i, "page_label": (labels or [None] * len(texts))[i],
             "chunk_index": i, "text": t} for i, t in enumerate(texts)]


A = chunks("a.pdf", ["engines and tires are tracked in the system", "the budget grew last year",
                     "contractors hold spare parts overseas"], labels=["1", "2", "3"])
B = chunks("b.md", ["zebra crossing rules in the city", "parts of a bicycle wheel"])


def make_index(with_reranker=True):
    idx = Index(connect(), FakeEmbedder(), FakeReranker() if with_reranker else None)
    idx.add_document("doc_a", A)
    idx.add_document("doc_b", B)
    return idx


def test_result_has_the_contract_shape():
    for mode in ("vector", "hybrid", "hybrid_rerank"):
        got = make_index().search("spare parts", mode=mode, top_k=3)
        assert [c["rank"] for c in got] == list(range(1, len(got) + 1)), mode
        assert all(set(c) == CHUNK_KEYS for c in got), mode
        assert all(0 <= c["relevance"] <= 1 for c in got), mode
    print("ok  all three modes return chunks with exactly the contract fields")


def test_labels_and_pages():
    got = make_index().search("zebra", mode="vector", top_k=5, document_ids=["doc_b"])
    top = got[0]
    assert top["label"] == "b.md, pdf page 1" and top["page_display"] == "pdf page 1" and top["chunk_id"] == "doc_b:0"
    a = make_index().search("budget", mode="vector", top_k=1, document_ids=["doc_a"])[0]
    assert a["label"] == "a.pdf, p. 2" and a["page_label"] == "2"
    print("ok  label and page_display: printed label when there is one, else pdf page N")


def test_document_filter():
    idx = make_index()
    only_b = idx.search("parts", mode="hybrid", top_k=10, document_ids=["doc_b"])
    assert only_b and all(c["document_id"] == "doc_b" for c in only_b)
    everything = idx.search("parts", mode="hybrid", top_k=10)
    assert {c["document_id"] for c in everything} == {"doc_a", "doc_b"}
    assert idx.search("parts", document_ids=["nope"]) == []
    print("ok  document_ids restricts the search; null searches everything; an unknown id finds nothing")


def test_modes_order_by_their_own_score():
    idx = make_index()
    for mode in ("vector", "hybrid", "hybrid_rerank"):
        scores = [c["score"] for c in idx.search("spare parts overseas", mode=mode, top_k=5)]
        assert scores == sorted(scores, reverse=True), mode
    top = idx.search("spare parts overseas", mode="hybrid_rerank", top_k=1)[0]
    assert top["text"] == "contractors hold spare parts overseas"
    assert top["relevance"] == round(1 / (1 + math.exp(-top["score"])), 3)
    print("ok  each mode is sorted by its own score; rerank relevance is sigmoid(logit)")


def test_top_k_and_pool():
    idx = make_index()
    assert len(idx.search("parts", mode="vector", top_k=2)) == 2
    assert len(idx.search("parts", mode="vector", top_k=50)) == 5   # only 5 chunks exist
    assert len(idx.search("parts", mode="hybrid_rerank", top_k=3, pool=1)) == 3  # pool is never below top_k
    print("ok  top_k is honoured, capped by what exists; pool never drops below top_k")


def test_delete_and_replace():
    idx = make_index()
    idx.delete_document("doc_b")
    assert idx.document_ids() == ["doc_a"]
    assert all(c["document_id"] == "doc_a" for c in idx.search("zebra", mode="vector", top_k=10))
    assert idx.add_document("doc_a", A) == 3          # adding again replaces, it does not duplicate
    assert len(idx.search("the", mode="vector", top_k=50)) == 3
    print("ok  delete removes a document; adding the same document again replaces it")


def test_bm25_rebuilds_after_a_change():
    idx = make_index()
    idx.search("quokka", mode="hybrid", top_k=3)       # builds the BM25 index
    idx.add_document("doc_c", chunks("c.txt", ["a quokka lives on an island"]))
    top = idx.search("quokka", mode="hybrid", top_k=1)[0]
    assert top["document_id"] == "doc_c"
    print("ok  a document added after a search is found at once (the BM25 cache is rebuilt)")


def test_empty_index_and_missing_reranker():
    empty = Index(connect(), FakeEmbedder(), FakeReranker())
    assert empty.search("anything") == [] and empty.document_ids() == []
    try:
        make_index(with_reranker=False).search("x", mode="hybrid_rerank")
        raise AssertionError("expected a ValueError")
    except ValueError:
        pass
    try:
        make_index().search("x", mode="magic")
        raise AssertionError("expected a ValueError")
    except ValueError:
        pass
    print("ok  an empty index returns nothing; a missing reranker or an unknown mode raises")


def test_add_document_reports_its_stages():
    idx = Index(connect(), FakeEmbedder(), FakeReranker())
    stages = []
    assert idx.add_document("doc_a", A, on_stage=stages.append) == 3
    assert stages == ["embedding", "storing"]
    print("ok  add_document reports embedding, then storing")


def test_search_stages_announces_reranking_only_for_rerank():
    idx = make_index()
    for mode, expected in (("hybrid_rerank", ["reranking"]), ("hybrid", []), ("vector", [])):
        stages = idx.search_stages("parts", mode=mode, top_k=2)
        seen = []
        try:
            while True:
                seen.append(next(stages))
        except StopIteration as finished:
            assert len(finished.value) == 2
        assert seen == expected, mode
    print("ok  the reranking stage is announced only in hybrid_rerank mode")


def test_threads_can_write_and_search_together():
    """A smoke test: it catches crashes under concurrent use. It does NOT prove the lock is needed
    (it also passes when the lock is removed, checked by hand), so do not read it as a race test."""
    import threading
    idx = make_index()
    errors = []

    def writer(n):
        try:
            for i in range(15):
                idx.add_document(f"w{n}", chunks(f"w{n}.md", [f"writer {n} round {i} zebra parts"]))
                idx.delete_document(f"w{n}") if i % 3 == 0 else None
        except Exception as error:  # noqa: BLE001 - the test reports whatever goes wrong
            errors.append(error)

    def reader():
        try:
            for _ in range(30):
                idx.search("zebra parts", mode="hybrid_rerank", top_k=3)
                idx.document_ids()
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(3)] + [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [], errors[:1]
    print("ok  smoke test: 3 writers and 3 readers at once raise no errors")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
