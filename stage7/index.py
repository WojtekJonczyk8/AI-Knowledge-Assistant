"""Stage 7, step 7a-2: the retrieval index. Qdrant stores the vectors, we keep the rest.

What lives where:
  * Qdrant: one vector per chunk plus a payload (document_id, file, page, text). Persistent, and
    "search only these documents" is a payload filter on document_id.
  * In memory: the BM25 index, built from the payloads and rebuilt when the collection changes.
  * Our code (stages 5 and 6): RRF fusion and the cross-encoder rerank. Nothing new is invented here,
    so the retrieval we measured in stage 6 is the retrieval that runs.

Three search modes (the contract's `mode`):
  vector         cosine similarity from Qdrant                       score = cosine
  hybrid         vector + BM25 fused with RRF                         score = RRF score
  hybrid_rerank  hybrid, then the cross-encoder on the top `pool`     score = cross-encoder logit

The embedder and the reranker are passed in (anything with SentenceTransformer's `encode` and
CrossEncoder's `predict`), so tests can use small fakes and the API loads the real models once.

Known limits: BM25 scores use the whole library (documents outside the search scope are masked out
afterwards, so IDF comes from all documents); the vector ranking asks Qdrant for every chunk in
scope, which is fine for thousands of chunks but would need a cut-off for much larger libraries.
"""
import sys
import threading
import uuid

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

sys.path.insert(0, "stage5")
from retrieval import ranking, rrf, tokenize  # noqa: E402

from contract_rules import page_display, relevance_from_logit, source_label  # noqa: E402

COLLECTION = "chunks"
MODES = ("vector", "hybrid", "hybrid_rerank")
BATCH = 256
_NAMESPACE = uuid.UUID("6f1c2a52-0d4e-4f0e-9a43-5d1d2f7a9c10")  # fixed, so point ids are reproducible


def connect(url=None):
    """A Qdrant client: a real server at `url` (for example "http://localhost:6333"), or, with no
    url, an in-process in-memory store (tests and experiments, nothing is saved)."""
    return QdrantClient(url=url) if url else QdrantClient(":memory:")


def load_models():
    """The real models (slow: a few seconds). Imported here so tests need not load them."""
    from sentence_transformers import CrossEncoder, SentenceTransformer
    return (SentenceTransformer("all-MiniLM-L6-v2"),
            CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2"))


def point_id(document_id, chunk_index):
    return str(uuid.uuid5(_NAMESPACE, f"{document_id}:{chunk_index}"))


class _Corpus:
    """Every chunk's payload in a fixed order, plus the BM25 index over their texts."""

    def __init__(self, payloads):
        self.payloads = sorted(payloads, key=lambda p: (p["document_id"], p["chunk_index"]))
        self.position = {(p["document_id"], p["chunk_index"]): i for i, p in enumerate(self.payloads)}
        self.bm25 = BM25Okapi([tokenize(p["text"]) for p in self.payloads])


class Index:
    def __init__(self, client, embedder, reranker=None, collection=COLLECTION):
        self.client, self.embedder, self.reranker, self.collection = client, embedder, reranker, collection
        self._corpus = None
        self._corpus_count = -1
        # Uploads are processed in background threads while questions are searched in others. This
        # lock covers every read or write of the collection and of the BM25 cache, as a precaution:
        # we have not verified that the Qdrant client is safe for concurrent use. (A stress test
        # passes with and without the lock, so it is NOT proven to be needed.) It is not held during
        # the slow model calls (embedding the chunks, the cross-encoder), so those never block each other.
        self._lock = threading.RLock()

    # ---- writing -------------------------------------------------------------------------

    def add_document(self, document_id, chunks, on_stage=None):
        """Embed and store a document's chunks (dicts with file, page_index, page_label,
        chunk_index, text, as stage 3 makes them). Adding the same document again replaces it.
        `on_stage` is called with "embedding" and then "storing" so a caller can show progress."""
        say = on_stage or (lambda stage: None)
        self.delete_document(document_id)
        if not chunks:
            return 0
        say("embedding")
        vectors = self.embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)  # slow: no lock
        say("storing")
        points = [models.PointStruct(
            id=point_id(document_id, c["chunk_index"]),
            vector=np.asarray(v, dtype=float).tolist(),
            payload={"document_id": document_id, "file": c["file"], "page_index": c["page_index"],
                     "page_label": c["page_label"], "chunk_index": c["chunk_index"], "text": c["text"]})
            for c, v in zip(chunks, vectors)]
        with self._lock:
            self._ensure_collection(vectors.shape[1])
            for i in range(0, len(points), BATCH):
                self.client.upsert(self.collection, points=points[i:i + BATCH])
            self._corpus = None
        return len(points)

    def delete_document(self, document_id):
        with self._lock:
            if self.client.collection_exists(self.collection):
                self.client.delete(self.collection, points_selector=models.FilterSelector(
                    filter=self._filter([document_id])))
            self._corpus = None

    def _ensure_collection(self, size):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=size, distance=models.Distance.COSINE))  # same measure as stage 4

    # ---- reading -------------------------------------------------------------------------

    def document_ids(self):
        corpus = self._load_corpus()
        return sorted({p["document_id"] for p in corpus.payloads}) if corpus else []

    def search(self, *args, **kwargs):
        """The top_k chunks for a question, best first, as contract Chunk dicts.
        Arguments: question, mode="hybrid_rerank", top_k=5, pool=30, document_ids=None."""
        stages = self.search_stages(*args, **kwargs)
        while True:
            try:
                next(stages)
            except StopIteration as finished:
                return finished.value

    def search_stages(self, question, mode="hybrid_rerank", top_k=5, pool=30, document_ids=None):
        """Same search as `search`, as a generator: it yields "reranking" just BEFORE the slow
        cross-encoder step runs (so a caller can tell the user), and returns the chunks."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if mode == "hybrid_rerank" and self.reranker is None:
            raise ValueError("mode hybrid_rerank needs a reranker")
        q_vec = np.asarray(self.embedder.encode(question, normalize_embeddings=True), dtype=float)
        with self._lock:
            phase = self._first_phase(q_vec, question, mode, top_k, pool, document_ids)
        if phase is None:
            return []
        corpus, order, scores, candidates = phase
        if candidates is not None:  # hybrid_rerank: the slow step, outside the lock
            yield "reranking"
            logits = np.asarray(self.reranker.predict(
                [(question, corpus.payloads[i]["text"]) for i in candidates]), dtype=float)
            best = np.argsort(-logits)[:top_k]
            order = [candidates[j] for j in best]
            scores = [logits[j] for j in best]
        return self._chunks(corpus, order, scores, rerank=(mode == "hybrid_rerank"))

    def _first_phase(self, q_vec, question, mode, top_k, pool, document_ids):
        """Everything that reads the collection (call with the lock held). Returns None when there
        is nothing to search, else (corpus, order, scores, candidates). `candidates` is set only for
        hybrid_rerank: the pool still to be reranked (order and scores are then placeholders)."""
        corpus = self._load_corpus()
        if corpus is None:
            return None
        scope = set(document_ids) if document_ids is not None else None
        mask = np.array([scope is None or p["document_id"] in scope for p in corpus.payloads])
        if not mask.any():
            return None

        # Vector ranking from Qdrant over every chunk in scope (cosine, best first).
        hits = self.client.query_points(
            self.collection, query=q_vec.tolist(),
            query_filter=None if scope is None else self._filter(scope),
            limit=int(mask.sum()), with_payload=["document_id", "chunk_index"]).points
        vec_order = [corpus.position[(h.payload["document_id"], h.payload["chunk_index"])] for h in hits]
        if mode == "vector":
            order = vec_order[:top_k]
            return corpus, order, [h.score for h in hits[:top_k]], None

        bm25_scores = np.where(mask, corpus.bm25.get_scores(tokenize(question)), 0.0)
        fused = rrf([vec_order, ranking(bm25_scores, only_positive=True)], len(corpus.payloads))
        by_fusion = [i for i in ranking(fused) if fused[i] > 0]
        if mode == "hybrid":
            order = by_fusion[:top_k]
            return corpus, order, [fused[i] for i in order], None
        return corpus, [], [], by_fusion[:max(pool, top_k)]

    # ---- helpers -------------------------------------------------------------------------

    @staticmethod
    def _filter(document_ids):
        return models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchAny(any=list(document_ids)))])

    def _load_corpus(self):
        """All payloads and the BM25 index, rebuilt only when the collection changed."""
        with self._lock:
            if not self.client.collection_exists(self.collection):
                return None
            count = self.client.count(self.collection, exact=True).count
            if count == 0:
                return None
            if self._corpus is None or count != self._corpus_count:
                payloads, offset = [], None
                while True:
                    points, offset = self.client.scroll(self.collection, limit=500, offset=offset,
                                                        with_payload=True, with_vectors=False)
                    payloads += [p.payload for p in points]
                    if offset is None:
                        break
                self._corpus, self._corpus_count = _Corpus(payloads), count
            return self._corpus

    @staticmethod
    def _chunks(corpus, order, scores, rerank):
        scores = [float(s) for s in scores]
        if rerank:
            relevance = [relevance_from_logit(s) for s in scores]
        else:  # min-max over the returned chunks; only for drawing a bar
            lo, hi = min(scores), max(scores)
            relevance = [(s - lo) / (hi - lo) if hi > lo else 1.0 for s in scores]
        chunks = []
        for rank, (i, s, r) in enumerate(zip(order, scores, relevance), start=1):
            p = corpus.payloads[i]
            chunks.append({
                "rank": rank,
                "chunk_id": f"{p['document_id']}:{p['chunk_index']}",
                "document_id": p["document_id"],
                "file": p["file"],
                "page_index": p["page_index"],
                "page_label": p["page_label"],
                "page_display": page_display(p["page_index"], p["page_label"]),
                "label": source_label(p["file"], p["page_index"], p["page_label"]),
                "text": p["text"],
                "score": round(s, 4),
                "relevance": round(r, 3),
            })
        return chunks
