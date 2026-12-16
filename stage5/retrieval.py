"""Stage 5: shared retrieval helpers (vector, BM25, RRF) used by the newer scripts.

Nothing runs on import. The earlier stage 5 scripts keep their own copies of these
functions; this module is what new scripts should import.
"""
import json
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "stage3")
from check_questions import normalize  # noqa: E402
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

PDF = "sample_docs/NIST.CSWP.29.pdf"
RRF_K = 60
STOPWORDS = set("""
a about according an and any are as at be by can do does for from has have how if in is it its
of on or say should that the their them this to was what when which who whom why will with
""".split())


def tokenize(text):
    """Lowercase tokens; identifiers like gv.oc-01 stay whole; filler words removed."""
    return [t for t in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


def ranking(scores, only_positive=False):
    """Chunk indexes, best first. Optionally drop chunks with score <= 0."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [i for i in order if scores[i] > 0] if only_positive else order


def rrf(rankings, n_chunks):
    """Merge rankings (lists of chunk indexes, best first) into one RRF score per chunk."""
    fused = np.zeros(n_chunks)
    for order in rankings:
        for rank, i in enumerate(order, start=1):
            fused[i] += 1.0 / (RRF_K + rank)
    return fused


def load_index():
    """Chunks (cleaned, sentence-aware, 500/100), normalized texts, embeddings, BM25 index, model."""
    chunks = chunk_pages_by_sentence(clean_pages(extract_pages(PDF)), 500, 100)
    normalized = [normalize(c["text"]) for c in chunks]
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return chunks, normalized, vectors, bm25, model


def answerable_questions():
    return [q for q in json.load(open("eval/questions_nist.json")) if q["source"] is not None]
