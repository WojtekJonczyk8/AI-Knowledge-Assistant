"""Stage 5, step 3: hybrid search = vector ranking + BM25 ranking, merged with RRF.

Reciprocal rank fusion: every ranking gives a chunk the score 1 / (RRF_K + rank), and the
scores from the rankings are added. Only rank positions are used, so BM25 scores and
cosine scores (different scales) never have to be compared. RRF_K = 60 is the usual
default; it softens the difference between rank 1 and rank 5.

One detail: BM25 gives score 0 to every chunk that shares no token with the question.
Those chunks are not "ranked" by BM25 (ordering them would be arbitrary), so they get no
BM25 contribution at all.

Reports the rank of the answer chunk (same definition as in step 2) for the two methods
and the hybrid, split into keyword-style questions (Q1-Q5) and paraphrases (Q7-Q10).
Helpers are copied from compare_bm25_vector.py, which runs its code on import.

Run from the project root:  python stage5/hybrid_search.py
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
    """Merge several rankings (lists of chunk indexes, best first) into one score per chunk."""
    fused = np.zeros(n_chunks)
    for order in rankings:
        for rank, i in enumerate(order, start=1):
            fused[i] += 1.0 / (RRF_K + rank)
    return fused


def rank_of_answer(scores, normalized, source):
    order = ranking(scores)
    return next((r + 1 for r, i in enumerate(order) if source in normalized[i]), None)


chunks = chunk_pages_by_sentence(clean_pages(extract_pages(PDF)), 500, 100)
normalized = [normalize(c["text"]) for c in chunks]
questions = [q for q in json.load(open("eval/questions_nist.json")) if q["source"] is not None]

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

methods = ["vector", "bm25", "hybrid"]
ranks = {m: [] for m in methods}
for q in questions:
    source = normalize(q["source"])
    vec_scores = vectors @ model.encode(q["question"], normalize_embeddings=True)
    bm_scores = bm25.get_scores(tokenize(q["question"]))
    hybrid = rrf([ranking(vec_scores), ranking(bm_scores, only_positive=True)], len(chunks))
    for m, s in zip(methods, [vec_scores, bm_scores, hybrid]):
        ranks[m].append(rank_of_answer(s, normalized, source))

print(f"rank of the answer chunk (1 = best) among {len(chunks)} chunks, RRF k={RRF_K}\n")
print(f"{'question':<10}" + "".join(f"{m:>10}" for m in methods))
for n, q in enumerate(questions):
    print(f"{'Q' + str(q['id']):<10}" + "".join(f"{(ranks[m][n] or '-'):>10}" for m in methods))

groups = {
    "Q1-Q5 (keyword-style)": [n for n, q in enumerate(questions) if q["id"] <= 5],
    "Q7-Q10 (paraphrase)": [n for n, q in enumerate(questions) if q["id"] >= 7],
    "all": list(range(len(questions))),
}
for name, idx in groups.items():
    print(f"\n{name}")
    for k in (1, 3, 10):
        print(f"  {'hit@' + str(k):<8}" + "".join(
            f"{np.mean([ranks[m][n] is not None and ranks[m][n] <= k for n in idx]):>10.2f}" for m in methods))
