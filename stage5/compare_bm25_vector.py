"""Stage 5, step 2: BM25 vs vector search, rank of the answer chunk per question.

Same chunks (cleaned, sentence-aware, 500/100) and the same definition of "answer
chunk" as stage 3: the best-ranked chunk that contains the whole `source`
(compared after whitespace normalization). rank 1 = best; "-" = not found at all.

Four rankings:
  vector           cosine similarity of MiniLM embeddings (what we had so far)
  bm25 words       BM25, tokens split on anything that is not a letter or digit
  bm25 words+stop  same, but common filler words are removed from question and chunks
  bm25 ids+stop    like the previous one, but identifiers like gv.oc-01 stay one token

Run from the project root:  python stage5/compare_bm25_vector.py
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

# A small, standard list of English filler words. Domain words stay (no "risk", "pay", ...).
STOPWORDS = set("""
a about according an and any are as at be by can do does for from has have how if in is it its
of on or say should that the their them this to was what when which who whom why will with
""".split())


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def ids(text):
    return re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())


def without_stopwords(tokenizer):
    return lambda text: [t for t in tokenizer(text) if t not in STOPWORDS]


BM25_VARIANTS = {
    "bm25 words": words,
    "bm25 words+stop": without_stopwords(words),
    "bm25 ids+stop": without_stopwords(ids),
}


def rank_of_answer(scores, normalized, source):
    """1-based position of the best-ranked chunk that contains the whole source (None if no chunk does)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])  # stable: ties keep chunk order
    return next((r + 1 for r, i in enumerate(order) if source in normalized[i]), None)


pages = clean_pages(extract_pages(PDF))
chunks = chunk_pages_by_sentence(pages, 500, 100)
normalized = [normalize(c["text"]) for c in chunks]
questions = [q for q in json.load(open("eval/questions_nist.json")) if q["source"] is not None]

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
indexes = {name: BM25Okapi([tok(c["text"]) for c in chunks]) for name, tok in BM25_VARIANTS.items()}

methods = ["vector", *BM25_VARIANTS]
ranks = {m: [] for m in methods}
for q in questions:
    source = normalize(q["source"])
    q_vec = model.encode(q["question"], normalize_embeddings=True)
    ranks["vector"].append(rank_of_answer(vectors @ q_vec, normalized, source))
    for name, tok in BM25_VARIANTS.items():
        ranks[name].append(rank_of_answer(indexes[name].get_scores(tok(q["question"])), normalized, source))

print(f"rank of the answer chunk (1 = best) among {len(chunks)} chunks\n")
print(f"{'question':<10}" + "".join(f"{m:>18}" for m in methods))
for n, q in enumerate(questions):
    print(f"{'Q' + str(q['id']):<10}" + "".join(f"{(ranks[m][n] or '-'):>18}" for m in methods))
print(f"\n{'hit@3':<10}" + "".join(f"{np.mean([r is not None and r <= 3 for r in ranks[m]]):>18.2f}" for m in methods))
print(f"{'hit@10':<10}" + "".join(f"{np.mean([r is not None and r <= 10 for r in ranks[m]]):>18.2f}" for m in methods))
