"""Stage 7, step 7a-2: does the Qdrant index retrieve what the stage 6 NumPy code retrieved?

Loads the GAO report both ways and compares, for every DEV question (the test split stays
untouched) and each mode, the top-10 chunk lists, then the metrics computed from them.

  reference  stage 6 logic (stage6/generate.py): NumPy cosine, BM25, RRF, cross-encoder on the pool
  new        stage7/index.py with an in-memory Qdrant

Same embedding model and the same cross-encoder in both, so any difference comes from the
vector store (exact NumPy against Qdrant) or from our changes to the code.

Run from the project root:  .venv/bin/python stage7/verify_index.py
Against a real server instead of the in-memory store (it uses its own scratch collection and
deletes it at the end, so the app's collection is not touched):
  QDRANT_URL=http://localhost:6333 .venv/bin/python stage7/verify_index.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "stage5")
from retrieval import accepted_sources, is_answer, load_index, ranking, rrf, tokenize  # noqa: E402

from index import Index, connect  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

PDF = "sample_docs/gao-f35.pdf"
POOL, TOP = 30, 10
canon = lambda s: __import__("re").sub(r"(?<=[A-Za-z0-9])- (?=[A-Za-z0-9])", "-", s)

chunks, normalized, vectors, bm25, model = load_index(pdf=PDF)
normalized = [canon(n) for n in normalized]
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
questions = [q for q in json.load(open("eval/questions_gao.json", encoding="utf-8")) if q["split"] == "dev"]

SCRATCH = "stage7_verify"
url = os.environ.get("QDRANT_URL") or None
client = connect(url)
if url and client.collection_exists(SCRATCH):
    client.delete_collection(SCRATCH)  # left over from an interrupted run
index = Index(client, model, reranker, collection=SCRATCH) if url else Index(client, model, reranker)
index.add_document("gao", chunks)
print(f"Qdrant: {url or 'in memory'}")
print(f"{len(chunks)} chunks stored; {len(questions)} dev questions "
      f"({sum(q['source'] is not None for q in questions)} answerable)\n")


def reference(q, mode):
    """The stage 6 retrieval, top TOP chunk indexes."""
    vec_order = ranking(vectors @ model.encode(q, normalize_embeddings=True))
    if mode == "vector":
        return vec_order[:TOP]
    pool = ranking(rrf([vec_order, ranking(bm25.get_scores(tokenize(q)), only_positive=True)], len(chunks)))[:POOL]
    if mode == "hybrid":
        return pool[:TOP]
    ce = reranker.predict([(q, chunks[i]["index_text"]) for i in pool])
    return [pool[j] for j in np.argsort(-ce)][:TOP]


def new(q, mode):
    return [int(c["chunk_id"].split(":")[1]) for c in index.search(q, mode=mode, top_k=TOP, pool=POOL)]


def rank_of_answer(q, order):
    sources = [canon(s) for s in accepted_sources(q)]
    for rank, i in enumerate(order, start=1):
        if is_answer(normalized[i], sources):
            return rank
    return None


def metrics(ranks):
    n = len(ranks)
    hit = lambda k: sum(r is not None and r <= k for r in ranks) / n
    return hit(1), hit(3), hit(10), sum(1 / r for r in ranks if r) / n


print(f"{'mode':<14}{'same top-10':>12}{'same top-5':>12}   {'':<9}hit@1  hit@3  hit@10  MRR")
for mode in ("vector", "hybrid", "hybrid_rerank"):
    ref_mode = "rerank" if mode == "hybrid_rerank" else mode
    same10 = same5 = 0
    ranks = {"reference": [], "new": []}
    differences = []
    for q in questions:
        ref, got = reference(q["question"], ref_mode), new(q["question"], mode)
        same10 += ref == got
        same5 += ref[:5] == got[:5]
        if ref != got:
            differences.append((q["id"], ref, got))
        if q["source"] is not None:
            ranks["reference"].append(rank_of_answer(q, ref))
            ranks["new"].append(rank_of_answer(q, got))
    print(f"{mode:<14}{same10:>9}/{len(questions)}{same5:>9}/{len(questions)}")
    for label in ("reference", "new"):
        h1, h3, h10, mrr = metrics(ranks[label])
        print(f"{'':<14}{'':>24}   {label:<9}{h1:.2f}   {h3:.2f}   {h10:.2f}   {mrr:.2f}")
    for qid, ref, got in differences:
        first = next(k for k in range(TOP) if ref[k] != got[k])
        print(f"    Q{qid}: lists differ from position {first + 1}: reference {ref[:first + 2]}  new {got[:first + 2]}")

if url:
    client.delete_collection(SCRATCH)
    print(f"\nscratch collection {SCRATCH!r} deleted")
