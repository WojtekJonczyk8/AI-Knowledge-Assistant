"""Stage 5, step 4: reranking with a cross-encoder.

Part 1, pool size: a reranker can only reorder what the first stage hands it, so we
measure how many answer chunks are inside the top-N of vector, BM25 and hybrid search.

Part 2, rerank: take the hybrid top-N as candidates, score every (question, chunk) pair
with a cross-encoder, and sort by that score. The cross-encoder reads question and chunk
together, which is more accurate than comparing two separately computed vectors, but too
slow to run on all chunks (hence the candidate pool).

Rank of the answer chunk as in the earlier steps; "-" = not in the candidate pool.

Run from the project root:  python stage5/rerank.py
"""
import numpy as np
from sentence_transformers import CrossEncoder

from retrieval import answerable_questions, load_index, normalize, ranking, rrf, tokenize

POOL_SIZES = [10, 20, 30, 50]
RERANK_POOLS = [20, 30]
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

chunks, normalized, vectors, bm25, model = load_index()
questions = answerable_questions()
reranker = CrossEncoder(CROSS_ENCODER)


def answer_rank(order, source):
    """1-based position of the first chunk in `order` containing the whole source, else None."""
    return next((r + 1 for r, i in enumerate(order) if source in normalized[i]), None)


def hit(rank, k):
    return rank is not None and rank <= k


rows = []
for q in questions:
    source = normalize(q["source"])
    vec_order = ranking(vectors @ model.encode(q["question"], normalize_embeddings=True))
    bm_scores = bm25.get_scores(tokenize(q["question"]))
    bm_order = ranking(bm_scores)
    hybrid_order = ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))

    row = {"id": q["id"], "first": {"vector": answer_rank(vec_order, source),
                                    "bm25": answer_rank(bm_order, source),
                                    "hybrid": answer_rank(hybrid_order, source)}}
    for n in RERANK_POOLS:
        pool = hybrid_order[:n]
        scores = reranker.predict([(q["question"], chunks[i]["text"]) for i in pool])
        reranked = [pool[j] for j in np.argsort(-scores)]
        row[f"rerank{n}"] = answer_rank(reranked, source)
    rows.append(row)

groups = {
    "Q1-Q5 (keyword-style)": [r for r in rows if r["id"] <= 5],
    "Q7-Q10 (paraphrase)": [r for r in rows if r["id"] >= 7],
    "all": rows,
}

print("PART 1: share of answers inside the top-N of the first stage (hit@N)\n")
print(f"{'':<24}{'N':>4}{'vector':>9}{'bm25':>9}{'hybrid':>9}")
for name, rs in groups.items():
    for n in POOL_SIZES:
        cells = "".join(f"{np.mean([hit(r['first'][m], n) for r in rs]):>9.2f}" for m in ("vector", "bm25", "hybrid"))
        print(f"{name if n == POOL_SIZES[0] else '':<24}{n:>4}{cells}")

print("\nPART 2: rank of the answer chunk after reranking the hybrid top-N\n")
print(f"{'question':<10}{'hybrid':>8}" + "".join(f"{'rerank@' + str(n):>11}" for n in RERANK_POOLS))
for r in rows:
    print(f"{'Q' + str(r['id']):<10}{(r['first']['hybrid'] or '-'):>8}"
          + "".join(f"{(r[f'rerank{n}'] or '-'):>11}" for n in RERANK_POOLS))

print()
for name, rs in groups.items():
    print(name)
    for k in (1, 3):
        print(f"  {'hit@' + str(k):<8}{np.mean([hit(r['first']['hybrid'], k) for r in rs]):>8.2f}"
              + "".join(f"{np.mean([hit(r[f'rerank{n}'], k) for r in rs]):>11.2f}" for n in RERANK_POOLS)
              + "   (hybrid, " + ", ".join(f"rerank@{n}" for n in RERANK_POOLS) + ")")
