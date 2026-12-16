"""Stage 5, step 7: one evaluation script with switches for the two data fixes.

  --labels strict|accepted   strict: only `source` counts as an answer (as in steps 2-6)
                             accepted: `source` plus every entry of `also_accepted`
  --toc keep|drop            drop: remove table-of-contents (dot leader) lines before chunking
  --prefix none|heading      heading: put the section breadcrumb in front of the embedded/indexed text
  --query original|rewrite|hyde|original+rewrite
                             what to search with: the question, or its Claude rewrite from
                             stage5/rewrites.json (the reranker always reads the original question)

Rank of the answer chunk (1 = best; "-" = none found / not in the rerank pool) for vector,
BM25, hybrid (RRF) and hybrid + cross-encoder rerank of the top 30, plus hit@1/3/10 for the
keyword-style questions (Q1-Q5), the paraphrases (Q7-Q10) and all.

Run from the project root:  python stage5/evaluate.py [--labels accepted] [--toc drop] [--prefix heading]
"""
import argparse
import json

import numpy as np
from sentence_transformers import CrossEncoder

from retrieval import accepted_sources, answerable_questions, is_answer, load_index, ranking, rrf, tokenize

POOL = 30

parser = argparse.ArgumentParser()
parser.add_argument("--labels", choices=["strict", "accepted"], default="strict")
parser.add_argument("--toc", choices=["keep", "drop"], default="keep")
parser.add_argument("--prefix", choices=["none", "heading"], default="none")
parser.add_argument("--query", choices=["original", "rewrite", "hyde", "original+rewrite"], default="original")
args = parser.parse_args()

chunks, normalized, vectors, bm25, model = load_index(drop_toc=args.toc == "drop", prefix=args.prefix == "heading")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
questions = answerable_questions()
rewrites = json.load(open("stage5/rewrites.json", encoding="utf-8")) if args.query != "original" else {}
print(f"labels={args.labels}, toc={args.toc}, prefix={args.prefix}, query={args.query}, {len(chunks)} chunks\n")


def search_text(q):
    """The text used to search (vector and BM25). The reranker always gets the original question."""
    if args.query == "original":
        return q["question"]
    entry = rewrites[str(q["id"])]
    if args.query == "original+rewrite":
        return q["question"] + " " + entry["rewrite"]
    return entry[args.query]


methods = ["vector", "bm25", "hybrid", "rerank30"]
ranks = {m: [] for m in methods}
for q in questions:
    sources = accepted_sources(q, accepted=args.labels == "accepted")
    vec_order = ranking(vectors @ model.encode(search_text(q), normalize_embeddings=True))
    bm_scores = bm25.get_scores(tokenize(search_text(q)))
    hybrid_order = ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))
    pool = hybrid_order[:POOL]
    ce = reranker.predict([(q["question"], chunks[i]["index_text"]) for i in pool])
    orders = {"vector": vec_order, "bm25": ranking(bm_scores), "hybrid": hybrid_order,
              "rerank30": [pool[j] for j in np.argsort(-ce)]}
    for m, order in orders.items():
        ranks[m].append(next((r + 1 for r, i in enumerate(order) if is_answer(normalized[i], sources)), None))

print(f"{'':<8}" + "".join(f"{m:>10}" for m in methods))
for n, q in enumerate(questions):
    print(f"{'Q' + str(q['id']):<8}" + "".join(f"{(ranks[m][n] or '-'):>10}" for m in methods))

groups = {"Q1-Q5": [n for n, q in enumerate(questions) if q["id"] <= 5],
          "Q7-Q10": [n for n, q in enumerate(questions) if q["id"] >= 7],
          "all": list(range(len(questions)))}
print()
for name, idx in groups.items():
    for k in (1, 3, 10):
        print(f"{name + ' hit@' + str(k):<14}" + "".join(
            f"{np.mean([ranks[m][n] is not None and ranks[m][n] <= k for n in idx]):>10.2f}" for m in methods))
