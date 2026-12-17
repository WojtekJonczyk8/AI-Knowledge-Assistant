"""Stage 6, step 4: retrieval evaluation on the GAO question set, with MRR and bootstrap CIs.

For each answerable question we find the rank of the first chunk that contains an accepted
source (strict rule: the whole normalized source lies inside one chunk), for four methods:
vector, BM25, hybrid (RRF) and hybrid + cross-encoder rerank of the top --pool (default 30).

Metrics (per method, with a 95% bootstrap confidence interval over the questions):
  hit@k  share of questions whose answer chunk is in the top k   (k = 1, 3, 10)
  MRR    mean of 1/rank of the first answer chunk (0 if not found)

Our `also_accepted` entries are OR-alternatives (the same fact stated twice), so hit@k is the
right metric. Recall@k in the strict sense needs "all of these chunks" labels, which only
multi-chunk questions would have.

Run from the project root:  python stage6/evaluate_retrieval.py [--split dev|test|all] [--pool N]
"""
import argparse
import json
import re
import sys

import numpy as np
from sentence_transformers import CrossEncoder

sys.path.insert(0, "stage5")
from retrieval import accepted_sources, answerable_questions, is_answer, load_index, ranking, rrf, tokenize  # noqa: E402

PDF = "sample_docs/gao-f35.pdf"
QUESTIONS = "eval/questions_gao.json"
METHODS = ["vector", "bm25", "hybrid", "rerank"]

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
parser.add_argument("--pool", type=int, default=30, help="how many hybrid candidates the reranker re-scores")
parser.add_argument("--drop-pages", default="", help="comma-separated PDF page indexes to leave out, e.g. 0,2,31")
parser.add_argument("--query", choices=["original", "rewrite", "hyde", "original+rewrite"], default="original",
                    help="what vector and BM25 search with (the reranker always reads the original question)")
parser.add_argument("--toc", choices=["keep", "drop"], default="keep")
args = parser.parse_args()
if args.split == "test":
    print("WARNING: the test split is meant to be used once, at the end of tuning.\n")

chunks, normalized, vectors, bm25, model = load_index(drop_toc=args.toc == "drop", pdf=PDF,
                                                     drop_pages={int(n) for n in args.drop_pages.split(",") if n})
# GAO text breaks lines after hyphens ("F- 35"); make the answer check and the stored chunk text agree.
canon = lambda s: re.sub(r"(?<=[A-Za-z0-9])- (?=[A-Za-z0-9])", "-", s)
normalized = [canon(n) for n in normalized]
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
questions = answerable_questions(QUESTIONS, None if args.split == "all" else args.split)
rewrites = json.load(open("stage6/rewrites_gao.json", encoding="utf-8")) if args.query != "original" else {}


def search_text(q):
    if args.query == "original":
        return q["question"]
    entry = rewrites[str(q["id"])]
    return q["question"] + " " + entry["rewrite"] if args.query == "original+rewrite" else entry[args.query]


print(f"query={args.query}, split={args.split}, toc={args.toc}, pool={args.pool}, drop_pages={args.drop_pages or '-'}, {len(questions)} answerable questions, {len(chunks)} chunks\n")

ranks = {m: [] for m in METHODS}
for q in questions:
    sources = [canon(s) for s in accepted_sources(q, accepted=True)]
    vec_order = ranking(vectors @ model.encode(search_text(q), normalize_embeddings=True))
    bm_scores = bm25.get_scores(tokenize(search_text(q)))
    hybrid_order = ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))
    pool = hybrid_order[:args.pool]
    ce = reranker.predict([(q["question"], chunks[i]["index_text"]) for i in pool])
    orders = {"vector": vec_order, "bm25": ranking(bm_scores), "hybrid": hybrid_order,
              "rerank": [pool[j] for j in np.argsort(-ce)]}
    for m, order in orders.items():
        ranks[m].append(next((r + 1 for r, i in enumerate(order) if is_answer(normalized[i], sources)), None))

print(f"{'':<8}" + "".join(f"{m:>10}" for m in METHODS))
for n, q in enumerate(questions):
    print(f"{'Q' + str(q['id']):<8}" + "".join(f"{(ranks[m][n] or '-'):>10}" for m in METHODS) + f"   [{q['type']}]")

rng = np.random.default_rng(0)
resamples = rng.integers(0, len(questions), size=(2000, len(questions)))  # same resamples for every method


def summarize(values):
    values = np.asarray(values, dtype=float)
    lo, hi = np.percentile(values[resamples].mean(axis=1), [2.5, 97.5])
    return f"{values.mean():.2f} [{lo:.2f}-{hi:.2f}]"


print()
rows = {f"hit@{k}": {m: [r is not None and r <= k for r in ranks[m]] for m in METHODS} for k in (1, 3, 10)}
rows["MRR"] = {m: [1 / r if r else 0 for r in ranks[m]] for m in METHODS}
print(f"{'':<8}" + "".join(f"{m:>18}" for m in METHODS))
for name, per_method in rows.items():
    print(f"{name:<8}" + "".join(f"{summarize(per_method[m]):>18}" for m in METHODS))
print("\nnot found at all:", {m: sum(r is None for r in ranks[m]) for m in METHODS})
