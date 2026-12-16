"""Stage 5, step 8: read the top candidates in full to find unlabeled valid answers.

For each chosen question prints the union of the top-N chunks of vector, BM25, hybrid and
hybrid+rerank (pool 30), with the full chunk text, which methods ranked it (and where), and
* if it is a labeled answer. Judging whether an unlabeled chunk really answers the question
is done by reading, not by code.

Run from the project root:  python stage5/inspect_candidates.py [ids...]   (default: 5 8 9 10)
"""
import re
import sys

import numpy as np
from sentence_transformers import CrossEncoder

from retrieval import accepted_sources, answerable_questions, is_answer, load_index, ranking, rrf, tokenize

TOP = 5
POOL = 30
ids = [int(a) for a in sys.argv[1:]] or [5, 8, 9, 10]

chunks, normalized, vectors, bm25, model = load_index(drop_toc=True)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

for q in answerable_questions():
    if q["id"] not in ids:
        continue
    sources = accepted_sources(q)
    vec_order = ranking(vectors @ model.encode(q["question"], normalize_embeddings=True))
    bm_scores = bm25.get_scores(tokenize(q["question"]))
    hybrid_order = ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))
    pool = hybrid_order[:POOL]
    ce = reranker.predict([(q["question"], chunks[i]["text"]) for i in pool])
    orders = {"vec": vec_order, "bm25": ranking(bm_scores), "hyb": hybrid_order,
              "rr": [pool[j] for j in np.argsort(-ce)]}

    seen = {}
    for name, order in orders.items():
        for rank, i in enumerate(order[:TOP], start=1):
            seen.setdefault(i, []).append(f"{name}#{rank}")

    print(f"\n{'=' * 100}\nQ{q['id']}: {q['question']}")
    print(f"labeled answer: {q['source'][:150]}")
    for i in sorted(seen, key=lambda i: hybrid_order.index(i)):
        mark = "*" if is_answer(normalized[i], sources) else " "
        print(f"\n {mark} id={i} p.{chunks[i]['page_label']}  [{', '.join(seen[i])}]")
        print("   " + re.sub(r"\s+", " ", chunks[i]["text"]))
