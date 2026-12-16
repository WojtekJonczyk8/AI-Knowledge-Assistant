"""Stage 5, step 5: look at what each method puts in the top-3 (retrieval first!).

For the chosen questions prints the top-3 chunks of vector, BM25, hybrid and
hybrid+rerank (pool 30). The labeled answer chunk is marked with *.

Run from the project root:  python stage5/inspect_rerank.py [question ids...]   (default: 1 2 7 8 9)
"""
import re
import sys

import numpy as np
from sentence_transformers import CrossEncoder

from retrieval import answerable_questions, load_index, normalize, ranking, rrf, tokenize

POOL = 30
TOP = 3
ids = [int(a) for a in sys.argv[1:]] or [1, 2, 7, 8, 9]

chunks, normalized, vectors, bm25, model = load_index()
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def show(title, order, answer_ids):
    print(f"  {title}")
    for i in order[:TOP]:
        mark = "*" if i in answer_ids else " "
        text = re.sub(r"\s+", " ", chunks[i]["text"])[:110]
        print(f"   {mark} id={i:<4}p.{chunks[i]['page_label']:<4} {text}")


for q in answerable_questions():
    if q["id"] not in ids:
        continue
    source = normalize(q["source"])
    answer_ids = {i for i, t in enumerate(normalized) if source in t}
    vec_order = ranking(vectors @ model.encode(q["question"], normalize_embeddings=True))
    bm_scores = bm25.get_scores(tokenize(q["question"]))
    hybrid_order = ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))
    pool = hybrid_order[:POOL]
    ce = reranker.predict([(q["question"], chunks[i]["text"]) for i in pool])
    reranked = [pool[j] for j in np.argsort(-ce)]

    print(f"\nQ{q['id']}: {q['question']}")
    print(f"  answer chunk(s): {sorted(answer_ids)}   text: {re.sub(chr(10), ' ', q['source'])[:100]}...")
    show("vector", vec_order, answer_ids)
    show("bm25", ranking(bm_scores), answer_ids)
    show("hybrid", hybrid_order, answer_ids)
    show(f"rerank (pool {POOL})", reranked, answer_ids)
