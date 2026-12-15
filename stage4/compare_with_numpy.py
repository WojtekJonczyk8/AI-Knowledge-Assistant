"""Stage 4, step 4: does Qdrant return the same top-k as our NumPy search?

For every NIST question we run two searches over the same 177 chunks:
  - NumPy:  scores = chunk_vectors @ question_vector, then take the k largest
  - Qdrant: client.query_points(...) on the collection loaded in step 3
and compare the chunk ids, the order and the scores.

Needs the Qdrant container running and `python stage4/load_chunks.py` run once.
Run from the project root:  python stage4/compare_with_numpy.py
"""
import json
import sys

import numpy as np
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "stage3")
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

PDF = "sample_docs/NIST.CSWP.29.pdf"
COLLECTION = "nist_csf"
TOP_K = 3

# Same chunks and embeddings as in load_chunks.py (same code, so the same vectors).
pages = clean_pages(extract_pages(PDF))
chunks = chunk_pages_by_sentence(pages, 500, 100)
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
ids = np.array([c["chunk_index"] for c in chunks])  # the ids we gave the Qdrant points

client = QdrantClient(host="localhost", port=6333)
questions = json.load(open("eval/questions_nist.json"))

all_same = True
for q in questions:
    q_vec = model.encode(q["question"], normalize_embeddings=True)

    # NumPy: dot product of normalized vectors = cosine similarity.
    scores = vectors @ q_vec
    top = np.argsort(-scores)[:TOP_K]
    numpy_hits = [(int(ids[i]), float(scores[i])) for i in top]

    # Qdrant: same question, same collection, exact search (the collection has no HNSW index yet).
    result = client.query_points(COLLECTION, query=q_vec.tolist(), limit=TOP_K)
    qdrant_hits = [(p.id, p.score) for p in result.points]

    same_ids = [i for i, _ in numpy_hits] == [i for i, _ in qdrant_hits]
    max_diff = max(abs(a[1] - b[1]) for a, b in zip(numpy_hits, qdrant_hits))
    all_same &= same_ids

    print(f"\n{q['id']}: {q['question']}")
    print(f"  {'rank':<5}{'numpy id':>9}{'numpy score':>13}{'qdrant id':>11}{'qdrant score':>14}")
    for rank, ((ni, ns), (qi, qs)) in enumerate(zip(numpy_hits, qdrant_hits), start=1):
        print(f"  {rank:<5}{ni:>9}{ns:>13.6f}{qi:>11}{qs:>14.6f}")
    print(f"  same ids and order: {same_ids}, max score difference: {max_diff:.2e}")

print(f"\nAll questions give the same top-{TOP_K}: {all_same}")
