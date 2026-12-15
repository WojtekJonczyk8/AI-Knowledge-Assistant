"""Stage 4, step 5: search with and without a payload filter.

A filter restricts the search to points whose payload matches a condition.
Here: only chunks from one printed page label. Qdrant applies the filter
*during* the search, so we still get TOP_K results (from the allowed points).

Run from the project root:
  python stage4/filter_by_page.py                 # question 2, page label 16
  python stage4/filter_by_page.py 4 26            # another question and page
"""
import json
import sys

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

COLLECTION = "nist_csf"
TOP_K = 3

question_id = int(sys.argv[1]) if len(sys.argv) > 1 else 2
page_label = sys.argv[2] if len(sys.argv) > 2 else "16"

questions = {q["id"]: q for q in json.load(open("eval/questions_nist.json"))}
question = questions[question_id]["question"]

client = QdrantClient(host="localhost", port=6333)
model = SentenceTransformer("all-MiniLM-L6-v2")
q_vec = model.encode(question, normalize_embeddings=True).tolist()

# The filter: payload field "page_label" must equal the given value.
# (page_label is stored as a string, so "16", not 16.)
page_filter = models.Filter(
    must=[models.FieldCondition(key="page_label", match=models.MatchValue(value=page_label))]
)


def show(title, points):
    print(f"\n{title}")
    for rank, p in enumerate(points, start=1):
        pl = p.payload
        preview = pl["text"][:90].replace("\n", " ")
        print(f"  {rank}. id={p.id:<4} p.{pl['page_label']:<4} score={p.score:.4f}  {preview}...")


print(f"Q{question_id}: {question}")
show("No filter:", client.query_points(COLLECTION, query=q_vec, limit=TOP_K).points)
show(f"Filter page_label == {page_label!r}:",
     client.query_points(COLLECTION, query=q_vec, query_filter=page_filter, limit=TOP_K).points)

# How many chunks does the filter leave? (the pool the search can choose from)
n = client.count(COLLECTION, count_filter=page_filter, exact=True).count
print(f"\nThe filter leaves {n} of the collection's chunks to choose from.")
