"""Stage 5, step 1: BM25 keyword search over the NIST chunks.

BM25 scores a chunk by the question words it contains: rare words count more,
and long chunks are slightly discounted. No vectors, no neural network.
Before BM25 can count words, text has to be split into tokens. Two tokenizers:
  words: lowercase, split on anything that is not a letter or digit
         "GV.OC-01" -> gv, oc, 01       (the identifier falls apart)
  ids:   same, but keep dots and hyphens inside a token
         "GV.OC-01" -> gv.oc-01         (the identifier stays one token)

Run from the project root:
  python stage5/bm25_search.py                  # question 2, tokenizer ids
  python stage5/bm25_search.py 2 words          # question 2, tokenizer words
"""
import json
import re
import sys

from rank_bm25 import BM25Okapi

sys.path.insert(0, "stage3")
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

PDF = "sample_docs/NIST.CSWP.29.pdf"
TOP_K = 3

TOKENIZERS = {
    "words": lambda text: re.findall(r"[a-z0-9]+", text.lower()),
    "ids": lambda text: re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower()),
}

question_id = int(sys.argv[1]) if len(sys.argv) > 1 else 2
tokenizer_name = sys.argv[2] if len(sys.argv) > 2 else "ids"
tokenize = TOKENIZERS[tokenizer_name]

# Same chunks as in stages 3 and 4.
pages = clean_pages(extract_pages(PDF))
chunks = chunk_pages_by_sentence(pages, 500, 100)

# Build the index: BM25 keeps the token lists and counts how many chunks contain each word.
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

questions = {q["id"]: q for q in json.load(open("eval/questions_nist.json"))}
question = questions[question_id]["question"]
query_tokens = tokenize(question)
print(f"Q{question_id}: {question}")
print(f"tokenizer: {tokenizer_name}, query tokens: {query_tokens}")

scores = bm25.get_scores(query_tokens)
top = sorted(range(len(chunks)), key=lambda i: -scores[i])[:TOP_K]
print(f"\nBM25 top-{TOP_K}:")
for rank, i in enumerate(top, start=1):
    c = chunks[i]
    preview = c["text"][:90].replace("\n", " ")
    print(f"  {rank}. id={c['chunk_index']:<4} p.{c['page_label']:<4} score={scores[i]:.3f}  {preview}...")
