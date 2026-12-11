"""Stage 2: compare chunk sizes by measuring retrieval recall@k (no LLM calls).

Run from the project root:  python stage2/compare_chunks.py [--strategy fixed|paragraph] [--top-k N]
    [--chunk-sizes ...] [--overlap-ratios ...]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNK_SIZES = [200, 500, 1000]
OVERLAP_RATIO = 0.2  # overlap = 20% of chunk size, so sizes stay comparable
TOP_K = 3


# Copied from stage1/rag.py on purpose: importing that file would also create
# the Anthropic client, and this experiment doesn't need the LLM at all.
def chunk_text(text, chunk_size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


def paragraph_chunks(text):
    # One chunk per paragraph. Our sample file separates paragraphs with a single
    # newline, so split on any run of newlines and drop empty pieces.
    return [p.strip() for p in re.split(r"\n+", text) if p.strip()]


def split_sentences(text):
    # Naive splitter: good enough because our `source` fields are clean prose.
    return [s.strip() for s in text.replace("? ", "?|").replace(". ", ".|").split("|") if s.strip()]


def evaluate(chunks, questions, model, top_k):
    vectors = model.encode(chunks, normalize_embeddings=True)

    rows = []
    for q in questions:
        query_vec = model.encode([q["question"]], normalize_embeddings=True)[0]
        scores = vectors @ query_vec
        top = np.argsort(scores)[::-1][:top_k]
        retrieved = [chunks[i] for i in top]

        if q["source"] is None:  # negative question: nothing to find, just show the top score
            rows.append((q["id"], None, None, float(scores[top[0]])))
            continue

        # strict: the whole source sits inside ONE retrieved chunk
        strict = any(q["source"] in c for c in retrieved)
        # covered: every sentence of the source is fully inside SOME retrieved chunk
        covered = all(any(s in c for c in retrieved) for s in split_sentences(q["source"]))
        rows.append((q["id"], strict, covered, float(scores[top[0]])))
    return len(chunks), rows


def report(label, chunks, questions, model, top_k):
    n_chunks, rows = evaluate(chunks, questions, model, top_k)
    scored = [r for r in rows if r[1] is not None]
    strict = sum(r[1] for r in scored) / len(scored)
    covered = sum(r[2] for r in scored) / len(scored)

    lengths = [len(c) for c in chunks]
    print(f"{label}  ({n_chunks} chunks, {min(lengths)}-{max(lengths)} chars)")
    for qid, s, c, top_score in rows:
        tag = "n/a (negative)" if s is None else f"strict={'Y' if s else 'N'} covered={'Y' if c else 'N'}"
        print(f"  Q{qid}: {tag}  top_score={top_score:.2f}")
    print(f"  recall@{top_k}: strict={strict:.2f}  covered={covered:.2f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["fixed", "paragraph"], default="fixed")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=CHUNK_SIZES)
    parser.add_argument("--overlap-ratios", type=float, nargs="+", default=[OVERLAP_RATIO])
    args = parser.parse_args()
    top_k = args.top_k

    text = Path("sample_docs/sample.txt").read_text(encoding="utf-8")
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    model = SentenceTransformer("all-MiniLM-L6-v2")

    if args.strategy == "paragraph":
        print(f"=== paragraph splitting, top-k = {top_k} ===\n")
        report("paragraphs", paragraph_chunks(text), questions, model, top_k)
        return

    for ratio in args.overlap_ratios:
        print(f"=== fixed-size, top-k = {top_k}, overlap = {ratio:.0%} of chunk size ===\n")
        for size in args.chunk_sizes:
            chunks = chunk_text(text, size, int(size * ratio))
            report(f"chunk_size={size}  overlap={int(size * ratio)} chars", chunks, questions, model, top_k)


if __name__ == "__main__":
    main()
