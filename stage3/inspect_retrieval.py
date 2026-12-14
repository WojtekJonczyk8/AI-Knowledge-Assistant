"""Stage 3, step 7: look at what retrieval actually returns for a question.

Pass/fail numbers say THAT retrieval failed. This shows WHY: the top-k chunks
that were retrieved, next to the chunk that holds the answer.

Run from the project root:
  python stage3/inspect_retrieval.py [--questions 2 4] [--chunk-size 500] [--top-k 3] [--clean] [--splitter fixed|sentence]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from check_questions import normalize
from chunk_pages import chunk_pages
from clean_pages import clean_pages
from sentence_chunks import chunk_pages_by_sentence
from extract_pages import extract_pages

PDF = "sample_docs/NIST.CSWP.29.pdf"
QUESTIONS = "eval/questions_nist.json"
SHOW_CHARS = 350  # how much of each chunk to print


def describe(rank, chunk, score, normalized_text, source):
    flag = "contains WHOLE source" if source in normalized_text else "no"
    return (f"#{rank}  score={score:.3f}  chunk {chunk['chunk_index']}  "
            f"page label {chunk['page_label']} (index {chunk['page_index']})  [{flag}]")


def preview(text):
    text = normalize(text)
    return text[:SHOW_CHARS] + ("..." if len(text) > SHOW_CHARS else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, nargs="+", default=[2, 4], help="question ids")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap-ratio", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--splitter", choices=["fixed", "sentence"], default="fixed")
    args = parser.parse_args()

    pages = extract_pages(PDF)
    if args.clean:
        pages = clean_pages(pages)
    overlap = int(args.chunk_size * args.overlap_ratio)
    split = chunk_pages_by_sentence if args.splitter == "sentence" else chunk_pages
    chunks = split(pages, args.chunk_size, overlap)
    normalized = [normalize(c["text"]) for c in chunks]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    questions = {q["id"]: q for q in json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))}

    print(f"{'CLEANED' if args.clean else 'RAW'} text, {args.splitter} splitter, chunk_size={args.chunk_size}, "
          f"overlap={overlap}, {len(chunks)} chunks\n")

    for qid in args.questions:
        q = questions[qid]
        source = normalize(q["source"]) if q["source"] else None
        scores = vectors @ model.encode([q["question"]], normalize_embeddings=True)[0]
        order = list(np.argsort(scores)[::-1])

        print("=" * 100)
        print(f"Q{qid}: {q['question']}")
        if source is None:
            print("(negative question, no source)")
        else:
            print(f"SOURCE on page label {q['page_label']}: {source}")

        print(f"\nTOP {args.top_k} RETRIEVED")
        for rank, i in enumerate(order[:args.top_k], 1):
            print(describe(rank, chunks[i], scores[i], normalized[i], source or ""))
            print("   " + preview(chunks[i]["text"]) + "\n")

        if source is None:
            continue

        whole = [(r + 1, i) for r, i in enumerate(order) if source in normalized[i]]
        if whole:
            print("ANSWER CHUNK(S) that contain the whole source")
            for rank, i in whole[:2]:
                print(describe(rank, chunks[i], scores[i], normalized[i], source))
                print("   " + preview(chunks[i]["text"]) + "\n")
        else:
            print("NO chunk contains the whole source (a boundary cut it). "
                  "Chunks holding its START and END:")
            head, tail = source[:40], source[-40:]
            for label, piece in (("start", head), ("end", tail)):
                for r, i in enumerate(order):
                    if piece in normalized[i]:
                        print(f"  {label}: " + describe(r + 1, chunks[i], scores[i], normalized[i], source))
                        print("   " + preview(chunks[i]["text"]) + "\n")
                        break


if __name__ == "__main__":
    main()
