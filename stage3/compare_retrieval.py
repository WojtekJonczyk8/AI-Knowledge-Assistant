"""Stage 3, step 5: baseline retrieval on the raw NIST chunks (no cleaning yet).

For every question we embed all chunks, rank them by cosine similarity, and check:
  strict   the whole `source` sits inside ONE retrieved chunk
  covered  every sentence of the source is fully inside SOME retrieved chunk
  page     at least one retrieved chunk comes from the expected page
  rank     position (1 = best) of the best-ranked chunk that contains the whole
           source; "-" means NO chunk contains it whole (a boundary cut it)

Run from the project root:
  python stage3/compare_retrieval.py [--chunk-sizes 200 500 1000] [--top-ks 1 3] [--overlap-ratio 0.2] [--clean] [--splitter fixed|sentence]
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


# Naive sentence splitter, same idea as in stage2/compare_chunks.py (copied: that
# file imports sentence-transformers at the top and lives in another folder).
def split_sentences(text):
    return [s.strip() for s in text.replace("? ", "?|").replace(". ", ".|").split("|") if s.strip()]


def evaluate(chunks, questions, model, top_ks):
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    # Chunk text has hard line breaks, so compare on whitespace-normalized text.
    normalized = [normalize(c["text"]) for c in chunks]

    rows = []
    for q in questions:
        query_vec = model.encode([q["question"]], normalize_embeddings=True)[0]
        scores = vectors @ query_vec
        order = np.argsort(scores)[::-1]  # chunk indexes, best first

        if q["source"] is None:  # negative question: just report the best score
            rows.append({"id": q["id"], "negative": True, "top_score": float(scores[order[0]])})
            continue

        source = normalize(q["source"])
        sentences = split_sentences(source)
        rank = next((r + 1 for r, i in enumerate(order) if source in normalized[i]), None)

        results = {}
        for k in top_ks:
            top = order[:k]
            results[k] = {
                "strict": any(source in normalized[i] for i in top),
                "covered": all(any(s in normalized[i] for i in top) for s in sentences),
                "page": any(chunks[i]["page_index"] == q["page_index"] for i in top),
            }
        rows.append({"id": q["id"], "negative": False, "rank": rank, "results": results,
                     "top_score": float(scores[order[0]])})
    return rows


def yn(flag):
    return "Y" if flag else "N"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[200, 500, 1000])
    parser.add_argument("--top-ks", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--overlap-ratio", type=float, default=0.2)
    parser.add_argument("--clean", action="store_true", help="remove running header and page number first")
    parser.add_argument("--splitter", choices=["fixed", "sentence"], default="fixed")
    args = parser.parse_args()

    pages = extract_pages(PDF)
    if args.clean:
        pages = clean_pages(pages)
    questions = json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))
    model = SentenceTransformer("all-MiniLM-L6-v2")

    for size in args.chunk_sizes:
        overlap = int(size * args.overlap_ratio)
        split = chunk_pages_by_sentence if args.splitter == "sentence" else chunk_pages
        chunks = split(pages, size, overlap)
        rows = evaluate(chunks, questions, model, args.top_ks)

        print(f"=== {'CLEANED' if args.clean else 'RAW'} {args.splitter.upper()} chunk_size={size} overlap={overlap} ({len(chunks)} chunks) ===")
        for row in rows:
            if row["negative"]:
                print(f"  Q{row['id']}: negative, top_score={row['top_score']:.2f}")
                continue
            cells = " | ".join(
                f"top{k}: strict={yn(r['strict'])} covered={yn(r['covered'])} page={yn(r['page'])}"
                for k, r in row["results"].items()
            )
            print(f"  Q{row['id']}: rank={row['rank'] or '-'}  {cells}")

        scored = [r for r in rows if not r["negative"]]
        for k in args.top_ks:
            def share(metric):
                return sum(r["results"][k][metric] for r in scored) / len(scored)
            print(f"  recall@{k}: strict={share('strict'):.2f} covered={share('covered'):.2f} page={share('page'):.2f}")
        print()


if __name__ == "__main__":
    main()
