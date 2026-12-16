"""Stage 5, step 6: does prepending the section heading to each chunk help retrieval?

Many chunks are fragments ("o GV.RM-01: ...", the middle of a list) that do not say which
section they belong to. Here every chunk gets a breadcrumb such as
  "3. Introduction to CSF Profiles and Tiers > 3.1. CSF Profiles"
in front of the text that is EMBEDDED and INDEXED by BM25. The stored/displayed chunk text
and the answer rule (the whole `source` inside the ORIGINAL chunk text) do not change, so the
numbers are directly comparable with the earlier steps. Same chunks, same questions, same
RRF; only the prefix differs.

Headings are found with PyMuPDF: lines set entirely in bold 12 pt. (The table of contents
uses bold 11 pt, so it is not mistaken for headings.)

Run from the project root:  python stage5/heading_prefix.py
"""
import re

import fitz  # PyMuPDF
import numpy as np
from rank_bm25 import BM25Okapi

from retrieval import (PDF, SentenceTransformer, answerable_questions, chunk_pages_by_sentence,
                       clean_pages, extract_pages, normalize, ranking, rrf, tokenize)


def compact(text):
    return re.sub(r"\s+", "", text)


def pretty(heading):
    """'3.1.CSF Profiles' -> '3.1. CSF Profiles' (the PDF has no space after the number)."""
    return re.sub(r"^((?:\d+\.)+|Appendix [A-C]\.)(?=\S)", r"\1 ", heading.strip())


def find_headings(pdf_path):
    """{page_index: [heading, ...]} in reading order; a heading = a line fully in bold 12 pt."""
    found = {}
    for page_index, page in enumerate(fitz.open(pdf_path)):
        headings = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if spans and all("Bold" in s["font"] and round(s["size"]) == 12 for s in spans):
                    headings.append(pretty("".join(s["text"] for s in spans)))
        found[page_index] = headings
    return found


def add_context(chunks, pages, headings):
    """For every chunk: the breadcrumb (top-level heading > sub-heading) in force at its start."""
    page_text = {p["page_index"]: compact(p["text"]) for p in pages}
    top, sub = None, None           # state carried from page to page
    state_at_page_start = {}
    heading_positions = {}
    for page in pages:
        pi = page["page_index"]
        state_at_page_start[pi] = (top, sub)
        found = []
        for h in headings[pi]:
            pos = page_text[pi].find(compact(h))
            if pos >= 0:
                found.append((pos, h))
        heading_positions[pi] = sorted(found)
        for _, h in heading_positions[pi]:           # state at the end of the page
            if re.match(r"^\d+\.\d+\.", h):
                sub = h
            else:
                top, sub = h, None

    contexts = []
    for c in chunks:
        pi = c["page_index"]
        top, sub = state_at_page_start[pi]
        start = page_text[pi].find(compact(c["text"])[:40])
        for pos, h in heading_positions[pi]:
            if start >= 0 and pos <= start:
                if re.match(r"^\d+\.\d+\.", h):
                    sub = h
                else:
                    top, sub = h, None
        contexts.append(" > ".join(x for x in (top, sub) if x))
    return contexts


pages = clean_pages(extract_pages(PDF))
chunks = chunk_pages_by_sentence(pages, 500, 100)
contexts = add_context(chunks, pages, find_headings(PDF))
normalized = [normalize(c["text"]) for c in chunks]  # the answer rule uses the ORIGINAL text

print("examples of the breadcrumb added to chunks:")
for i in (10, 36, 63, 114, 172):
    print(f"  chunk {i:<4} p.{chunks[i]['page_label']:<4} [{contexts[i]}]")
print(f"chunks without any heading: {sum(not c for c in contexts)} of {len(chunks)}\n")

model = SentenceTransformer("all-MiniLM-L6-v2")
variants = {
    "plain": [c["text"] for c in chunks],
    "prefix": [f"{ctx}\n{c['text']}" if ctx else c["text"] for c, ctx in zip(chunks, contexts)],
}
vectors = {n: model.encode(t, normalize_embeddings=True) for n, t in variants.items()}
bm25 = {n: BM25Okapi([tokenize(x) for x in t]) for n, t in variants.items()}

questions = answerable_questions()
columns = [(v, m) for v in variants for m in ("vector", "bm25", "hybrid")]
ranks = {col: [] for col in columns}
for q in questions:
    source = normalize(q["source"])
    q_vec = model.encode(q["question"], normalize_embeddings=True)
    for v in variants:
        vec_order = ranking(vectors[v] @ q_vec)
        bm_scores = bm25[v].get_scores(tokenize(q["question"]))
        orders = {"vector": vec_order, "bm25": ranking(bm_scores),
                  "hybrid": ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))}
        for m, order in orders.items():
            ranks[(v, m)].append(next((r + 1 for r, i in enumerate(order) if source in normalized[i]), None))

print("rank of the answer chunk (1 = best) among", len(chunks), "chunks")
print(f"{'':<10}" + "".join(f"{v + ' ' + m:>15}" for v, m in columns))
for n, q in enumerate(questions):
    print(f"{'Q' + str(q['id']):<10}" + "".join(f"{(ranks[c][n] or '-'):>15}" for c in columns))

groups = {"Q1-Q5": [n for n, q in enumerate(questions) if q["id"] <= 5],
          "Q7-Q10": [n for n, q in enumerate(questions) if q["id"] >= 7],
          "all": list(range(len(questions)))}
print()
for name, idx in groups.items():
    for k in (1, 3, 10):
        print(f"{name + ' hit@' + str(k):<14}" + "".join(
            f"{np.mean([ranks[c][n] is not None and ranks[c][n] <= k for n in idx]):>15.2f}" for c in columns))
