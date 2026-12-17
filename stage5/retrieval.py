"""Stage 5: shared retrieval helpers (vector, BM25, RRF) used by the newer scripts.

Nothing runs on import. The earlier stage 5 scripts keep their own copies of these
functions; this module is what new scripts should import.
"""
import json
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "stage3")
from check_questions import normalize  # noqa: E402
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402
from headings import add_context, find_headings  # noqa: E402

PDF = "sample_docs/NIST.CSWP.29.pdf"
RRF_K = 60
STOPWORDS = set("""
a about according an and any are as at be by can do does for from has have how if in is it its
of on or say should that the their them this to was what when which who whom why will with
""".split())


def tokenize(text):
    """Lowercase tokens; identifiers like gv.oc-01 stay whole; filler words removed."""
    return [t for t in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


def ranking(scores, only_positive=False):
    """Chunk indexes, best first. Optionally drop chunks with score <= 0."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [i for i in order if scores[i] > 0] if only_positive else order


def rrf(rankings, n_chunks):
    """Merge rankings (lists of chunk indexes, best first) into one RRF score per chunk."""
    fused = np.zeros(n_chunks)
    for order in rankings:
        for rank, i in enumerate(order, start=1):
            fused[i] += 1.0 / (RRF_K + rank)
    return fused


def drop_dot_leaders(pages):
    """Remove table-of-contents style lines ("Overview ........ 1"). A page left with almost
    nothing after that (the TOC page itself) is dropped entirely."""
    kept = []
    for page in pages:
        lines = page["text"].split("\n")
        text = "\n".join(line for line in lines if not re.search(r"\.{4,}", line))
        if text != page["text"] and len(normalize(text)) < 80:
            continue
        kept.append({**page, "text": text})
    return kept


def load_index(drop_toc=False, prefix=False, pdf=PDF, drop_pages=()):
    """Chunks (cleaned, sentence-aware, 500/100), normalized texts, embeddings, BM25 index, model.

    prefix=True: a section breadcrumb is put in front of the text that is embedded and indexed.
    Every chunk gets "index_text" (what was embedded/indexed); `normalized` and chunk["text"]
    stay the ORIGINAL text, which is what the answer rule checks.
    """
    pages = [p for p in clean_pages(extract_pages(pdf)) if p["page_index"] not in drop_pages]
    if drop_toc:
        pages = drop_dot_leaders(pages)
    chunks = chunk_pages_by_sentence(pages, 500, 100)
    normalized = [normalize(c["text"]) for c in chunks]
    if prefix:
        contexts = add_context(chunks, pages, find_headings(pdf))
        texts = [f"{ctx}\n{c['text']}" if ctx else c["text"] for c, ctx in zip(chunks, contexts)]
    else:
        texts = [c["text"] for c in chunks]
    for c, t in zip(chunks, texts):
        c["index_text"] = t
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode(texts, normalize_embeddings=True)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    return chunks, normalized, vectors, bm25, model


def accepted_sources(question, accepted=True):
    """Normalized source texts that count as a correct answer for this question."""
    sources = [question["source"]]
    if accepted:
        sources += [a["source"] for a in question.get("also_accepted", [])]
    return [normalize(s) for s in sources]


def is_answer(normalized_chunk, sources):
    return any(s in normalized_chunk for s in sources)


def answerable_questions(path="eval/questions_nist.json", split=None):
    """Questions that have a source. split="dev"/"test" keeps only that part (files without a
    "split" field, like the NIST set, are not filtered)."""
    questions = json.load(open(path, encoding="utf-8"))
    return [q for q in questions if q["source"] is not None and split in (None, q.get("split", split))]
