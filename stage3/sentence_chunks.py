"""Stage 3, step 8: chunk pages on sentence boundaries instead of fixed windows.

Fixed-size chunking cuts text wherever the character count runs out, so a
sentence can be split across two chunks and neither contains it whole.
Here we split the page into sentences first and pack WHOLE sentences into
chunks. The overlap is measured in whole sentences too.

Same output records as chunk_pages.py, so the two can be compared directly.

Run from the project root:  python stage3/sentence_chunks.py
"""
import re

from check_questions import normalize
from chunk_pages import chunk_pages
from clean_pages import clean_pages
from extract_pages import extract_pages

# In this PDF, list items start with "• " (top level) or "o " (sub-level).
BULLET = re.compile(r"^(•|o)\s")
# A sentence ends at . ! ? followed by whitespace and a capital letter (or quote/bracket).
# "Fig. 4" is not split, because a digit follows.
# Second alternative: a footnote marker glued to the full stop ("quarterly.22 Consequently").
# The marker is dropped and counts as a sentence end. It needs a letter or bracket before the
# full stop, so version numbers like "CSF 1.1 Subcategories" are left alone.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])|(?<=[a-z)”’\"][.!?])\d{1,2}\s+(?=[A-Z“\"(])")


def split_units(text):
    """Group wrapped lines into units: a new unit starts at every bullet line."""
    units, current = [], []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if BULLET.match(line) and current:
            units.append(" ".join(current))
            current = []
        current.append(line)
    if current:
        units.append(" ".join(current))
    return units


def split_sentences(text):
    sentences = []
    for unit in split_units(text):
        sentences.extend(s.strip() for s in SENTENCE_END.split(unit) if s.strip())
    return sentences


def hard_wrap(text, size):
    """Fallback for a 'sentence' longer than a whole chunk (e.g. a flattened table):
    cut it at word boundaries."""
    pieces, current = [], ""
    for word in text.split(" "):
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def pack_sentences(sentences, chunk_size, overlap):
    pieces = []
    for s in sentences:
        pieces.extend(hard_wrap(s, chunk_size) if len(s) > chunk_size else [s])

    chunks, current = [], []
    for s in pieces:
        length = len(" ".join(current))
        if current and length + 1 + len(s) > chunk_size:
            chunks.append(" ".join(current))
            # carry over the last whole sentences, as many as fit in the overlap budget
            carry = []
            for prev in reversed(current):
                if len(" ".join([prev] + carry)) > overlap:
                    break
                carry.insert(0, prev)
            current = carry
            if current and len(" ".join(current)) + 1 + len(s) > chunk_size:
                current = []  # carried sentences leave no room for the new one
        current.append(s)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages_by_sentence(pages, chunk_size, overlap):
    chunks = []
    for page in pages:
        for piece in pack_sentences(split_sentences(page["text"]), chunk_size, overlap):
            chunks.append({
                "file": page["file"],
                "page_index": page["page_index"],
                "page_label": page["page_label"],
                "chunk_index": len(chunks),
                "text": piece,
            })
    return chunks


if __name__ == "__main__":
    import json
    from pathlib import Path

    pages = clean_pages(extract_pages("sample_docs/NIST.CSWP.29.pdf"))
    questions = [q for q in json.loads(Path("eval/questions_nist.json").read_text(encoding="utf-8"))
                 if q["source"]]

    print("How many of the 5 answer sources survive WHOLE inside at least one chunk?")
    print("(this does not use embeddings: it only measures whether chunking cut the answer)\n")
    print("chunk_size   fixed-size   sentence-aware   (chunks: fixed / sentence)")
    for size in (200, 500, 1000):
        overlap = int(size * 0.2)
        fixed = chunk_pages(pages, size, overlap)
        sentence = chunk_pages_by_sentence(pages, size, overlap)
        fixed_text = [normalize(c["text"]) for c in fixed]
        sentence_text = [normalize(c["text"]) for c in sentence]
        n_fixed = sum(any(normalize(q["source"]) in t for t in fixed_text) for q in questions)
        n_sentence = sum(any(normalize(q["source"]) in t for t in sentence_text) for q in questions)
        print(f"{size:>10}   {n_fixed:>6}/5   {n_sentence:>12}/5      ({len(fixed)} / {len(sentence)})")

    print("\nSample sentence-aware chunks (size 500) from page index 5:")
    for c in [c for c in chunk_pages_by_sentence(pages, 500, 100) if c["page_index"] == 5][:3]:
        print(f"--- chunk {c['chunk_index']} ({len(c['text'])} chars) ---")
        print(c["text"], "\n")
