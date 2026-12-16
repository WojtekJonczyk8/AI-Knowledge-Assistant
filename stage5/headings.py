"""Stage 5: find section headings in the PDF and build a breadcrumb for every chunk.

Headings are lines set entirely in bold 12 pt (PyMuPDF). The table of contents uses bold 11 pt,
so it is not mistaken for headings. Nothing runs on import.
"""
import re

import fitz  # PyMuPDF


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
