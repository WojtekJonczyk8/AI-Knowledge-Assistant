"""Stage 3, step 2: turn a PDF into one record per page.

Each record keeps what we will need later for citations:
  file        name of the PDF
  page_index  position in the file, counted from 0 (what PyMuPDF uses)
  page_label  the number printed on the page ("iii", "15"), or None
  text        the raw text exactly as PyMuPDF returns it (no cleaning yet)

Run from the project root:  python stage3/extract_pages.py [pdf_path]
"""
import re
import sys
from pathlib import Path

import pymupdf

# A page label is a short line made only of digits ("15") or roman numerals ("iv"),
# optionally written as "Page 15" (GAO reports do this).
LABEL_PATTERN = re.compile(r"^(?:Page\s+)?(\d{1,4}|[ivxlc]{1,6})$")
LABEL_SEARCH_LINES = 6  # the label sits near the top, under the running header


def label_of(line):
    """The page label if this line is one ("15", "iv" or "Page 15"), else None."""
    match = LABEL_PATTERN.match(line.strip())
    return match.group(1) if match else None


def find_page_label(text):
    """Return the printed page number found in the first lines of a page, or None."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines[:LABEL_SEARCH_LINES]:
        label = label_of(line)
        if label:
            return label
    return None


def extract_pages(pdf_path):
    pdf_path = Path(pdf_path)
    records = []
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            text = page.get_text()
            records.append({
                "file": pdf_path.name,
                "page_index": page_index,
                "page_label": find_page_label(text),
                "text": text,
            })
    return records


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_docs/NIST.CSWP.29.pdf"
    pages = extract_pages(path)

    print(f"{path}: {len(pages)} pages\n")
    print("index  label   chars  lines")
    for p in pages:
        label = p["page_label"] or "-"
        print(f"{p['page_index']:>5}  {label:<6} {len(p['text']):>6} {p['text'].count(chr(10)):>6}")

    total = sum(len(p["text"]) for p in pages)
    no_label = [p["page_index"] for p in pages if p["page_label"] is None]
    print(f"\ntotal characters: {total}")
    print(f"pages without a label: {no_label}")
