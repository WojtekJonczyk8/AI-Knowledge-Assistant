"""Print the raw text PyMuPDF extracts from chosen PDF pages.

Run from the project root:
  python experiments/04_pdf_print_pages.py [pdf_path] [page_index ...]

Page indexes are counted from 0. Nothing is cleaned up: this is exactly what
the parser returns, so we can see line breaks, headers and table layout.
"""
import sys

import pymupdf

MAX_CHARS = 1700  # keep the output readable; set to None to print everything

pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample_docs/NIST.CSWP.29.pdf"
pages = [int(a) for a in sys.argv[2:]] or [0, 19, 20]

doc = pymupdf.open(pdf_path)

for i in pages:
  text = doc[i].get_text()  # plain text: one string, lines separated by "\n"
  print(f"=== page index {i}  ({len(text)} chars, {text.count(chr(10))} lines) ===")
  print(text if MAX_CHARS is None else text[:MAX_CHARS])
  if MAX_CHARS is not None and len(text) > MAX_CHARS:
    print(f"... [{len(text) - MAX_CHARS} more chars]")
  print()
