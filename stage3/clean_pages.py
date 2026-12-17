"""Stage 3, step 6: remove running headers and page numbers from page text.

A running header is a line that repeats near the top of most pages. We find
those lines automatically (no hard-coded "NIST CSWP 29"), so the same code can
work on other documents. The page number is removed too, because it is already
stored in the `page_label` field and only adds noise to the text.

Run from the project root:  python stage3/clean_pages.py [pdf_path]
"""
import sys
from collections import Counter

from extract_pages import extract_pages, label_of

HEADER_WINDOW = 8        # only the first 8 non-empty lines of a page can be header
HEADER_MIN_SHARE = 0.5   # a line is a header if it shows up on at least half the pages


def top_lines(text):
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return lines[:HEADER_WINDOW]


def find_header_lines(pages):
    """Lines that appear near the top of at least HEADER_MIN_SHARE of the pages."""
    counts = Counter()
    for page in pages:
        counts.update(set(top_lines(page["text"])))
    threshold = len(pages) * HEADER_MIN_SHARE
    return {line for line, n in counts.items() if n >= threshold}


def clean_page_text(text, header_lines, page_label):
    kept = []
    seen = 0  # non-empty lines seen so far
    label_removed = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            seen += 1
        in_window = seen <= HEADER_WINDOW
        if in_window and stripped in header_lines:
            continue
        if in_window and page_label and label_of(stripped) == page_label and not label_removed:
            label_removed = True
            continue
        if not stripped and not kept:  # blank lines left at the very top
            continue
        kept.append(line)
    return "\n".join(kept)


def clean_pages(pages):
    """Return copies of the page records with the header and page number removed."""
    header_lines = find_header_lines(pages)
    return [{**page, "text": clean_page_text(page["text"], header_lines, page["page_label"])}
            for page in pages]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_docs/NIST.CSWP.29.pdf"
    pages = extract_pages(path)
    cleaned = clean_pages(pages)

    print("detected header lines:")
    for line in sorted(find_header_lines(pages)):
        print(f"  {line!r}")

    before = sum(len(p["text"]) for p in pages)
    after = sum(len(p["text"]) for p in cleaned)
    print(f"\ntotal characters: {before} -> {after}  (removed {before - after}, {(before - after) / before:.1%})")

    index = 20
    print(f"\n--- page_index {index} before (first 300 chars) ---")
    print(pages[index]["text"][:300])
    print(f"--- page_index {index} after (first 300 chars) ---")
    print(cleaned[index]["text"][:300])
