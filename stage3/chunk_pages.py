"""Stage 3, step 3: chunk each page separately and keep the page metadata.

We reuse the plain fixed-size splitter from Stage 2 and run it once per page,
so a chunk never crosses a page boundary and always has exactly one page to cite.

Run from the project root:  python stage3/chunk_pages.py [pdf_path]
"""
import sys

from extract_pages import extract_pages  # same folder, so this import works when run as a script

CHUNK_SIZE = 500  # characters
OVERLAP = 100
HEADER = "NIST CSWP 29"  # the running header printed on every body page


# Same splitter as stage1/rag.py and stage2/compare_chunks.py, copied on purpose:
# those files import heavy libraries (sentence-transformers, anthropic).
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


def chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Turn page records into chunk records. Each chunk inherits its page's metadata."""
    chunks = []
    for page in pages:
        for piece in chunk_text(page["text"], chunk_size, overlap):
            chunks.append({
                "file": page["file"],
                "page_index": page["page_index"],
                "page_label": page["page_label"],
                "chunk_index": len(chunks),  # position across the whole document
                "text": piece,
            })
    return chunks


def show(chunk, title):
    print(f"--- {title}: chunk {chunk['chunk_index']}, "
          f"{chunk['file']} page_index={chunk['page_index']} label={chunk['page_label']} "
          f"({len(chunk['text'])} chars) ---")
    print(chunk["text"])
    print()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_docs/NIST.CSWP.29.pdf"
    pages = extract_pages(path)
    chunks = chunk_pages(pages)

    lengths = [len(c["text"]) for c in chunks]
    print(f"{len(pages)} pages -> {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={OVERLAP})")
    print(f"chunk length: min={min(lengths)} max={max(lengths)} avg={sum(lengths) / len(lengths):.0f}")
    print(f"chunks under 100 chars: {sum(1 for n in lengths if n < 100)}")
    print(f"chunks containing the running header '{HEADER}': "
          f"{sum(1 for c in chunks if HEADER in c['text'])}\n")

    def first_chunk_of(page_index):
        return next(c for c in chunks if c["page_index"] == page_index)

    show(first_chunk_of(20), "clean Core page, first chunk")
    show(chunks[first_chunk_of(19)["chunk_index"] + 2], "table page, third chunk")
    # the last chunk of page 5, to see what the end of a page looks like
    last_of_5 = [c for c in chunks if c["page_index"] == 5][-1]
    show(last_of_5, "end of page 5, last chunk")
