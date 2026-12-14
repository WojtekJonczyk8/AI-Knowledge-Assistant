"""Stage 3, step 10: RAG over the PDF, with file + page citations.

Pipeline: extract pages -> clean -> sentence-aware chunks (each keeps file and
page) -> embed -> retrieve top-k -> ask Claude to answer ONLY from the context
and cite by copying the source label shown above each chunk, for example
[NIST.CSWP.29.pdf, p. 16].

After the answer we check the citations against what was really in the prompt.

Run from the project root:
  python stage3/rag_pdf.py "What does outcome GV.OC-01 say?"
  python stage3/rag_pdf.py --ids 4 6          # use questions from eval/questions_nist.json
"""
import argparse
import json
import re
from pathlib import Path

import anthropic
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from clean_pages import clean_pages
from extract_pages import extract_pages
from sentence_chunks import chunk_pages_by_sentence

load_dotenv()  # reads ANTHROPIC_API_KEY from .env

PDF = "sample_docs/NIST.CSWP.29.pdf"
QUESTIONS = "eval/questions_nist.json"
MODEL = "claude-sonnet-5-5"  # same model as stage1/rag.py
CHUNK_SIZE = 500
OVERLAP = 100
TOP_K = 3

SYSTEM_PROMPT = (
    "Answer only using the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Every context block starts with a source label in square brackets, like "
    "[file.pdf, p. 7]. After each statement, cite the block(s) you used by copying "
    "its label exactly as written, for example [file.pdf, p. 7]."
)

# matches citations like [NIST.CSWP.29.pdf, p. 16] or [NIST.CSWP.29.pdf, pdf page 1]
CITATION = re.compile(r"\[([^\[\]]+?, (?:p\. [^\[\]]+|pdf page \d+))\]")

client = anthropic.Anthropic()


def source_label(chunk):
    """The label shown to the model. Uses the printed page number when there is one."""
    page = f"p. {chunk['page_label']}" if chunk["page_label"] else f"pdf page {chunk['page_index'] + 1}"
    return f"{chunk['file']}, {page}"


def retrieve(question, chunks, vectors, model, k=TOP_K):
    query_vector = model.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ query_vector
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]


def build_prompt(question, retrieved):
    blocks = [f"[{source_label(chunk)}]\n{chunk['text']}" for chunk, _ in retrieved]
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question, retrieved):
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,  # room for the model's own thinking plus a short answer
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, retrieved)}],
    )
    if response.stop_reason == "refusal":
        return f"[the model declined to answer: {response.stop_details}]"
    return "".join(block.text for block in response.content if block.type == "text")


def check_citations(text, retrieved, expected_label=None):
    shown = {source_label(chunk) for chunk, _ in retrieved}
    cited = set(CITATION.findall(text))
    invented = sorted(cited - shown)
    print(f"  citations in answer: {sorted(cited) or 'none'}")
    print(f"  all cited labels were in the prompt: {'yes' if cited and not invented else 'NO'}"
          + (f" (not in prompt: {invented})" if invented else ""))
    if expected_label:
        hit = any(label.endswith(f"p. {expected_label}") for label in cited)
        print(f"  cites the expected page (p. {expected_label}): {'yes' if hit else 'NO'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="*", help="question text")
    parser.add_argument("--ids", type=int, nargs="+", default=[], help="ids from eval/questions_nist.json")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    asked = [(q, None) for q in args.questions]
    if args.ids:
        by_id = {q["id"]: q for q in json.loads(Path(QUESTIONS).read_text(encoding="utf-8"))}
        asked += [(by_id[i]["question"], by_id[i]["page_label"]) for i in args.ids]
    if not asked:
        parser.error("give a question or --ids")

    pages = clean_pages(extract_pages(PDF))
    chunks = chunk_pages_by_sentence(pages, CHUNK_SIZE, OVERLAP)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    print(f"{len(chunks)} chunks ready\n")

    for question, expected in asked:
        retrieved = retrieve(question, chunks, vectors, embedder, args.top_k)
        print("=" * 90)
        print(f"Q: {question}\n")
        print("RETRIEVED (check this first):")
        for chunk, score in retrieved:
            preview = " ".join(chunk["text"].split())[:110]
            print(f"  [{source_label(chunk)}] score={score:.2f}  {preview}...")

        text = answer(question, retrieved)
        print(f"\nANSWER:\n{text}\n")
        print("CITATION CHECK:")
        check_citations(text, retrieved, expected)
        print()


if __name__ == "__main__":
    main()
