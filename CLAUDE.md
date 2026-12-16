# AI Knowledge Assistant

## Project summary

A **learning project**: build a Retrieval-Augmented Generation (RAG) system from
scratch, end to end. Documents go in, answers with source citations come out.
The goal is to understand each part of the pipeline (chunking, embeddings,
retrieval, prompting, evaluation), not just to ship a working app.

Longer-term vision: a "Document Intelligence Platform" where users upload
documents (PDF, DOCX, TXT, MD) and ask questions answered only from those
documents, with sources (file, page).

## How to work with me (important)

- This is for learning. Explain what code does and why before or while writing it.
- Prefer small, incremental steps over large finished solutions.
- Build from scratch first. Do not introduce LangChain or LlamaIndex until the
  final stage, when we compare what they save us.
- When something goes wrong in RAG, check retrieval first (which chunks reached
  the prompt) before blaming the model.
- Suggest experiments and ways to measure results, and note findings in README.md.

## Pipeline

1. Ingestion: load text, split into overlapping chunks, embed, store vectors.
2. Retrieval: embed the question, find the top-k chunks by cosine similarity.
3. Generation: send chunks and the question to an LLM that answers only from
   the context and cites chunk numbers.
4. Evaluation: a hand-written question set, recall@k, and LLM-as-judge (Ragas).

## Tech stack

- Python in a virtual environment (`.venv`)
- `sentence-transformers` with `all-MiniLM-L6-v2` for embeddings (English)
- NumPy for similarity search in stages 1-3; Qdrant (Docker, `qdrant_storage/`) from stage 4
- Anthropic API (Claude) for generation, key in `.env`
- `rank-bm25` for keyword search and a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`), stage 5
- Planned: python-docx, Ragas, FastAPI, Streamlit, Docker Compose

## Learning plan and status

- [x] Stage 0: embeddings and cosine similarity (`experiments/`)
- [x] Stage 1: single-file RAG with Claude (`stage1/rag.py`)
- [x] Stage 2: chunking experiments (size, overlap, paragraph-based splitting)
- [x] Stage 3: real PDFs, parsing, metadata (file, page) for citations
- [x] Stage 4: vector database (Qdrant), approximate vs exact search
- [x] Stage 5: hybrid search (BM25 + vectors), reranking, query rewriting
- [ ] Stage 6: evaluation (question set in `eval/`, recall@k, Ragas)
- [ ] Stage 7: app layer (FastAPI, streaming, Streamlit UI, Docker)

Next up: stage 6. Evaluation: a larger question set written before looking at results,
ideally on a document the model has not seen (Claude knows the NIST CSF, which contaminated
the query rewriting test), several accepted sources per question (`also_accepted` in
`eval/questions_nist.json` is the start), recall@k, and an LLM judge (Ragas). Stage 5
findings are in README.md: on 9 questions BM25 and hybrid are about equal, the reranker did
not help, the heading prefix was not adopted, query rewriting looks promising but untested
fairly. Run `python stage5/evaluate.py --labels accepted --toc drop [--query rewrite]` for
the current numbers. Qdrant is running in Docker (`docker start qdrant`); the stage 5 scripts
do not need it.

## Project structure

```
experiments/   small standalone scripts (stage 0)
stage1/        rag.py, the single-file RAG pipeline
stage2/        compare_chunks.py, chunk size comparison (recall@k)
stage3/        PDF pipeline: extract, clean, chunk, compare, inspect, rag_pdf.py
stage4/        Qdrant: load chunks, compare with NumPy, page filter, exact vs HNSW benchmark
stage5/        BM25, hybrid (RRF), reranker, heading prefix, query rewriting; evaluate.py is the yardstick
sample_docs/   test documents: sample.txt and the NIST CSF 2.0 PDF (public texts only)
eval/          questions.json (for sample.txt), questions_nist.json (for the PDF)
README.md      overview, progress checklist, and experiment findings
```

Do not put documents in `data/`; that folder is gitignored.

## Conventions

- Everything in the repo is in English: code, comments, docs, commit messages.
- Commit messages: short, imperative, prefixed with the stage when relevant
  (for example "Stage 2: compare chunk sizes").
- Never commit secrets. `.env` is gitignored; `.env.example` holds the template.
- Run scripts from the project root so relative paths work.
- Use only public texts as sample documents.

## Environment notes

- Machine: Intel Mac, so PyTorch is capped at 2.2.2.
- Pinned in `requirements.txt`: `torch==2.2.2`, `numpy<2`,
  `transformers>=4.41,<4.50`, `sentence-transformers>=3.0,<4`.
- Current `stage1/rag.py` calls Claude directly (model `claude-sonnet-5-5`).
  An optional variant with switchable backends (Ollama or Anthropic via
  `LLM_BACKEND`) exists but is not in use.
