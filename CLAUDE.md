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
4. Evaluation: a hand-written question set with a dev/test split, hit@k and MRR with bootstrap
   intervals, a closed-book baseline, and an LLM judge checked against hand labels (stage 6).

## Tech stack

- Python in a virtual environment (`.venv`)
- `sentence-transformers` with `all-MiniLM-L6-v2` for embeddings (English)
- NumPy for similarity search in stages 1-3; Qdrant (Docker, `qdrant_storage/`) from stage 4
- Anthropic API (Claude) for generation, key in `.env`
- `rank-bm25` for keyword search and a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`), stage 5
- Own LLM judge (`stage6/judge.py`, Claude). Ragas was tried in a separate throwaway venv only (see Environment notes)
- Stage 7 backend: FastAPI + uvicorn + python-multipart, Server-Sent Events for streaming, Qdrant as the index
- Stage 7 frontend (`frontend/`): custom React 19 + TypeScript + Vite + Tailwind 4, Vitest + Testing Library,
  self-hosted fonts (Fraunces, Plus Jakarta Sans). This replaced the earlier Streamlit plan.
- Docker Compose (`docker-compose.yml`, `docker/`): Qdrant, the backend (CPU torch, models baked into the image) and nginx serving the built frontend
- Planned: python-docx

## Learning plan and status

- [x] Stage 0: embeddings and cosine similarity (`experiments/`)
- [x] Stage 1: single-file RAG with Claude (`stage1/rag.py`)
- [x] Stage 2: chunking experiments (size, overlap, paragraph-based splitting)
- [x] Stage 3: real PDFs, parsing, metadata (file, page) for citations
- [x] Stage 4: vector database (Qdrant), approximate vs exact search
- [x] Stage 5: hybrid search (BM25 + vectors), reranking, query rewriting
- [x] Stage 6: evaluation (GAO question set with dev/test split, hit@k and MRR, closed-book baseline, judge, Ragas cross-check)
- [ ] Stage 7: app layer (in progress). Done: API contract and fixtures, citation parser, Qdrant index,
      streaming answers, ingestion and document registry, FastAPI endpoints, startup wiring, React frontend
      (API layer, chat, sidebar, markdown), weak-match guard (7e).
      Docker Compose and a run against the real Qdrant server done. Left: the README's stage 7 notes.

Next up: finish stage 7. The contract is `stage7/api_contract.md` (v0.1, source of truth); recorded SSE
fixtures in `stage7/fixtures/` are read by both the backend tests and the frontend tests. The frontend is
built (typed API layer, chat state reducer, chat screen, documents sidebar, markdown in answers); what is left
is the README's stage 7 notes (design decisions, the 7e result and its caveats, the Docker setup).
`weak_match` is true when the top cross-encoder score is below -5.68 (step 7e, `stage7/calibrate_weak_match.py`;
a first guard: 3 of 4 misses caught on dev + NIST, none of the one GAO miss) and null outside `hybrid_rerank` mode.
`abstained` is true only when the answer starts with "I don't know" (measured: 8 of 12 hand-labelled
abstentions, no false alarms).

Retrieval configuration to build on, decided in stage 6 and written up in README.md: hybrid search (BM25 +
vectors with RRF) then the cross-encoder on the top 30, top 5 chunks to the prompt, the original
question as the query, no query rewriting (it failed its pre-set rule on the test split). The
reranker's edge rests on the dev questions only. Generation was never the failure (70 of 70 right
when the answer chunk was in the prompt); retrieval misses are, and one can read like a real
answer, so keep showing the retrieved chunks and sources in the UI. Numbers: run
`python stage6/evaluate_retrieval.py [--split dev|test|all] [--pool N] [--query original|rewrite|hyde|original+rewrite]`
for retrieval, `stage6/generate.py` then `stage6/judge.py` for answers and grades (cached JSON files
in `stage6/`). Stage 5's `evaluate.py` still reproduces the NIST numbers. Qdrant runs in Docker
(`docker start qdrant`); the stage 5 and 6 scripts do not need it, and the stage 7 app uses an in-memory
Qdrant unless `QDRANT_URL` is set. Untried ideas are listed under "Next" in the README's Stage 6 section
(two-chunk questions, a type-balanced split, document expansion).

### Running stage 7

- Backend (from the project root): `.venv/bin/uvicorn main:build_app --factory --app-dir stage7 --port 8000`.
  Env: `ANTHROPIC_API_KEY` (from `.env`; without it `/api/ask` answers 503), `QDRANT_URL`, `APP_DATA_DIR`
  (default `data`).
- Backend tests: `.venv/bin/python stage7/test_X.py` for each test file (plain asserts, no pytest), and
  `.venv/bin/python stage7/check_fixtures.py`.
- Frontend: `cd frontend && npm run dev` (proxies `/api` to port 8000), `npm test`, `npm run typecheck`,
  `npm run build`.
- Everything in Docker: `docker compose up --build`, then open http://localhost:8080 (key from `.env`; data lives in named
  volumes; `docker compose down -v` deletes it).
- `stage7/try_live.py` runs dev questions end to end and spends real API money (about $0.003 per question).

## Project structure

```
experiments/   small standalone scripts (stage 0)
stage1/        rag.py, the single-file RAG pipeline
stage2/        compare_chunks.py, chunk size comparison (recall@k)
stage3/        PDF pipeline: extract, clean, chunk, compare, inspect, rag_pdf.py
stage4/        Qdrant: load chunks, compare with NumPy, page filter, exact vs HNSW benchmark
stage5/        BM25, hybrid (RRF), reranker, heading prefix, query rewriting; evaluate.py is the yardstick;
               retrieval.py holds the shared helpers
stage6/        GAO evaluation: evaluate_retrieval.py (hit@k, MRR, CIs), closed_book.py, generate.py,
               judge.py / judge_core.py / judge_stress.py, hand_labels.json, Ragas cross-check scripts
stage7/        app backend: api_contract.md, api.py (FastAPI), main.py (startup), index.py (Qdrant + hybrid +
               rerank), answer.py (streaming answers), ingest.py, store.py, citations.py, contract_rules.py,
               fixtures/, test_*.py, try_live.py
frontend/      React app (src/, tests next to the code); prototype/index.html is the static visual reference
docker/         Dockerfiles for the backend and the frontend, nginx.conf; docker-compose.yml is in the project root
sample_docs/   test documents: sample.txt, the NIST CSF 2.0 PDF and the GAO F-35 report (public texts only)
eval/          questions.json (sample.txt), questions_nist.json (NIST PDF), questions_gao.json (GAO PDF,
               30 questions, dev/test split)
README.md      overview, progress checklist, and experiment findings
```

Do not put sample documents in `data/`; that folder is gitignored. It is the app's runtime folder
(uploads, the document registry `documents.json`, caches).

## Conventions

- Everything in the repo is in English: code, comments, docs, commit messages.
- Commit messages: short, imperative, prefixed with the stage when relevant
  (for example "Stage 2: compare chunk sizes").
- Never commit secrets. `.env` is gitignored; `.env.example` holds the template.
- Run scripts from the project root so relative paths work.
- Use only public texts as sample documents.
- The test split of `eval/questions_gao.json` (`id % 3 == 0`) has been used once. Do not tune on it; new
  questions go in dev, and a reference answer must be entailed by its gold chunk.

## Environment notes

- Machine: Intel Mac, so PyTorch is capped at 2.2.2.
- Pinned in `requirements.txt`: `torch==2.2.2`, `numpy<2`,
  `transformers>=4.41,<4.50`, `sentence-transformers>=3.0,<4`.
- Ragas cannot be installed in `.venv`: it pulls LangChain and `huggingface-hub` 2.x, which breaks the
  pinned `transformers`. It was run in a throwaway venv outside the repo (`stage6/ragas_export.py`
  writes its input, `stage6/ragas_check.py` runs there). Do not add it to `requirements.txt`.
- Current `stage1/rag.py` calls Claude directly (model `claude-sonnet-5-5`).
  An optional variant with switchable backends (Ollama or Anthropic via
  `LLM_BACKEND`) exists but is not in use.
