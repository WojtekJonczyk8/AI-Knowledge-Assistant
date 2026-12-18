# AI-Knowledge-Assistant
Document Intelligence Platform powered by RAG and Large Language Models

Upload documents (PDF, TXT, Markdown), ask questions, and get answers written only from those
documents, streamed word by word, with the source passages (file and page) shown next to the answer.
Built from scratch as a learning project: chunking, embeddings, hybrid search, reranking and
evaluation are all hand-written, and the stage notes below record what was measured along the way.

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) and an Anthropic API key. Run these from the
project root:

```bash
cp .env.example .env          # then open .env and paste your ANTHROPIC_API_KEY
docker compose up --build     # the first build takes about 4 minutes
```

Then open http://localhost:8080, drop a document onto the sidebar, and ask a question. A GAO report
for trying it is in `sample_docs/gao-f35.pdf`; a question it can answer: "How many parts in
maintenance or repair had not been entered into ELMS as of March 2026, and what were they worth?"

- Stop it with `docker compose down`. Your documents are kept in Docker volumes;
  `docker compose down -v` deletes them too.
- Another port: `APP_PORT=9090 docker compose up`.
- A question costs about $0.003 of API usage. Uploading costs nothing (the models run locally).

**What it handles, and what it does not**
- PDF, TXT and MD files up to 20 MB. A scanned PDF (an image without text) cannot be read. DOCX is
  planned, not supported.
- English text: the embedding model is English-only.
- Each question stands alone; there is no conversation memory.
- It was measured on two documents only (see Stage 6 and 7). The evidence panel shows exactly which
  passages the model was given. When an answer looks wrong, check there first: in these tests a wrong
  answer was almost always a retrieval miss, not a model error.

**Develop without Docker**

```bash
# backend (Python 3.12), from the project root
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn main:build_app --factory --app-dir stage7 --port 8000
# frontend, in a second terminal (Node 24); the dev server proxies /api to port 8000
cd frontend && npm install && npm run dev        # http://localhost:5173
```

Tests: `for t in stage7/test_*.py; do .venv/bin/python $t; done` for the backend (plain asserts, no
pytest) and `cd frontend && npm test` for the frontend. Without `QDRANT_URL` the backend keeps vectors
in memory; with a Qdrant server (`docker start qdrant` or any server) set it in `.env`.

The rest of this file is the learning log, stage by stage. Stage 7 describes how the app is built.


## Stage 0
- Related sentences scored ~0.34, unrelated 0.01-0.07.
- Stock sentences matched with zero shared words (semantic, not keyword).
- Absolute scores are low for this model, so use ranking, not fixed thresholds.
- You can use multilingual models for queries in different languages.

## Stage 1
- Answerable questions returned correct answers with chunk citations.
- Reworded questions still found the right chunk, with a slightly lower
  similarity score than the original wording.
- For a question the document can't answer, the model said it didn't know
  instead of guessing.
- Similarity scores are low in absolute terms, so ranking matters more
  than any fixed threshold.
## Stage 2
Compared chunk sizes (20% overlap, top-3) on `sample_docs/sample.txt` with
`eval/questions.json`. Run: `python stage2/compare_chunks.py [--strategy fixed|paragraph] [--top-k N] [--chunk-sizes ...] [--overlap-ratios ...]`.

| chunk size | chunks | strict recall@3 | covered recall@3 |
|---|---|---|---|
| 200 | 24 | 0.50 | 0.50 |
| 500 | 10 | 0.75 | 1.00 |
| 1000 | 5 | 1.00 | 1.00 |

- Strict = the whole source is in one retrieved chunk. Covered = every source
  sentence is fully inside some retrieved chunk.
- 200 chars cut long sentences and missed 2 of 4 questions.
- 500 chars split a two-sentence answer across chunks (covered, not strict).
- Bigger chunks lower the top similarity score (mixed topics).
- For the unanswerable question the top score was 0.54 at 200 chars vs 0.42 at
  1000, close to real hits at small sizes, so a score threshold can't detect it.
- Caveat: the corpus is tiny (5 chunks at 1000), so recall@3 is nearly
  guaranteed there. Repeat on real PDFs in Stage 3.
- MiniLM truncates input at 256 tokens (~1000 chars), which may cut the tail of
  the largest chunks.
- Todo: neighbour-chunk metric, packing short paragraphs / splitting long ones.

### Top-1 retrieval (`--top-k 1`)

| chunk size | strict recall@1 | covered recall@1 |
|---|---|---|
| 200 | 0.50 | 0.50 |
| 500 | 0.75 | 0.75 |
| 1000 | 1.00 | 1.00 |

- At 500 chars "covered" drops from 1.00 (k=3) to 0.75: the two-sentence answer
  only passed at k=3 because its sentences sat in different retrieved chunks.
- 200 chars is unchanged. "Covered" needs each sentence whole inside one chunk,
  so it doesn't credit stitching adjacent chunks and may understate small chunks.
- 1000 chars is still perfect, but the corpus is only 5 chunks, so it is a weak test.

### Overlap comparison (`--overlap-ratios 0 0.1 0.2 0.3`)

Strict / covered recall, 4 scored questions (each step = 0.25).

| chunk size | overlap | k=1 | k=3 |
|---|---|---|---|
| 200 | 0% | 0.50 / 0.50 | 0.50 / 0.50 |
| 200 | 10% | 0.75 / 0.75 | 0.75 / 0.75 |
| 200 | 20% | 0.50 / 0.50 | 0.50 / 0.50 |
| 200 | 30% | 0.25 / 0.25 | 0.50 / 0.50 |
| 500 | 0% | 0.50 / 0.50 | 0.50 / 0.50 |
| 500 | 10% | 0.75 / 0.75 | 0.75 / 0.75 |
| 500 | 20% | 0.75 / 0.75 | 0.75 / 1.00 |
| 500 | 30% | 0.75 / 0.75 | 0.75 / 1.00 |

- No overlap is worst at 500 chars (0.50 vs 0.75 with any overlap).
- At 500 chars 10% is enough for strict recall; 20%+ only adds "covered" at k=3
  (the two-sentence question).
- At 200 chars the results zig-zag (0.50, 0.75, 0.50, 0.25 at k=1): overlap only
  helps when a cut happens to land inside a source sentence, and some sentences
  are longer than 200 chars, so no overlap fits them in one chunk.
- Overlap costs chunks (500 chars: 8 -> 11; 200 chars: 19 -> 27) and adds
  near-duplicates that compete for top-k slots.
- Takeaway: some overlap beats none; the data is too small to pick a ratio.

### Paragraph-based splitting (`--strategy paragraph`)

One chunk per paragraph (split on newlines), no overlap.

| strategy | chunks | chunk length | recall@1 (strict / covered) | recall@3 (strict / covered) |
|---|---|---|---|---|
| fixed 200 | 24 | 19-200 | 0.50 / 0.50 | 0.50 / 0.50 |
| fixed 500 | 10 | 99-500 | 0.75 / 0.75 | 0.75 / 1.00 |
| fixed 1000 | 5 | 499-1000 | 1.00 / 1.00 | 1.00 / 1.00 |
| paragraph | 8 | 354-630 | 1.00 / 1.00 | 1.00 / 1.00 |

- Paragraph chunks are about the size of fixed 500 but end at natural boundaries,
  so no sentence is cut and the two-sentence answer stays together. The top-1
  chunk was correct for every question.
- Fixed 1000 also scored 1.00, but with only 5 chunks, and MiniLM may truncate
  the tail of each one. Paragraph chunks are smaller.
- Unanswerable question: top score 0.46, below real hits (0.55-0.69), a slightly
  clearer gap than with fixed chunks but still not a reliable threshold.
- Caveat: `sample.txt` is the best case (one clean topic per paragraph, no layout
  noise). Real PDFs have headers, mid-sentence line breaks and very long or short
  paragraphs, so retest in Stage 3.

## Stage 3
Real PDF: NIST Cybersecurity Framework 2.0 (32 pages, `sample_docs/NIST.CSWP.29.pdf`),
parsed with PyMuPDF. Scripts are in `stage3/` (run from the project root, in this
order): `extract_pages.py`, `chunk_pages.py`, `clean_pages.py`, `sentence_chunks.py`,
`compare_retrieval.py`, `inspect_retrieval.py`, `rag_pdf.py`. Questions:
`eval/questions_nist.json` (5 answerable + 1 negative, each with file and page),
checked against the PDF by `check_questions.py`. Small exploration scripts are in
`experiments/03_*` and `experiments/04_*`.

**Parsing**
- PyMuPDF returns visual lines, so sentences have hard line breaks in the middle.
  Matching a `source` against text needs whitespace collapsed first.
- The PDF defines no page labels. The printed page number exists only as text:
  roman numerals in the front matter (i-iv), then 1-27. File index = label + 4 in the body.
  Each record keeps both `page_index` (for the machine) and `page_label` (for citations).
- A running header (3 lines) repeats on every body page. It is detected automatically
  as "lines near the top of at least half the pages".
- Tables come out one cell per line, with structure lost (table pages have 67-93
  lines against 25-47 on normal pages).

**Retrieval, strict recall@3 at chunk size 200 / 500 / 1000 (MiniLM, 20% overlap)**

| setup | strict@3 |
|---|---|
| raw text, fixed-size chunks (baseline) | 0.40 / 0.20 / 0.40 |
| header and page number removed, fixed-size | 0.20 / 0.00 / 0.20 |
| header removed, sentence-aware chunks | 0.40 / 0.40 / 0.40 |

- The same method scored 0.75-1.00 on the Solar System text. The sample was a best case.
- Removing the header did not help. It moves every chunk boundary, and with 5 questions
  one flip is 0.20, so the effect is within noise.
- Looking at the retrieved chunks (`inspect_retrieval.py`) showed two different problems:
  - `GV.OC-01` ranked 19th. Other lists of outcomes (`ID.RA-06`, `RC.RP-06`) outscore it:
    the embedding matches the shape of the text, not the exact identifier.
  - The sentence for the paraphrase question was cut between two chunks. The overlap (100
    chars) was shorter than the sentence (about 165).
- Sentence-aware splitting keeps all 5 answers whole in some chunk at every size (fixed-size:
  3, 4 and 5 of 5). After that, every remaining miss is a ranking problem, not a chunking one.
- Limits of the splitter: whole-sentence overlap is often empty when the last sentence is
  longer than the overlap budget; tables still fall back to word-boundary cuts; the bullet
  rules are tuned to this PDF.

**Citations (`rag_pdf.py`)**
- Each chunk keeps `file` and `page_label`. The prompt labels every context block
  `[NIST.CSWP.29.pdf, p. 16]`, and the model is told to cite by copying the label.
  Labels are strings, so `p. iv` works too.
- Checked on two questions only: the answerable one was answered with citations to p. 26 and
  p. 1, and the made-up question ("what fine...") got "I don't know".
- The check verifies that every cited label was in the prompt (catches invented pages). It does
  not verify that the cited chunk supports the claim.
- The top-1 chunk for that question was a glossary entry that also answers it, but the eval
  counts only the p. 1 sentence. Strict recall can undercount valid retrieval, so an eval may
  need several accepted sources per question.

**Next**
- Exact identifiers (`GV.OC-01`): hybrid search with BM25 (Stage 5).
- Ranking misses: reranking, a larger k, query rewriting (Stage 5).
- Tables: not solved. Rebuild rows from `find_tables()` or accept the limitation.
- Eval: accept several sources per question, add more questions, check that citations support
  the claim, for example with an LLM judge (Stage 6).

## Stage 4

Moved the chunk vectors from a NumPy array into Qdrant (Docker, `qdrant/qdrant`, data in
`qdrant_storage/`) and compared exact search with approximate search (HNSW).

**Loading (`load_chunks.py`)**
- Same chunks as `rag_pdf.py` (cleaned, sentence-aware, 500 chars, overlap 100): 177 points in
  the collection `nist_csf` (384 dims, cosine).
- Each point is id + vector + payload (`file`, `page_index`, `page_label`, `chunk_index`, `text`).
  The payload is what makes citations and filters possible without a separate lookup.
- `indexed_vectors=0`: Qdrant builds HNSW only above a size threshold (`indexing_threshold`,
  10000 KB). 177 vectors are about 265 KB, so at this size every search is exact.
- Qdrant's embedded (local) mode only does exact search, so the Docker server is needed to
  use HNSW at all.

**Qdrant vs NumPy (`compare_with_numpy.py`)**
- All 6 NIST questions give the same top-3 chunk ids in the same order. Scores differ by at
  most about 1e-7 (float32 rounding). On this data Qdrant does the same brute-force search we
  wrote ourselves; what it adds is storage, payloads, filters and, at scale, an index.

**Payload filter (`filter_by_page.py`)**
- A filter restricts the pool the search chooses from, and it is applied during the search, so
  we still get k results.
- Q2 (`GV.OC-01`): unfiltered, the answer is not in the top-3. Filtered to page 16 it is rank 2.
  Scores do not change (the lookalike `GV.OC-04` on the same page still wins), only the
  competition does.
- Useful when the scope is known: one file among many, one user's documents (access control),
  a date or version, a page the user picked. It does not improve ranking, and a wrong filter
  fails silently: the search returns the best of whatever is left, however irrelevant.

**Exact vs HNSW (`build_big_collection.py`, `benchmark_hnsw.py`)**
- 177 chunks are too few to see a difference, so `nist_big` holds 100,000 vectors: noisy
  copies of the 177 real ones (noise std 0.025 per dimension, mean cosine to the source chunk
  0.90). Synthetic data: the comparison is valid, the absolute numbers are not those of a real
  corpus.
- 200 queries, top-10, defaults `m=16`, `ef_construct=100`. Index recall = share of the exact
  top-10 that HNSW also returns.

| setting | median ms | p95 ms | recall@10 |
|---|---|---|---|
| exact | 6.6 | 7.7 | 1.000 |
| HNSW `hnsw_ef=10` | 1.9 | 2.7 | 0.894 |
| HNSW `hnsw_ef=32` | 1.9 | 2.4 | 0.990 |
| HNSW `hnsw_ef=64` | 2.0 | 2.5 | 0.998 |
| HNSW `hnsw_ef=128` | 2.0 | 2.3 | 1.000 |
| HNSW `hnsw_ef=256` | 2.3 | 2.7 | 1.000 |

- HNSW is about 3.4x faster at 100k vectors. Exact search grows linearly with the collection,
  HNSW roughly logarithmically, so the gap widens with size.
- `hnsw_ef` is the query-time width of the graph search. At `ef = k` about 1 in 10 true
  neighbours is missed; from `ef=32` recall is 99%, and latency barely moves, so a higher `ef`
  is cheap here.
- Memory: raw vectors 154 MB, the whole container about 410 MB (graph, process and the small
  collection included). The index cost alone was not measured.
- Caveats: one run on a laptop, latency includes a localhost gRPC round trip, and noisy copies
  form easy clusters, so real embeddings may need a higher `ef`.
- This is index recall (HNSW vs exact), not retrieval recall (vs the hand labels). Neither
  Qdrant nor HNSW changes which chunks are semantically closest, so the stage 3 ranking misses
  stay.

**Next**
- Exact identifiers and ranking misses are still open: BM25 and reranking (Stage 5).
- Not done here: payload index on `page_label`, quantization, `on_disk` storage, measuring the
  index memory separately.

## Stage 5

Goal: fix the two stage 3 retrieval problems, exact identifiers (`GV.OC-01` ranked 19th) and
ranking misses. Tried BM25, hybrid search (RRF), a cross-encoder reranker, a section heading
prefix and Claude query rewriting. Everything below is measured on the NIST PDF with
`stage5/evaluate.py`, over 9 answerable questions, so one question is 0.11. Treat differences
of one or two questions as noise.

**Eval changes**
- Added Q7-Q10 to `eval/questions_nist.json`: strong paraphrases that share almost no words
  with their source ("potential client" for "prospective customers", "one-off" for "repeat
  these steps"). Q1-Q6 had been written close to the source wording, which favours keyword
  search.
- Added `also_accepted`: extra sources that count as a correct answer. Inspecting the top
  chunks showed that the labels undercounted: Q1 has the same statement in the Abstract, Q4 in
  a definition and the glossary, and Q7 in the Preface (one word different). Each was checked
  in the PDF. This is a measurement fix, not a retrieval gain: hybrid hit@1 went from 0.33 to
  0.56 with no change to the search.
- Dropped the table of contents (dot-leader lines) before chunking: 177 to 172 chunks. It had
  taken a top-3 slot (Q9) but changed no hit@k.
- Read the top candidates of Q5, Q8, Q9 and Q10 in full for more unlabeled answers; found none
  that I would accept (Q5 has two partial ones, not added). So the remaining misses are real.

**BM25 (`rank-bm25`) and tokenization**
- BM25 scores a chunk by the question words it contains; rare words weigh more. Strong on exact
  words, blind to synonyms.
- Tokenization decides the result. Keeping `gv.oc-01` as one token still failed on Q2 at first:
  in a 177-chunk corpus "what" and "does" have an IDF of about 3 (the identifier has 4.25), and
  a chunk with those two filler words outscored the answer. A small stop-word list fixes it.

**Results, all 9 questions (accepted labels, table of contents dropped, original question)**

| method | hit@1 | hit@3 | hit@10 |
|---|---|---|---|
| vector (MiniLM) | 0.22 | 0.33 | 0.78 |
| BM25 | 0.44 | 0.67 | 0.78 |
| hybrid (RRF, k=60) | 0.56 | 0.67 | 0.78 |
| hybrid + cross-encoder on top 30 | 0.44 | 0.67 | 0.78 |

- Vector and BM25 fail in opposite places. Keyword-style Q1-Q5: BM25 hit@3 1.00, vector 0.40
  (strict labels, the first comparison). Paraphrases Q7-Q10: vector is better (hit@10 0.75
  against 0.50).
- Hybrid (reciprocal rank fusion: `1/(60 + rank)` summed over both rankings) is a hedge, not a
  winner. It ties the best single method at hit@10 and does best on the paraphrases at hit@3,
  but equal weights let a bad vector rank drag a good BM25 hit down (Q1: BM25 rank 1, hybrid
  rank 9 under the old labels). RRF rewards a chunk that is middling in both lists over one
  that is excellent in one.
- Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, hybrid top 30): no gain. It fixed Q5
  (rank 9 to 2) and hurt Q9 (3 to 5) and Q2 (1 to 2). It can only reorder its pool, and Q7 and
  Q8 are never in it. It also does not read identifier codes: for Q2 it put three chunks from
  the same outcome list at the top, because one chunk holds several outcomes.

**What the inspection showed**
- Q7 and Q8 are vocabulary gaps: nothing valid shows up in any top 5. Vector search ranks the
  PROTECT Function chunk first for "protects itself", BM25 finds generic chunks.
- Q9 is right topic, wrong claim: chunks about "Categories" and "Subcategories" outrank the
  sentence that says order and size do not imply priority.
- Embeddings and BM25 cannot tell these apart; that needs a model that reads the claim.

**Section heading prefix (`headings.py`, `--prefix heading`): not adopted**
- Every chunk got a breadcrumb such as `3. Introduction to CSF Profiles and Tiers > 3.1. CSF
  Profiles`, found from bold 12 pt lines, in front of the text that is embedded and indexed.
- Under the old labels hybrid hit@3 rose from 0.56 to 0.78. Under the corrected labels it is
  0.67 to 0.78, and the whole gain is Q5. Hybrid hit@1 fell from 0.56 to 0.33, Q8 got much
  worse (rank 53 to 109). By question: hybrid better on 1, worse on 4. The first result was
  mostly the label undercount, which is why an experiment has to be rerun after the yardstick
  changes.

**Query rewriting with Claude (`rewrite_queries.py`, `--query`)**
- Two generic prompts (they say nothing about the corpus): `rewrite` (a search query in formal
  vocabulary, identifiers kept) and `hyde` (a short passage that would answer the question).
  Results are cached in `stage5/rewrites.json`, one sample each. Vector and BM25 search with
  the new text; the reranker always reads the original question.

| search text | method | hit@1 | hit@3 | hit@10 |
|---|---|---|---|---|
| original question | hybrid | 0.56 | 0.67 | 0.78 |
| rewrite | hybrid | 0.67 | 0.89 | 0.89 |
| rewrite | hybrid + rerank | 0.56 | 0.89 | 0.89 |
| hypothetical passage | hybrid | 0.22 | 0.56 | 0.78 |
| hypothetical passage | hybrid + rerank | 0.56 | 0.78 | 1.00 |
| original + rewrite | hybrid | 0.67 | 0.78 | 0.89 |

- The only change that moved the paraphrases: on Q7-Q10 hybrid hit@3 goes 0.50 to 0.75 (Q7 rank
  34 to 1, Q9 3 to 1; BM25 finds Q10 at rank 1). The rewrite supplies the document's vocabulary
  ("technology-neutral", "sector-agnostic").
- Contamination: Claude knows the NIST CSF from training. Q5's rewrite names `GV.OC-03` and
  Q2's passage quotes the `GV.OC-01` text, so Q1-Q5 are not evidence. Q7-Q10 are cleaner but
  not clean ("technology-neutral" is the CSF's own phrase).
- Failure mode: without a hint about the corpus the rewriter guesses the domain. Q8 became SOC
  2 and ISO 27001, Q10's "profile" a software performance profile. A rewrite also dropped an
  exact word in Q1 (BM25 rank 1 to 11), so keeping the original question next to the rewrite
  is the safer default.
- Not measured: latency and cost of one extra call per question, variation between regenerated
  rewrites, the exact API cost.

**Conclusions and limits**
- On this small set BM25 and hybrid are about equal, the reranker does not earn its cost, and
  the heading prefix did nothing reliable. Rewriting is promising but untested on a fair
  question set.
- Q8 is unsolved by every method except hypothetical passage plus reranker (rank 9).
- 9 questions, several variants compared and the best read off, labels corrected after seeing
  failures: confirm nothing here without new questions (Stage 6).

**Next**
- Stage 6: a larger question set written before looking at results, ideally on a document the
  model has not seen (the contamination above), several accepted sources per question, recall@k
  and an LLM judge.
- Untried: document expansion (Claude writes questions each chunk answers, indexed with the
  chunk), one chunk per outcome in Appendix A for exact identifiers, a corpus description in the
  rewrite prompt, query rewriting cost and latency.


## Stage 6

Goal: measure the pipeline properly. A larger question set written before looking at results,
on a document the model has not seen, with a dev/test split, MRR and confidence intervals, a
closed-book baseline, generation graded by an LLM judge that is itself checked, and a
cross-check with Ragas. Scripts are in `stage6/`; stage 5 helpers were generalized
(`stage5/retrieval.py` takes `pdf`, question file, `split`, `drop_pages`).

**Test document and question set**
- Document: GAO-27-108713, "F-35 PROGRAM: DOD Needs to Strengthen Oversight of Tens of Billions
  of Dollars in Parts" (Nov 2026, 36 pages, about 10,300 words; a US government work that may be
  redistributed), `sample_docs/gao-f35.pdf`. It is dated after the model's training data, so
  the NIST contamination does not apply. Closed-book check below confirms it. 186 chunks.
- `eval/questions_gao.json`: 30 questions, 26 answerable and 4 negative (no answer in the
  report). Types: numeric, paraphrase, explanation, definition, keyword, identifier, date,
  list, false premise, negative. Each has a verbatim `source` quote, a page, optional
  `also_accepted` sources. A script checks every source is on its page and whole inside one chunk.
- Split decided before any evaluation: `test` if `id % 3 == 0` (9 answerable + 1 negative), the
  rest `dev` (17 + 3). The test split was used once, after the configuration was fixed.
- Limits: one author wrote all questions (Claude, from the report), so they follow how it read
  the text; the generator and the judge are the same model; the split by id left most of the
  hard "explanation" questions in dev, so test is easy; sources are OR-alternatives, so there are
  no questions that need two chunks together.

**Making the pipeline handle a second document**
- Page labels are written "Page 4" here, not "4": the label pattern accepts an optional "Page "
  prefix (the NIST extraction output is identical before and after).
- Footnote numbers are glued to the text (`...verification).31 Without`). A full stop followed
  by a footnote marker did not count as a sentence end, so one oversize "sentence" was
  hard-wrapped mid-phrase and one answer sentence was in no chunk. `SENTENCE_END` now accepts
  digits after a word-ending full stop (188 to 186 chunks; the NIST chunks hash is unchanged).
- The PDF breaks lines after hyphens ("F-\n35"). The evaluation matcher normalizes it; retrieval
  still sees "F- 35".
- Not fixed: pages that start mid-sentence, a scanned DOD comment letter with no text, a
  Highlights page that duplicates the findings, a "(Recommendation N)" tag that is split from its
  sentence.

**Metrics** (`stage6/evaluate_retrieval.py`)
- hit@k: the answer chunk is in the top k (the earlier stages called this recall@k). MRR: the
  mean of 1/rank of the first answer chunk. 95% intervals come from resampling the questions
  2,000 times. Recall@k in the strict sense needs "all of these chunks" labels, which our
  OR-alternatives are not.
- Intervals on 17 questions are about +-0.2 and on 9 about +-0.3. When every question succeeds the
  interval collapses to [1.00-1.00]; that is not certainty.

**Retrieval, dev set (17 answerable, original question)**

| method | hit@1 | hit@3 | hit@10 | MRR |
|---|---|---|---|---|
| vector | 0.35 | 0.71 | 0.82 | 0.54 |
| BM25 | 0.35 | 0.47 | 0.76 | 0.47 |
| hybrid (RRF) | 0.41 | 0.65 | 0.88 | 0.57 |
| hybrid + rerank (pool 30) | **0.71** | **0.88** | 0.94 | **0.81** |

- Unlike on NIST the reranker helps here, but on dev only (see the test result below).
- The weak cases, with the answer chunk and the top results read in full, fall into four patterns:
  - Vocabulary gap (Q11, Q7): "complete count of every part" against "wall-to-wall inventory is not
    feasible"; the answer chunk is vector rank 131 and never reaches the reranker.
  - Homogeneous document (Q7, Q10): a third of the chunks are about "F-35 parts records in ELMS";
    the answer is one of six or seven neighbours. Only the cross-encoder separates them.
  - The word "GAO" in the question (Q20): vector search returns the order-form and contact pages.
  - Acronym against expansion (Q17): "accountable property officers" against "APOs".

**Experiments on dev**
- Rerank pool: 30 and 50 are identical; 100 puts Q11 at rank 5 (hit@10 0.94 to 1.00, MRR 0.81
  to 0.82), nothing else moves. 100 is more than half of this corpus, so it does not scale: the
  first stage has to find the candidate.
- Dropping boilerplate pages (cover, contents, DOD letter, acknowledgments, back page; 173
  chunks): no meaningful change, not adopted. My Q20 diagnosis was only partly right: without the
  contact pages other "GAO found..." chunks take their place (vector rank 30 to 22). Dropping
  Highlights too lowers the scores, partly because it holds second accepted sources.
- Query rewriting (same two prompts as stage 5, `stage6/rewrite_queries.py`): hybrid MRR 0.57 to
  0.69 and BM25 hit@10 0.76 to 1.00, Q11 rescued (hybrid rank 77 to 1). It also hurt: Q7 vector
  rank 6 to 93 (the rewrite invented "ALIS", "batch processing"), Q20 30 to 63. After the reranker
  hit@1 stays 0.71. The hypothetical passages (HyDE) invent confident figures ("38 percent",
  "4,862 parts", "six recommendations"). This is the first fair test of rewriting, because the
  model has not seen the report.

**Retrieval, test set (9 answerable). The decision rule was written first:** the shipped
configuration is fixed (hybrid + rerank, pool 30, top 5, original query); rewriting is adopted
only if rerank MRR rises by 0.10 or more and no answer falls from the top 3 to outside the top 10.

| search text | vector MRR | BM25 MRR | hybrid MRR | rerank MRR |
|---|---|---|---|---|
| original | 0.84 | 0.92 | 0.90 | 0.82 |
| rewrite | 0.68 | 0.57 | 0.78 | 0.83 |
| HyDE | 0.63 | 0.61 | 0.79 | 0.82 |
| original + rewrite | 0.78 | 0.73 | 0.90 | 0.83 |

- Rerank MRR +0.01: the rule fails, rewriting stays off. It lowered hybrid and BM25 MRR.
- Test is easy: 7 of 9 questions are rank 1 for every method. The dev advantage of the reranker
  is not confirmed (hit@1 hybrid 0.89, rerank 0.78: one question, Q21), and not contradicted
  either. Pooled over dev and test, rerank hit@1 is 19/26 against 15/26 for hybrid.
- Q24 ("How does GAO sum up the department's progress...") is the one hard test question, another
  vocabulary gap (reference: "minimal progress in attaining and maintaining accountability"):
  vector rank 34, hybrid and rerank 11, BM25 4.

**Closed-book baseline (`closed_book.py`)**
- Claude, no document, "I don't know" allowed: 2 of 17 correct (the DD Form 200 and the textbook
  definition of a wall-to-wall inventory, general knowledge), 14 abstained, 1 wrong (Q1: "1993-1994",
  confidently; the report says November 1996). Negatives: 2 abstained, 1 bluffed (Q28 named
  Lockheed Martin; the report says only "one prime contractor").
- Test split: 1 of 9 correct (Q9, the "disapproved" rating, general DFARS knowledge), 1 wrong
  (Q3: "$1.7 trillion" against the report's "more than $1.9 trillion"), 7 abstained; the negative
  (Q27) got a confident "$75-80 million per aircraft". Combined: 3 of 26 correct, 2 wrong, 21
  abstained, and 2 of 4 negatives were bluffs. Contamination is low, so retrieval gains mean
  something, and the closed-book failures are confident wrong answers, not silence.

**Generation (`generate.py`), graded by hand and by the judge**
- Configs: vector top 5, hybrid + rerank top 5, and "oracle" (only the gold chunk) to separate
  generation from retrieval. Same stage 3 system prompt (answer only from the context, cite the
  source label).

| config | dev correct (17) | test correct (9) | combined |
|---|---|---|---|
| closed-book | 2/17 | 1/9 | 3/26 |
| vector top 5 | 12 | 8 | 20/26 |
| hybrid + rerank top 5 | 16 | 8 | 24/26 |
| oracle | 17 | 9 | 26/26 |

- Whenever the answer chunk was in the prompt the answer was right: 70 of 70 across the three
  configs. Every miss is a retrieval miss, so check retrieval first, as always.
- A miss is not always an abstention. On dev the model said "I don't know" (Q11, Q17, Q20). On
  test Q24 it answered with Highlights-page "challenges" and "deficiencies", cited correctly,
  fluent and not the reference, then hedged in the last line. A user would not know the real
  assessment existed.
- All 8 negative answers (4 questions, 2 configs) abstained. No answer cited a label that was not
  in the prompt (86 answers). The citation check only proves the label was shown, not that the
  passage supports the claim.

**The judge (`judge.py`, `judge_core.py`)**
- One Claude call per answer returns JSON: `label` (correct / wrong / abstain), `supported`
  (every claim is in the context) and a reason. I graded every answer by hand first
  (`hand_labels.json`, written before the judge ran), then compared.
- Agreement 84/86 = 0.98, Cohen's kappa 0.93 (dev 55/57, test 29/29, clear-cut 66/66, borderline
  18/20). The two disagreements are dev answers that hedge and add related facts (Q7, Q10): I said
  wrong, the judge said abstain, and its reading is the more consistent one. The judge flagged one
  unsupported answer in 86 (vector Q7, a causal claim the context does not state).
- Why the agreement overstates: 70 of 86 labels are "correct", the easy class.
- Stress test with planted errors (`judge_stress.py`): 17 corrupted facts and 8 answers swapped
  between questions, all labelled wrong (25/25); 17 correct answers plus one invented sentence, all
  17 flagged unsupported while staying correct; 17 untouched answers raised no false alarm. The
  errors were blunt and hand-written, and the judge saw the reference. Not tested: partly right
  answers, near-miss qualifiers, faithfulness without a reference.
- Parsing failures were real: a judge reply that did not start with a label dropped a question
  from a tally, and a "first label word" rule read "the correct answer is none" as `correct`.
  The grade is now the first line that is exactly one label word, an unparsed reply is reported,
  and the first complete JSON object is read when the judge answers twice.

**Ragas (isolated, 20 rerank answers)**
- Not installed in the project venv: `ragas` 0.4.4 would add 59 packages (LangChain, langgraph,
  openai, datasets) and upgrade `huggingface-hub` to 2.x, while the pinned `transformers` 4.49
  needs `<1.0`. It ran in a throwaway venv outside the repo, fed by `ragas_export.py` /
  `ragas_input.json`, with telemetry off and `max_tokens` raised from its default of 1024
  (Claude's thinking counts toward it and structured output was cut off).
- Faithfulness averaged 0.86 against our 20/20 supported. The three lowest scores I opened were
  artifacts: our `[file, p. N]` citation counted as an unsupported statement, and "I don't know"
  counted as a claim about the answerer. The other seven scores below 1 were not inspected.
- Context recall caught two of my references (Q8, Q10) that asked for more than their gold chunk
  holds (the "$2.5 billion" caveat and the "locations are unknown" bullet are in the neighbouring
  chunk). I narrowed both; recall went from 0.5 and 0.0 to 1.0. It is now 1.0 on 16 of 17, with
  Q11 the real miss, which agrees with the exact label. A reference answer has to be entailed
  by its gold chunk; our exact labels check only the source quote, not the reference.
- Factual correctness scored a correct DD Form 200 answer 0.33: extra true detail counts against
  it, and it has no notion of a correct "I don't know". Skipped after the probe.
- What it adds over our judge is a claim-level faithfulness score; on this task it also costs more
  (about $0.55 for 20 answers, ours about $0.15 for 57).

**Cost of the stage** (about $1.2, some scripts did not log usage): generation $0.22, our judge
$0.24 plus $0.08 stress test, Ragas about $0.55, rewrites, closed-book and re-scores the rest.
A generation call is about $0.0026 (940 input tokens, 150 output).

**Conclusions and limits**
- Stage 7 configuration: hybrid + rerank, pool 30, top 5, original question, no rewriting. The
  reranker's edge rests on the dev questions, rewriting did not pass its rule, and the test set
  was too easy to separate any configuration.
- Retrieval is the bottleneck, not generation, and a retrieval miss can look like a real answer.
- The judge is good enough for clear errors and unsupported claims; its borderline calls
  (hedge plus related facts) are about one in ten and fuzzy.
- 30 questions by one author, a test set that is too easy, one model family for generator and
  judge: treat differences of one or two questions as noise, as in stage 5.

**Next**
- Questions that need two chunks (AND labels, so recall@k in the strict sense), and a split
  balanced by question type.
- A second judge model; faithfulness without a reference.
- Q24-type vocabulary gaps: a corpus description in the rewrite prompt, document expansion (Claude
  writes the questions each chunk answers), a larger candidate pool only with a cheaper reranker.


## Stage 7

Goal: turn the measured pipeline into an app: upload documents, ask, read a streamed answer with
its sources. Built contract first, then the backend, then a custom frontend, then Docker. Code in
`stage7/` (API) and `frontend/` (React); run it with `docker compose up --build` and open
http://localhost:8080. The spec is `stage7/api_contract.md`; the rest of this section is what
the measurements and the bugs taught, not a tour of the code.

**How it is put together**
- Contract first: `stage7/api_contract.md` is the source of truth, and six recorded streams in
  `stage7/fixtures/` are read by both the backend tests and the frontend tests. The passages,
  answers and token counts in them are real (stage 6 data); the scores and timings are made up,
  and each file says so. A checker validates every fixture against the contract.
- Backend: FastAPI. Qdrant holds the vectors and payload (with a per-document filter), BM25 is
  rebuilt in memory when the collection changes, and RRF fusion and the cross-encoder are the
  stage 5/6 code. Answers stream as Server-Sent Events over a `POST` read with `fetch`, because
  `EventSource` cannot send a body. The event order is `status*, sources, (status | token |
  citation)*, done`, with `error` possible at any time.
- Frontend: React, TypeScript, Vite, Tailwind, no UI library. The SSE reader, the chat state
  (a pure reducer) and a small markdown subset are written by hand; the markdown renderer has to
  place a citation chip inside a list item or bold text, which a library does not know about.
- Docker: Qdrant, the backend (CPU-only torch, both models baked into the image, 1.68 GB) and
  nginx serving the built frontend (49 MB) and proxying `/api` with buffering off.

**The evidence is always on screen**
- Stage 6 showed generation was never the failure (70 of 70 right when the answer chunk was in the
  prompt) and that a retrieval miss can read like a real answer. So the UI always shows the
  retrieved chunks next to the answer, marks which ones the answer cited, and does not hide them
  when the answer abstains or the stream fails midway.

**Deciding `abstained`: measure, then choose**
- First idea: "no citation means abstained". Checked on the 86 hand-labelled stage 6 answers it
  caught 0 of the 12 abstentions: the model cites a passage even when it says it does not know.
- Chosen: the answer begins with "I don't know" (a regex). It caught 8 of 12 with no false alarms.
  A broader phrase list caught 12 of 12 with 4 false alarms, but it was fitted on those same
  answers, so it was not taken.
- Known misses: abstentions phrased "The context doesn't say...", and a fluent cited answer to a
  passage that does not contain the answer (Q24). That is why `abstained` is a hint, not a verdict.

**Step 7e: a `weak_match` warning, and why it is only a first guard**
- Question: when the 5 chunks in the prompt miss the answer chunk, is the top cross-encoder score
  lower? `stage7/calibrate_weak_match.py` runs it with no API calls. The decision rule was written
  in the script before any number was seen: ship a threshold only if there are at least 3 misses
  and it flags 2/3 of them while flagging at most 10% of the hits.
- Data: the GAO dev questions plus the NIST set (a different document), pooled because each alone
  had too few misses. The GAO test split was not touched. Result: 22 hits, 4 misses.
- Top-1 score: hits median 6.4 (min -9.2), misses median -7.6 (max -3.8), unanswerable questions 1.4
  to 9.8. The rule gave `weak_match = top-1 score < -5.68`: 3 of 4 misses flagged, 1 of 22 hits.
- Why it is weak: the 3 misses it catches are all NIST; the one GAO miss (Q11, -3.8) is not
  flagged. "3 of 4" has a 95% interval of about 30% to 95%. A threshold of -1.73 would catch all
  four at the same single false alarm, but picking it after seeing the data would defeat the point
  of writing the rule first. Right-topic-but-missing-fact cases (Q28, +9.8) score high and no score
  threshold can see them.
- Shipped anyway as a guard for a reranker that is clearly lost; `null` in the modes whose scores
  are not logits (`hybrid`, `vector`).

**Checking the new code against the old**
- The Qdrant index reproduces stage 6 on the 20 dev questions: hit@1/3/10 and MRR are identical
  in all three modes (hybrid + rerank 0.71 / 0.88 / 0.94 / 0.81). In memory, a few top-10 lists
  differ only by swaps of two identical chunks (177 and 178); on a real server all 20 lists in
  all modes are identical.
- Ingestion of the GAO report through the app gives 36 pages and 186 chunks, the same as stages
  3, 5 and 6.
- A real-server run: upload (about 5 s), restart, `down` and `up` all keep the documents; deleting
  a document returns the collection to exactly its previous point count.

**Bugs the tests found (all fixed)**
- The stage 3 header cleaner removes lines near the top of at least half the pages, so a one or two
  page PDF lost its text and failed as "no text". Now only PDFs of five or more pages are cleaned
  (the threshold is a judgement call).
- A `\r` at the end of one network chunk and a `\n` at the start of the next made the SSE parser
  see a blank line and split one event in two. The parser now holds a trailing `\r` back.
- A slow, old list response could wipe a document that had just been uploaded; list requests are
  now numbered and an older answer never overwrites a newer one.
- Several tests first passed for the wrong reason (a cancel test passed because CPython frees an
  unreferenced generator; a "delete while processing" test passed because the worker died on a
  missing file). After a test passed I broke the code on purpose and checked that it failed; this
  caught each of these.

**Cost**: the live runs for the whole stage were about $0.01 (a question is about $0.003).
Everything else, including the 7e calibration, uses no API calls.

**Limits and open points**
- `cited_ranks` can overstate what the model used: a citation is a page label, so every chunk on
  that page counts as cited. Citing chunk numbers would be exact but changes the stage 6 prompt and
  needs a re-run of the evaluation.
- Single-turn: no conversation history, so a follow-up question gets no memory of the last one.
- `weak_match` and `abstained` are hints. Both miss fluent, cited non-answers.
- No authentication, and the contract's `rate_limited` code is never sent. It is a local app.
- A real model answer through Docker and nginx was tried by hand once and looked fine. The streaming
  through nginx was timed only with a slow fake server (and a control that proves the check can fail),
  not with a measured real answer.
- Markdown covers paragraphs, lists, headings, code and bold/italic; tables and links show as text.

**Next**
- More questions for the weak-match guard, especially GAO misses, before trusting the threshold.
- Chunk-number citations, with an evaluation re-run.
- DOCX upload, the one planned format that is missing.
- The final stage: compare what LangChain or LlamaIndex would have saved over this hand-built
  pipeline.
