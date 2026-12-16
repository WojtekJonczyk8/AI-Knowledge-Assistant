# AI-Knowledge-Assistant
Document Intelligence Platform powered by RAG and Large Language Models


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
