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
