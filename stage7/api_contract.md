# API contract, version 0.1 (draft)

The agreement between the backend (FastAPI) and the frontend (React). Both sides are built
against this file. When it changes, the change is made here first.

Grounded in what the code returns today: a chunk has `file`, `page_index`, `page_label`,
`chunk_index`, `text` (stage 3); the best retrieval is hybrid (BM25 + vectors, RRF) then the
cross-encoder on the top 30, top 5 to the prompt (stage 6); citations in answers are labels like
`[gao-f35.pdf, p. 14]` (stage 3 system prompt).

## Principles

1. **Evidence before answer.** The sources arrive before the first answer token, so the user can see
   what the model was given while it writes.
2. **The server does the parsing.** The client never regexes citation labels out of text; it receives
   structured events.
3. **Nothing invented.** A field the backend cannot compute yet is `null` or absent, never a made-up
   value (see `weak_match`, `highlights`).
4. **Additive changes only** within a major version. Clients ignore unknown fields and unknown event
   types.

## Conventions

- Base path `/api`. JSON, UTF-8, `snake_case` field names.
- Ids are opaque strings. `document_id` is the first 12 hex characters of the SHA-256 of the file
  (uploading the same file twice gives the same document). `chunk_id` is `"<document_id>:<chunk_index>"`.
- Times are ISO 8601 UTC. Durations are integer milliseconds.
- Page display: `page_display` is `"p. 14"` when the page has a printed label, otherwise
  `"pdf page 3"` (1-based). This is exactly what the stage 3 prompt uses in labels.

## Endpoints

| Method and path | Purpose | Success |
|---|---|---|
| `GET /api/health` | Liveness, and whether the models and Qdrant are ready | `200` |
| `GET /api/documents` | List documents | `200` |
| `POST /api/documents` | Upload one file (multipart, field `file`) | `202`, or `200` if the same file already exists |
| `GET /api/documents/{id}` | One document (the client polls this while it is processing) | `200` |
| `DELETE /api/documents/{id}` | Remove a document and its chunks | `204` |
| `POST /api/ask` | Ask a question, answer streamed as server-sent events | `200` stream |

### Document

```json
{
  "id": "a1b2c3d4e5f6",
  "name": "gao-f35.pdf",
  "type": "pdf",
  "size_bytes": 1048576,
  "pages": 36,
  "chunks": 186,
  "status": "ready",
  "progress": 1.0,
  "stage": null,
  "error": null,
  "added_at": "2026-12-18T09:30:00Z"
}
```

- `status`: `processing` | `ready` | `failed`.
- While `processing`: `progress` is 0..1 and `stage` is `extracting` | `chunking` | `embedding` |
  `storing`. `pages` and `chunks` are `null` until known.
- When `failed`: `error` is `{ "code", "message" }`. The document stays listed so the user can
  delete it.
- Upload is asynchronous: `POST` returns `202` with the document in `processing` state.
  The client polls `GET /api/documents/{id}` (about once per second) until it is not `processing`.
- Uploading a file that is already stored (same content hash, so the same `id`) is not an error:
  `POST` returns `200` with the existing document and does nothing else. The client treats `200`
  and `202` alike, since both carry a document. A document in `failed` state is re-processed by a new
  upload of the same file (`202`).

Limits (v0.1): `pdf`, `txt`, `md`; at most 20 MB per file. `docx` is planned.

### Ask request

```json
{
  "question": "How many F-35 parts could not be accounted for?",
  "document_ids": null,
  "mode": "hybrid_rerank",
  "top_k": 5,
  "pool": 30
}
```

| Field | Type | Default | Rules |
|---|---|---|---|
| `question` | string | required | 1 to 1000 characters after trimming |
| `document_ids` | string[] or null | `null` | `null` searches all ready documents; otherwise only these |
| `mode` | enum | `hybrid_rerank` | `hybrid_rerank` \| `hybrid` \| `vector` |
| `top_k` | integer | 5 | 1 to 10, chunks that go into the prompt |
| `pool` | integer | 30 | 10 to 100, candidates the reranker sees; must be at least `top_k`; ignored unless `mode` is `hybrid_rerank` |

The question is used as written, with no rewriting (stage 6 decision). Single-turn: there is no
conversation history in v0.1.

`POST` with `fetch` streaming is used instead of `EventSource`, because `EventSource` only supports `GET`.

## The answer stream

Response `Content-Type: text/event-stream`. Each event is `event: <name>` plus one `data:` line of
JSON, followed by a blank line. Order is fixed:

```
status* -> sources -> (status | token | citation)* -> done
```

with `error` possible at any point (it ends the stream). `status` and `token` may interleave
freely after `sources`.

| Event | When | Data |
|---|---|---|
| `status` | the stage changes | `{ "stage": "searching" \| "reranking" \| "generating" }` |
| `sources` | retrieval finished, before any token | `{ "chunks": [Chunk, ...], "timings_ms": { "retrieval": 640 } }` |
| `token` | a piece of answer text | `{ "text": "Approximately 17,000 " }` |
| `citation` | the model cited a source, in place in the text | `{ "label": "gao-f35.pdf, p. 14", "ranks": [1] }` |
| `done` | generation finished | see below |
| `error` | something failed | `{ "code": "upstream_error", "message": "..." }` |

### Chunk

```json
{
  "rank": 1,
  "chunk_id": "a1b2c3d4e5f6:87",
  "document_id": "a1b2c3d4e5f6",
  "file": "gao-f35.pdf",
  "page_index": 13,
  "page_label": "14",
  "page_display": "p. 14",
  "label": "gao-f35.pdf, p. 14",
  "text": "Our analysis of the contractor records found that ...",
  "score": 6.21,
  "relevance": 0.998
}
```

- `rank` is 1-based, best first. It is the number the UI shows on the card and what `citation.ranks`
  and `done.cited_ranks` refer to.
- `text` is the chunk exactly as it was put in the prompt.
- `score` is the **raw** value of the last ranking stage: the cross-encoder logit in
  `hybrid_rerank` mode (unbounded, can be negative, roughly -11 to +11), the RRF score in
  `hybrid`, the cosine similarity in `vector`. It is only comparable within one request and one
  mode.
- `relevance` is `sigmoid(score)` for the reranker, and a min-max scale over the returned chunks for
  the other modes. **It is for drawing the bar only. It is not a probability** and must not be shown
  as a percentage.

### Citations in the stream

The model writes labels like `[gao-f35.pdf, p. 14]` inside its answer. The server holds back text
from a `[` until the matching `]` (at most 120 characters). If the bracket content equals the label
of a chunk that was in the prompt, the server emits `citation` instead of the bracketed text. Otherwise
it flushes the text as a normal `token`, and the label is reported in `done.invented_labels`.

- `ranks` lists **every** chunk in the prompt with that label, because two chunks can share a page.
  The chip shows the page; clicking it focuses `ranks[0]`.
- The client appends a citation chip at the position of the event; it never parses `token` text for labels.

### done

```json
{
  "answer": "Approximately 17,000 parts, worth about $1.3 billion, could not be accounted for [gao-f35.pdf, p. 14]. ...",
  "cited_ranks": [1, 3],
  "invented_labels": [],
  "abstained": false,
  "weak_match": null,
  "highlights": null,
  "stop_reason": "end_turn",
  "model": "claude-sonnet-5-5",
  "config": { "mode": "hybrid_rerank", "top_k": 5, "pool": 30 },
  "timings_ms": { "retrieval": 640, "generation": 1480 },
  "usage": { "input_tokens": 940, "output_tokens": 150 }
}
```

- `answer` is the full text including the raw labels, for copying and logging. The client renders from
  `token` and `citation` events, not from this field.
- `cited_ranks` are the ranks the answer cited (sorted, unique). Cards not in it are shown dimmed.
- `abstained`: v0.1 heuristic, **true when the answer contains no citation**. It is a heuristic and
  can be wrong: a fluent answer that cites a passage which does not contain the answer (stage 6, Q24)
  is `abstained: false`. This is why the UI always shows the evidence next to the answer (decision 1).
- `weak_match`: `true` / `false` once a threshold has been calibrated on the evaluation set (step
  7e). Until then it is `null`, and the client shows no warning. The client must treat `null` as
  "unknown", never as `false`.
- `highlights`: reserved. When present it is `[{ "rank": 1, "start": 41, "end": 112 }]`, character offsets of
  the most relevant sentence inside `chunks[rank-1].text`. Always `null` in v0.1 (decision 2), so the
  UI highlights nothing and shows the whole passage.
- `stop_reason` other than `end_turn` (for example `max_tokens`) means the answer may be cut off; the
  client shows a notice.

## Errors

Non-stream errors use the HTTP status and this body:

```json
{ "error": { "code": "unsupported_file_type", "message": "Only PDF, TXT and MD files are supported." } }
```

| Code | HTTP | Meaning |
|---|---|---|
| `invalid_request` | 422 | A field is missing or out of range (`details` lists the fields) |
| `unsupported_file_type` | 415 | Not pdf, txt or md |
| `file_too_large` | 413 | Over 20 MB |
| `document_not_found` | 404 | Unknown id, in the path or in `document_ids` |
| `no_documents` | 409 | `/ask` with no ready document in scope |
| `not_ready` | 503 | Models or Qdrant are still starting (see `/api/health`) |
| `upstream_error` | 502 | The LLM provider failed |
| `rate_limited` | 429 | Too many requests (with `Retry-After`) |
| `internal_error` | 500 | A bug on our side |

Once a stream has started, the status is already `200`, so a failure is sent as an `error` event
and the stream ends. A cancelled request (the client aborts the `fetch`) stops generation on the
server.

## How the prototype's fake data maps to this

| Prototype (`SCENARIOS`) | Contract |
|---|---|
| `chunks[].page`, `file` | `page_display`, `file`, `label` |
| `chunks[].score` (0..1) | `relevance` for the bar, `score` kept raw |
| `chunks[].cited` | `done.cited_ranks` |
| `chunks[].mark` (highlighted sentence) | `done.highlights` (`null` in v0.1, so the prototype's `<mark>` is dropped for now) |
| answer parts `{c: 1}` | `citation` events |
| `state: "absent"` | `done.abstained` |
| `state: "weak"` / `WEAK_THRESHOLD` | `done.weak_match` (stays `null` until 7e) |
| `meta` line | `config` + `timings_ms` |
| status steps | `status` events |

## Decisions

1. **"Not in your documents" is a heuristic.** `abstained` is true when the answer has no citation. We keep
   the stage 6 system prompt unchanged, because changing it would invalidate the measured generation
   results and need an evaluation re-run. Known limit: a fluent non-answer that cites (Q24) is not
   caught, which is why the evidence panel is always visible. A later experiment can measure
   how often the heuristic is wrong on the 26 GAO questions.
2. **No sentence highlight in v0.1.** `highlights` is reserved and always `null`. The model cites a chunk,
   not a sentence, and we will not guess. Possible later experiment: the sentence in the cited chunk most
   similar to each answer sentence.
3. **Same file twice returns the existing document** (`200`), see the Document section.

## Still open

- **Conversation history.** Out of scope for v0.1 (single-turn). If it comes later, `ask` gets an optional
  `history` array, and retrieval needs a decision about query rewriting, which stage 6 turned off.

## Next

Shared example payloads (a normal answer, an abstention, a weak match, an error) in `stage7/fixtures/`.
The mock stream in the frontend and the backend tests both read the same files, so the two sides
cannot drift apart silently.
