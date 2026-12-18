// Zod schemas for stage7/api_contract.md (v0.1). TypeScript types are derived from them, so the
// runtime check and the compile-time type cannot drift apart. Unknown extra fields are stripped,
// so the server can add fields without breaking an older UI; missing or wrong fields throw.
import { z } from "zod";

export const Mode = z.enum(["hybrid_rerank", "hybrid", "vector"]);

export const Chunk = z.object({
  rank: z.number().int().min(1),
  chunk_id: z.string(),
  document_id: z.string(),
  file: z.string(),
  page_index: z.number().int(),
  page_label: z.string().nullable(),
  page_display: z.string(),
  label: z.string(), // "<file>, <page_display>": the text the model cites
  text: z.string(),
  score: z.number(), // raw value of the last ranking stage, not comparable across modes
  relevance: z.number().min(0).max(1), // for drawing a bar only, never a probability
});
export type Chunk = z.infer<typeof Chunk>;

export const AskRequest = z.object({
  question: z.string().min(1).max(1000),
  document_ids: z.array(z.string()).nullable().optional(),
  mode: Mode.optional(),
  top_k: z.number().int().min(1).max(10).optional(),
  pool: z.number().int().min(10).max(100).optional(),
});
export type AskRequest = z.infer<typeof AskRequest>;

// One schema per SSE event. The `event` field of the frame picks which one applies.
export const StatusData = z.object({ stage: z.enum(["searching", "reranking", "generating"]) });
export const SourcesData = z.object({
  chunks: z.array(Chunk),
  timings_ms: z.object({ retrieval: z.number() }),
});
export const TokenData = z.object({ text: z.string() });
export const CitationData = z.object({ label: z.string(), ranks: z.array(z.number().int()) });
export const DoneData = z.object({
  answer: z.string(),
  cited_ranks: z.array(z.number().int()),
  invented_labels: z.array(z.string()),
  abstained: z.boolean(),
  weak_match: z.boolean().nullable(), // null until calibrated (step 7e)
  highlights: z.array(z.unknown()).nullable(), // null in v0.1
  stop_reason: z.string(), // anything but "end_turn" means the answer may be cut off
  model: z.string(),
  config: z.object({ mode: Mode, top_k: z.number(), pool: z.number() }),
  timings_ms: z.object({ retrieval: z.number(), generation: z.number() }),
  usage: z.object({ input_tokens: z.number(), output_tokens: z.number() }),
});
export const ErrorData = z.object({
  code: z.string(),
  message: z.string(),
  details: z.array(z.object({ field: z.string(), message: z.string() })).optional(),
});

export const StreamEvent = z.discriminatedUnion("event", [
  z.object({ event: z.literal("status"), data: StatusData }),
  z.object({ event: z.literal("sources"), data: SourcesData }),
  z.object({ event: z.literal("token"), data: TokenData }),
  z.object({ event: z.literal("citation"), data: CitationData }),
  z.object({ event: z.literal("done"), data: DoneData }),
  z.object({ event: z.literal("error"), data: ErrorData }),
]);
export type StreamEvent = z.infer<typeof StreamEvent>;
export type DoneData = z.infer<typeof DoneData>;

export const DocumentInfo = z.object({
  id: z.string(),
  name: z.string(),
  type: z.enum(["pdf", "txt", "md"]),
  size_bytes: z.number().int(),
  pages: z.number().int().nullable(),
  chunks: z.number().int().nullable(),
  status: z.enum(["processing", "ready", "failed"]),
  progress: z.number().min(0).max(1),
  stage: z.enum(["extracting", "chunking", "embedding", "storing"]).nullable(),
  error: z.object({ code: z.string(), message: z.string() }).nullable(),
  added_at: z.string(),
});
export type DocumentInfo = z.infer<typeof DocumentInfo>;
export const DocumentList = z.object({ documents: z.array(DocumentInfo) });

export const Health = z.object({
  status: z.string(),
  ready: z.boolean(),
  qdrant: z.enum(["ok", "unreachable"]),
});

// Non-stream errors: { "error": { code, message, details? } }
export const ApiErrorBody = z.object({ error: ErrorData });
