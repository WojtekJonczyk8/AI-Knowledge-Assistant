// Chat state, as a pure reducer: (state, action) -> new state. No React, no network, so it can be
// tested by replaying recorded streams. A hook will later feed it with the events from readEvents().
//
// One Turn is one question and its answer. The answer is a list of parts, not a string, so that a
// citation can be drawn as a chip in the middle of the text.
import type { Chunk, DoneData, StreamEvent } from "../api/schemas";

export type Phase = "searching" | "reranking" | "generating" | "done" | "error" | "cancelled";
export type Part = { kind: "text"; text: string } | { kind: "citation"; label: string; ranks: number[] };

export interface Turn {
  id: string;
  question: string;
  phase: Phase;
  chunks: Chunk[]; // the evidence: what the model was given. Empty until `sources` arrives.
  retrievalMs: number | null;
  parts: Part[];
  done: DoneData | null; // the final facts (abstained, weak_match, usage...). Only after `done`.
  error: { code: string; message: string } | null;
}

export interface ChatState {
  turns: Turn[];
}

export type ChatAction =
  | { type: "ask"; id: string; question: string }
  | { type: "event"; event: StreamEvent }
  | { type: "cancel" };

export const initialChat: ChatState = { turns: [] };

export const isActive = (t: Turn) => t.phase === "searching" || t.phase === "reranking" || t.phase === "generating";

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case "ask":
      return { turns: [...state.turns, newTurn(action.id, action.question)] };
    case "event":
      return updateLast(state, (t) => applyEvent(t, action.event));
    case "cancel":
      return updateLast(state, (t) => ({ ...t, phase: "cancelled" }));
  }
}

function newTurn(id: string, question: string): Turn {
  return { id, question, phase: "searching", chunks: [], retrievalMs: null, parts: [], done: null, error: null };
}

/** Events and cancel only ever concern the newest turn, and only while it is still running. */
function updateLast(state: ChatState, change: (t: Turn) => Turn): ChatState {
  const last = state.turns.at(-1);
  if (!last || !isActive(last)) return state; // late events after done, error or stop are dropped
  return { turns: [...state.turns.slice(0, -1), change(last)] };
}

function applyEvent(t: Turn, e: StreamEvent): Turn {
  switch (e.event) {
    case "status":
      return { ...t, phase: e.data.stage };
    case "sources":
      return { ...t, chunks: e.data.chunks, retrievalMs: e.data.timings_ms.retrieval };
    case "token": {
      const last = t.parts.at(-1);
      const parts: Part[] =
        last?.kind === "text"
          ? [...t.parts.slice(0, -1), { kind: "text", text: last.text + e.data.text }]
          : [...t.parts, { kind: "text", text: e.data.text }];
      return { ...t, parts };
    }
    case "citation":
      return { ...t, parts: [...t.parts, { kind: "citation", label: e.data.label, ranks: e.data.ranks }] };
    case "done":
      return { ...t, phase: "done", done: e.data };
    case "error":
      return { ...t, phase: "error", error: { code: e.data.code, message: e.data.message } };
  }
}

/** The answer as plain text with [label] markers, the same form the model wrote (for copy). */
export function answerText(t: Turn): string {
  return t.parts.map((p) => (p.kind === "text" ? p.text : `[${p.label}]`)).join("");
}

/**
 * Ranks of the chunks the answer cited. While streaming this is built from the citation events;
 * once `done` arrives the server's list is the truth. Note a citation is a page label, so every
 * chunk on that page counts as cited: it can overstate what the model really used.
 */
export function citedRanks(t: Turn): number[] {
  if (t.done) return t.done.cited_ranks;
  const ranks = new Set<number>();
  for (const p of t.parts) if (p.kind === "citation") p.ranks.forEach((r) => ranks.add(r));
  return [...ranks].sort((a, b) => a - b);
}
