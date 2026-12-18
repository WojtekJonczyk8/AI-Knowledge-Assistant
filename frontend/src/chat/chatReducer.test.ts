import { describe, expect, it } from "vitest";
import { StreamEvent } from "../api/schemas";
import { fixtures, STREAMS } from "../test/fixtures";
import { answerText, chatReducer, citedRanks, initialChat, isActive, type ChatState } from "./chatReducer";

const events = (name: string) => fixtures[name]!.events.map((e) => StreamEvent.parse(e));
const ask = (s: ChatState = initialChat) => chatReducer(s, { type: "ask", id: "t1", question: "Q?" });
const feed = (s: ChatState, evs: StreamEvent[]) => evs.reduce((st, event) => chatReducer(st, { type: "event", event }), s);
const last = (s: ChatState) => s.turns.at(-1)!;

describe("replaying the recorded streams", () => {
  for (const name of STREAMS.filter((n) => n !== "error_midstream")) {
    it(`${name}: ends done, and the parts rebuild the final answer`, () => {
      const turn = last(feed(ask(), events(name)));
      expect(turn.phase).toBe("done");
      expect(answerText(turn)).toBe(turn.done!.answer);
      expect(turn.chunks.length).toBeGreaterThan(0);
      expect(citedRanks(turn)).toEqual(turn.done!.cited_ranks);
    });
  }

  it("keeps the partial text when the stream fails midway", () => {
    const turn = last(feed(ask(), events("error_midstream")));
    expect(turn.phase).toBe("error");
    expect(turn.error?.code).toBe("upstream_error");
    expect(turn.done).toBeNull();
    expect(answerText(turn).length).toBeGreaterThan(0);
    expect(turn.chunks.length).toBeGreaterThan(0); // the evidence stays visible
  });

  it("carries the abstained and weak_match flags from done", () => {
    expect(last(feed(ask(), events("abstain"))).done?.abstained).toBe(true);
    expect(last(feed(ask(), events("weak_match_ui"))).done?.weak_match).toBe(true);
  });
});

describe("during the stream", () => {
  it("follows the phases and merges tokens into one text part", () => {
    const evs = events("answer");
    const upToFirstToken = evs.slice(0, evs.findIndex((e) => e.event === "token") + 2);
    const mid = last(feed(ask(), upToFirstToken));
    expect(isActive(mid)).toBe(true);
    expect(mid.phase).toBe("generating");
    expect(mid.retrievalMs).not.toBeNull();
    expect(mid.parts.filter((p) => p.kind === "text")).toHaveLength(1);
  });

  it("builds cited ranks from citation events before done arrives", () => {
    const evs = events("answer");
    const withoutDone = evs.filter((e) => e.event !== "done");
    expect(citedRanks(last(feed(ask(), withoutDone)))).toEqual([1, 2]);
  });
});

describe("turns", () => {
  it("cancel ends an active turn and later events are ignored", () => {
    const evs = events("answer");
    let s = feed(ask(), evs.slice(0, 4));
    s = chatReducer(s, { type: "cancel" });
    const frozen = last(s);
    expect(frozen.phase).toBe("cancelled");
    s = feed(s, evs.slice(4));
    expect(last(s)).toEqual(frozen);
  });

  it("ignores events after done, and when there is no turn", () => {
    const finished = feed(ask(), events("answer"));
    expect(feed(finished, events("abstain"))).toBe(finished);
    expect(feed(initialChat, events("answer"))).toBe(initialChat);
    expect(chatReducer(initialChat, { type: "cancel" })).toBe(initialChat);
  });

  it("keeps earlier turns untouched when a new question is asked", () => {
    const first = feed(ask(), events("answer"));
    const second = chatReducer(first, { type: "ask", id: "t2", question: "Next?" });
    expect(second.turns).toHaveLength(2);
    expect(second.turns[0]).toBe(first.turns[0]);
    expect(last(second).phase).toBe("searching");
  });

  it("never mutates the previous state", () => {
    const before = ask();
    const snapshot = structuredClone(before);
    feed(before, events("answer"));
    expect(before).toEqual(snapshot);
  });
});
