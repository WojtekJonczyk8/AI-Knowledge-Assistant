// The hook the UI talks to. It owns what a reducer must not: the network request and the
// AbortController. Everything that changes the screen goes through the reducer.
import { useCallback, useEffect, useReducer, useRef } from "react";
import { askStream } from "../api/ask";
import type { AskRequest } from "../api/schemas";
import { chatReducer, initialChat, isActive } from "./chatReducer";

export type AskOptions = Omit<AskRequest, "question">;

export function useChat(fetchFn: typeof fetch = fetch) {
  const [state, dispatch] = useReducer(chatReducer, initialChat);
  const running = useRef<AbortController | null>(null); // set while a request is in flight
  const counter = useRef(0);

  const ask = useCallback(
    async (rawQuestion: string, options: AskOptions = {}) => {
      const question = rawQuestion.trim();
      if (!question || running.current) return; // one question at a time (contract v0.1 is single-turn)

      const controller = new AbortController();
      running.current = controller;
      dispatch({ type: "ask", id: `turn-${++counter.current}`, question });
      try {
        for await (const event of askStream({ question, ...options }, controller.signal, fetchFn)) {
          if (controller.signal.aborted) break;
          dispatch({ type: "event", event });
        }
      } finally {
        if (running.current === controller) running.current = null;
      }
    },
    [fetchFn],
  );

  /** The stop button: mark the turn cancelled first, then abort, which also tells the server to stop generating. */
  const stop = useCallback(() => {
    const controller = running.current;
    if (!controller) return;
    dispatch({ type: "cancel" });
    controller.abort();
  }, []);

  // Leaving the page must not leave a request (and a paid generation) running.
  useEffect(() => () => running.current?.abort(), []);

  const lastTurn = state.turns.at(-1);
  return { turns: state.turns, ask, stop, busy: lastTurn ? isActive(lastTurn) : false };
}
