import { useEffect, useRef, useState } from "react";
import { citedRanks } from "../chat/chatReducer";
import { useChat } from "../chat/useChat";
import { AnswerView } from "./AnswerView";
import { Composer } from "./Composer";
import { EvidencePanel } from "./EvidencePanel";

const EXAMPLES = [
  "How many F-35 parts were in maintenance or repair but not entered into the records?",
  "What is the F-35's top speed?",
  "What did GAO recommend to DOD about its parts records?",
];

interface Props {
  fetchFn?: typeof fetch;
  documentIds?: string[] | null; // which documents a question searches; null or undefined = all ready ones
  blockedReason?: string; // when set, asking is off (for example: no document is ready)
}

export function ChatScreen({ fetchFn, documentIds, blockedReason }: Props) {
  const { turns, ask, stop, busy } = useChat(fetchFn);
  const [panelOpen, setPanelOpen] = useState(true);
  const [shownId, setShownId] = useState<string | null>(null); // which turn's evidence; null = the newest
  const [focus, setFocus] = useState<{ ranks: number[]; nonce: number } | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const stick = useRef(true); // follow the stream only while the reader is at the bottom

  const shown = turns.find((t) => t.id === shownId) ?? turns.at(-1);
  const evidenceOpen = panelOpen && !!shown && shown.chunks.length > 0;

  // Keep the newest text in view, unless the reader scrolled up to read.
  useEffect(() => {
    if (stick.current) bottom.current?.scrollIntoView?.({ block: "end" });
  }, [turns]);

  useEffect(() => {
    if (!evidenceOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setPanelOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [evidenceOpen]);

  function send(question: string) {
    setShownId(null); // a new question shows its own evidence
    setPanelOpen(true);
    stick.current = true;
    void ask(question, { document_ids: documentIds ?? null });
  }

  return (
    <div className="flex min-h-0 flex-1">
      <main className="flex min-w-0 flex-1 flex-col">
        <div
          className="flex-1 overflow-y-auto px-4 py-6 sm:px-6"
          onScroll={(e) => {
            const el = e.currentTarget;
            stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className="mx-auto grid max-w-[720px] gap-6">
            {turns.length === 0 ? (
              <section className="pt-[8vh] text-center">
                <h1 className="font-display text-[clamp(32px,4.6vw,46px)] font-semibold leading-[1.08] tracking-tight">
                  Ask your documents.{" "}
                  <span className="bg-gradient-to-r from-[#7c7cf2] to-[#b07cf2] bg-clip-text text-transparent">See the proof.</span>
                </h1>
                <p className="mx-auto mb-7 mt-3 max-w-[460px] text-muted">
                  Answers come only from your files, and every claim points to the passage it came from.
                </p>
                <div className="grid gap-2.5 text-left">
                  {EXAMPLES.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => send(q)}
                      disabled={!!blockedReason}
                      className="rounded-card border border-line bg-surface px-4 py-3.5 text-sm shadow-card transition hover:-translate-y-0.5 hover:border-accent disabled:opacity-50 disabled:hover:translate-y-0 disabled:hover:border-line"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </section>
            ) : (
              turns.map((t) => (
                <section key={t.id} className="grid gap-4" aria-label={t.question}>
                  <p className="animate-rise justify-self-end rounded-[18px_18px_4px_18px] bg-accent px-4 py-2.5 text-white sm:max-w-[85%] dark:text-page">
                    {t.question}
                  </p>
                  <AnswerView
                    turn={t}
                    onShowEvidence={() => {
                      setShownId(t.id);
                      setFocus(null);
                      setPanelOpen(true);
                    }}
                    onCite={(ranks) => {
                      setShownId(t.id);
                      setPanelOpen(true);
                      setFocus({ ranks, nonce: Date.now() });
                    }}
                  />
                </section>
              ))
            )}
            <div ref={bottom} />
          </div>
        </div>
        <Composer busy={busy} onSend={send} onStop={stop} disabledReason={blockedReason} />
      </main>

      {evidenceOpen && shown && (
        <EvidencePanel
          chunks={shown.chunks}
          cited={citedRanks(shown)}
          dimUncited={shown.phase === "done" && !shown.done?.abstained && citedRanks(shown).length > 0}
          focus={focus}
          onClose={() => setPanelOpen(false)}
        />
      )}
    </div>
  );
}
