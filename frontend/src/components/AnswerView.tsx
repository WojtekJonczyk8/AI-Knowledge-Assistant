import { useState } from "react";
import type { Chunk } from "../api/schemas";
import { answerText, isActive, type Turn } from "../chat/chatReducer";

interface Props {
  turn: Turn;
  onCite: (ranks: number[]) => void;
  onShowEvidence: () => void;
}

const STEPS = [
  ["searching", "Searching"],
  ["reranking", "Reranking"],
  ["generating", "Writing answer"],
] as const;

export function AnswerView({ turn, onCite, onShowEvidence }: Props) {
  const active = isActive(turn);
  const { done } = turn;
  const hasText = turn.parts.length > 0;

  return (
    <article className="animate-rise grid gap-4" aria-busy={active}>
      {active && <Steps phase={turn.phase} />}
      {active && !hasText && (
        <div className="grid gap-2.5" aria-hidden>
          <div className="h-3.5 w-[90%] animate-shimmer rounded-[7px] bg-gradient-to-r from-surface-2 via-line to-surface-2 bg-[length:200%_100%]" />
          <div className="h-3.5 w-[70%] animate-shimmer rounded-[7px] bg-gradient-to-r from-surface-2 via-line to-surface-2 bg-[length:200%_100%]" />
        </div>
      )}

      {done?.abstained && (
        <Notice icon="⌀" title="Not in your documents">
          The passages in the evidence panel are the closest matches. Check them to see whether the answer is really absent.
        </Notice>
      )}
      {done?.weak_match === true && (
        <Notice icon="△" title="Weak match">
          The best passage scored low. Verify this answer against the sources.
        </Notice>
      )}
      {done && done.stop_reason !== "end_turn" && (
        <Notice icon="△" title="The answer may be cut off">
          The model stopped before it finished ({done.stop_reason}).
        </Notice>
      )}

      {hasText && (
        // Not a live region on purpose: announcing every token would be unusable. The phase line is the status.
        <div className={`whitespace-pre-wrap font-display text-[17px] leading-[1.6] ${turn.phase === "generating" ? "streaming-caret" : ""}`}>
          {turn.parts.map((p, i) =>
            p.kind === "text" ? (
              <span key={i}>{p.text}</span>
            ) : (
              <button
                key={i}
                type="button"
                onClick={() => onCite(p.ranks)}
                title="Show source"
                className="mx-0.5 inline-flex items-center rounded-full border border-transparent bg-accent-soft px-2 py-px align-baseline font-mono text-xs font-semibold text-accent-strong transition hover:-translate-y-px hover:border-accent"
              >
                {chipLabel(p.label, p.ranks, turn.chunks)}
              </button>
            ),
          )}
        </div>
      )}

      {turn.phase === "error" && turn.error && (
        <Notice icon="△" title={hasText ? "The answer was cut short" : "Something went wrong"}>
          {turn.error.message}
        </Notice>
      )}
      {turn.phase === "cancelled" && <p className="text-sm text-muted">Stopped.</p>}

      {!active && (
        <div className="flex flex-wrap items-center gap-2">
          {turn.chunks.length > 0 && (
            <button type="button" onClick={onShowEvidence} className={pill}>
              View evidence ({turn.chunks.length})
            </button>
          )}
          {hasText && <CopyButton text={answerText(turn)} />}
          {done && (
            <span className="font-mono text-xs text-muted">
              {done.config.mode} · top {done.config.top_k} · {seconds(done.timings_ms.retrieval)} search · {seconds(done.timings_ms.generation)} answer
            </span>
          )}
        </div>
      )}
    </article>
  );
}

const pill = "rounded-full border border-line bg-surface px-3 py-1 text-[13px] text-muted transition hover:border-accent hover:text-ink";
const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

/** "p. 11" for the chip: the page part of the label, taken from a chunk that carries it. */
function chipLabel(label: string, ranks: number[], chunks: Chunk[]) {
  const chunk = chunks.find((c) => c.rank === ranks[0]);
  return chunk?.page_display ?? label;
}

function Steps({ phase }: { phase: Turn["phase"] }) {
  const at = STEPS.findIndex(([p]) => p === phase);
  return (
    <div role="status" className="flex flex-wrap items-center gap-2.5 text-[13.5px] text-muted">
      <span className="size-2 animate-pulse-dot rounded-full bg-accent" aria-hidden />
      {STEPS.map(([key, label], i) => (
        <span
          key={key}
          aria-current={i === at ? "step" : undefined}
          className={`rounded-full px-2.5 py-0.5 text-xs ${
            i === at ? "bg-accent-soft font-semibold text-accent-strong" : i < at ? "bg-surface-2 text-ok" : "bg-surface-2"
          }`}
        >
          {label}
        </span>
      ))}
    </div>
  );
}

function Notice({ icon, title, children }: { icon: string; title: string; children: React.ReactNode }) {
  // Amber and neutral on purpose: a weak match is a caution, not an alarm.
  return (
    <div className="flex gap-3 rounded-card border border-warn-line bg-warn-bg p-3 text-sm text-warn-ink">
      <span aria-hidden>{icon}</span>
      <div>
        <b className="block">{title}</b>
        {children}
      </div>
    </div>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className={pill}
      onClick={async () => {
        await navigator.clipboard?.writeText(text).catch(() => {});
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      }}
    >
      {copied ? "Copied" : "Copy"}
    </button>
  );
}
