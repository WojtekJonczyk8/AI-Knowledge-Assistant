import { useEffect, useRef } from "react";
import type { Chunk } from "../api/schemas";

interface Props {
  chunks: Chunk[];
  cited: number[]; // ranks the answer cited
  dimUncited: boolean; // dim the others (not when the answer abstained: then all are "closest matches")
  focus: { ranks: number[]; nonce: number } | null; // set when a citation chip is clicked
  onClose: () => void;
}

/** The evidence: what the model was given. Always available, because a wrong answer can read like a right one. */
export function EvidencePanel({ chunks, cited, dimUncited, focus, onClose }: Props) {
  const refs = useRef(new Map<number, HTMLElement>());

  useEffect(() => {
    const first = focus?.ranks[0];
    if (first !== undefined) refs.current.get(first)?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
  }, [focus]);

  return (
    <aside
      aria-label="Evidence"
      className="fixed inset-x-0 bottom-0 z-20 flex h-[62vh] flex-col rounded-t-[20px] border border-line bg-surface shadow-card lg:static lg:h-auto lg:w-[400px] lg:rounded-none lg:border-y-0 lg:border-r-0 lg:shadow-none"
    >
      <header className="flex items-center justify-between px-[18px] pb-2.5 pt-[18px]">
        <h2 className="font-display text-lg font-semibold tracking-tight">
          Evidence
          <small className="block font-sans text-xs font-normal text-muted">
            The {chunks.length} passages the model was given
          </small>
        </h2>
        <button type="button" onClick={onClose} aria-label="Close evidence" className="rounded-lg px-2 py-1 text-muted hover:text-ink">
          ✕
        </button>
      </header>
      <ol className="grid flex-1 content-start gap-3 overflow-y-auto px-[18px] pb-6 pt-1">
        {chunks.map((c) => {
          const isCited = cited.includes(c.rank);
          const focused = focus?.ranks.includes(c.rank) ?? false;
          return (
            <li
              key={c.rank}
              ref={(el) => {
                if (el) refs.current.set(c.rank, el);
                else refs.current.delete(c.rank);
              }}
              aria-current={focused || undefined}
              className={`animate-rise rounded-card border bg-surface p-3.5 transition ${
                focused ? "border-accent opacity-100 ring-4 ring-accent/30" : "border-line"
              } ${dimUncited && !isCited && !focused ? "opacity-60" : ""}`}
            >
              <div className="mb-2 flex items-center gap-2">
                <span className="grid size-[22px] place-items-center rounded-[7px] bg-accent-soft font-mono text-xs font-bold text-accent-strong">
                  {c.rank}
                </span>
                <span className="min-w-0 flex-1 truncate text-[13px] font-medium">
                  {c.file} · {c.page_display}
                </span>
                {isCited && <span className="rounded-full bg-ok/15 px-2 py-0.5 text-[11px] font-semibold text-ok">cited</span>}
              </div>
              {/* The bar only draws relative strength. It is not a probability (see the contract). */}
              <div className="mb-2.5 h-1 overflow-hidden rounded bg-surface-2" title={`relevance ${c.relevance.toFixed(2)}`}>
                <div
                  className="h-full origin-left animate-grow rounded bg-gradient-to-r from-[#7c7cf2] to-[#b07cf2]"
                  style={{ width: `${Math.round(c.relevance * 100)}%` }}
                />
              </div>
              <p className="whitespace-pre-wrap text-[13.5px] leading-relaxed text-muted">{c.text}</p>
            </li>
          );
        })}
      </ol>
    </aside>
  );
}
