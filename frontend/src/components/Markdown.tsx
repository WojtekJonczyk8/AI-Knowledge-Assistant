import type { ReactNode } from "react";
import type { Part } from "../chat/chatReducer";
import { parseAnswer, type Block, type Cite, type Inline } from "../chat/markdown";

interface Props {
  parts: Part[];
  streaming: boolean; // adds the blinking caret at the end of the last block
  renderCitation: (part: Cite, key: number) => ReactNode;
}

/** Draws the tree from parseAnswer as React elements. Text goes in as text, never as HTML. */
export function Markdown({ parts, streaming, renderCitation }: Props) {
  const blocks = parseAnswer(parts, streaming);
  const caret = <span className="caret" aria-hidden />;

  const inline = (nodes: Inline[]): ReactNode[] =>
    nodes.map((n, i) => {
      switch (n.t) {
        case "text":
          return n.s;
        case "bold":
          return <strong key={i} className="font-semibold">{inline(n.c)}</strong>;
        case "italic":
          return <em key={i}>{inline(n.c)}</em>;
        case "code":
          return <code key={i} className="rounded bg-surface-2 px-1 font-mono text-[0.85em]">{n.s}</code>;
        case "cite":
          return renderCitation(n.part, i);
      }
    });
  // Lines of one paragraph are separated by a line break, as the model wrote them.
  const lines = (ls: Inline[][], tail?: ReactNode) =>
    ls.map((l, i) => (
      <span key={i}>
        {i > 0 && <br />}
        {inline(l)}
        {i === ls.length - 1 && tail}
      </span>
    ));

  const block = (b: Block, i: number, last: boolean): ReactNode => {
    const tail = last && streaming ? caret : undefined;
    switch (b.t) {
      case "p":
        return <p key={i}>{lines(b.lines, tail)}</p>;
      case "h":
        return (
          <h3 key={i} className={`font-semibold tracking-tight ${b.level <= 2 ? "text-xl" : "text-lg"}`}>
            {inline(b.c)}
            {tail}
          </h3>
        );
      case "list": {
        const Tag = b.ordered ? "ol" : "ul";
        return (
          <Tag key={i} start={b.ordered ? b.start : undefined} className={`grid gap-1.5 pl-6 ${b.ordered ? "list-decimal" : "list-disc"} marker:text-muted`}>
            {b.items.map((item, k) => (
              <li key={k}>{lines(item, last && k === b.items.length - 1 ? tail : undefined)}</li>
            ))}
          </Tag>
        );
      }
      case "code":
        return (
          <pre key={i} className="overflow-x-auto rounded-card bg-surface-2 p-3 font-mono text-[13px] leading-relaxed">
            {b.text}
          </pre>
        );
      case "hr":
        return <hr key={i} className="border-line" />;
    }
  };

  return (
    <div className="grid gap-3 font-display text-[17px] leading-[1.6]">
      {blocks.map((b, i) => block(b, i, i === blocks.length - 1))}
    </div>
  );
}
