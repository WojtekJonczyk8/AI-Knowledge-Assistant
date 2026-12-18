// A small markdown parser for model answers. Pure: parts in, a tree out, no React, so it is easy to test.
//
// The input is the answer as PARTS (text and citation), not one string, because a citation chip
// can sit anywhere: inside a list item, inside bold text. So the parser works on "atoms": a string
// or a citation. Supported: paragraphs, "-" / "*" / "1." lists, # headings, --- rules, ``` code
// blocks, and inline **bold**, *italic* and `code`. Anything else stays plain text. That is enough
// for what the model writes here, and nothing in it can produce HTML.
import type { Part } from "./chatReducer";

export type Cite = Extract<Part, { kind: "citation" }>;
type Atom = string | Cite;

export type Inline =
  | { t: "text"; s: string }
  | { t: "bold" | "italic"; c: Inline[] }
  | { t: "code"; s: string }
  | { t: "cite"; part: Cite };

export type Block =
  | { t: "p"; lines: Inline[][] }
  | { t: "list"; ordered: boolean; start: number; items: Inline[][][] } // item = lines
  | { t: "h"; level: number; c: Inline[] }
  | { t: "code"; text: string }
  | { t: "hr" };

/** `streaming`: the answer is still arriving, so an unclosed ** is shown as bold already. */
export function parseAnswer(parts: Part[], streaming: boolean): Block[] {
  const lines = toLines(parts);
  const blocks: Block[] = [];
  let para: Atom[][] = [];
  let list: Extract<Block, { t: "list" }> | null = null;
  const inline = (atoms: Atom[]) => parseInline(atoms, streaming);
  const endPara = () => {
    if (para.length) blocks.push({ t: "p", lines: para.map(inline) });
    para = [];
  };
  const endList = () => {
    list = null;
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    const first = typeof line[0] === "string" ? line[0] : "";

    if (/^\s*```/.test(first)) {
      endPara();
      endList();
      const body: string[] = [];
      for (i++; i < lines.length && !/^\s*```/.test(typeof lines[i]![0] === "string" ? (lines[i]![0] as string) : ""); i++) {
        body.push(plain(lines[i]!));
      }
      blocks.push({ t: "code", text: body.join("\n") }); // an unclosed fence runs to the end (while streaming)
      continue;
    }
    if (line.every((a) => typeof a === "string" && a.trim() === "")) {
      endPara();
      endList();
      continue;
    }
    const heading = /^(#{1,4})\s+/.exec(first);
    if (heading) {
      endPara();
      endList();
      blocks.push({ t: "h", level: heading[1]!.length, c: inline(strip(line, heading[0].length)) });
      continue;
    }
    if (line.length === 1 && /^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(first)) {
      endPara();
      endList();
      blocks.push({ t: "hr" });
      continue;
    }
    const bullet = /^\s*[-*•]\s+/.exec(first);
    const numbered = /^\s*(\d+)[.)]\s+/.exec(first);
    const marker = bullet ?? numbered;
    if (marker) {
      endPara();
      const ordered = !!numbered;
      if (!list || list.ordered !== ordered) {
        list = { t: "list", ordered, start: numbered ? Number(numbered[1]) : 1, items: [] };
        blocks.push(list);
      }
      list.items.push([inline(strip(line, marker[0].length))]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(first)) {
      list.items.at(-1)!.push(inline(line)); // an indented line continues the item above it
      continue;
    }
    endList();
    para.push(line);
  }
  endPara();
  return blocks;
}

/** Split the parts into lines. A citation stays inside the line it appeared in. */
function toLines(parts: Part[]): Atom[][] {
  const lines: Atom[][] = [[]];
  for (const p of parts) {
    if (p.kind === "citation") {
      lines.at(-1)!.push(p);
      continue;
    }
    const pieces = p.text.split("\n");
    pieces.forEach((piece, k) => {
      if (k > 0) lines.push([]);
      if (piece !== "") lines.at(-1)!.push(piece);
    });
  }
  return lines;
}

/** Drop the first `n` characters of a line (the list or heading marker). */
function strip(line: Atom[], n: number): Atom[] {
  const [head, ...rest] = line;
  const left = (head as string).slice(n);
  return left === "" ? rest : [left, ...rest];
}

const plain = (atoms: Atom[]) => atoms.map((a) => (typeof a === "string" ? a : `[${a.label}]`)).join("");

// ---------- inline ----------
type Tok = { k: "text"; s: string } | { k: "mark"; m: "**" | "*" | "`" } | { k: "cite"; part: Cite };

function parseInline(atoms: Atom[], streaming: boolean): Inline[] {
  const toks: Tok[] = [];
  for (const a of atoms) {
    if (typeof a !== "string") toks.push({ k: "cite", part: a });
    else
      for (const piece of a.split(/(\*\*|\*|`)/)) {
        if (piece === "") continue;
        toks.push(piece === "**" || piece === "*" || piece === "`" ? { k: "mark", m: piece } : { k: "text", s: piece });
      }
  }
  return build(toks, streaming);
}

const tokText = (t: Tok) => (t.k === "text" ? t.s : t.k === "mark" ? t.m : `[${t.part.label}]`);

/** An emphasis mark opens only before a non-space and closes only after one: "2 * 3 * 4" is not italic. */
const canOpen = (toks: Tok[], i: number) => {
  const next = toks[i + 1];
  return !!next && !(next.k === "text" && /^\s/.test(next.s));
};
const canClose = (toks: Tok[], j: number, from: number) => {
  const prev = toks[j - 1];
  return j - 1 > from && !!prev && !(prev.k === "text" && /\s$/.test(prev.s));
};

function build(toks: Tok[], streaming: boolean): Inline[] {
  const out: Inline[] = [];
  const addText = (s: string) => {
    const last = out.at(-1);
    if (last?.t === "text") last.s += s;
    else out.push({ t: "text", s });
  };

  for (let i = 0; i < toks.length; i++) {
    const t = toks[i]!;
    if (t.k === "text") addText(t.s);
    else if (t.k === "cite") out.push({ t: "cite", part: t.part });
    else {
      const opens = t.m === "`" || canOpen(toks, i);
      let close = -1;
      if (opens) {
        for (let j = i + 1; j < toks.length; j++) {
          const c = toks[j]!;
          if (c.k === "mark" && c.m === t.m && (t.m === "`" ? j > i + 1 : canClose(toks, j, i))) {
            close = j;
            break;
          }
        }
      }
      if (close !== -1) {
        const inner = toks.slice(i + 1, close);
        out.push(t.m === "`" ? { t: "code", s: inner.map(tokText).join("") } : { t: t.m === "**" ? "bold" : "italic", c: build(inner, streaming) });
        i = close;
      } else if (opens && streaming && t.m === "**") {
        out.push({ t: "bold", c: build(toks.slice(i + 1), streaming) }); // not closed yet: show it bold, not as asterisks
        break;
      } else addText(t.m); // an unmatched mark is just a character
    }
  }
  return out;
}
