import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Markdown } from "../components/Markdown";
import { fixtures, STREAMS } from "../test/fixtures";
import { StreamEvent } from "../api/schemas";
import { chatReducer, initialChat, type Part } from "./chatReducer";
import { parseAnswer, type Block, type Inline } from "./markdown";

const text = (s: string): Part => ({ kind: "text", text: s });
const cite = (label = "f.pdf, p. 1", ranks = [1]): Part => ({ kind: "citation", label, ranks });
const parse = (parts: Part[] | string, streaming = false) => parseAnswer(typeof parts === "string" ? [text(parts)] : parts, streaming);

/** Parts of a recorded answer, as the reducer builds them. */
function partsOf(name: string): Part[] {
  const state = fixtures[name]!.events.reduce((s, e) => chatReducer(s, { type: "event", event: StreamEvent.parse(e) }), chatReducer(initialChat, { type: "ask", id: "t", question: "q" }));
  return state.turns[0]!.parts;
}

const inlines = (b: Block): Inline[] =>
  b.t === "p" ? b.lines.flat() : b.t === "list" ? b.items.flat(2) : b.t === "h" ? b.c : [];
const walk = (nodes: Inline[]): Inline[] => nodes.flatMap((n) => (n.t === "bold" || n.t === "italic" ? [n, ...walk(n.c)] : [n]));
const countCites = (blocks: Block[]) => blocks.flatMap(inlines).flatMap((n) => walk([n])).filter((n) => n.t === "cite").length;

describe("blocks", () => {
  it("splits paragraphs on blank lines and keeps single line breaks", () => {
    const [a, b] = parse("one\ntwo\n\nthree");
    expect(a).toMatchObject({ t: "p", lines: [[{ s: "one" }], [{ s: "two" }]] });
    expect(b).toMatchObject({ t: "p", lines: [[{ s: "three" }]] });
  });

  it("reads bullet lists, whatever the bullet character", () => {
    const [list] = parse("- a\n* b\n• c");
    expect(list).toMatchObject({ t: "list", ordered: false });
    expect((list as Extract<Block, { t: "list" }>).items).toHaveLength(3);
  });

  it("reads numbered lists and keeps the first number", () => {
    expect(parse("3. x\n4) y")[0]).toMatchObject({ t: "list", ordered: true, start: 3 });
  });

  it("an indented line continues the item above it", () => {
    const [list] = parse("- first\n  more of first\n- second") as [Extract<Block, { t: "list" }>];
    expect(list.items).toHaveLength(2);
    expect(list.items[0]).toHaveLength(2);
  });

  it("reads headings, rules and code blocks", () => {
    expect(parse("## Title")[0]).toMatchObject({ t: "h", level: 2 });
    expect(parse("---")[0]).toEqual({ t: "hr" });
    expect(parse("```\nx = 1 **\n```")[0]).toEqual({ t: "code", text: "x = 1 **" });
    expect(parse("```\nopen block")[0]).toEqual({ t: "code", text: "open block" }); // unclosed fence while streaming
  });

  it("a star followed by a word is not a bullet", () => {
    expect(parse("**Scale:** big")[0]!.t).toBe("p");
    expect(parse("*note* here")[0]!.t).toBe("p");
  });
});

describe("inline", () => {
  it("bold, italic and code", () => {
    const [p] = parse("a **b** *c* `d`") as [Extract<Block, { t: "p" }>];
    expect(p.lines[0]!.map((n) => n.t)).toEqual(["text", "bold", "text", "italic", "text", "code"]);
  });

  it("a citation can sit inside bold text and inside a list item", () => {
    const c = cite();
    const [p] = parse([text("**see "), c, text("**")]) as [Extract<Block, { t: "p" }>];
    expect(p.lines[0]![0]).toMatchObject({ t: "bold", c: [{ t: "text", s: "see " }, { t: "cite", part: c }] });
    const [list] = parse([text("- item "), c, text(".")]) as [Extract<Block, { t: "list" }>];
    expect(list.items[0]![0]!.some((n) => n.t === "cite")).toBe(true);
  });

  it("spaced stars are not italic: 2 * 3 * 4", () => {
    const [p] = parse("2 * 3 * 4") as [Extract<Block, { t: "p" }>];
    expect(p.lines[0]).toEqual([{ t: "text", s: "2 * 3 * 4" }]);
  });

  it("a star before a space cannot open emphasis, even if a closing star follows a word later: 2 * b*c", () => {
    const [p] = parse("2 * b*c") as [Extract<Block, { t: "p" }>];
    expect(p.lines[0]).toEqual([{ t: "text", s: "2 * b*c" }]);
  });

  it("an unclosed ** is literal once the answer is done, and bold while it is streaming", () => {
    const done = parse("a **b", false)[0] as Extract<Block, { t: "p" }>;
    expect(done.lines[0]).toEqual([{ t: "text", s: "a **b" }]);
    const live = parse("a **b", true)[0] as Extract<Block, { t: "p" }>;
    expect(live.lines[0]!.map((n) => n.t)).toEqual(["text", "bold"]);
  });

  it("markup inside code is left alone", () => {
    const [p] = parse("`**x**`") as [Extract<Block, { t: "p" }>];
    expect(p.lines[0]).toEqual([{ t: "code", s: "**x**" }]);
  });
});

describe("with the recorded answers", () => {
  for (const name of STREAMS) {
    it(`${name}: no citation is lost, at any point of the stream`, () => {
      const parts = partsOf(name);
      expect(() => parse(parts)).not.toThrow();
      expect(countCites(parse(parts))).toBe(parts.filter((p) => p.kind === "citation").length);

      // Cut the answer after every character, as a stream would, and parse each prefix.
      const flat = parts.flatMap((p): Part[] => (p.kind === "text" ? [...p.text].map(text) : [p]));
      for (let n = 0; n <= flat.length; n++) {
        const prefix = flat.slice(0, n);
        const merged = prefix.reduce<Part[]>((acc, p) => {
          const last = acc.at(-1);
          if (p.kind === "text" && last?.kind === "text") acc[acc.length - 1] = text(last.text + p.text);
          else acc.push(p);
          return acc;
        }, []);
        expect(countCites(parse(merged, true))).toBe(merged.filter((p) => p.kind === "citation").length);
      }
    });
  }

  it("weak_match_ui has a real bulleted list with bold labels", () => {
    const blocks = parse(partsOf("weak_match_ui"));
    const list = blocks.find((b) => b.t === "list") as Extract<Block, { t: "list" }>;
    expect(list.items).toHaveLength(3);
    expect(list.items[0]![0]![0]).toMatchObject({ t: "bold" });
  });
});

describe("<Markdown>", () => {
  const draw = (parts: Part[], streaming = false) =>
    render(<Markdown parts={parts} streaming={streaming} renderCitation={(p, k) => <button key={k}>{p.label}</button>} />);

  it("draws lists, bold and the citation component", () => {
    const { container, getByRole } = draw([text("Intro\n\n- **A:** one "), cite("f.pdf, p. 2"), text("\n- B")]);
    expect(container.querySelectorAll("ul > li")).toHaveLength(2);
    expect(container.querySelector("strong")?.textContent).toBe("A:");
    expect(getByRole("button", { name: "f.pdf, p. 2" })).toBeInTheDocument();
    expect(container.textContent).not.toContain("**");
  });

  it("shows HTML from the model as text, never as elements", () => {
    const { container } = draw([text('<script>alert(1)</script> <b>x</b> <img src=x onerror=alert(1)>')]);
    expect(container.querySelector("script, b, img")).toBeNull();
    expect(container.textContent).toContain("<script>alert(1)</script>");
  });

  it("puts the caret at the end of the last block only while streaming", () => {
    expect(draw([text("a\n\nb")], true).container.querySelectorAll(".caret")).toHaveLength(1);
    expect(draw([text("a\n\nb")], false).container.querySelectorAll(".caret")).toHaveLength(0);
  });
});
