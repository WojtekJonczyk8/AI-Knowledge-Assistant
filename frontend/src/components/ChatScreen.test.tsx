// The whole chat screen against the recorded streams: type a question, watch the answer, the notices
// and the evidence panel. Only `fetch` is fake.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { bodyOf, encodeSse, fixtures } from "../test/fixtures";
import { ChatScreen } from "./ChatScreen";

const replay = (name: string) => (() => Promise.resolve(new Response(bodyOf(encodeSse(fixtures[name]!.events), 200)))) as unknown as typeof fetch;

async function askAndWait(name: string, question = "A question?") {
  const user = userEvent.setup();
  render(<ChatScreen fetchFn={replay(name)} />);
  await user.type(screen.getByRole("textbox", { name: "Your question" }), `${question}{Enter}`);
  await screen.findByRole("button", { name: /View evidence/ }); // the action row appears when the turn ends
  return user;
}

describe("ChatScreen", () => {
  it("starts with examples, and clicking one asks it", async () => {
    const user = userEvent.setup();
    render(<ChatScreen fetchFn={replay("answer")} />);
    expect(screen.getByRole("heading", { level: 1 })).toBeInTheDocument();
    await user.click(screen.getAllByRole("button", { name: /F-35/ })[0]!);
    expect(await screen.findByRole("button", { name: /View evidence/ })).toBeInTheDocument();
  });

  it("shows a streamed answer with citation chips, and cited evidence", async () => {
    await askAndWait("answer");
    expect(within(screen.getByRole("article")).getByText(/17,000 parts into ELMS/)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "p. 11" }).length).toBeGreaterThan(0);
    const panel = screen.getByRole("complementary", { name: "Evidence" });
    const cards = within(panel).getAllByRole("listitem");
    expect(cards).toHaveLength(5);
    expect(within(cards[0]!).getByText("cited")).toBeInTheDocument();
    expect(within(cards[4]!).queryByText("cited")).toBeNull();
    expect(screen.queryByText("Not in your documents")).toBeNull();
    expect(screen.queryByText("Weak match")).toBeNull();
  });

  it("a click on a citation chip focuses its evidence card", async () => {
    const user = await askAndWait("answer");
    await user.click(screen.getAllByRole("button", { name: "p. 11" })[0]!);
    const cards = within(screen.getByRole("complementary", { name: "Evidence" })).getAllByRole("listitem");
    expect(cards[0]).toHaveAttribute("aria-current", "true"); // rank 1
    expect(cards[1]).toHaveAttribute("aria-current", "true"); // rank 2 is on the same page
    expect(cards[2]).not.toHaveAttribute("aria-current");
  });

  it("tells the reader when the answer is not in the documents, and does not dim the evidence", async () => {
    await askAndWait("abstain");
    expect(screen.getByText("Not in your documents")).toBeInTheDocument();
    const cards = within(screen.getByRole("complementary", { name: "Evidence" })).getAllByRole("listitem");
    expect(cards.every((c) => !c.className.includes("opacity-60"))).toBe(true);
  });

  it("warns about a weak match", async () => {
    await askAndWait("weak_match_ui");
    expect(screen.getByText("Weak match")).toBeInTheDocument();
  });

  it("keeps the partial answer and the evidence when the stream fails", async () => {
    await askAndWait("error_midstream");
    expect(screen.getByText("The answer was cut short")).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: "Evidence" })).toBeInTheDocument();
  });

  it("Enter sends, Shift+Enter does not, and the send button is off for an empty box", async () => {
    let calls = 0;
    const f = (() => {
      calls++;
      return Promise.resolve(new Response(bodyOf(encodeSse(fixtures["answer"]!.events), 200)));
    }) as unknown as typeof fetch;
    const user = userEvent.setup();
    render(<ChatScreen fetchFn={f} />);
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    const box = screen.getByRole("textbox", { name: "Your question" });
    await user.type(box, "line one{Shift>}{Enter}{/Shift}line two");
    expect(box).toHaveValue("line one\nline two");
    expect(calls).toBe(0);
    await user.type(box, "{Enter}");
    await waitFor(() => expect(calls).toBe(1));
    expect(box).toHaveValue("");
  });

  it("the stop button ends a running answer as Stopped", async () => {
    const hang = ((_u: string, init: RequestInit) => {
      const body = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(new TextEncoder().encode(encodeSse(fixtures["answer"]!.events.slice(0, 2))));
          init.signal?.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
        },
      });
      return Promise.resolve(new Response(body));
    }) as unknown as typeof fetch;
    const user = userEvent.setup();
    render(<ChatScreen fetchFn={hang} />);
    await user.type(screen.getByRole("textbox", { name: "Your question" }), "Q?{Enter}");
    await user.click(await screen.findByRole("button", { name: "Stop" }));
    expect(await screen.findByText("Stopped.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument();
  });

  it("Escape closes the evidence panel and View evidence opens it again", async () => {
    const user = await askAndWait("answer");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("complementary", { name: "Evidence" })).toBeNull();
    await user.click(screen.getByRole("button", { name: /View evidence/ }));
    expect(screen.getByRole("complementary", { name: "Evidence" })).toBeInTheDocument();
  });
});
