import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import App from "./App";
import { bodyOf, encodeSse, fixtures } from "./test/fixtures";
import { doc, fakeApi } from "./test/fakeApi";

/** One fake backend for the whole app: health, documents (in memory) and ask (a recorded stream). */
function backend(docs = [doc({ id: "a", name: "a.pdf" }), doc({ id: "b", name: "b.pdf" })]) {
  const api = fakeApi(docs);
  const asked: { question: string; document_ids?: string[] | null }[] = [];
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => {
    if (url === "/api/health") return Promise.resolve(new Response(JSON.stringify({ status: "ok", ready: true, qdrant: "ok" })));
    if (url === "/api/ask") {
      asked.push(JSON.parse(init!.body as string));
      return Promise.resolve(new Response(bodyOf(encodeSse(fixtures["answer"]!.events), 500)));
    }
    return api.fn(url, init);
  });
  return { asked };
}

describe("App", () => {
  it("shows the headline and the example questions", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<App />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Ask your documents. See the proof.");
    expect(screen.getAllByRole("button", { name: /F-35/ }).length).toBeGreaterThan(0);
  });

  it("switches the theme from the button", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: "Dark mode" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(screen.getByRole("button", { name: "Light mode" })).toBeInTheDocument();
  });

  it("blocks asking until a document is ready, and says why", async () => {
    backend([]);
    render(<App />);
    const box = await screen.findByRole("textbox", { name: "Your question" });
    await waitFor(() => expect(box).toBeDisabled());
    expect(box).toHaveAttribute("placeholder", "Add a document to start asking questions");
  });

  it("asks across all documents by default (document_ids null)", async () => {
    const { asked } = backend();
    render(<App />);
    await screen.findByRole("checkbox", { name: "Search in a.pdf" });
    await userEvent.type(screen.getByRole("textbox", { name: "Your question" }), "Q?{Enter}");
    await waitFor(() => expect(asked).toHaveLength(1));
    expect(asked[0]).toMatchObject({ question: "Q?", document_ids: null });
  });

  it("a ticked-off document is left out of the question", async () => {
    const { asked } = backend();
    render(<App />);
    await userEvent.click(await screen.findByRole("checkbox", { name: "Search in a.pdf" }));
    await userEvent.type(screen.getByRole("textbox", { name: "Your question" }), "Q?{Enter}");
    await waitFor(() => expect(asked).toHaveLength(1));
    expect(asked[0]!.document_ids).toEqual(["b"]);
  });

  it("blocks asking when every document is unticked", async () => {
    backend([doc({ id: "a", name: "a.pdf" })]);
    render(<App />);
    await userEvent.click(await screen.findByRole("checkbox", { name: "Search in a.pdf" }));
    expect(screen.getByRole("textbox", { name: "Your question" })).toHaveAttribute("placeholder", "Tick at least one document to search in");
  });
});
