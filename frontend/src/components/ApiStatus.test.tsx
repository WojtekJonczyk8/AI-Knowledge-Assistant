import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ApiStatus } from "./ApiStatus";

function stubHealth(body: unknown) {
  vi.stubGlobal("fetch", vi.fn(() => Promise.resolve({ json: () => Promise.resolve(body) })));
}

describe("ApiStatus", () => {
  it("starts in the checking state", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {}))); // never answers
    render(<ApiStatus />);
    expect(screen.getByRole("status")).toHaveTextContent("Checking the API");
  });

  it("shows ready when the API says so", async () => {
    stubHealth({ status: "ok", ready: true, qdrant: "ok" });
    render(<ApiStatus />);
    expect(await screen.findByText("API ready")).toBeInTheDocument();
  });

  it("shows loading while the models are not ready", async () => {
    stubHealth({ status: "ok", ready: false, qdrant: "ok" });
    render(<ApiStatus />);
    expect(await screen.findByText(/loading its models/)).toBeInTheDocument();
  });

  it("shows offline when the request fails", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new Error("network"))));
    render(<ApiStatus />);
    expect(await screen.findByText("API not reachable")).toBeInTheDocument();
  });

  it("treats an unexpected answer as not ready, not as ready", async () => {
    stubHealth("<html>a proxy error page</html>");
    render(<ApiStatus />);
    expect(await screen.findByText(/loading its models/)).toBeInTheDocument();
  });

  it("polls again and notices when the API comes up", async () => {
    const answers = [{ ready: false }, { ready: true }];
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve({ json: () => Promise.resolve(answers.shift() ?? { ready: true }) })));
    render(<ApiStatus intervalMs={20} />);
    expect(await screen.findByText(/loading its models/)).toBeInTheDocument();
    expect(await screen.findByText("API ready")).toBeInTheDocument();
  });
});
