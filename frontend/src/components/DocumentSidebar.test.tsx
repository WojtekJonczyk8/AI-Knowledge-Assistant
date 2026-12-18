import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { useDocuments } from "../hooks/useDocuments";
import { doc, fakeApi, pdf } from "../test/fakeApi";
import { fixtures } from "../test/fixtures";
import type { DocumentInfo } from "../api/schemas";
import { DocumentSidebar } from "./DocumentSidebar";

function Harness({ api }: { api: ReturnType<typeof fakeApi> }) {
  return <DocumentSidebar docs={useDocuments(api.fn, 20)} />;
}
const setup = (docs: DocumentInfo[] = []) => {
  const api = fakeApi(docs);
  render(<Harness api={api} />);
  return { api, user: userEvent.setup() };
};

describe("DocumentSidebar", () => {
  it("shows a document in each state, from the recorded documents.json", async () => {
    setup(fixtures["documents"]!.documents as DocumentInfo[]);
    expect(await screen.findByText("36 pages · 186 passages")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Search in gao-f35.pdf" })).toBeChecked();
    expect(screen.getByText("Embedding · 55%")).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Processing meeting-notes.md" })).toHaveAttribute("aria-valuenow", "55");
    expect(screen.getByText("No text could be extracted. The PDF looks like a scan.")).toBeInTheDocument();
    // only a ready document can be searched
    expect(screen.queryByRole("checkbox", { name: "Search in scan.pdf" })).toBeNull();
  });

  it("says so when there are no documents", async () => {
    setup();
    expect(await screen.findByText(/Nothing here yet/)).toBeInTheDocument();
  });

  it("uploading shows the file as processing, then ready", async () => {
    const { user } = setup();
    await user.upload(screen.getByTestId("file-input"), pdf("report.pdf"));
    expect(await screen.findByText(/Embedding|Reading the file/)).toBeInTheDocument();
    expect(await screen.findByText("3 pages · 12 passages")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Search in report.pdf" })).toBeInTheDocument();
  });

  it("drag and drop uploads too", async () => {
    setup();
    fireEvent.drop(screen.getByRole("button", { name: /Add documents/ }), { dataTransfer: { files: [pdf("dropped.pdf")] } });
    expect(await screen.findByText("dropped.pdf")).toBeInTheDocument();
  });

  it("shows why a file was refused, and the alert can be dismissed", async () => {
    const { user } = setup();
    await user.upload(screen.getByTestId("file-input"), pdf("broken.pdf"));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("broken.pdf: Only PDF, TXT and MD files are supported.");
    await user.click(within(alert).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("removing asks first: Keep cancels, Remove deletes", async () => {
    const { user, api } = setup([doc({ id: "a", name: "a.pdf" })]);
    await user.click(await screen.findByRole("button", { name: "Remove a.pdf" }));
    await user.click(screen.getByRole("button", { name: "Keep" }));
    expect(screen.getByText("a.pdf")).toBeInTheDocument();
    expect(api.calls.some((c) => c.method === "DELETE")).toBe(false);

    await user.click(screen.getByRole("button", { name: "Remove a.pdf" }));
    await user.click(screen.getByRole("button", { name: "Confirm removing a.pdf" }));
    await waitFor(() => expect(screen.queryByText("a.pdf")).toBeNull());
    expect(api.docs).toHaveLength(0);
  });

  it("the scope line appears with two or more ready documents", async () => {
    const { user } = setup([doc({ id: "a", name: "a.pdf" }), doc({ id: "b", name: "b.pdf" })]);
    expect(await screen.findByText(/Searching in 2 of 2/)).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "Search in a.pdf" }));
    expect(screen.getByText(/Searching in 1 of 2/)).toBeInTheDocument();
  });
});
