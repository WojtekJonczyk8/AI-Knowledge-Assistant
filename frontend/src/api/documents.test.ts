import { describe, expect, it } from "vitest";
import { doc, fakeApi, pdf } from "../test/fakeApi";
import { ApiError } from "./errors";
import { checkFile, deleteDocument, listDocuments, MAX_BYTES, uploadDocument } from "./documents";

describe("checkFile", () => {
  it("accepts pdf, txt and md in any letter case, up to exactly 20 MB", () => {
    for (const name of ["a.pdf", "b.TXT", "c.Md"]) expect(checkFile(pdf(name))).toBeNull();
    expect(checkFile(pdf("big.pdf", MAX_BYTES))).toBeNull();
  });
  it("rejects other types and files over 20 MB", () => {
    expect(checkFile(pdf("a.docx"))?.code).toBe("unsupported_file_type");
    expect(checkFile(pdf("a"))?.code).toBe("unsupported_file_type");
    expect(checkFile(pdf("big.pdf", MAX_BYTES + 1))?.code).toBe("file_too_large");
  });
});

describe("document calls", () => {
  it("lists documents validated against the schema", async () => {
    const api = fakeApi([doc({ id: "a", name: "a.pdf" })]);
    expect((await listDocuments(api.fn)).map((d) => d.id)).toEqual(["a"]);
    const bad = (() => Promise.resolve(new Response(JSON.stringify({ documents: [{ id: 1 }] })))) as unknown as typeof fetch;
    await expect(listDocuments(bad)).rejects.toThrow(); // a body that breaks the contract is not shown as data
  });

  it("uploads the file as multipart field `file`", async () => {
    const api = fakeApi();
    const created = await uploadDocument(pdf("new.pdf"), api.fn);
    expect(created).toMatchObject({ name: "new.pdf", status: "processing" });
    const body = api.calls[0]!.body as FormData;
    expect(body).toBeInstanceOf(FormData);
    expect((body.get("file") as File).name).toBe("new.pdf");
  });

  it("does not send a file the client already knows is wrong", async () => {
    const api = fakeApi();
    await expect(uploadDocument(pdf("x.docx"), api.fn)).rejects.toMatchObject({ code: "unsupported_file_type" });
    expect(api.calls).toHaveLength(0);
  });

  it("returns the existing document when the same file is uploaded again (200)", async () => {
    const api = fakeApi([doc({ id: "a", name: "same.pdf" })]);
    expect((await uploadDocument(pdf("same.pdf"), api.fn)).id).toBe("a");
  });

  it("turns server errors and a dead network into ApiError", async () => {
    await expect(deleteDocument("nope", fakeApi().fn)).rejects.toMatchObject({ code: "document_not_found", status: 404 });
    const dead = (() => Promise.reject(new TypeError("Failed to fetch"))) as unknown as typeof fetch;
    await expect(listDocuments(dead)).rejects.toBeInstanceOf(ApiError);
    await expect(listDocuments(dead)).rejects.toMatchObject({ code: "network_error" });
  });

  it("deletes with the id escaped in the path", async () => {
    const api = fakeApi([doc({ id: "a b", name: "a.pdf" })]);
    await deleteDocument("a b", api.fn);
    expect(api.calls[0]!.url).toBe("/api/documents/a%20b");
    expect(api.docs).toHaveLength(0);
  });
});
