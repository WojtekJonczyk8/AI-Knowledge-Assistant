// The document endpoints. Every function takes `fetchFn` so tests can pass a fake.
import { ApiError, errorFromResponse } from "./errors";
import { DocumentInfo, DocumentList } from "./schemas";

export const ALLOWED_EXTENSIONS = [".pdf", ".txt", ".md"];
export const MAX_BYTES = 20 * 1024 * 1024; // the same limit as the server: exactly 20 MB is allowed

/** The checks the server makes anyway, done first so the user gets an answer without a 20 MB upload. */
export function checkFile(file: File): ApiError | null {
  const name = file.name.toLowerCase();
  if (!ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext))) {
    return new ApiError("unsupported_file_type", "Only PDF, TXT and MD files are supported.");
  }
  if (file.size > MAX_BYTES) return new ApiError("file_too_large", "The file is larger than 20 MB.");
  return null;
}

async function request(fetchFn: typeof fetch, url: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetchFn(url, init);
  } catch {
    throw new ApiError("network_error", "Could not reach the server.");
  }
  if (!response.ok) throw await errorFromResponse(response);
  return response;
}

export async function listDocuments(fetchFn: typeof fetch = fetch): Promise<DocumentInfo[]> {
  const response = await request(fetchFn, "/api/documents");
  return DocumentList.parse(await response.json()).documents;
}

/** Upload one file. 202 (new) and 200 (already stored) both carry the document. */
export async function uploadDocument(file: File, fetchFn: typeof fetch = fetch): Promise<DocumentInfo> {
  const rejected = checkFile(file);
  if (rejected) throw rejected;
  const form = new FormData();
  form.append("file", file); // the field name is part of the contract; no Content-Type, the browser adds the boundary
  const response = await request(fetchFn, "/api/documents", { method: "POST", body: form });
  return DocumentInfo.parse(await response.json());
}

export async function deleteDocument(id: string, fetchFn: typeof fetch = fetch): Promise<void> {
  await request(fetchFn, `/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
}
