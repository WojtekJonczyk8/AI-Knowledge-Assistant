import { useRef, useState, type DragEvent } from "react";
import { ALLOWED_EXTENSIONS } from "../api/documents";
import type { DocumentInfo } from "../api/schemas";
import type { useDocuments } from "../hooks/useDocuments";

type Docs = ReturnType<typeof useDocuments>;

const STAGE_LABEL: Record<NonNullable<DocumentInfo["stage"]>, string> = {
  extracting: "Reading the file",
  chunking: "Splitting into passages",
  embedding: "Embedding",
  storing: "Saving",
};

export function DocumentSidebar({ docs, className = "" }: { docs: Docs; className?: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  const pick = (files: FileList | File[] | null) => {
    if (files && files.length > 0) void docs.upload([...files]);
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    pick(e.dataTransfer.files);
  };

  return (
    <aside aria-label="Documents" className={`flex w-72 shrink-0 flex-col gap-4 overflow-y-auto border-r border-line bg-surface p-4 ${className}`}>
      <h2 className="font-display text-lg font-semibold tracking-tight">Documents</h2>

      <button
        type="button"
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={`rounded-card border-2 border-dashed px-3 py-5 text-center text-sm transition ${
          over ? "border-accent bg-accent-soft text-accent-strong" : "border-line text-muted hover:border-accent hover:text-ink"
        }`}
      >
        <b className="block text-ink">Add documents</b>
        Drop files here or click · PDF, TXT, MD · up to 20 MB
      </button>
      {/* The real file input stays hidden; the button above opens it. */}
      <input
        ref={input}
        type="file"
        multiple
        hidden
        data-testid="file-input"
        accept={ALLOWED_EXTENSIONS.join(",")}
        onChange={(e) => {
          pick(e.target.files);
          e.target.value = ""; // so the same file can be chosen again
        }}
      />

      {docs.problems.map((p) => (
        <div key={p.id} role="alert" className="flex gap-2 rounded-card border border-warn-line bg-warn-bg p-2.5 text-[13px] text-warn-ink">
          <span className="flex-1">{p.text}</span>
          <button type="button" aria-label="Dismiss" onClick={() => docs.dismissProblem(p.id)}>
            ✕
          </button>
        </div>
      ))}

      {docs.loadError && <p role="alert" className="text-[13px] text-warn-ink">{docs.loadError}</p>}
      {!docs.loading && !docs.loadError && docs.documents.length === 0 && (
        <p className="text-[13px] text-muted">Nothing here yet. Add a document to start asking questions.</p>
      )}

      <ul className="grid gap-2.5">
        {docs.documents.map((d) => (
          <DocumentItem key={d.id} doc={d} inScope={!docs.excluded.has(d.id)} onToggle={() => docs.toggleScope(d.id)} onRemove={() => docs.remove(d.id)} />
        ))}
      </ul>

      {docs.readyCount > 1 && (
        <p className="text-xs text-muted">
          Searching in {docs.inScopeCount} of {docs.readyCount} documents. Untick one to leave it out.
        </p>
      )}
    </aside>
  );
}

function DocumentItem({ doc, inScope, onToggle, onRemove }: { doc: DocumentInfo; inScope: boolean; onToggle: () => void; onRemove: () => void }) {
  const [confirming, setConfirming] = useState(false);
  const ready = doc.status === "ready";

  return (
    <li className="animate-rise rounded-card border border-line bg-surface-2/50 p-3">
      <div className="flex items-start gap-2.5">
        {ready ? (
          <input
            type="checkbox"
            checked={inScope}
            onChange={onToggle}
            aria-label={`Search in ${doc.name}`}
            className="mt-1 size-4 accent-[var(--accent)]"
          />
        ) : (
          <span className="mt-1 size-4" aria-hidden />
        )}
        <div className="min-w-0 flex-1">
          <b className="block truncate text-[13.5px]" title={doc.name}>{doc.name}</b>
          <small className="text-xs text-muted">
            {ready && `${doc.pages ?? "?"} ${doc.type === "pdf" ? "pages" : "sections"} · ${doc.chunks ?? "?"} passages`}
            {doc.status === "processing" && `${doc.stage ? STAGE_LABEL[doc.stage] : "Waiting"} · ${Math.round(doc.progress * 100)}%`}
            {doc.status === "failed" && "Could not be processed"}
          </small>
        </div>
        {confirming ? (
          <span className="flex gap-1 text-xs">
            <button type="button" onClick={onRemove} className="rounded-md bg-warn-bg px-2 py-1 text-warn-ink" aria-label={`Confirm removing ${doc.name}`}>
              Remove
            </button>
            <button type="button" onClick={() => setConfirming(false)} className="rounded-md px-2 py-1 text-muted">
              Keep
            </button>
          </span>
        ) : (
          <button type="button" onClick={() => setConfirming(true)} aria-label={`Remove ${doc.name}`} className="rounded-md px-1.5 text-muted hover:text-ink">
            ✕
          </button>
        )}
      </div>

      {doc.status === "processing" && (
        <div role="progressbar" aria-label={`Processing ${doc.name}`} aria-valuenow={Math.round(doc.progress * 100)} aria-valuemin={0} aria-valuemax={100} className="mt-2.5 h-1 overflow-hidden rounded bg-surface-2">
          <div className="h-full rounded bg-gradient-to-r from-[#7c7cf2] to-[#b07cf2] transition-[width] duration-500" style={{ width: `${Math.round(doc.progress * 100)}%` }} />
        </div>
      )}
      {doc.status === "failed" && doc.error && <p className="mt-2 text-[13px] text-warn-ink">{doc.error.message}</p>}
    </li>
  );
}
