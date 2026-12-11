import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, Loader2, Table2, Trash2, UploadCloud } from "lucide-react";
import { deleteDocument, listDocuments, uploadDocuments } from "../api";

export default function DocumentPanel({ disabled }) {
  const [docs, setDocs] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [drag, setDrag] = useState(false);
  const inputRef = useRef(null);

  const refresh = useCallback(() => listDocuments().then(setDocs).catch((e) => setError(e.message)), []);
  useEffect(() => {
    refresh();
  }, [refresh]);

  const upload = async (files) => {
    if (!files?.length) return;
    setBusy(true);
    setError(null);
    try {
      await uploadDocuments(Array.from(files));
      await refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  const remove = async (id) => {
    try {
      await deleteDocument(id);
      await refresh();
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="rounded-panel border border-line bg-white p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-[13px] font-semibold text-ink">Knowledge sources</h2>
        <span className="text-xs text-ink-muted">
          {docs.length} {docs.length === 1 ? "file" : "files"}
        </span>
      </div>

      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        onKeyDown={(e) => {
          if (!disabled && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          upload(e.dataTransfer.files);
        }}
        onClick={() => !disabled && inputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-4 py-5 text-center transition ${
          drag ? "border-accent bg-accent-soft" : "border-line-strong bg-paper/60 hover:border-accent-line hover:bg-accent-soft/60"
        } ${disabled ? "pointer-events-none opacity-50" : ""}`}
      >
        {busy ? (
          <Loader2 className="animate-spin text-accent" size={20} />
        ) : (
          <UploadCloud className="text-ink-muted" size={20} />
        )}
        <p className="mt-2 text-[13px] font-medium text-ink-soft">
          {busy ? "Processing and embedding…" : "Drop files here or click to upload"}
        </p>
        <p className="mt-0.5 text-xs text-ink-muted">PDF, DOCX, TXT, MD, CSV, XLSX · up to 25 MB each, 10 at a time</p>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.md,.csv,.xlsx"
          className="hidden"
          onChange={(e) => upload(e.target.files)}
        />
      </div>

      {error && (
        <p className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</p>
      )}

      <ul className="mt-3 max-h-44 divide-y divide-line overflow-y-auto">
        {docs.map((d) => (
          <li key={d.id} className="group flex items-center gap-2.5 py-2 text-xs">
            {d.kind === "data" ? (
              <Table2 size={15} className="shrink-0 text-emerald-600" />
            ) : (
              <FileText size={15} className="shrink-0 text-accent" />
            )}
            <span className="truncate font-medium text-ink-soft" title={d.filename}>
              {d.filename}
            </span>
            <span className="ml-auto shrink-0 tabular-nums text-ink-muted">
              {d.kind === "text"
                ? `${d.summary.chunks} chunks`
                : `${d.summary.tables.reduce((a, t) => a + t.rows, 0)} rows`}
            </span>
            <button
              onClick={() => remove(d.id)}
              disabled={disabled}
              className="rounded p-1 text-ink-faint transition hover:bg-rose-50 hover:text-rose-600 disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-transparent disabled:hover:text-ink-faint"
              title={disabled ? "Unavailable while a run is active" : "Delete"}
              aria-label={`Delete ${d.filename}`}
            >
              <Trash2 size={14} />
            </button>
          </li>
        ))}
        {docs.length === 0 && (
          <li className="py-2 text-xs text-ink-muted">No files yet. Questions are answered from the web only.</li>
        )}
      </ul>
    </div>
  );
}