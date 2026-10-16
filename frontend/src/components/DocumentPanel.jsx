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
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-700">Knowledge sources</h2>
        <span className="text-xs text-slate-400">{docs.length} file(s)</span>
      </div>

      <div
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
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-4 text-center transition ${
          drag ? "border-indigo-400 bg-indigo-50" : "border-slate-300 hover:border-indigo-300"
        } ${disabled ? "pointer-events-none opacity-50" : ""}`}
      >
        {busy ? (
          <Loader2 className="animate-spin text-indigo-500" size={22} />
        ) : (
          <UploadCloud className="text-slate-400" size={22} />
        )}
        <p className="mt-1 text-xs text-slate-500">
          {busy ? "Processing & embedding…" : "Drop or click to upload PDF, DOCX, TXT, MD, CSV, XLSX"}
        </p>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.md,.csv,.xlsx"
          className="hidden"
          onChange={(e) => upload(e.target.files)}
        />
      </div>

      {error && <p className="mt-2 rounded bg-rose-50 p-2 text-xs text-rose-700">{error}</p>}

      <ul className="mt-3 max-h-40 space-y-1 overflow-y-auto">
        {docs.map((d) => (
          <li key={d.id} className="flex items-center gap-2 rounded-md bg-slate-50 px-2 py-1.5 text-xs">
            {d.kind === "data" ? (
              <Table2 size={14} className="shrink-0 text-emerald-600" />
            ) : (
              <FileText size={14} className="shrink-0 text-indigo-600" />
            )}
            <span className="truncate font-medium text-slate-700" title={d.filename}>
              {d.filename}
            </span>
            <span className="ml-auto shrink-0 text-slate-400">
              {d.kind === "text"
                ? `${d.summary.chunks} chunks`
                : `${d.summary.tables.reduce((a, t) => a + t.rows, 0)} rows`}
            </span>
            <button onClick={() => remove(d.id)} className="text-slate-400 hover:text-rose-600" title="Delete">
              <Trash2 size={13} />
            </button>
          </li>
        ))}
        {docs.length === 0 && <li className="text-xs text-slate-400">No files yet — web search only.</li>}
      </ul>
    </div>
  );
}