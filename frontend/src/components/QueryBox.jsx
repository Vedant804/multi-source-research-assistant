import { useState } from "react";
import { Send, Square } from "lucide-react";

const EXAMPLES = [
  "Compare the latest developments in solid-state batteries and summarize commercial readiness",
  "Summarize my uploaded documents and highlight risks",
  "What are the top trends in my uploaded sales data, and how do they compare to industry news?",
];

export default function QueryBox({ running, onSubmit, onStop }) {
  const [query, setQuery] = useState("");

  const submit = () => {
    if (query.trim().length >= 3 && !running) onSubmit(query.trim());
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <label className="mb-2 block text-sm font-semibold text-slate-700">Research question</label>
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") submit();
        }}
        rows={4}
        placeholder="Ask anything. The agents will search the web, your documents and your data…"
        className="w-full resize-none rounded-lg border border-slate-300 p-3 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100"
      />
      <div className="mt-3 flex items-center justify-between gap-3">
        <span className="text-xs text-slate-400">Ctrl/⌘ + Enter to run</span>
        {running ? (
          <button
            onClick={onStop}
            className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-700"
          >
            <Square size={14} /> Stop
          </button>
        ) : (
          <button
            onClick={submit}
            disabled={query.trim().length < 3}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Send size={14} /> Run research
          </button>
        )}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            onClick={() => setQuery(ex)}
            className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-left text-xs text-slate-600 hover:border-indigo-300 hover:bg-indigo-50"
          >
            {ex.length > 60 ? ex.slice(0, 57) + "…" : ex}
          </button>
        ))}
      </div>
    </div>
  );
}