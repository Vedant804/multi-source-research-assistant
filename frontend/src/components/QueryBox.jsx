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
    <div className="rounded-panel border border-line bg-white p-4">
      <label htmlFor="query" className="mb-2 block text-[13px] font-semibold text-ink">
        Research question
      </label>
      <textarea
        id="query"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") submit();
        }}
        rows={4}
        placeholder="Ask anything. The agents will search the web, your documents and your data."
        className="w-full resize-none rounded-lg border border-line-strong bg-white p-3 text-sm leading-relaxed text-ink outline-none transition placeholder:text-ink-faint focus:border-accent focus:ring-2 focus:ring-accent-soft"
      />

      <div className="mt-3 flex items-center justify-between gap-3">
        <span className="text-xs text-ink-muted">Ctrl or ⌘ + Enter to run</span>
        {running ? (
          <button
            onClick={onStop}
            className="inline-flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2 text-sm font-medium text-rose-700 transition hover:bg-rose-100"
          >
            <Square size={13} fill="currentColor" /> Stop
          </button>
        ) : (
          <button
            onClick={submit}
            disabled={query.trim().length < 3}
            className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Send size={14} /> Run research
          </button>
        )}
      </div>

      <div className="mt-4 border-t border-line pt-3">
        <p className="mb-2 text-xs font-medium text-ink-muted">Examples</p>
        <div className="flex flex-col gap-1.5">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              onClick={() => setQuery(ex)}
              className="rounded-md border border-line px-3 py-2 text-left text-xs leading-snug text-ink-soft transition hover:border-accent-line hover:bg-accent-soft"
            >
              {ex}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}