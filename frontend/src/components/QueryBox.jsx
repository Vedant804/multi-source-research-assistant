import { useState } from "react";
import { Send, Square } from "lucide-react";

const EXAMPLES = [
  {
    label: "Analyse my data",
    text: "In my uploaded results, which model is fastest to train and which has the best recall? Give the mean for every model.",
  },
  {
    label: "Check a document against the data",
    text: "Does my uploaded project report agree with my uploaded data? List every claim the data contradicts.",
  },
  {
    label: "Regulation, official sources",
    text: "Which obligations of the EU AI Act apply from August 2026? Cite official EU sources.",
  },
];

export default function QueryBox({ running, onSubmit, onStop, compact = false }) {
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

      {!compact && (
        <div className="mt-4 border-t border-line pt-3">
          <p className="mb-2 text-xs font-medium text-ink-muted">Try an example</p>
          <div className="flex flex-col gap-1.5">
            {EXAMPLES.map((ex) => (
              <button
                key={ex.label}
                onClick={() => setQuery(ex.text)}
                title={ex.text}
                className="group flex items-baseline gap-2 rounded-md border border-line px-3 py-2 text-left text-xs leading-snug transition hover:border-accent-line hover:bg-accent-soft"
              >
                <span className="shrink-0 font-medium text-ink">{ex.label}</span>
                <span className="min-w-0 truncate text-ink-muted">{ex.text}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}