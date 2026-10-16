import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Check, Copy, Download, FileSearch } from "lucide-react";

export default function ReportView({ report, running, error }) {
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    await navigator.clipboard.writeText(report);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const download = () => {
    const url = URL.createObjectURL(new Blob([report], { type: "text/markdown" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "research-report.md";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-slate-200 bg-white px-6 py-3">
        <h2 className="text-sm font-semibold text-slate-700">Final report</h2>
        <div className="flex gap-2">
          <button
            onClick={copy}
            disabled={!report}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 px-3 py-1.5 text-xs text-slate-600 hover:bg-slate-50 disabled:opacity-40"
          >
            {copied ? <Check size={13} /> : <Copy size={13} />} {copied ? "Copied" : "Copy"}
          </button>
          <button
            onClick={download}
            disabled={!report}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 px-3 py-1.5 text-xs text-slate-600 hover:bg-slate-50 disabled:opacity-40"
          >
            <Download size={13} /> .md
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto bg-white px-8 py-6">
        {error && (
          <div className="mb-4 flex items-start gap-2 rounded-lg bg-rose-50 p-3 text-sm text-rose-700">
            <AlertTriangle size={16} className="mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {report ? (
          <article className={`prose prose-slate max-w-none prose-headings:scroll-mt-4 ${running ? "cursor-blink" : ""}`}>
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{report}</ReactMarkdown>
          </article>
        ) : (
          !error && (
            <div className="flex h-full flex-col items-center justify-center text-center text-slate-400">
              <FileSearch size={40} className="mb-3" />
              <p className="text-sm">
                {running ? "Agents are working — the report will stream here…" : "Run a query to generate a cited research report."}
              </p>
            </div>
          )
        )}
      </div>
    </div>
  );
}