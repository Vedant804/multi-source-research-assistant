import { useState } from "react";
import { createPortal } from "react-dom";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Check, Copy, FileDown, FileSearch } from "lucide-react";

export default function ReportView({ report, running, error }) {
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    await navigator.clipboard.writeText(report);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };


  // Opens the browser print dialog; choose "Save as PDF" as the destination.
  // The document title becomes the default file name.
  const downloadPdf = () => {
    const previousTitle = document.title;
    const stamp = new Date().toISOString().slice(0, 10);
    document.title = `research-report-${stamp}`;
    const restore = () => {
      document.title = previousTitle;
      window.removeEventListener("afterprint", restore);
    };
    window.addEventListener("afterprint", restore);
    window.print();
  };

  const btn =
    "inline-flex items-center gap-1.5 rounded-md border border-line-strong bg-white px-3 py-1.5 text-xs font-medium text-ink-soft transition hover:bg-paper disabled:cursor-not-allowed disabled:opacity-40";

  return (
    <div className="flex h-full flex-col">
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-line bg-white px-6">
        <h2 className="text-[13px] font-semibold text-ink">Report</h2>
        <div className="flex gap-2">
          <button onClick={copy} disabled={!report} className={btn}>
            {copied ? <Check size={13} className="text-emerald-600" /> : <Copy size={13} />}
            {copied ? "Copied" : "Copy"}
          </button>
          <button
            onClick={downloadPdf}
            disabled={!report || running}
            className={btn}
            title={running ? "Available when the report is finished" : "Save as PDF"}
          >
            <FileDown size={13} /> PDF
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto bg-white px-6 py-10 sm:px-10">
        {error && (
          <div className="mx-auto mb-6 flex max-w-[44rem] items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
            <AlertTriangle size={16} className="mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {report ? (
          <article
            className={`report prose prose-slate mx-auto max-w-[44rem] prose-headings:scroll-mt-4 ${
              running ? "cursor-blink" : ""
            }`}
          >
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{report}</ReactMarkdown>
          </article>
        ) : (
          !error && (
            <div className="mx-auto flex h-full max-w-sm flex-col items-center justify-center text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-accent-soft text-accent">
                <FileSearch size={22} />
              </div>
              <p className="text-sm font-medium text-ink">{running ? "Agents are working" : "No report yet"}</p>
              <p className="mt-1 text-sm leading-relaxed text-ink-muted">
                {running
                  ? "The report will appear here as soon as the first section is written."
                  : "Enter a research question on the left and select Run research. The cited report will appear here."}
              </p>
            </div>
          )
        )}
      </div>

      {/* Print-only copy: rendered outside #root so the page flows and paginates normally */}
      {report &&
        createPortal(
          <div className="print-only">
            <p className="print-meta">Research report · {new Date().toLocaleDateString()}</p>
            <article className="report prose prose-slate max-w-none">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{report}</ReactMarkdown>
            </article>
          </div>,
          document.body
        )}
    </div>
  );
}