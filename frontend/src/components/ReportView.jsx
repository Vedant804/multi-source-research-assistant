import { useMemo, useState } from "react";
import { createPortal } from "react-dom";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, Check, Copy, FileDown, FileSearch, ShieldCheck } from "lucide-react";
import { META, StatusIcon } from "./AgentTimeline";
import { AGENT_ORDER } from "../hooks/useResearch";

const SOURCES_MARK = /\n---\n\n## Sources\n/;

/** Citations become links: [W1] to its web page, [D1]/[F1] to its entry in the Sources list. */
function linkCitations(md) {
  const idx = md.search(SOURCES_MARK);
  if (idx === -1) return md;
  const body = md.slice(0, idx);
  const tail = md.slice(idx);
  const urls = {};
  for (const m of tail.matchAll(/\*\*\[(W\d+)\]\*\*\s*\[[^\]]*\]\((https?:\/\/[^\s)]+)\)/g)) {
    urls[m[1]] = m[2];
  }
  const listed = new Set([...tail.matchAll(/\*\*\[([WDF]\d+)\]\*\*/g)].map((m) => m[1]));
  const linked = body.replace(/\[([WDF]\d+)\](?!\()/g, (whole, id) => {
    if (id.startsWith("W") && urls[id]) return `[\\[${id}\\]](${urls[id]})`;
    if (listed.has(id)) return `[\\[${id}\\]](#src-${id})`;
    return whole;
  });
  return linked + tail;
}

const textOf = (children) =>
  [children].flat(Infinity).map((c) => (typeof c === "string" ? c : textOf(c?.props?.children ?? ""))).join("");

/** withAnchors: give Sources entries an id so citations can jump to them (only one copy may have ids). */
const makeComponents = (withAnchors) => ({
  a: ({ node, children, href = "", ...props }) => {
    const isCitation = /^\[[WDF]\d+\]$/.test(textOf(children));
    if (href.startsWith("#")) {
      return (
        <a href={href} className={isCitation ? "cite" : undefined} {...props}>
          {children}
        </a>
      );
    }
    return (
      <a href={href} {...props} className={isCitation ? "cite" : undefined} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  },
  li: ({ node, children, ...props }) => {
    const m = withAnchors && textOf(children).match(/^\s*\[([WDF]\d+)\]/);
    return (
      <li id={m ? `src-${m[1]}` : undefined} {...props}>
        {children}
      </li>
    );
  },
});
const screenComponents = makeComponents(true);
const printComponents = makeComponents(false);

/** Live list of the pipeline steps, shown in the report pane until the report starts. */
function Progress({ agents }) {
  const done = AGENT_ORDER.filter((id) => ["done", "skipped", "error"].includes(agents[id]?.status)).length;
  return (
    <div className="mx-auto w-full max-w-md">
      <div className="mb-4 flex items-center justify-between">
        <p className="text-sm font-medium text-ink">Agents are working</p>
        <p className="text-xs tabular-nums text-ink-muted">
          {done} of {AGENT_ORDER.length} steps
        </p>
      </div>
      <div className="mb-5 h-1 overflow-hidden rounded-full bg-line">
        <div className="h-full rounded-full bg-accent transition-all duration-500" style={{ width: `${(done / AGENT_ORDER.length) * 100}%` }} />
      </div>
      <ol className="space-y-2.5">
        {AGENT_ORDER.map((id) => {
          const st = agents[id] ?? { status: "idle" };
          const { label, icon: Icon } = META[id];
          return (
            <li key={id} className={`flex items-start gap-3 ${st.status === "idle" ? "opacity-50" : ""}`}>
              <span className="mt-0.5">
                <StatusIcon status={st.status} />
              </span>
              <div className="min-w-0">
                <p className="flex items-center gap-1.5 text-[13px] font-medium text-ink">
                  <Icon size={13} className="text-ink-muted" /> {label}
                </p>
                {st.message && <p className="truncate text-xs text-ink-muted">{st.message}</p>}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** One line on how the report was checked: claims, confidence, corrections from the data check. */
function Verification({ agents }) {
  const fc = agents.fact_checker ?? {};
  const claims = fc.data?.claims ?? [];
  const conf = fc.data?.confidence;
  const reportMsg = agents.report_generator?.message ?? "";
  const dataCheck = reportMsg.match(/data check: ([^·]+)/)?.[1]?.trim();
  const draftShown = /draft shown/.test(reportMsg);
  if (fc.status === "skipped") {
    return <p className="text-xs text-ink-muted">No relevant evidence was found, so nothing could be fact-checked.</p>;
  }
  if (typeof conf !== "number") return null;
  const supported = claims.filter((c) => c.verdict === "supported").length;
  const tone = conf >= 0.85 ? "text-emerald-700 bg-emerald-50 ring-emerald-200" : conf >= 0.6 ? "text-amber-700 bg-amber-50 ring-amber-200" : "text-rose-700 bg-rose-50 ring-rose-200";
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-ink-muted">
      <span className="inline-flex items-center gap-1.5 font-medium text-ink-soft">
        <ShieldCheck size={14} className="text-accent" /> Fact-checked
      </span>
      {claims.length > 0 && (
        <span>
          {supported} of {claims.length} claims supported
        </span>
      )}
      <span className={`rounded px-1.5 py-0.5 font-medium ring-1 ring-inset ${tone}`}>Confidence {Math.round(conf * 100)}%</span>
      {dataCheck && <span>Data check: {dataCheck}</span>}
      {draftShown && <span className="text-amber-700">Showing the checked draft (formatting step failed)</span>}
    </div>
  );
}

/** clipboard API needs HTTPS/localhost; this works everywhere. */
function legacyCopy(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand("copy");
  document.body.removeChild(ta);
  if (!ok) throw new Error("copy failed");
}

export default function ReportView({ report, running, error, agents }) {
  const [copied, setCopied] = useState(false);
  const rendered = useMemo(() => linkCitations(report || ""), [report]);

  const copy = async () => {
    try {
      if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(report);
      else legacyCopy(report);
    } catch {
      try {
        legacyCopy(report);
      } catch {
        return; // nothing more we can do; leave the button unchanged
      }
    }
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
    <div className="flex flex-col lg:h-full">
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-line bg-white px-4 sm:px-6">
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

      {report && !running && (
        <div className="border-b border-line bg-paper/60 px-4 py-2.5 sm:px-6">
          <Verification agents={agents} />
        </div>
      )}

      <div className="flex-1 bg-white px-4 py-8 sm:px-10 sm:py-10 lg:overflow-y-auto">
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
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={screenComponents}>
              {rendered}
            </ReactMarkdown>
          </article>
        ) : running && !error ? (
          <Progress agents={agents} />
        ) : (
          !error && (
            <div className="mx-auto flex min-h-[16rem] max-w-sm flex-col items-center justify-center text-center lg:h-full">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-accent-soft text-accent">
                <FileSearch size={22} />
              </div>
              <p className="text-sm font-medium text-ink">No report yet</p>
              <p className="mt-1 text-sm leading-relaxed text-ink-muted">
                Enter a research question and select Run research. The cited, fact-checked report will appear here.
              </p>
            </div>
          )
        )}
      </div>

      {/* Print-only copy, rendered outside #root so the page flows and paginates normally.
          Only mounted when the run is finished, so it is not re-parsed on every streamed token. */}
      {report &&
        !running &&
        createPortal(
          <div className="print-only">
            <p className="print-meta">Research report · {new Date().toLocaleDateString()}</p>
            <article className="report prose prose-slate max-w-none">
              <ReactMarkdown remarkPlugins={[remarkGfm]} components={printComponents}>
                {rendered}
              </ReactMarkdown>
            </article>
          </div>,
          document.body
        )}
    </div>
  );
}