import { useState } from "react";
import {
  Brain,
  ChevronDown,
  CheckCircle2,
  Circle,
  FileOutput,
  FileText,
  Globe,
  Loader2,
  MinusCircle,
  ShieldCheck,
  Sparkles,
  Table2,
  XCircle,
} from "lucide-react";

export const META = {
  planner: { label: "Planner", icon: Brain, desc: "Breaks the query into tasks" },
  web_agent: { label: "Web search", icon: Globe, desc: "Searches the live web" },
  rag_agent: { label: "Documents", icon: FileText, desc: "Queries uploaded documents" },
  data_agent: { label: "Data", icon: Table2, desc: "Analyses CSV and Excel files" },
  research_agent: { label: "Research", icon: Sparkles, desc: "Synthesizes findings" },
  fact_checker: { label: "Fact checker", icon: ShieldCheck, desc: "Verifies claims" },
  report_generator: { label: "Report", icon: FileOutput, desc: "Writes the final report" },
};

const VERDICT = {
  supported: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  partial: "bg-amber-50 text-amber-700 ring-amber-200",
  unsupported: "bg-rose-50 text-rose-700 ring-rose-200",
};

export function StatusIcon({ status }) {
  switch (status) {
    case "running":
      return <Loader2 size={16} className="animate-spin text-accent" />;
    case "done":
      return <CheckCircle2 size={16} className="text-emerald-600" />;
    case "skipped":
      return <MinusCircle size={16} className="text-ink-faint" />;
    case "error":
      return <XCircle size={16} className="text-rose-600" />;
    default:
      return <Circle size={16} className="text-line-strong" />;
  }
}

function Details({ id, data }) {
  if (!data) return null;

  if (id === "planner" && data.tasks) {
    return (
      <div className="mt-2.5 space-y-1.5">
        <p className="text-xs leading-snug text-ink-muted">{data.objective}</p>
        {data.tasks.map((t) => (
          <div key={t.id} className="flex items-baseline gap-2 rounded-md bg-paper px-2 py-1.5 text-xs">
            <span className="shrink-0 rounded bg-accent-soft px-1.5 py-0.5 font-mono text-[11px] text-accent">
              {t.agent}
            </span>
            <span className="text-ink-soft">{t.question}</span>
          </div>
        ))}
      </div>
    );
  }

  if (data.sources?.length) {
    return (
      <ul className="mt-2.5 max-h-28 space-y-1 overflow-y-auto text-xs text-ink-soft">
        {data.sources.slice(0, 8).map((s) => (
          <li key={s.id} className="truncate">
            <span className="mr-1.5 font-mono text-ink-faint">[{s.id}]</span>
            {s.title || s.ref}
          </li>
        ))}
      </ul>
    );
  }

  if (id === "fact_checker" && (data.claims?.length || typeof data.confidence === "number")) {
    return (
      <div className="mt-2.5">
        {typeof data.confidence === "number" && (
          <p className="mb-1.5 text-xs text-ink-muted">
            Overall confidence:{" "}
            <span className="font-semibold text-ink">{Math.round(data.confidence * 100)}%</span>
          </p>
        )}
        <ul className="max-h-40 space-y-1.5 overflow-y-auto">
          {(data.claims ?? []).map((c, i) => (
            <li key={i} className="flex items-start gap-2 text-xs text-ink-soft">
              <span className={`shrink-0 rounded px-1.5 py-0.5 font-medium ring-1 ring-inset ${VERDICT[c.verdict]}`}>
                {c.verdict}
              </span>
              <span className="leading-snug">{c.claim}</span>
            </li>
          ))}
        </ul>
      </div>
    );
  }
  return null;
}

function AgentCard({ id, state }) {
  const { label, icon: Icon, desc } = META[id];
  const running = state.status === "running";
  const idle = state.status === "idle";
  return (
    <div
      className={`rounded-lg border bg-white p-3 transition-colors ${
        running ? "border-accent ring-2 ring-accent-soft" : "border-line"
      }`}
    >
      <div className={`flex items-center gap-2 ${idle ? "opacity-60" : ""}`}>
        <Icon size={15} className={running ? "text-accent" : "text-ink-muted"} />
        <span className="text-[13px] font-semibold text-ink">{label}</span>
        <span className="ml-auto">
          <StatusIcon status={state.status} />
        </span>
      </div>
      <p className={`mt-1 text-xs leading-snug text-ink-muted ${idle ? "opacity-60" : ""}`}>{state.message || desc}</p>
      <Details id={id} data={state.data} />
    </div>
  );
}

const Connector = () => <div className="mx-auto h-4 w-px bg-line-strong" />;

// Open by default on large screens. On phones and tablets the report pane already shows live progress,
// so the full timeline starts collapsed and the report is not pushed far down the page.
const startsOpen = () => typeof window === "undefined" || window.matchMedia("(min-width: 1024px)").matches;

export default function AgentTimeline({ agents }) {
  const [open, setOpen] = useState(startsOpen);
  return (
    <div className="rounded-panel border border-line bg-white p-4">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between text-left"
      >
        <h2 className="text-[13px] font-semibold text-ink">Agent activity</h2>
        <span className="inline-flex items-center gap-1 text-xs text-ink-muted">
          {open ? "Hide details" : "Show details"}
          <ChevronDown size={14} className={`transition-transform ${open ? "rotate-180" : ""}`} />
        </span>
      </button>
      {open && (
        <div className="mt-3">
          <AgentCard id="planner" state={agents.planner} />
          <Connector />

          <p className="mb-1.5 text-center text-xs text-ink-muted">Run in parallel</p>
          <div className="grid grid-cols-1 gap-2 xl:grid-cols-3">
            <AgentCard id="web_agent" state={agents.web_agent} />
            <AgentCard id="rag_agent" state={agents.rag_agent} />
            <AgentCard id="data_agent" state={agents.data_agent} />
          </div>
          <Connector />

          <AgentCard id="research_agent" state={agents.research_agent} />
          <Connector />
          <AgentCard id="fact_checker" state={agents.fact_checker} />
          <Connector />
          <AgentCard id="report_generator" state={agents.report_generator} />
        </div>
      )}
    </div>
  );
}
