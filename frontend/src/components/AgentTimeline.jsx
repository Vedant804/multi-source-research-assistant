import {
  Brain,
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

const META = {
  planner: { label: "Planner", icon: Brain, desc: "Breaks the query into tasks" },
  web_agent: { label: "Web Search", icon: Globe, desc: "Searches the live web" },
  rag_agent: { label: "RAG", icon: FileText, desc: "Queries uploaded documents" },
  data_agent: { label: "Data", icon: Table2, desc: "Analyses CSV / Excel" },
  research_agent: { label: "Research", icon: Sparkles, desc: "Synthesizes findings" },
  fact_checker: { label: "Fact Checker", icon: ShieldCheck, desc: "Verifies claims" },
  report_generator: { label: "Report", icon: FileOutput, desc: "Writes the final report" },
};

const VERDICT = {
  supported: "bg-emerald-100 text-emerald-700",
  partial: "bg-amber-100 text-amber-700",
  unsupported: "bg-rose-100 text-rose-700",
};

function StatusIcon({ status }) {
  switch (status) {
    case "running":
      return <Loader2 size={18} className="animate-spin text-indigo-600" />;
    case "done":
      return <CheckCircle2 size={18} className="text-emerald-600" />;
    case "skipped":
      return <MinusCircle size={18} className="text-slate-400" />;
    case "error":
      return <XCircle size={18} className="text-rose-600" />;
    default:
      return <Circle size={18} className="text-slate-300" />;
  }
}

function Details({ id, data }) {
  if (!data) return null;

  if (id === "planner" && data.tasks) {
    return (
      <div className="mt-2 space-y-1">
        <p className="text-xs italic text-slate-500">{data.objective}</p>
        {data.tasks.map((t) => (
          <div key={t.id} className="flex gap-2 rounded bg-slate-50 p-1.5 text-xs">
            <span className="shrink-0 rounded bg-indigo-100 px-1.5 font-mono text-indigo-700">{t.agent}</span>
            <span className="text-slate-700">{t.question}</span>
          </div>
        ))}
      </div>
    );
  }

  if (data.sources?.length) {
    return (
      <ul className="mt-2 max-h-28 space-y-0.5 overflow-y-auto text-xs text-slate-600">
        {data.sources.slice(0, 8).map((s) => (
          <li key={s.id} className="truncate">
            <span className="mr-1 font-mono text-slate-400">[{s.id}]</span>
            {s.title || s.ref}
          </li>
        ))}
      </ul>
    );
  }

  if (id === "fact_checker" && data.claims?.length) {
    return (
      <ul className="mt-2 max-h-40 space-y-1 overflow-y-auto">
        {data.claims.map((c, i) => (
          <li key={i} className="flex items-start gap-2 text-xs text-slate-700">
            <span className={`shrink-0 rounded px-1.5 py-0.5 font-medium ${VERDICT[c.verdict]}`}>{c.verdict}</span>
            <span>{c.claim}</span>
          </li>
        ))}
      </ul>
    );
  }
  return null;
}

function AgentCard({ id, state }) {
  const { label, icon: Icon, desc } = META[id];
  const active = state.status === "running";
  return (
    <div
      className={`rounded-lg border bg-white p-3 transition ${
        active ? "border-indigo-400 shadow-md shadow-indigo-100" : "border-slate-200"
      } ${state.status === "idle" ? "opacity-60" : ""}`}
    >
      <div className="flex items-center gap-2">
        <Icon size={16} className="text-slate-500" />
        <span className="text-sm font-semibold text-slate-800">{label}</span>
        <span className="ml-auto">
          <StatusIcon status={state.status} />
        </span>
      </div>
      <p className="mt-0.5 text-xs text-slate-500">{state.message || desc}</p>
      <Details id={id} data={state.data} />
    </div>
  );
}

const Connector = () => <div className="mx-auto h-4 w-px bg-slate-300" />;

export default function AgentTimeline({ agents }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 shadow-sm">
      <h2 className="mb-3 text-sm font-semibold text-slate-700">Agent execution</h2>

      <AgentCard id="planner" state={agents.planner} />
      <Connector />

      <p className="mb-1 text-center text-[10px] font-semibold uppercase tracking-wider text-slate-400">
        Parallel workers
      </p>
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
  );
}