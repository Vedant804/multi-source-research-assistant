import { Microscope } from "lucide-react";
import AgentTimeline from "./components/AgentTimeline";
import DocumentPanel from "./components/DocumentPanel";
import QueryBox from "./components/QueryBox";
import ReportView from "./components/ReportView";
import { useResearch } from "./hooks/useResearch";

export default function App() {
  const { agents, report, running, error, runId, start, stop } = useResearch();

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-3 border-b border-slate-200 bg-white px-6 py-3">
        <div className="rounded-lg bg-indigo-600 p-2 text-white">
          <Microscope size={18} />
        </div>
        <div>
          <h1 className="text-base font-bold leading-tight">Multi-Source Research Assistant</h1>
          <p className="text-xs text-slate-500">Web · Documents · Data — planned, researched, fact-checked</p>
        </div>
        {runId && <span className="ml-auto font-mono text-[10px] text-slate-400">run {runId.slice(0, 8)}</span>}
      </header>

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(380px,44%)_1fr]">
        {/* Left pane: input + live agent execution */}
        <section className="min-h-0 space-y-4 overflow-y-auto border-r border-slate-200 p-4">
          <QueryBox running={running} onSubmit={start} onStop={stop} />
          <DocumentPanel disabled={running} />
          <AgentTimeline agents={agents} />
        </section>

        {/* Right pane: streaming markdown report */}
        <section className="min-h-0 bg-white">
          <ReportView report={report} running={running} error={error} />
        </section>
      </main>
    </div>
  );
}