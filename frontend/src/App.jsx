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
      <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line bg-white px-5">
        <div className="flex h-8 w-8 items-center justify-center rounded-md bg-accent text-white">
          <Microscope size={17} strokeWidth={2} />
        </div>
        <div className="leading-tight">
          <h1 className="text-[15px] font-semibold tracking-tight text-ink">Research Assistant</h1>
          <p className="hidden text-xs text-ink-muted sm:block">
            Searches the web, your documents and your data, then fact-checks the result
          </p>
        </div>

        <div className="ml-auto flex items-center gap-3">
          {running && (
            <span className="inline-flex items-center gap-2 rounded-full bg-accent-soft px-2.5 py-1 text-xs font-medium text-accent">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
              Running
            </span>
          )}
          {runId && (
            <span className="rounded-md border border-line px-2 py-1 font-mono text-[11px] text-ink-muted">
              {runId.slice(0, 8)}
            </span>
          )}
        </div>
      </header>

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(380px,42%)_1fr]">
        {/* Left pane: input, sources and live agent execution */}
        <section className="min-h-0 space-y-4 overflow-y-auto border-r border-line bg-paper p-5">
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