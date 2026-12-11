import { Microscope } from "lucide-react";
import AgentTimeline from "./components/AgentTimeline";
import DocumentPanel from "./components/DocumentPanel";
import QueryBox from "./components/QueryBox";
import ReportView from "./components/ReportView";
import { useResearch } from "./hooks/useResearch";

export default function App() {
  const { agents, report, running, error, runId, start, stop } = useResearch();

  return (
    <div className="flex min-h-full flex-col lg:h-full">
      <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-3 border-b border-line bg-white px-4 sm:px-5">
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
            <span
              className="hidden rounded-md border border-line px-2 py-1 font-mono text-[11px] text-ink-muted sm:inline"
              title={`Run ID ${runId} (for the server logs)`}
            >
              run {runId.slice(0, 8)}
            </span>
          )}
        </div>
      </header>

      {/* Phones and tablets: one page that scrolls. Large screens: two panes that scroll separately. */}
      <main className="grid flex-1 grid-cols-1 lg:min-h-0 lg:grid-cols-[minmax(380px,42%)_1fr]">
        {/* Left pane: input, sources and live agent execution */}
        <section className="space-y-4 border-line bg-paper p-4 sm:p-5 lg:min-h-0 lg:overflow-y-auto lg:border-r">
          <QueryBox running={running} onSubmit={start} onStop={stop} compact={running || Boolean(report)} />
          <DocumentPanel disabled={running} />
          <AgentTimeline agents={agents} />
        </section>

        {/* Right pane: streaming markdown report */}
        <section className="border-t border-line bg-white lg:min-h-0 lg:border-t-0">
          <ReportView report={report} running={running} error={error} agents={agents} />
        </section>
      </main>
    </div>
  );
}