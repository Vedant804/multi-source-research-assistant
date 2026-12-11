import { useCallback, useRef, useState } from "react";
import { streamResearch } from "../api";

export const AGENT_ORDER = [
  "planner",
  "web_agent",
  "rag_agent",
  "data_agent",
  "research_agent",
  "fact_checker",
  "report_generator",
];

const initialAgents = () =>
  Object.fromEntries(AGENT_ORDER.map((k) => [k, { status: "idle", message: "", data: null }]));

export function useResearch() {
  const [agents, setAgents] = useState(initialAgents);
  const [report, setReport] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const [runId, setRunId] = useState(null);
  const abortRef = useRef(null);

  const handleEvent = useCallback((ev) => {
    switch (ev.type) {
      case "run_started":
        setRunId(ev.run_id);
        break;
      case "agent":
        setAgents((prev) => {
          const cur = prev[ev.agent] ?? { status: "idle", message: "", data: null };
          return {
            ...prev,
            [ev.agent]: {
              status: ev.status,
              message: ev.message ?? cur.message,
              data: ev.data ?? cur.data,
            },
          };
        });
        break;
      case "token":
        setReport((r) => r + ev.text);
        break;
      case "final":
        setReport(ev.report);
        break;
      case "error":
        setError(ev.message);
        break;
      default:
        break;
    }
  }, []);

  const start = useCallback(
    async (query) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const isCurrent = () => abortRef.current === ctrl;

      setAgents(initialAgents());
      setReport("");
      setError(null);
      setRunId(null);
      setRunning(true);

      let finished = false; // true once the server sent "done" or "error"
      const onEvent = (ev) => {
        if (!isCurrent()) return; // ignore late events of an aborted run
        if (ev.type === "done" || ev.type === "error") finished = true;
        handleEvent(ev);
      };

      try {
        await streamResearch(query, onEvent, ctrl.signal);
        if (!finished && isCurrent()) {
          setError("The connection closed before the run finished. Please try again.");
        }
      } catch (e) {
        if (e.name !== "AbortError" && isCurrent()) setError(e.message);
      } finally {
        // An aborted old run must not switch off the "running" state of a newer run.
        if (isCurrent()) setRunning(false);
      }
    },
    [handleEvent]
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
    setRunning(false);
  }, []);

  return { agents, report, running, error, runId, start, stop };
}