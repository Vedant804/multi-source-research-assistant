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
      setAgents(initialAgents());
      setReport("");
      setError(null);
      setRunId(null);
      setRunning(true);
      try {
        await streamResearch(query, handleEvent, ctrl.signal);
      } catch (e) {
        if (e.name !== "AbortError") setError(e.message);
      } finally {
        setRunning(false);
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