export function getSessionId() {
  let id = localStorage.getItem("ra_session");
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem("ra_session", id);
  }
  return id;
}

const authHeaders = () => ({ "X-Session-Id": getSessionId() });

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export const listDocuments = () =>
  fetch("/api/documents", { headers: authHeaders() }).then(handle);

export function uploadDocuments(files) {
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  return fetch("/api/documents", { method: "POST", headers: authHeaders(), body: fd }).then(handle);
}

export const deleteDocument = (id) =>
  fetch(`/api/documents/${id}`, { method: "DELETE", headers: authHeaders() }).then(handle);

/** POST + SSE over fetch (EventSource can't POST). Calls onEvent for each parsed event. */
export async function streamResearch(query, onEvent, signal) {
  const res = await fetch("/api/research/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ query }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {}
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const line = frame.split("\n").find((l) => l.startsWith("data:"));
      if (line) {
        try {
          onEvent(JSON.parse(line.slice(5).trim()));
        } catch {}
      }
    }
  }
}