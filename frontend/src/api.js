const MAX_UPLOAD_MB = 25; // keep in sync with MAX_UPLOAD_MB on the backend
const MAX_FILES_PER_UPLOAD = 10; // keep in sync with MAX_FILES_PER_UPLOAD on the backend

// Where the API lives. Empty (the default) = same origin: the Vite dev proxy in development, or a
// reverse proxy that serves the built app and forwards /api in production. Set VITE_API_BASE at
// build time (e.g. https://api.example.com) only when the API is on another domain; then add this
// app's origin to CORS_ORIGINS on the backend.
const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/+$/, "");
const api = (path) => `${API_BASE}/api${path}`;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** crypto.randomUUID only exists on HTTPS/localhost; this also works over http://<LAN-IP>. */
function uuid() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const b = new Uint8Array(16);
  if (globalThis.crypto?.getRandomValues) {
    globalThis.crypto.getRandomValues(b);
  } else {
    for (let i = 0; i < 16; i++) b[i] = Math.floor(Math.random() * 256);
  }
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

let memoryId = null; // used when localStorage is unavailable (private mode, blocked storage)

export function getSessionId() {
  try {
    let id = localStorage.getItem("ra_session");
    if (!id || !UUID_RE.test(id)) {
      id = uuid();
      localStorage.setItem("ra_session", id);
    }
    return id;
  } catch {
    if (!memoryId) memoryId = uuid();
    return memoryId;
  }
}

const authHeaders = () => ({ "X-Session-Id": getSessionId() });

function detailText(detail, fallback) {
  if (!detail) return fallback;
  return typeof detail === "string" ? detail : JSON.stringify(detail);
}

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = detailText((await res.json()).detail, detail);
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export const listDocuments = () =>
  fetch(api("/documents"), { headers: authHeaders() }).then(handle);

export function uploadDocuments(files) {
  if (files.length > MAX_FILES_PER_UPLOAD) {
    return Promise.reject(new Error(`Upload at most ${MAX_FILES_PER_UPLOAD} files at a time`));
  }
  for (const f of files) {
    if (f.size > MAX_UPLOAD_MB * 1024 * 1024) {
      return Promise.reject(new Error(`${f.name} is larger than ${MAX_UPLOAD_MB} MB`));
    }
  }
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  return fetch(api("/documents"), { method: "POST", headers: authHeaders(), body: fd }).then(handle);
}

export const deleteDocument = (id) =>
  fetch(api(`/documents/${encodeURIComponent(id)}`), { method: "DELETE", headers: authHeaders() }).then(handle);

function parseFrame(frame, onEvent) {
  const line = frame.split("\n").find((l) => l.startsWith("data:"));
  if (!line) return;
  try {
    onEvent(JSON.parse(line.slice(5).trim()));
  } catch {}
}

/** POST + SSE over fetch (EventSource can't POST). Calls onEvent for each parsed event. */
export async function streamResearch(query, onEvent, signal) {
  const res = await fetch(api("/research/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ query }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      detail = detailText((await res.json()).detail, detail);
    } catch {}
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) parseFrame(frame, onEvent);
  }
  if (buffer.trim()) parseFrame(buffer, onEvent); // last frame without a trailing blank line
}