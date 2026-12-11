# Multi-Source Research Assistant

Ask a research question and get a cited report built from three kinds of sources at once:

- **the web** (Tavily, or DuckDuckGo when no Tavily key is set),
- **documents you upload** (PDF, DOCX, TXT, MD), searched by meaning,
- **data you upload** (CSV, XLSX), analysed with a fixed set of pandas operations.

Several agents work on the question in parallel. Their findings are merged into a draft, the draft
is fact-checked against the evidence, and the final report is checked in code against the uploaded
data. You can watch each step live in the browser.

Every claim in the report cites its source: `[W#]` web, `[D#]` document, `[F#]` data.

---

## Architecture

```mermaid
flowchart TD
    UI["React + Vite frontend<br/>query box · uploads · live agent timeline · report"]
    API["FastAPI backend<br/>/api/research/stream (SSE) · /api/documents"]
    UI -- "HTTP + Server-Sent Events<br/>X-Session-Id header" --> API

    subgraph Pipeline["LangGraph pipeline (one run per question)"]
        P["Planner<br/>splits the question into up to 6 tasks"]
        W["Web agent<br/>Tavily / DuckDuckGo<br/>official sources first for legal questions"]
        R["RAG agent<br/>pgvector similarity search<br/>over your documents"]
        D["Data agent<br/>per-group summary computed in code<br/>+ whitelisted pandas operations"]
        RA["Research agent<br/>relevance filter, then synthesis<br/>into a cited draft"]
        FC["Fact checker<br/>claim-by-claim verdicts,<br/>document-vs-data discrepancies,<br/>confidence score"]
        RG["Report generator<br/>final report + code check of<br/>numbers, rankings and tables"]
        P --> W & R & D
        W & R & D --> RA --> FC --> RG
    end

    API --> P
    RG -- "report" --> API

    PG[("PostgreSQL + pgvector<br/>documents, text chunks, embeddings")]
    RD[("Redis<br/>search cache, rate limits, run history")]
    FS[("Upload folder<br/>CSV / XLSX files")]
    LLM{{"Google Gemini<br/>chat model + embeddings"}}

    R --> PG
    D --> FS
    W --> RD
    API --> RD
    P & W & R & D & RA & FC & RG -.-> LLM
```

### How a run works

1. **Planner** breaks the question into tasks and assigns each to the web, document or data agent.
2. **Web, RAG and data agents** run in parallel.
   - The **web agent** searches the web. For questions about laws and regulations (EU, UK, US, India) it searches official domains first, such as EUR-Lex and the European Commission.
   - The **RAG agent** embeds each task and retrieves the 5 most similar passages from your documents (minimum similarity 0.3).
   - The **data agent** first computes, in code, the mean, min and max of every numeric column for every group, with a ranking. The language model then picks extra operations from a fixed list: `describe`, `value_counts`, `groupby_agg`, `top_n`, `correlation` and `time_trend`. It chooses parameters only; it never writes code. When the question names a specific row (for example `RUN-008`), the full row is attached.
3. **Research agent** drops evidence that is not about the question. For example, it drops web results about a different company. If nothing relevant is left, the report says so and cites nothing. Otherwise it writes a cited draft.
4. **Fact checker** marks each claim supported, partial or unsupported. It also lists places where an uploaded document contradicts the uploaded data, then rewrites the draft accordingly.
5. **Report generator** formats the final report. A **code check** then compares every number, ranking and table that cites `[F#]` with the computed values, then either corrects the value or flags it under *Caveats*. If the formatted report has more than 3 problems, the fact-checked draft is shown instead.

The **confidence** shown in the timeline is the lower of two values: the model's own estimate and the share of supported claims. It is capped at 95%, or at 80% when a document contradicts the data.

---

## Requirements

- Python 3.11 (3.10 also works)
- Node.js 18 or newer
- Docker with Docker Compose, for PostgreSQL (with pgvector) and Redis
- A Google Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey))
- Optional: a Tavily API key for better web search ([tavily.com](https://tavily.com))

---

## Setup (local development)

### 1. Start PostgreSQL and Redis

From the project root:

```bash
docker compose up -d postgres redis
```

Both are reachable from this machine only (127.0.0.1). The database tables are created
automatically when the backend starts.

### 2. Configure the backend

```bash
cd backend
cp .env.example .env
```

Edit `.env` and set at least `GOOGLE_API_KEY`. Setting `TAVILY_API_KEY` and `LLM_FALLBACK_MODEL` is
recommended; see [Configuration](#configuration).

### 3. Install and run the backend

With conda:

```bash
conda create -n research python=3.11 -y
conda activate research
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8080
```

Or with a virtual environment:

```bash
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8080
```

Check that it is up: `curl http://localhost:8080/api/health` should return
`{"status":"ok","redis":true,"postgres":true}`. The interactive API docs are at
http://localhost:8080/docs.

### 4. Install and run the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev server forwards `/api` to the backend on port 8080.

### 5. Try it

Upload a CSV and/or a document in the left panel, then ask a question, for example:

- *"Which model has the best mean recall in my experiment results, and does the project report agree?"*
- *"What changes in the EU AI Act apply from August 2026?"*

`TEST_QUESTIONS.md` lists test questions with their expected answers for the sample files in the
project root.

### Run the tests

```bash
cd backend
python -m pytest
```

The tests need no API keys, database or Redis.

---

## Configuration

All settings are environment variables, read from `backend/.env`. The defaults are in
`backend/app/config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | (empty) | Gemini API key. Required. |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Chat model used by all agents. |
| `LLM_FALLBACK_MODEL` | (empty) | Backup model used when the main one is overloaded (429/503). Recommended. |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `gemini-embedding-001` / `768` | Embeddings for document search. Changing the dimension requires re-uploading documents. |
| `TAVILY_API_KEY` | (empty) | Web search. Without it, DuckDuckGo is used. |
| `DATABASE_URL` | `postgresql://research:research@localhost:5432/research` | PostgreSQL connection. |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection. |
| `UPLOAD_DIR` | `./uploads` | Where CSV/XLSX files are stored. |
| `MAX_UPLOAD_MB` | `25` | Maximum size per file. |
| `MAX_FILES_PER_UPLOAD` / `MAX_DOCS_PER_SESSION` | `10` / `50` | Upload limits. |
| `RUNS_PER_MINUTE` / `RUNS_PER_MINUTE_PER_IP` | `6` / `12` | Research runs allowed per session and per client IP. |
| `UPLOADS_PER_MINUTE_PER_IP` | `20` | Upload requests allowed per client IP. |
| `DOC_RETENTION_DAYS` | `30` | Uploaded files older than this are deleted (`0` keeps them forever). |
| `CORS_ORIGINS` | `http://localhost:5173,…` | Browser origins allowed to call the API. Only needed when the frontend is served from another origin. |
| `ENABLE_DOCS` | `true` | Serves `/docs` and `/openapi.json`. Set `false` in production. |

---

## Deploying

The project has been run and tested locally only. The steps below are what a deployment needs.
Read the [limitations](#limitations) first, especially the one about authentication.

1. **Build the frontend.** Serve the API from the same domain under `/api` (recommended), then:
   ```bash
   cd frontend && npm ci && npm run build      # output in frontend/dist
   ```
   If the API is on a different domain, build with `VITE_API_BASE=https://api.example.com npm run build`
   instead, and add the frontend's origin to `CORS_ORIGINS`.

2. **Run the backend and databases with Docker Compose.** Create a `.env` file next to
   `docker-compose.yml` with strong passwords:
   ```bash
   POSTGRES_PASSWORD=<long random value>
   REDIS_PASSWORD=<long random value>
   ```
   In `backend/.env`, set `ENABLE_DOCS=false` and your API keys. Then run:
   ```bash
   docker compose --profile full up -d --build
   ```
   The API listens on `127.0.0.1:8080` and runs as an unprivileged user. Postgres and Redis are
   not published outside the host.
   - `POSTGRES_PASSWORD` only applies when the database volume is first created. For an existing
     volume, change the password inside Postgres as well.

3. **Put a reverse proxy with HTTPS in front** (nginx, Caddy, …). It serves `frontend/dist` and
   forwards `/api` to `127.0.0.1:8080`. Turn off response buffering, so the live timeline streams,
   and limit the request size. An nginx example:
   ```nginx
   client_max_body_size 260m;             # 10 files x 25 MB

   location /api/ {
       proxy_pass http://127.0.0.1:8080;
       proxy_set_header Host $host;
       proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
       proxy_set_header X-Forwarded-Proto $scheme;
       proxy_buffering off;               # required for the live (SSE) stream
       proxy_read_timeout 600s;
   }

   location / {
       root /srv/research-assistant/frontend/dist;
       try_files $uri /index.html;
   }
   ```
   The per-IP rate limits need the real client address. The Docker image runs uvicorn with
   `--proxy-headers`. Set `FORWARDED_ALLOW_IPS` to the proxy's address if the proxy is not on the
   same host. If you run uvicorn yourself, add
   `--proxy-headers --forwarded-allow-ips <proxy address>`.

4. **Set a spending limit** or budget alert for your Gemini and Tavily keys. The rate limits slow
   abuse down, but they cannot stop someone who uses many IP addresses.

---

## Limitations

**Security and access**
- **There are no user accounts.** Each browser gets a random session ID, stored in `localStorage`
  and sent with every request. Anyone who learns a session ID can see and delete that session's
  uploads and run history. Do not use the app for confidential files unless you add authentication,
  for example basic auth or single sign-on at the reverse proxy.
- Rate limits are per session and per IP address. Users behind the same NAT or proxy share one IP
  limit.
- Web pages and uploaded documents are passed to the language model as untrusted text. The model
  has no tools it could misuse, and reports are rendered without raw HTML. Still, a page written to
  mislead can mislead the report.

**Answer quality**
- The **code check of the report** only covers numbers that cite uploaded data (`[F#]`). It
  recognises means, minimums, maximums, medians, totals, rankings and single rows. It works on the
  wording of sentences, so unusual phrasing can slip through or, rarely, be flagged wrongly.
  Numbers quoted from web pages or documents are checked only by the language-model fact checker.
- The **fact checker is a language model**. Its verdicts can be wrong, and the confidence
  percentage is a heuristic, not a calibrated probability.
- The **relevance check** treats capitalised names in the question (companies, places, products) as
  required. If the sources spell a name differently, the app may wrongly answer that nothing
  relevant was found.

**Data analysis**
- Only the fixed operations listed above are available. There are no joins across files, no
  arbitrary filters or formulas, no statistical tests and no automatic outlier detection.
- The automatic per-group summary uses one grouping column per table, chosen from the question, and
  at most 8 numeric columns.
- A name in the question that matches more than 20 rows is treated as a group, not as individual
  rows.

**Documents and web**
- Text is extracted from PDF, DOCX, TXT and MD files. Scanned PDFs (images) need OCR first, and
  tables inside PDFs are read as plain text.
- Document search returns the 5 most similar passages per task. Search is exact (no vector index),
  which is accurate but slows down with very large numbers of documents in one session.
- The web agent uses search-result snippets; it does not open and read full pages. Results can be
  out of date. The official-source preference covers legal questions about the EU, UK, US and India
  only.

**Operations**
- Everything depends on the Gemini API. When the model is overloaded (HTTP 503/429), steps are
  retried. If the final formatting step still fails, the fact-checked draft is shown instead.
  Setting `LLM_FALLBACK_MODEL` helps.
- A run usually takes 20–60 seconds. It holds one HTTP connection open for its whole length. There
  is no job queue, and closing the browser tab cancels the run.
- Run results are kept in Redis for 24 hours. Uploaded files are deleted after `DOC_RETENTION_DAYS`.
- The app has been tested with questions in English only.

---

## Project layout

```
backend/
  app/
    main.py              FastAPI app, CORS, upload size limit, cleanup task
    config.py            settings (environment variables)
    routers/             /api/research (SSE stream, history) and /api/documents
    agents/              planner, web/rag/data agents, researcher, relevance,
                         fact_checker, report, report_check, graph
    services/            data_ops (pandas operations), documents (ingestion),
                         vectorstore (pgvector), websearch
  tests/                 pytest suite (no external services needed)
  Dockerfile
frontend/
  src/                   React app: QueryBox, DocumentPanel, AgentTimeline, ReportView
docker-compose.yml       PostgreSQL + Redis (+ the API with --profile full)
```
