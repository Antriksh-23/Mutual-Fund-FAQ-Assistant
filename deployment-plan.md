# Deployment Plan: Split Hosting (Backend on Railway + Frontend on Vercel)

> **Architecture:** Static Zero-PII Frontend hosted globally on **Vercel** (`app/static/`) communicating over HTTPS + strict CORS with the stateless FastAPI + Two-Tier RAG Backend hosted as a Docker container on **Railway** (`app/` + `config/` + `data/snapshot/current/`).

```mermaid
flowchart LR
    U["User Browser"] -->|"HTTPS GET / (Static UI)"| V["Vercel Edge CDN\n(app/static/ + vercel.json)"]
    U -->|"HTTPS GET /api/config & POST /api/chat\n(CORS Allowlisted)"| R["Railway Docker Container\n(FastAPI + ChromaDB + BM25 + bge-small-en-v1.5)"]
    R -->|"Tier B Only (0-Token Tier A)"| G["Groq API\n(openai/gpt-oss-120b)"]
```

---

## 1. Why Split Railway + Vercel Works Cleanly Here

| Component | Host | Rationale |
| :--- | :--- | :--- |
| **Backend API (`app/main.py`)** | **Railway (Docker)** | `chromadb`, `sentence-transformers`, CPU PyTorch, and the pre-built `data/snapshot/current/` (~22 MB) exceed serverless bundle limits (e.g. Vercel's 250 MB limit) and require ~1–1.5 GB RAM in a persistent container. Pre-baking `BAAI/bge-small-en-v1.5` in [`Dockerfile`](./Dockerfile) keeps Railway boot time under a few seconds. |
| **Frontend UI (`app/static/`)** | **Vercel (Static)** | Pure static HTML/CSS/JS with zero build-time framework overhead, served globally with `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, and runtime `API_BASE_URL` injection via [`vercel.json`](./vercel.json). |

---

## 2. Implemented Code & Config Changes

1. **Configurable CORS on FastAPI ([`app/settings.py`](./app/settings.py), [`app/main.py`](./app/main.py)):**
   - Added `CORS_ALLOW_ORIGINS` (comma-separated origins) and `CORS_ALLOW_ORIGIN_REGEX` (optional regex for Vercel preview URLs) to `Settings`.
   - Mounted `CORSMiddleware` conditionally in `create_app()` with `allow_credentials=False` (Zero-PII stateless design), `allow_methods=["GET", "POST", "OPTIONS"]`, and `allow_headers=["Content-Type", "Accept", "X-Admin-Token"]`.
2. **Production Railway Container ([`Dockerfile`](./Dockerfile), [`.dockerignore`](./.dockerignore), [`railway.toml`](./railway.toml)):**
   - Installs CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) before `requirements.txt` to avoid multi-GB CUDA wheels.
   - Pre-caches `BAAI/bge-small-en-v1.5` into `/app/.cache/huggingface` during image build.
   - Copies `app/`, `config/`, `ingest/`, and `data/snapshot/current/`, binds `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`, and configures `/api/health` healthcheck (`healthcheckTimeout = 120`).
3. **Vercel Frontend Config & API Routing ([`vercel.json`](./vercel.json), [`.vercelignore`](./.vercelignore), [`app/static/config.js`](./app/static/config.js), [`app/static/index.html`](./app/static/index.html), [`app/static/app.js`](./app/static/app.js)):**
   - `vercel.json` explicitly sets `"framework": null` and `"installCommand": ""` (preventing Vercel's zero-config FastAPI detector from bundling `app/main.py` + `requirements.txt` into a >500 MB Python Lambda), sets `outputDirectory` to `app/static`, rewrites `/static/:path*` to `/:path*`, and adds security headers.
   - `.vercelignore` excludes backend Python/data/tests on Vercel CLI uploads while keeping Railway's `.dockerignore` separate.
   - `app/static/app.js` prefixes `/api/config` and `/api/chat` using `window.__API_BASE_URL__` (empty `""` locally for same-origin FastAPI serving, populated on Vercel from `API_BASE_URL` during build).

---

## 3. Step-by-Step Deployment Instructions

### Step 1 — Deploy the Backend on Railway
1. Go to [Railway](https://railway.app/) → **New Project** → **Deploy from GitHub repo** → select `Antriksh-23/Mutual-Fund-FAQ-Assistant`.
2. Railway automatically detects [`railway.toml`](./railway.toml) and [`Dockerfile`](./Dockerfile). Ensure the service has **at least 2 GB RAM** (1.5–2 GB recommended for PyTorch + ChromaDB).
3. In the Railway service → **Variables**, add:
   ```env
   APP_ENV=production
   LOG_LEVEL=INFO
   LLM_PROVIDER=groq
   GROQ_API_KEY=<your-groq-api-key>
   GROQ_MODEL=openai/gpt-oss-120b
   GROQ_REASONING_EFFORT=low
   GROQ_MAX_COMPLETION_TOKENS=320
   PREFER_DETERMINISTIC_TIER_A=true
   EMBEDDING_PROVIDER=local
   EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
   CORS_ALLOW_ORIGINS=https://your-vercel-app.vercel.app
   CORS_ALLOW_ORIGIN_REGEX=https://.*\.vercel\.app
   ```
   *(You can temporarily leave `CORS_ALLOW_ORIGINS` blank or set `CORS_ALLOW_ORIGIN_REGEX=https://.*\.vercel\.app` first, then lock `CORS_ALLOW_ORIGINS` to your exact Vercel domain after Step 2.)*
4. Go to **Settings → Networking → Generate Domain** to get your Railway HTTPS URL, e.g.:
   `https://mutual-fund-faq-assistant-production.up.railway.app`
5. Verify the backend directly in your browser or terminal:
   - `GET https://<your-railway-domain>/api/health` → expect `{"status": "ok", "schemes_loaded": 5, "freshness_status": "fresh", ...}`.
   - `GET https://<your-railway-domain>/api/config` → expect `disclaimer: "Facts-only. No investment advice."` and 3 `example_questions`.

### Step 2 — Deploy the Frontend on Vercel
1. Go to [Vercel](https://vercel.com/) → **Add New… → Project** → import `Antriksh-23/Mutual-Fund-FAQ-Assistant`.
2. Leave **Framework Preset** as **Other** (`vercel.json` handles `buildCommand`, `outputDirectory`, and `rewrites` automatically).
3. Under **Environment Variables**, add:
   - **Name:** `API_BASE_URL`
   - **Value:** `https://<your-railway-domain>` *(no trailing slash, e.g. `https://mutual-fund-faq-assistant-production.up.railway.app`)*
4. Click **Deploy**.
5. Once deployed, copy your production Vercel URL (e.g. `https://mutual-fund-faq-assistant.vercel.app`).

### Step 3 — Tighten Railway CORS & Verify Live End-to-End
1. Back in **Railway → Variables**, set:
   - `CORS_ALLOW_ORIGINS=https://<your-exact-vercel-domain>`
   - Remove `CORS_ALLOW_ORIGIN_REGEX` if you don't need preview deployments, or keep `https://.*\.vercel\.app` for PR previews.
   - Railway redeploys automatically when variables change.
2. Open `https://<your-vercel-domain>` and verify:
   - Sticky disclaimer `"Facts-only. No investment advice."` and `Snapshot: 2026-11-25` render cleanly (proving `/api/config` succeeded across CORS).
   - Click all 3 example chips and verify `1–3` sentences, `1` allowlisted citation URL, and `Last updated from sources: ...` footer.
   - Test an advisory query (`Should I invest in HDFC Mid Cap Fund?`), performance query (`What is the 3 year return of HDFC Small Cap Fund?`), and dummy PAN (`Check my PAN ABCDE1234F`).
   - Run the automated verifier against your live Railway URL from local if desired:
     ```powershell
     python -m tests.verify_live_manual --server-url https://<your-railway-domain> --skip-live-llm --skip-live-urls --skip-upstream
     ```
