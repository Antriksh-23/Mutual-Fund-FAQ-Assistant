# Mutual Fund FAQ Assistant (Facts-Only RAG)

> **Disclaimer:** `"Facts-only. No investment advice."`

A lightweight, compliance-first Retrieval-Augmented Generation (RAG) web assistant that answers objective, verifiable questions about **5 HDFC Mutual Fund Direct-Growth schemes** and official Indian mutual fund regulations (ELSS lock-in, Riskometer, TER/Direct vs. Regular definitions, and statement/capital gains download procedures) using strictly verified public **HDFC AMC**, **AMFI**, and **SEBI** sources.

---

## 1. Selected AMC, Schemes & Source Governance

- **Selected AMC:** **HDFC Mutual Fund** (`hdfcfund.com`)
- **In-Scope Reference Schemes (Direct Plan - Growth):**

| Scheme ID | Canonical Scheme Name | Category | Reference Groww Seed (Non-Indexed) | Official HDFC Source Basis |
| :--- | :--- | :--- | :--- | :--- |
| `hdfc_mid_cap_direct_growth` | HDFC Mid Cap Fund - Direct Plan - Growth | Mid Cap Fund | `groww.in/.../hdfc-mid-cap-fund-direct-growth` | Product Page, Factsheet (`2026-10-31`), SID/KIM (`2026-11-25`) |
| `hdfc_small_cap_direct_growth` | HDFC Small Cap Fund - Direct Plan - Growth | Small Cap Fund | `groww.in/.../hdfc-small-cap-fund-direct-growth` | Product Page, Factsheet (`2026-10-31`), SID/KIM (`2026-11-25`) |
| `hdfc_large_cap_direct_growth` | HDFC Large Cap Fund - Direct Plan - Growth | Large Cap Fund | `groww.in/.../hdfc-large-cap-fund-direct-growth` | Product Page, Factsheet (`2026-10-31`), SID/KIM (`2026-11-25`) |
| `hdfc_silver_etf_fof_direct_growth` | HDFC Silver ETF Fund of Fund - Direct Plan - Growth | Fund of Fund (Domestic) | `groww.in/.../hdfc-silver-etf-fof-direct-growth` | Product Page, Factsheet (`2026-10-31`), SID/KIM (`2026-11-25`) |
| `hdfc_multi_cap_direct_growth` | HDFC Multi Cap Fund - Direct Plan - Growth | Multi Cap Fund | `groww.in/.../hdfc-multi-cap-fund-direct-growth` | Product Page, Factsheet (`2026-10-31`), SID/KIM (`2026-11-25`) |

- **Strict Source Governance:**
  - The Groww URLs in `config/schemes.yaml` serve **strictly as non-indexed scope/alias seeds** (`groww_reference_url`).
  - Offline ingestion (`ingest/`) and runtime citation validation (`Gate 5`) enforce a strict domain allowlist (`hdfcfund.com`, `amfiindia.com`, `sebi.gov.in`) and hard denylist (`groww.in`, `valueresearchonline.com`, `moneycontrol.com`, `etmoney.com`, `kuvera.in`, `coin.zerodha.com`, `morningstar.*`).
  - Monthly Factsheet trailing-return/SIP-return tables are **quarantined** during ingestion (`contains_performance_numbers=True`) so return figures never enter the Tier B RAG index.

---

## 2. Architecture Overview (Two-Tier Grounded RAG + 5-Gate Compliance)

The application separates **offline snapshot ingestion** (`ingest/`) from a **stateless, zero-PII online runtime** (`app/`):

```mermaid
flowchart LR
    U["User Query"] --> G1["Gate 1: PII Firewall\n(In-RAM Pre-Log / Pre-LLM Block)"]
    G1 -- "PII Found" --> TPL["Deterministic Template"]
    G1 -- "Clean" --> G2["Gate 2: Intent & Policy Router\n(Advisory > Performance > Scope > Factual)"]
    G2 -- "Advisory / Performance / Out-of-Scope" --> TPL
    G2 -- "Factual" --> G3["Gate 3: Entity Resolution & Hybrid Retriever\n(Tier A scheme_facts.json + Chroma/BM25 RRF)"]
    G3 -- "Ambiguity / Low Sim" --> TPL
    G3 -- "Tier A Fast Path\n(0 LLM Tokens)" --> G5["Gate 5: Validator & Formatter\n(<=3 Sentences, 1 Allowlisted URL, Footer)"]
    G3 -- "Tier B Regulatory / Process\n(Compact Excerpts)" --> G4["Gate 4: Constrained Synthesis\n(temp=0.0, Groq / Gemini / OpenAI / Ollama)"]
    G4 --> G5
    TPL --> G5
```

### Key Architectural Guarantees
1. **Two-Tier Grounding:**
   - **Tier A (`data/snapshot/current/scheme_facts.json`):** Verified per-scheme JSON attributes (`expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, `benchmark_index`) with field-level `source_url` and `source_as_of_date`, eliminating cross-scheme metric swaps and stale factsheet vs. KIM conflicts.
   - **Tier B (`chroma/` + `bm25_index.pkl`):** Hybrid Dense (`BAAI/bge-small-en-v1.5`) + Lexical (`BM25Okapi`) retrieval fused via Reciprocal Rank Fusion ($k=60$), with calibrated abstention (`min_vector_sim >= 0.70` plus BM25 domain-token overlap in `0.70–0.76`).
2. **Token-Minimal RAG Mode (Groq Quota Friendly):**
   - Authoritative Tier A scheme queries (`PREFER_DETERMINISTIC_TIER_A=true`) resolve deterministically with **0 LLM calls and 0 tokens**.
   - Tier B regulatory/service queries select query-focused sentences capped at `LLM_TIER_B_MAX_CHUNKS=2`, `LLM_TIER_B_CHUNK_CHAR_LIMIT=420`, and `LLM_TIER_B_TOTAL_CHAR_BUDGET=950`, and configure `GroqLLMClient` (`openai/gpt-oss-120b`) with `reasoning_effort="low"`, `include_reasoning=False`, and `max_completion_tokens=320` to stay well inside tight rate limits (30 RPM / 1K RPD / 8K TPM / 200K TPD).
3. **Zero-PII & Deterministic Post-Validation:**
   - Gate 1 inspects raw queries in memory before any logging, retrieval, or LLM call across PAN, Verhoeff-validated Aadhaar, Email, Phone, OTP, and Account/Folio patterns.
   - FastAPI custom error handlers suppress raw `input` payloads on 422/500 responses, and `/api/chat` sets `Cache-Control: no-store`.
   - Gate 5 strips stray URLs, enforces finance-aware `1–3` sentences, verifies **1** allowlisted URL in `corpus_manifest.json`, and appends:
     ```text
     Source: <canonical_url>
     Last updated from sources: <YYYY-MM-DD>
     ```

---

## 3. Setup & Running Locally

### Prerequisites
- Python **3.11+** (tested on Python 3.12.10)
- Pre-built verified corpus snapshot is already included in `data/snapshot/current/` for zero-setup startup (or rebuild fresh via `ingest.run_pipeline`).

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Copy `.env.example` to `.env` and fill in your provider credentials (never commit `.env`):

```bash
cp .env.example .env
```

- **Option A — Groq (`openai/gpt-oss-120b`, recommended token-minimal config):**
  ```env
  LLM_PROVIDER=groq
  GROQ_API_KEY=<your-groq-api-key>
  GROQ_MODEL=openai/gpt-oss-120b
  GROQ_REASONING_EFFORT=low
  GROQ_MAX_COMPLETION_TOKENS=320
  PREFER_DETERMINISTIC_TIER_A=true
  EMBEDDING_PROVIDER=local
  EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
  ```
- **Option B — Google Gemini or OpenAI:** Set `LLM_PROVIDER=gemini` (`GEMINI_API_KEY`) or `LLM_PROVIDER=openai` (`OPENAI_API_KEY`).
- **Option C — Fully Local / Air-Gapped (`Ollama`):**
  ```env
  LLM_PROVIDER=ollama
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_MODEL=llama3.2
  EMBEDDING_PROVIDER=local
  ```
- **Option D — Zero-Key Deterministic Mode:** Even with no API key set, Tier A lookups and deterministic Tier B fallbacks operate gracefully without crashing.
- **Snapshot Freshness & Hot-Reload Controls (Optional, see `.env.example`):**
  ```env
  SNAPSHOT_MAX_AGE_DAYS=40
  ENABLE_SNAPSHOT_HOT_RELOAD=true
  SNAPSHOT_POLL_INTERVAL_SECONDS=30.0
  ADMIN_RELOAD_TOKEN=
  ```

### 3. Run the Web Server
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/` in your browser. Bootstrap metadata is exposed at `GET /api/config`, and `GET /api/health` reports snapshot readiness plus freshness telemetry (`snapshot_date`, `snapshot_age_days`, `freshness_status`: `"fresh" | "stale" | "unknown"` against `SNAPSHOT_MAX_AGE_DAYS`).

When `ENABLE_SNAPSHOT_HOT_RELOAD=true`, the server watches `data/snapshot/CURRENT_SNAPSHOT` and swaps `app.state.pipeline` in place without downtime when a new snapshot is promoted. You can also trigger an immediate reload via `POST /api/admin/reload` with header `X-Admin-Token: <ADMIN_RELOAD_TOKEN>` when `ADMIN_RELOAD_TOKEN` is configured.

### 4. Run Automated Tests & Golden Q&A Benchmark
```bash
# Full compliance, grounding, ingestion, and API/UI suite
pytest -v

# 48-query Golden Q&A evaluation (offline deterministic mode)
python -m tests.eval_golden_qa

# Optional: run Golden Q&A evaluation against your configured live LLM in .env
python -m tests.eval_golden_qa --live-llm

# Full Live & Manual Verification suite (live URLs, Tier A & quarantine audit,
# upstream change detection, live LLM Golden Q&A, live Uvicorn + zero-PII log check)
python -m tests.verify_live_manual
```

---

## 4. Corpus Refresh, Eval Gate & Snapshot Rollback Runbook

### Automated Eval-Gated Monthly Refresh (Recommended)
Run the Phase 6 orchestrator whenever HDFC Mutual Fund publishes its monthly factsheet or SEBI/HDFC issues an addendum:
```bash
# Conditional check -> staged ingest -> Golden Eval Gate -> atomic promotion
python -m ingest.orchestrate --verify-live-urls

# Optional: scan allowlisted HDFC pages for newer PDF links, apply config updates, and notify running API
python -m ingest.orchestrate --discover --apply-discovered --verify-live-urls --reload-url http://127.0.0.1:8000/api/admin/reload
```
The orchestrator compares upstream `ETag`, `Last-Modified`, and `SHA-256` digests against the active `corpus_manifest.json` (`skipped_unchanged` when nothing changed unless `--force` is passed). When sources change, it builds a staging snapshot via `build_staging_snapshot`, runs the Golden Q&A Eval Gate (`100%` compliance, `>= 98%` factual accuracy by default via `--min-accuracy`), aborts and cleans staging on gate failure, atomically swaps `data/snapshot/current/` + `CURRENT_SNAPSHOT` on pass, and appends a zero-PII run record to `data/snapshot/orchestration_history.jsonl`.

### Direct Ingestion Pipeline
To run Stages 1–5 directly without discovery or the Golden Eval Gate:
```bash
python -m ingest.run_pipeline --verify-live-urls
```
The pipeline fetches allowlisted PDFs/HTML to `data/raw/<run_id>/`, quarantines performance tables, validates all 5 schemes' Tier A attributes and Pillar 2/3 chunk counts in `ingest/verify.py`, builds Chroma + BM25 in a staging directory, and atomically promotes `data/snapshot/current/` while retaining timestamped snapshots under `data/snapshot/<timestamp>/`.

### Instant Rollback
If a newly published source document alters formatting or needs rollback to a prior verified snapshot:
```bash
python -m ingest.run_pipeline --rollback <snapshot_id>
```
With `ENABLE_SNAPSHOT_HOT_RELOAD=true`, the running FastAPI server picks up the updated `CURRENT_SNAPSHOT` pointer automatically (or trigger `POST /api/admin/reload` / restart `uvicorn` for immediate reload).

### CI & Scheduled Refresh Workflows (`.github/workflows/`)
- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Runs `pytest -v` and offline `python -m tests.eval_golden_qa` on pushes and pull requests to `main` / `master`.
- **[`.github/workflows/monthly-corpus-refresh.yml`](.github/workflows/monthly-corpus-refresh.yml):** Runs on the `10th` of each month at `03:00 UTC` (plus manual `workflow_dispatch` with optional `discover` and `force` inputs) to execute `python -m ingest.orchestrate --verify-live-urls`, re-run `pytest -v`, and open a PR if `config/` or `data/snapshot/current/` updated.

### Split Production Deployment (Railway Backend + Vercel Frontend)
See **[`deployment-plan.md`](./deployment-plan.md)** for full instructions on deploying the FastAPI + ChromaDB container to **Railway** ([`Dockerfile`](./Dockerfile), [`railway.toml`](./railway.toml)) and the static UI to **Vercel** ([`vercel.json`](./vercel.json)).

---

## 5. Known Architectural Trade-Offs & Limitations

1. **Fixed 5-Scheme Scope:** Covers only 1 AMC (**HDFC Mutual Fund**) and 5 Direct-Growth schemes (`Mid Cap`, `Small Cap`, `Large Cap`, `Silver ETF Fund of Fund`, `Multi Cap`), plus general ELSS lock-in, Riskometer, TER, and statement/CAS download rules. Other AMCs or HDFC schemes are intentionally refused via `OUT_OF_SCOPE`.
2. **Offline Snapshot Freshness vs. Real-Time NAV:** The runtime queries an immutable pre-verified snapshot rather than scraping live websites per request. Intraday/today's live NAV queries honestly disclose the snapshot `source_as_of_date` and link to the official HDFC disclosure rather than presenting stale data as real-time.
3. **3-Sentence & 1-Link Ceiling:** Complex multi-step portal workflows (such as capital gains / CAS download across CAMS, KFintech, or MFCentral) are condensed into `<= 3` factual sentences with **1** canonical AMFI/HDFC link.
4. **Performance-Table Quarantine:** Trailing return and SIP return tables inside monthly factsheets are intentionally excluded from the Tier B index; return/comparison queries route straight to the official HDFC Mutual Fund factsheet link without computing or reciting returns.
5. **External Portal & PDF Drift:** Official AMC/AMFI/SEBI URLs and PDF table layouts can change over time; `ingest/verify.py` blocks promotion on broken extractions so parser rules can be updated safely before corrupt data enters production.

---

## Disclaimer

> **Facts-only. No investment advice.**
