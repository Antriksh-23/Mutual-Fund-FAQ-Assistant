# Phase-Wise Implementation Plan: Mutual Fund FAQ Assistant (Facts-Only RAG)

> **Source Basis:** Derived directly from [`architecture.md`](./architecture.md) and [`problemStatement.md`](./problemStatement.md).
> **Guiding Principle:** *Prioritize accuracy over intelligence.* Build a provably compliant, deterministic, two-tier grounded RAG system before exposing the minimal UI.

---

## 1. Plan Overview & Phase Sequencing

This plan breaks the architecture into **Phase 0** (project scaffolding and typed contracts) followed by **Phases 1–5** (mapping 1:1 to [`architecture.md`](./architecture.md) §13) and **Phase 6** (end-to-end pipeline orchestration, quality-gated promotion, and zero-downtime reload). Each phase has explicit inputs, file deliverables, engineering tasks, edge-case rules, and blocking exit criteria.

```mermaid
flowchart LR
    P0["Phase 0\nScaffolding &\nTyped Schemas"] --> P1["Phase 1\nCorpus Discovery &\nConfig Registry"]
    P1 --> P2["Phase 2\nOffline Ingestion &\nTier A Fact Store"]
    P2 --> P3["Phase 3\n5-Gate Guardrails &\nRAG Core"]
    P3 --> P4["Phase 4\nFastAPI Server &\nMinimal Web UI"]
    P4 --> P5["Phase 5\nTest Suite, Golden Eval\n& README Deliverable"]
    P5 --> P6["Phase 6\nPipeline Orchestration,\nEval Gate & Hot-Reload"]
```

### Summary Schedule & Milestones

| Phase | Core Focus | Primary Artifacts | Key Milestone / Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Repo structure, dependencies, Pydantic v2 models | `requirements.txt`, `.env.example`, `app/settings.py`, shared schemas | Clean Python 3.11+ env; typed schemas import cleanly |
| **Phase 1** | Official URL discovery & YAML registries | `config/schemes.yaml`, `config/sources.yaml`, `config/templates.yaml` | All 5 schemes + 3 corpus pillars mapped to HTTP-200 allowlisted URLs |
| **Phase 2** | Allowlisted crawl, layout-aware PDF/HTML parse, Tier A + Hybrid index | `ingest/*.py`, `data/snapshot/current/` | Ingestion verification assertions pass; snapshot atomically promoted |
| **Phase 3** | Gates 1–5 (`PII` -> `Router` -> `Retriever` -> `LLM` -> `Validator`) | `app/guardrails/*.py`, `app/rag/*.py` | Zero PII leakage, strict routing precedence, `<=3` sentences + 1 URL + footer |
| **Phase 4** | Stateless REST endpoints & minimal static frontend | `app/main.py`, `app/static/*` | Interactive UI renders welcome, 3 chips, disclaimer, single citation & date |
| **Phase 5** | Adversarial tests, 40–50 Golden Q&A benchmark, `README.md` | `tests/*.py`, `tests/eval_golden_qa.py`, `README.md` | 100% compliance invariants; >=98% factual accuracy; final sign-off |
| **Phase 6** | Conditional refresh, eval-gated promotion, hot-reload & CI workflows | `ingest/discover.py`, `ingest/orchestrate.py`, `app/main.py`, `.github/workflows/*` | Unchanged runs short-circuit; bad staging fails eval gate; zero-downtime swap |

---

## 2. Phase 0 — Project Scaffolding, Environment & Shared Contracts

### Objective
Establish the Python 3.11+ project layout, pinned dependencies, environment configuration, and shared Pydantic v2 data models so offline ingestion (`ingest/`) and online runtime (`app/`) enforce identical schemas from day one.

### Prerequisites
- Local Python 3.11+ runtime installed.
- Existing specification documents: [`architecture.md`](./architecture.md), [`problemStatement.md`](./problemStatement.md).

### Tasks & Deliverables

1. **Create Repository Directory Tree** (aligned with [`architecture.md`](./architecture.md) §9.2):
   - Directories: `config/`, `ingest/`, `app/`, `app/guardrails/`, `app/rag/`, `app/static/`, `data/raw/`, `data/snapshot/`, `tests/`.
   - Package markers: `ingest/__init__.py`, `app/__init__.py`, `app/guardrails/__init__.py`, `app/rag/__init__.py`, `tests/__init__.py`.
2. **Author `requirements.txt` & `.env.example` & `.gitignore`**:
   - Core packages: `fastapi`, `uvicorn[standard]`, `pydantic>=2.0`, `pydantic-settings`, `pyyaml`, `httpx`, `PyMuPDF` (`fitz`), `pdfplumber`, `beautifulsoup4`, `trafilatura`, `chromadb`, `rank-bm25`, `sentence-transformers` (and/or optional provider SDKs `google-genai`, `openai`, `ollama`), `pytest`.
   - `.env.example`: LLM provider selector (`LLM_PROVIDER=groq|gemini|openai|ollama|mock`), token-budget controls (`PREFER_DETERMINISTIC_TIER_A`, `LLM_TIER_B_*`), embedding mode (`EMBEDDING_PROVIDER=local|api`), model names, snapshot path (`SNAPSHOT_DIR=data/snapshot/current`), and API key placeholders (never committed with real secrets).
   - `.gitignore`: Exclude `.env`, `__pycache__/`, `.pytest_cache/`, `data/raw/`, and timestamped historical snapshots (`data/snapshot/[0-9]*/`), while tracking `data/snapshot/current/` for zero-setup review (fully reproducible via `python -m ingest.run_pipeline`).
3. **Implement `app/settings.py` & Core Pydantic v2 Schemas**:
   - Typed settings loader reading `.env` and `config/*.yaml`.
   - Canonical models shared across `ingest/` and `app/`:
     - **Tier A (`SchemeRecord`, `SchemeAttribute`)**: `scheme_id`, `canonical_name`, `aliases`, `groww_reference_url`, `category`, `is_elss`, `official_urls` (`scheme_page`, `factsheet_pdf`, `sid_pdf`, `kim_pdf`), and `attributes` (`expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, `benchmark_index`), each holding `value`, `note`, `source_url`, `source_doc_title`, and `source_as_of_date`.
     - **Tier B (`ChunkMetadata`, `DocumentChunk`)**: `chunk_id` (SHA-256 of `(source_url, section_path, chunk_index)`), `corpus_pillar` (`scheme_doc | regulatory_amfi_sebi | service_guide`), `scheme_id` (`str | None`), `plan_scope` (`direct_growth | both_plans | general`), `topic_tags` (`expense_ratio`, `exit_load`, `min_sip`, `elss_lock_in`, `riskometer`, `benchmark`, `statements_capital_gains`, `investor_education`), `source_domain`, `source_url`, `source_type`, `source_as_of_date` (ISO `YYYY-MM-DD`), `content_raw`, `content_prefixed`.
     - **Manifest (`CorpusManifest`)**: `snapshot_id`, `snapshot_date`, per-document metadata (`source_url`, `source_as_of_date`, `sha256`, `source_type`), `consolidated_factsheet_url`, `schemes_directory_url`, and `educational_urls`.
     - **API DTOs (`ChatRequest`, `ChatResponse`, `ConfigResponse`, `HealthResponse`)**: matching [`architecture.md`](./architecture.md) §7.1.

### Verification & Exit Criteria
- `python -m venv .venv` + `pip install -r requirements.txt` succeeds cleanly.
- Importing `app.settings` and instantiating sample Pydantic models succeeds with strict validation (invalid domains, missing `source_as_of_date`, or invalid `corpus_pillar` enum values raise `ValidationError`).

---

## 3. Phase 1 — Corpus Discovery & Config Registry

> *Maps to [`architecture.md`](./architecture.md) §13, Phase 1.*

### Objective
Discover, verify, and pin every official AMC (`hdfcfund.com`), AMFI (`amfiindia.com`), and SEBI (`sebi.gov.in`) URL required to answer all 7 factual query categories and refusal routes, without indexing Groww or any third-party aggregator.

### Prerequisites
- Phase 0 complete.

### Tasks & Deliverables

1. **Map the 5 Groww Seed Schemes to Official HDFC AMC URLs (`config/schemes.yaml`)**:
   - Preserve the 5 Groww URLs solely as non-indexed `groww_reference_url` metadata and slug/alias matching seeds:
     1. `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth`
     2. `https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth`
     3. `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth`
     4. `https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth`
     5. `https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth`
   - For each scheme, locate and record its canonical official `hdfcfund.com` URLs:
     - `scheme_page` (official HDFC Mutual Fund product page)
     - `factsheet_pdf` (latest HDFC Mutual Fund Monthly Factsheet URL — consolidated or scheme-specific)
     - `sid_pdf` (Scheme Information Document PDF)
     - `kim_pdf` (Key Information Memorandum PDF)
   - Define `canonical_name`, `category`, `is_elss: false`, and comprehensive `aliases` (covering Groww slugs, common abbreviations such as `"hdfc mid cap"`, `"hdfc mid-cap opportunities"`, `"silver etf fof"`, and Direct-Growth variants).

2. **Curate Domain Governance & 3-Pillar Source Registry (`config/sources.yaml`)**:
   - Define strict **allowlist** (`hdfcfund.com`, `*.hdfcfund.com`, `amfiindia.com`, `*.amfiindia.com`, `sebi.gov.in`, `*.sebi.gov.in`) and hard **denylist** (`groww.in`, `valueresearchonline.com`, `moneycontrol.com`, `etmoney.com`, `kuvera.in`, `coin.zerodha.com`, `morningstar.*`).
   - Populate **Pillar 2 (`regulatory_amfi_sebi`)** verified URLs:
     - AMFI/SEBI pages defining **ELSS 3-year statutory lock-in**.
     - AMFI/SEBI **6-level Riskometer** & scheme categorization documentation.
     - AMFI/SEBI definitions of **TER (Direct vs. Regular)** and **Exit Load**.
     - Curated **educational refusal links** (AMFI investor education / SEBI investor portal) mapped to advisory refusal and PII privacy notices.
   - Populate **Pillar 3 (`service_guide`)** verified URLs:
     - Official HDFC AMC Investor Services / FAQ pages and AMFI **CAS / Account Statement / Capital Gains Statement** download guides (noting that mentions of CAMS/KFintech/MFCentral in official text are fine, while emitted citations always use `hdfcfund.com` or `amfiindia.com`).
   - Record official fallback URLs: `consolidated_factsheet_url` and `hdfc_schemes_directory_url`.

3. **Author Deterministic Templates & UI Config (`config/templates.yaml`)**:
   - Store the exact static strings required by [`architecture.md`](./architecture.md) §7.2 and §8:
     - `disclaimer`: `"Facts-only. No investment advice."`
     - `welcome_message`: Concise onboarding copy listing the 5 HDFC Direct-Growth schemes + general MF rules/statement guides.
     - `example_questions`: Exactly 3 factual chips (e.g., Expense Ratio of HDFC Mid-Cap Fund Direct Growth, Exit load & minimum SIP of HDFC Small Cap Fund, How to download capital gains statement).
     - `advisory_refusal`: Polite refusal + facts-only reminder + AMFI/SEBI educational link slot.
     - `performance_factsheet_only`: Explicit statement of no return calculations or performance comparisons + official HDFC Mutual Fund factsheet link slot.
     - `pii_blocked`: Privacy notice listing PAN/Aadhaar/account/OTP/email/phone + official AMFI/SEBI investor guidelines link slot.
     - `out_of_scope` & `scheme_ambiguity` & `low_confidence_abstain`: Polite boundary/clarification templates listing supported scope/schemes + official directory link slot.
   - Verify every template body has `<= 3` sentences and contains zero inline URLs (URLs are injected via Gate 5).

4. **Run URL Pre-Flight Check**:
   - Write a small validation check confirming every URL in `config/schemes.yaml`, `config/sources.yaml`, and `config/templates.yaml` (except `groww_reference_url`) passes allowlist validation and returns HTTP `200` with valid PDF or HTML content-type.

### Verification & Exit Criteria
- All 5 schemes have complete `official_urls` and `aliases` in `config/schemes.yaml`.
- All 3 corpus pillars have verified HTTP-200 official URLs in `config/sources.yaml`.
- Zero denylisted domains appear anywhere in crawlable `sources.yaml` entries.
- Every template in `config/templates.yaml` passes `<= 3` sentence validation.

---

## 4. Phase 2 — Offline Ingestion Pipeline & Tier A Fact Store

> *Maps to [`architecture.md`](./architecture.md) §13, Phase 2.*

### Objective
Build `ingest/` to download official documents, parse dense multi-column financial PDFs and HTML pages cleanly, quarantine performance/return tables, extract verified Tier A per-scheme attributes, build the Hybrid Vector + BM25 index, and atomically publish `data/snapshot/current/`.

### Prerequisites
- Phase 1 complete (`config/schemes.yaml` and `config/sources.yaml` populated with verified official URLs).

### Tasks & Deliverables

1. **Stage 1 — Allowlisted Fetcher (`ingest/fetch.py`)**:
   - Enforce domain allowlist & denylist check **before** issuing any HTTP request (hard fail on violation).
   - Fetch HTML and PDFs with resilient retry/backoff and explicit headers; save raw files to `data/raw/<run_id>/`.
   - Record fetch metadata manifest (`source_url`, `http_status`, `Last-Modified`, `ETag`, `fetched_at`, `sha256`, `local_path`).

2. **Stage 2 — Layout-Aware Parsers (`ingest/parse_pdf.py`, `ingest/parse_html.py`)**:
   - **PDF Parsing (`parse_pdf.py`)**:
     - Use `PyMuPDF` (`fitz`) to segment pages by section headings and extract document publication/`as_of_date` metadata.
     - Use `pdfplumber` to detect and extract tables, serializing multi-column TER, Load Structure, Minimum Investment, Riskometer, and Benchmark tables into normalized Markdown tables with column headers repeated/preserved on every row.
     - **Performance Table Quarantine (Critical Compliance Guard):** Detect tables/sections matching trailing return or SIP return headers (`1 Year`, `3 Years`, `5 Years`, `Since Inception`, `CAGR`, `XIRR`, `SIP Returns`, `Benchmark Returns`, `Value of Rs. 10,000 invested`) and tag them `contains_performance_numbers=True` so they are **excluded from the Tier B RAG index**, while keeping the factsheet URL in `corpus_manifest.json`.
   - **HTML Parsing (`parse_html.py`)**:
     - Parse official HDFC AMC, AMFI, and SEBI HTML pages using `BeautifulSoup` / `trafilatura`, stripping navigation menus, cookie banners, promotional widgets, and scripts.
     - Extract page publication / "Last Updated" date (`source_as_of_date`) where available, or fall back to verified HTTP `Last-Modified` / explicit config override date with audit log entry.

3. **Stage 3 — Section- & Scheme-Tagged Chunker (`ingest/chunker.py`)**:
   - Split parsed documents at logical section boundaries first (~350–500 tokens max, 50-token overlap inside narrative prose only).
   - **Never split Markdown tables mid-row**; keep table header rows attached when large tables require chunk splitting.
   - Ensure `"Direct"` vs. `"Regular"` plan labels remain explicitly attached to every TER and minimum investment row.
   - Generate `content_prefixed` by prepending `[Scheme Name | Section Title | Source Date: YYYY-MM-DD]` for embedding precision, and compute deterministic `chunk_id` (`sha256(source_url, section_path, chunk_index)`).

4. **Stage 4 — Tier A Fact Extraction & Blocking Verification (`ingest/extract_facts.py`, `ingest/verify.py`)**:
   - **`extract_facts.py`**: Populate `scheme_facts.json` for all 5 schemes across the 5 required attributes (`expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, `benchmark_index`) using deterministic table/regex extractors over parsed SID/KIM/Factsheet/scheme-page structures (if optional LLM-assisted extraction is used as fallback, verify extracted value as an exact substring of the source table/text before accepting).
   - **`verify.py` (Blocking Ingestion Assertions)** — fail pipeline and refuse snapshot promotion if ANY check fails:
     1. Any of the 5 schemes is missing `expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, or `benchmark_index`.
     2. Any attribute's `source_url` or any chunk's `source_url` fails domain allowlist validation or fails HTTP 200 verification.
     3. Any `source_as_of_date` is missing or fails strict ISO `YYYY-MM-DD` parsing.
     4. Any required pillar/topic (`elss_lock_in`, `statements_capital_gains`) has `0` indexed chunks.
     5. Any chunk tagged `contains_performance_numbers=True` appears in the indexable chunk list.

5. **Stage 5 — Hybrid Index Builder & Atomic Snapshot Promotion (`ingest/run_pipeline.py`)**:
   - Build dense embeddings (local `BAAI/bge-small-en-v1.5` via `sentence-transformers` default, or configured API embedder) into `data/snapshot/<timestamp>/chroma/`.
   - Build lexical index using `rank-bm25` over tokenized financial text (preserving tokens like `TER`, `1%`, `TRI`, `ELSS`, `CAS`, `IDCW`, `FoF`) and save to `data/snapshot/<timestamp>/bm25_index.pkl`.
   - Write `scheme_facts.json` and `corpus_manifest.json` inside `data/snapshot/<timestamp>/`.
   - **Atomic Snapshot Swap**: Promote `data/snapshot/<timestamp>/` to `data/snapshot/current` only after `verify.py` passes completely. *(Implementation note for Windows: implement atomic pointer promotion with `os.replace` on a `CURRENT_SNAPSHOT` pointer file or directory junction/symlink fallback so snapshot swaps never fail on Windows without Developer Mode privileges, while retaining older `<timestamp>/` directories for rollback.)*

### Verification & Exit Criteria
- `python -m ingest.run_pipeline` completes end-to-end with exit code `0`.
- `data/snapshot/current/` contains `scheme_facts.json`, `corpus_manifest.json`, `bm25_index.pkl`, and `chroma/`.
- Manual spot-check confirms all 5 schemes' Direct-Growth TER, exit load, min SIP, Riskometer, and benchmark match official HDFC source documents verbatim, and zero trailing-return numbers exist in indexed chunks.

---

## 5. Phase 3 — Five-Gate Guardrails & RAG Core

> *Maps to [`architecture.md`](./architecture.md) §13, Phase 3.*

### Objective
Implement the complete five-gate compliance and retrieval pipeline (`app/guardrails/` and `app/rag/`) so every query is screened for PII, routed by strict safety precedence, grounded deterministically in Tier A + Tier B evidence, synthesized concisely at `temperature=0.0`, and post-validated before leaving the backend.

### Prerequisites
- Phase 2 complete (verified `data/snapshot/current/` available).

### Tasks & Deliverables

1. **Gate 1 — Pre-Execution PII Firewall (`app/guardrails/pii_firewall.py`)**:
   - Inspect raw query strictly in RAM *before* logging, caching, embedding, or LLM API calls.
   - Implement detectors for all 6 required entities:
     - **PAN:** `\b[A-Z]{5}[0-9]{4}[A-Z]\b` (case-insensitive, normalized whitespace handling for obfuscated spacing checks if needed carefully without false positives).
     - **Aadhaar:** `\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b` validated via **Verhoeff checksum** + contextual trigger (`aadhaar` / `uidai` near 12 digits).
     - **Email:** `[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+`.
     - **Phone:** `(?:\+91[\s-]?)?[6-9][0-9]{9}\b` and context triggers (`phone`, `mobile`, `contact no` + digits).
     - **OTP:** Context keywords (`otp`, `one time password`, `verification code`, `pin`) near 4–8 digit tokens.
     - **Account / Folio:** Context keywords (`account`, `a/c`, `folio`, `demat`, `bank`) near 8–18 alphanumeric/digit tokens.
   - On detection: return `PIIBlockedResult(category=...)`, discard raw query, emit **only** `{event: "pii_blocked", category, timestamp}` to structured logger, and short-circuit to the PII refusal template.

2. **Gate 2 — Deterministic Intent & Policy Router (`app/guardrails/router.py`)**:
   - Implement two-stage classifier: deterministic high-precision regex/keyword rules first, with optional lightweight structured LLM classifier (`temperature=0.0`) only for ambiguous phrasing.
   - Enforce strict safety precedence:
     `PII > ADVISORY > PERFORMANCE > OUT_OF_SCOPE > FACTUAL_SCHEME / FACTUAL_REGULATORY_PROCESS`
   - Implement mixed-intent precedence rules (`architecture.md` §6.2):
     - Advisory + factual/performance -> routes to `ADVISORY` refusal + AMFI/SEBI educational link.
     - Performance + factual (no advice) -> routes to `PERFORMANCE` factsheet-only redirect + official HDFC factsheet link.
   - Handle non-ELSS trap queries (e.g., *"ELSS lock-in for HDFC Mid-Cap?"*) by routing as `FACTUAL_REGULATORY_PROCESS` (or hybrid flag) so the answer states the 3-year ELSS statutory rule while clarifying HDFC Mid-Cap is not an ELSS scheme.
   - Detect unsupported AMCs/schemes (e.g., *"HDFC Flexi Cap"*, *"SBI Bluechip"*) and non-MF topics (stocks, crypto) -> `OUT_OF_SCOPE`.

3. **Gate 3 — Entity Resolution & Hybrid Grounded Retriever (`app/rag/entities.py`, `app/rag/retriever.py`)**:
   - **`entities.py`**:
     - Resolve Groww slugs, scheme names, and fuzzy aliases from `config/schemes.yaml` to canonical `scheme_id`(s).
     - Detect **missing-scheme ambiguity** on scheme-attribute queries (e.g., *"What is the expense ratio?"* with no scheme named) -> return clarification listing the 5 supported HDFC Direct-Growth schemes + HDFC directory URL.
     - Enforce **Direct - Growth** plan default; surface explicit Regular vs. Direct distinction only when user explicitly asks about plan differences.
     - Map query keywords to target attribute/topic tag (`expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, `benchmark_index`, `elss_lock_in`, `statements_capital_gains`), including query-side synonym expansion for `statements_capital_gains` (`capital gains statement` / `tax statement` -> also match `Consolidated Account Statement`, `CAS`, `e-CAS`, `account statement`, `MFCentral`, since official AMFI/HDFC docs use CAS/eServices terminology).
     - Flag temporal/live-NAV phrasing (`today's NAV`, `live NAV`, `current NAV`) so the response discloses snapshot `source_as_of_date` honestly or directs to the official scheme page/factsheet instead of presenting offline snapshot NAV as live.
   - **`retriever.py`** *(tuned from empirical analysis of the `956`-chunk `BAAI/bge-small-en-v1.5` + `BM25Okapi` snapshot)*:
     - Load read-only snapshot (`scheme_facts.json`, `corpus_manifest.json`, `bm25_index.pkl`, `chroma/` collection `mutual_fund_faq_chunks`) at startup.
     - **Two-Stage Metadata Filtering (ChromaDB 1.5.9 Constraint):** Because `topic_tags` is stored in Chroma as a pipe-delimited string (`"|expense_ratio|min_sip|"`) and Chroma 1.5.9's `where` `$contains` does not match string substrings, pass Chroma `where` filters **only** for exact scalar fields (`scheme_id`, `corpus_pillar`), fetch an expanded dense candidate pool (`n_results=25`), and apply exact `target_topic in chunk.metadata.topic_tags` filtering in Python alongside BM25 candidate filtering.
     - **Single-scheme core attribute (`FACTUAL_SCHEME`)**:
       - Ground primary answer value, `source_url`, and `source_as_of_date` strictly from **Tier A (`scheme_facts.json`)** (preventing dense-ranking mismatches such as `Quantitative Measures/Risk` outranking Riskometer text, or older `2026-10-31` Factsheet `1 year` exit load chunks outranking newer `2026-11-25` KIM `30 days` exit load for HDFC Multi Cap Fund).
       - Retrieve top-2 supporting chunks from **Tier B** filtered by `scheme_id == target_scheme_id AND target_topic in topic_tags`, **excluding stale contradictory chunks** whose `source_as_of_date < tier_a_attr.source_as_of_date` and prioritizing chunks matching the verified Tier A attribute document/value.
     - **Multi-attribute / 2-scheme factual comparison / `FACTUAL_REGULATORY_PROCESS`**:
       - Execute scalar-filtered + Python topic-filtered **Dense top-15** + **BM25 top-15** (reusing `tokenize_financial_text`), fuse with **Reciprocal Rank Fusion (RRF, $k=60$)** with a light recency tie-breaker, apply per-source section deduplication so one document does not crowd out complementary sources (e.g., pairing AMFI Download CAS with HDFC SAI eServices), and select top-3 chunks.
     - **Calibrated Abstention Gate:** Because `BAAI/bge-small-en-v1.5` compresses cosine similarities (`~0.55` on unrelated CEO queries and `~0.685` on out-of-scope stock dividend queries vs. `0.71–0.77` for valid regulatory/service queries and `0.85–0.91` for scheme queries), require **`min_vector_sim >= 0.70`** (updating the initial `0.45` baseline in `app/settings.py` / `.env.example`) **AND**, when `0.70 <= dense_sim < 0.76`, require non-zero BM25 domain-token overlap within the filtered pillar/topic before invoking Gate 4; otherwise abstain cleanly with the official directory link.

4. **Gate 4 — Provider-Agnostic Constrained Generator (`app/rag/llm_client.py`, `app/rag/generator.py`)**:
   - **`llm_client.py`**: Define clean `LLMClient` protocol/ABC with adapters for `Groq` (OpenAI-compatible `openai/gpt-oss-120b` with `reasoning_effort="low"` and `include_reasoning=False`), `Gemini`, `OpenAI`, `Ollama` (local), plus a `MockLLMClient` for deterministic offline testing. Configure `temperature=0.0`, `top_p=1.0`, `max_tokens=180`.
   - **`generator.py`**:
     - Build strict grounding system prompt instructing the model to use *only* supplied Tier A facts and Tier B chunks, write `<= 3` plain-text factual sentences, never output URLs/links/footers, and never compute returns or give opinions.
     - Support optional zero-LLM deterministic phrasing for straightforward single-attribute Tier A lookups (`benchmark_index`, `riskometer`, `expense_ratio_direct`) when desired or as fallback if LLM provider is unavailable.

5. **Gate 5 — Post-Generation Compliance Validator & Formatter (`app/guardrails/validator.py`)**:
   - Execute deterministic post-processing on every response (both LLM-generated prose and deterministic templates):
     1. **URL Sanitization:** Strip any raw URLs or markdown links `[label](url)` from body prose.
     2. **Prohibited Content Scan:** Scan prose against Advisory regex (`\b(should invest|recommend|buy|sell|better fund|best fund|good time to invest|ideal for you|guaranteed returns)\b`) and Performance Calculation regex (`\b(cagr|xirr|annualized return|trailing return|outperform|underperform|corpus value would be)\b`, skipped only inside the authorized refusal template). If triggered, discard LLM draft and substitute deterministic refusal/abstention template.
     3. **Finance-Aware 3-Sentence Enforcement:** Split prose while protecting numeric decimals (`0.75%`), currency (`Rs. 100`, `Rs. 5,000`), and standard abbreviations (`e.g.`, `i.e.`, `Ltd.`, `No.`, `w.e.f.`). Trim cleanly to max 3 complete sentences (or fall back to Tier A deterministic summary if trimming breaks completeness).
     4. **Single-Citation Injection:** Resolve exactly **1 canonical URL** (Tier A attribute `source_url` for single-scheme attribute; consolidated `HDFC Monthly Factsheet` URL for 2-scheme comparison; top-ranked retrieved URL for regulatory/service; template-assigned URL for refusals/abstentions) and assert membership in `allowlist` AND `corpus_manifest.json` verified URL set.
     5. **Freshness Footer Injection:** Append exact two-line suffix from `corpus_manifest.json`:
        ```text
        Source: <canonical_url>
        Last updated from sources: <YYYY-MM-DD>
        ```

### Verification & Exit Criteria
- Running an offline Python harness simulating all 6 routes (`PII_BLOCKED`, `ADVISORY`, `PERFORMANCE`, `OUT_OF_SCOPE`, `FACTUAL_SCHEME`, `FACTUAL_REGULATORY_PROCESS`) confirms Gate 1–5 invariants hold for every route.
- Zero PII strings ever reach logs, Gate 3, or Gate 4.
- Every returned payload contains `1 <= len(answer_sentences) <= 3`, `1` allowlisted `citation_url`, and valid `last_updated` date from `corpus_manifest.json`.

---

## 6. Phase 4 — FastAPI Backend & Minimal Web UI

> *Maps to [`architecture.md`](./architecture.md) §13, Phase 4.*

### Objective
Expose the 5-gate pipeline via a stateless FastAPI service and deliver a clean, compliant single-page web interface displaying the welcome message, 3 clickable example questions, persistent disclaimer, single external citation link, and freshness footer.

### Prerequisites
- Phase 3 complete (all 5 gates and RAG orchestrator operational).

### Tasks & Deliverables

1. **FastAPI Application & Lifecycle (`app/main.py`)**:
   - Use FastAPI `lifespan` context to load `data/snapshot/current/` (`scheme_facts.json`, `corpus_manifest.json`, `bm25_index.pkl`, Chroma collection) and `config/templates.yaml` into read-only memory.
   - Disable request-body access logging on `/api/chat` and ensure error handlers never echo raw user queries (preventing accidental PII leakage in server logs or stack traces).
   - Implement the 4 REST endpoints defined in [`architecture.md`](./architecture.md) §7.1:
     - `GET /`: Serve `app/static/index.html`.
     - `GET /api/config`: Return `{welcome_message, disclaimer, example_questions, supported_schemes, corpus_as_of}`.
     - `POST /api/chat`: Accept `{query}` (with sane length validation), run Gates 1 -> 2 -> 3 -> 4 -> 5, and return `{answer_sentences, citation_url, citation_label, last_updated, formatted_response, route}`.
     - `GET /api/health`: Return `{status: "ok", snapshot_id, schemes_loaded: 5}` (or degraded status if snapshot missing/incomplete).

2. **Minimal Frontend (`app/static/index.html`, `app/static/styles.css`, `app/static/app.js`)**:
   - **Sticky Disclaimer Banner:** Always visible at the top of the viewport displaying `"Facts-only. No investment advice."` (never collapsible or hidden).
   - **Welcome Card & 3 Example Chips:** Hydrated dynamically from `GET /api/config`; clicking any of the 3 chips populates the input and triggers `POST /api/chat`.
   - **Zero-PII UI Surface:**
     - No sign-up, login, email, phone, or PAN inputs.
     - No `localStorage`, `sessionStorage`, or cookie persistence of user queries/chat history (strictly in-memory for the current browser tab).
     - Explicit input placeholder warning users not to enter PAN, Aadhaar, account numbers, or personal details.
   - **Compliant Response Card Rendering:**
     - Displays the `1–3` answer sentences cleanly.
     - Renders **exactly 1** external citation anchor (`target="_blank" rel="noopener noreferrer"`).
     - Renders `Last updated from sources: <YYYY-MM-DD>` footer verbatim beneath the citation.
     - Shows graceful inline loading state and safe network-error message without retrying PII-sensitive inputs blindly.

### Verification & Exit Criteria
- `uvicorn app.main:app --reload` starts cleanly; `GET /api/health` returns `{"status": "ok", ..., "schemes_loaded": 5}`.
- `GET /api/config` returns `"Facts-only. No investment advice."` and `len(example_questions) == 3`.
- Manual browser walkthrough (desktop + mobile viewport) verifies clicking all 3 example chips, submitting a factual query, an advisory query, a performance query, and a dummy PAN query (verifying UI renders clean refusal and server logs contain zero PAN text).

---

## 7. Phase 5 — Verification, Evaluation Harness & Documentation Deliverables

> *Maps to [`architecture.md`](./architecture.md) §13, Phase 5.*

### Objective
Build comprehensive automated compliance tests, run the 40–50 query Golden Q&A evaluation benchmark, and author the final `README.md` deliverable satisfying every requirement in [`problemStatement.md`](./problemStatement.md) §§6–7.

### Prerequisites
- Phase 4 complete (backend + UI operational).

### Tasks & Deliverables

1. **Automated Unit & Compliance Test Suites (`pytest`)**:
   - **`tests/test_pii_firewall.py`**:
     - Test PAN (standard + lowercase + tricky surrounding text), valid & invalid Verhoeff Aadhaar numbers (with spaces/hyphens and `aadhaar` keyword), Indian phone numbers (`+91`, 10-digit), emails, OTPs, and account/folio patterns.
     - Assert 100% block rate, 0 calls to retriever/LLM (via spy/mock), and 0 raw PII substrings in captured `caplog`.
   - **`tests/test_router_compliance.py`**:
     - Test advisory triggers (*"Should I invest in HDFC Mid-Cap?"*, *"Which fund is better?"*, *"Best SIP for 5 years?"*).
     - Test performance triggers (*"3-year return of HDFC Small Cap"*, *"Calculate Rs. 5000 SIP value"*, *"Compare performance of Large Cap vs Mid Cap"*).
     - Test mixed-intent precedence (`ADVISORY` > `PERFORMANCE` > `FACTUAL`).
     - Test unsupported schemes (*"HDFC Flexi Cap TER"*, *"SBI Bluechip"*) and non-MF queries -> `OUT_OF_SCOPE`.
   - **`tests/test_output_validator.py`**:
     - Test URL stripping when simulated LLM leaks markdown or bare URLs.
     - Test advisory/return phrase regex fallback overriding rogue LLM prose.
     - Test sentence counting across decimals (`0.75%`), currency (`Rs. 100`), and abbreviations (`e.g.`, `No.`), asserting `<= 3` sentences always.
     - Assert exact 1 URL on `{hdfcfund.com, amfiindia.com, sebi.gov.in}` and exact `Last updated from sources: <YYYY-MM-DD>` footer.
   - **`tests/test_retrieval_grounding.py`**:
     - Cross-scheme isolation: ask TER, Exit Load, Min SIP, Riskometer, and Benchmark across all 5 HDFC schemes and assert 0 metric swaps between schemes.
     - Plan isolation: verify Direct-Growth TER is returned instead of Regular Plan TER.
     - Ambiguity handling: query *"What is the expense ratio?"* without scheme name -> clarification listing the 5 schemes.
     - Performance quarantine check: confirm trailing return strings from factsheet PDFs are absent from Tier B search results.
   - **API & UI Smoke Tests** (in `tests/test_api_ui.py` or `eval_golden_qa.py`):
     - FastAPI `TestClient` checks on `/`, `/api/config`, `/api/health`, `/api/chat`: confirm welcome message, 3 example chips, and exact `"Facts-only. No investment advice."` disclaimer in served HTML/config.

2. **Golden Q&A Benchmark Runner (`tests/eval_golden_qa.py` + `tests/golden_qa.json`)**:
   - Curate **40–50 realistic queries** spanning:
     - All 7 factual categories (Expense Ratio, Exit Load, Min SIP, ELSS Lock-In, Riskometer, Benchmark Index, Statement & Capital Gains Downloads) across all 5 HDFC schemes.
     - Factual 2-scheme comparisons (e.g., Min SIP of Large Cap vs. Small Cap -> 1 consolidated factsheet link).
     - ELSS non-ELSS trap (e.g., *"ELSS lock-in for HDFC Mid-Cap"*).
     - Advisory, Performance, PII, Ambiguous, and Out-of-Scope edge cases.
   - Run evaluation end-to-end and report metrics:
     - Factual accuracy vs. Tier A verified ground truth (Target: **>= 98%**).
     - Compliance pass rate (`<= 3` sentences, exact 1 allowlisted URL, freshness footer, 0 advice, 0 return calcs, 0 PII leaks) (Target: **100%**).

3. **Final Documentation Deliverable (`README.md`)**:
   - **Setup Instructions:** Python 3.11+ setup, `.env` configuration (Groq / Gemini / OpenAI cloud LLM vs. fully local `Ollama` + `sentence-transformers`), ingestion command (`python -m ingest.run_pipeline`), server startup (`uvicorn app.main:app`), and test execution (`pytest` + `python -m tests.eval_golden_qa [--live-llm]`).
   - **Selected AMC & Schemes:** **HDFC Mutual Fund** and the 5 Direct-Growth schemes (referencing Groww seed context and official HDFC AMC / AMFI / SEBI sources).
   - **Architecture Overview:** Concise explanation + diagram of the **Two-Tier Grounded Retrieval** + **Five-Gate Compliance Pipeline**.
   - **Disclaimer Snippet:** Exact `"Facts-only. No investment advice."`.
   - **Corpus Refresh & Rollback Runbook:** Monthly post-factsheet sync procedure and snapshot rollback instructions.
   - **Known Architectural Trade-Offs & Limitations:** Transparently document the 5 limitations from [`architecture.md`](./architecture.md) §12 (fixed 5-scheme scope, offline snapshot vs. live NAV, 3-sentence/1-link ceiling for multi-step portal guides, performance-table quarantine, external AMC PDF layout drift).

### Verification & Exit Criteria (`problemStatement.md` §7 Sign-Off)
- `pytest` passes 100% with 0 skipped compliance assertions.
- `python -m tests.eval_golden_qa` achieves **>= 98%** grounded factual accuracy and **100%** compliance formatting/refusal/PII invariants.
- `README.md` covers all 4 required deliverable sections plus the exact disclaimer snippet.

---

## 8. Phase 6 — Pipeline Orchestration, Eval-Gated Promotion & Operational Automation

### Objective
Automate the full lifecycle around the verified offline ingestion pipeline (`ingest/`) and stateless online runtime (`app/`) so monthly HDFC factsheet/SID/KIM refreshes are discovered safely, rebuilt only when upstream official documents change, validated against the Golden Q&A compliance & accuracy benchmark *before* promotion, and hot-reloaded by the running FastAPI service with zero downtime and zero PII retention.

### Prerequisites
- Phases 0–5 complete (`ingest/run_pipeline.py`, `app/rag/pipeline.py`, `app/main.py`, and `tests/eval_golden_qa.py` operational).

### Tasks & Deliverables

1. **Allowlisted Source Discovery & Conditional Change Detection (`ingest/discover.py`)**:
   - **Official Document Discovery:** Inspect strictly allowlisted `hdfcfund.com` pages (e.g., `sources.hdfc_schemes_directory_url` and configured scheme pages) using pre-request `assert_url_allowed` governance to detect newly published Monthly Factsheet, SID, or KIM PDF links, verify HTTP `200` + `%PDF-` payload headers, and surface candidate config updates without ever querying or citing denylisted domains.
   - **Conditional Change Detection (`ETag` / `Last-Modified` / `SHA-256`):** Compare configured source URLs, HTTP cache headers (`ETag`, `Last-Modified`), and content `sha256` digests against the active `data/snapshot/current/corpus_manifest.json` (and any linked `fetch_manifest.json`). When all sources are unchanged and `--force` is not set, short-circuit with `skipped_unchanged` to avoid unnecessary Chroma/BM25 rebuilds.

2. **Staged Quality-Gated Orchestrator & Run Telemetry (`ingest/run_pipeline.py`, `ingest/orchestrate.py`)**:
   - Refactor `ingest/run_pipeline.py` to expose `build_staging_snapshot(...)` (running Stages 1–5 into `_staging_<snapshot_id>` through `verify_snapshot_artifacts`) separately from `promote_snapshot_atomically(...)`.
   - Implement `ingest/orchestrate.py` (`python -m ingest.orchestrate`) chaining:
     `discovery (optional) -> conditional change detection -> build_staging_snapshot -> Golden Q&A Eval Gate (100% compliance, >= 98% factual accuracy) -> atomic promotion -> optional API reload notification`.
   - On Eval Gate failure, remove `_staging_<snapshot_id>`, preserve `data/snapshot/current/` intact, and return a non-zero exit code.
   - Persist zero-PII `OrchestrationRunRecord` JSON lines to `data/snapshot/orchestration_history.jsonl` capturing `run_id`, timestamps, `status`, `snapshot_id`, changed/unchanged counts, eval metrics, and duration.

3. **Zero-Downtime Snapshot Hot-Reload & Freshness Health (`app/main.py`, `app/schemas.py`, `app/settings.py`)**:
   - Extend `HealthResponse` with `snapshot_date`, `snapshot_age_days`, and `freshness_status` (`"fresh" | "stale" | "unknown"`) evaluated against `SNAPSHOT_MAX_AGE_DAYS` (default `40` days).
   - Add snapshot-pointer watching (`CURRENT_SNAPSHOT`) inside FastAPI `lifespan` (controlled by `ENABLE_SNAPSHOT_HOT_RELOAD` and `SNAPSHOT_POLL_INTERVAL_SECONDS`) plus an optional token-protected `POST /api/admin/reload` endpoint (`X-Admin-Token` matching `ADMIN_RELOAD_TOKEN`) that builds a new `MutualFundFAQPipeline`, atomically swaps `app.state.pipeline`, and closes the superseded Chroma client cleanly.

4. **CI/CD & Scheduled Monthly Refresh Workflows (`.github/workflows/`)**:
   - **`.github/workflows/ci.yml`:** Run `pytest -v` and offline `python -m tests.eval_golden_qa` on pushes and pull requests.
   - **`.github/workflows/monthly-corpus-refresh.yml`:** Scheduled monthly post-factsheet cron (`10th` of each month) + `workflow_dispatch` executing `python -m ingest.orchestrate --verify-live-urls`, re-running `pytest`, and opening a reviewable PR when `data/snapshot/current/` updates.

### Verification & Exit Criteria
- `ingest/orchestrate.py` unit/integration tests verify:
  - Unchanged upstream manifests trigger `skipped_unchanged` without rebuilding indices.
  - A failing Golden Eval Gate aborts promotion, cleans staging, and leaves `data/snapshot/current/` untouched.
  - Passing staging builds promote atomically and append a zero-PII record to `orchestration_history.jsonl`.
- `app/main.py` tests verify `GET /api/health` freshness fields (`fresh` vs `stale`), automatic hot-reload when `CURRENT_SNAPSHOT` changes, and `POST /api/admin/reload` token enforcement.

---

## 9. Key Engineering Risks & Mitigations

| Risk | Affected Phase | Concrete Mitigation |
| :--- | :--- | :--- |
| **HDFC Monthly Factsheet PDF layout changes or multi-column extraction errors** | Phase 2 | Combine `PyMuPDF` heading segmentation with `pdfplumber` table geometry; enforce blocking non-null checks in `ingest/verify.py` and keep prior `data/snapshot/<timestamp>/` for instant rollback. |
| **Windows symlink permission errors during atomic snapshot swap** | Phase 2 | Use a `CURRENT_SNAPSHOT` pointer file (atomically swapped via `os.replace`) or junction fallback alongside symlink support so `python -m ingest.run_pipeline` runs unprivileged on Windows and Linux. |
| **Aadhaar 12-digit regex matching random numeric IDs** | Phase 3 | Require **Verhoeff checksum validation** on standalone 12-digit matches (unless accompanied by `aadhaar`/`uidai` keyword) to eliminate false positives. |
| **Sentence splitter breaking on financial decimals (`0.75%`) or currency (`Rs. 100`)** | Phase 3 | Implement finance-aware boundary rules protecting decimal points (`\d\.\d`), Indian abbreviations (`Rs.`, `No.`, `e.g.`, `i.e.`, `Ltd.`, `w.e.f.`), and verify with edge-case tests in `test_output_validator.py`. |
| **Statement / CAS guides mentioning CAMS, KFintech, or MFCentral** | Phase 1–3 | Allow factual summary of official HDFC/AMFI instructions inside prose while strictly sourcing chunks and emitted citation URLs only from `hdfcfund.com` or `amfiindia.com`. |
| **LLM API unavailability during CI or local review** | Phase 3–5 | Keep Gate 4 `LLMClient` provider-agnostic (`Ollama` local support + `MockLLMClient` for deterministic unit tests) and support zero-LLM deterministic phrasing for single-attribute Tier A lookups. |
| **`BAAI/bge-small-en-v1.5` cosine compression & multi-date PDF conflicts** | Phase 3 | Calibrate abstention to `min_vector_sim >= 0.70` + BM25 lexical overlap guard, post-filter pipe-delimited `topic_tags` in Python after Chroma scalar filtering, and suppress stale Tier B chunks older than the authoritative Tier A `source_as_of_date`. |
