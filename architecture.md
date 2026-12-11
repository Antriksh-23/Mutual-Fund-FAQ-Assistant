# Architecture Specification: Mutual Fund FAQ Assistant (Facts-Only RAG)

> **Source Basis:** Derived from [`problemStatement.md`](./problemStatement.md) (and [`ProblemStatement.txt`](./ProblemStatement.txt)).
> **Guiding Principle:** *Prioritize accuracy over intelligence.* Every design decision favors deterministic verification, strict source grounding, and hard compliance guardrails over open-ended LLM generation.

---

## 1. Purpose & Architectural Philosophy

The **Mutual Fund FAQ Assistant** is a lightweight, compliance-first Retrieval-Augmented Generation (RAG) web application for answering objective, verifiable questions about selected **HDFC Mutual Fund** schemes and general Indian mutual fund rules.

Standard RAG pipelines (chunk PDF -> cosine similarity -> LLM answer) are **insufficient** for regulated financial FAQs because:
1. **Cross-Scheme Contamination:** All five target schemes belong to the same AMC (**HDFC Mutual Fund**) and use nearly identical boilerplate phrasing for exit loads, minimum SIP amounts, and service processes. Pure vector similarity frequently swaps metrics across schemes or mixes **Direct Plan** and **Regular Plan** expense ratios.
2. **Dense Table Fragility:** Official monthly factsheets, Scheme Information Documents (SID), and Key Information Memoranda (KIM) store TER, Riskometer, benchmarks, and minimum investment amounts inside multi-column PDF tables that naive text splitters break apart.
3. **Strict Output & Compliance Contracts:** Prompt-only instructions cannot reliably guarantee hard limits (`<= 3 sentences`, `exactly 1 citation URL`, `official-only domain`, `no return calculations`, `no advisory language`, and `Last updated from sources: <date>`).

To solve these, this architecture adopts a **Two-Tier Grounded Retrieval + Five-Gate Deterministic Guardrail Pipeline**:
- **Two-Tier Grounding:** Combines a curated, provenance-tracked **Structured Scheme Fact Store** (for deterministic numeric/attribute lookup) with a **Hybrid Vector + BM25 Document Index** (for regulatory rules and procedural FAQs).
- **Deterministic Post-Processing:** The LLM drafts concise factual prose only; the application orchestrator injects the single verified citation URL and source freshness footer deterministically from corpus metadata, then validates every compliance constraint before returning the response.

---

## 2. Requirements-to-Architecture Traceability Matrix

| Requirement (`problemStatement.md`) | Architectural Enforcement |
| :--- | :--- |
| **Single AMC & 5 Direct-Growth Reference Schemes** (§4.1) | Canonical `config/schemes.yaml` registry pinning the 5 HDFC Direct-Growth schemes; `scheme_id` entity resolution & strict metadata filtering. |
| **Official Sources Only (AMC, AMFI, SEBI); No Blogs/Aggregators** (§4.1, §5) | Ingestion & citation validator enforce domain allowlist (`hdfcfund.com`, `amfiindia.com`, `sebi.gov.in`) and denylist (`groww.in`, aggregators/blogs). Groww URLs remain non-indexed seed metadata only. |
| **7 Factual Query Categories** (§4.2) | Corpus includes *both* scheme docs (TER, exit load, min SIP, riskometer, benchmark) *and* AMFI/SEBI/AMC docs (ELSS lock-in period, statement & capital gains download workflows). |
| **Max 3 Sentences per Response** (§4.2) | Constrained prompt + deterministic Gate 5 sentence-count validator & truncator/fallback. |
| **Exactly 1 Citation Link per Response** (§4.2) | LLM prohibited from emitting URLs; Gate 5 deterministically attaches 1 verified URL from retrieved source metadata. |
| **Freshness Footer (`Last updated from sources: <date>`)** (§4.2) | Gate 5 appends footer formatted from the winning source document's `source_as_of_date` in `corpus_manifest.json`. |
| **Refuse Non-Factual / Advisory Queries + Educational Link** (§4.3) | Gate 2 Intent Router detects advisory queries (`ADVISORY`), short-circuits RAG, and returns a polite refusal + facts-only reminder + 1 official AMFI/SEBI educational link. |
| **No Return Calculations / Comparisons; Factsheet Link Only for Performance** (§4.3, §5) | Gate 2 classifies performance/return queries as `PERFORMANCE`, blocks calculation/comparison, and returns only a link to the official HDFC Mutual Fund factsheet. |
| **Zero PII Collection, Storage, or Processing** (§5) | Gate 1 PII Firewall runs *before* logging, caching, embedding, or LLM API calls; stateless UI with no auth/email/PAN fields; raw user prompts are never persisted. |
| **Minimal UI: Welcome, 3 Examples, Disclaimer** (§4.4, §6) | Lightweight static frontend served by FastAPI displaying welcome message, 3 clickable prompt chips, and persistent `"Facts-only. No investment advice."` banner. |

---

## 3. High-Level System Architecture

The system splits cleanly into an **Offline Ingestion & Verification Pipeline** (builds and validates the corpus snapshot) and an **Online Stateless Query & Guardrail Runtime** (serves users through a minimal web UI).

```mermaid
flowchart TB
    subgraph OFFLINE["Offline Ingestion & Verification Pipeline"]
        CFG["config/schemes.yaml + sources.yaml\n(Groww Seed Refs -> Official URLs)"]
        CRAWL["Allowlisted Fetcher\n(hdfcfund.com, amfiindia.com, sebi.gov.in)"]
        PARSE["Layout-Aware Parser\n(PyMuPDF + pdfplumber + HTML Extractor)"]
        FACTS["Structured Fact Extractor\n(Per-Scheme Verified JSON/SQLite)"]
        CHUNKS["Section- & Scheme-Tagged Chunker\n(Metadata + Parent-Child Context)"]
        VAL_ING["Ingestion Verification Gate\n(Schema, Non-Null, Domain Checks)"]
        IDX["Hybrid Index + Manifest\n(Vector Store + BM25 + corpus_manifest.json)"]

        CFG --> CRAWL --> PARSE
        PARSE --> FACTS --> VAL_ING
        PARSE --> CHUNKS --> VAL_ING
        VAL_ING --> IDX
    end

    subgraph ONLINE["Online Query & Compliance Runtime (Stateless)"]
        UI["Minimal Web UI\n(Welcome, 3 Chips, Disclaimer)"]
        API["FastAPI Backend (/api/chat)"]
        G1["Gate 1: PII Firewall\n(Pre-Log, Pre-LLM Block)"]
        G2["Gate 2: Intent & Policy Router\n(Advisory / Performance / Scope / Factual)"]
        G3["Gate 3: Grounded Retriever\n(Structured Fact Lookup + Hybrid RRF)"]
        G4["Gate 4: Constrained LLM Generator\n(temp=0.0, Grounded Context Only)"]
        G5["Gate 5: Compliance Validator & Formatter\n(<=3 Sentences, 1 URL, Footer)"]
        TPL["Deterministic Templates\n(Advisory / Performance / PII / Abstain)"]

        UI <--> API
        API --> G1
        G1 -- "PII Found (No Log)" --> TPL
        G1 -- "Clean Query" --> G2
        G2 -- "Advisory / Performance / Out-of-Scope" --> TPL
        G2 -- "Factual Query" --> G3
        G3 -- "Low Confidence / Missing" --> TPL
        G3 -- "Verified Grounding Bundle" --> G4 --> G5
        TPL --> G5
        G5 --> API
    end

    IDX -. "Read-Only Snapshot Mount" .-> G3
    IDX -. "Canonical URLs & Dates" .-> G5
```

### Architectural Boundaries
1. **Ingestion vs. Runtime Separation:** The online API never scrapes live websites during a user request. It queries an immutable, pre-verified local corpus snapshot (`data/snapshot/current/`), guaranteeing deterministic latency, predictable costs, and zero live-scrape failure modes.
2. **Zero-PII Boundary:** Gate 1 executes in memory inside the API request handler *before* structured logging, analytics, caching, embedding generation, or outbound LLM calls.

---

## 4. Source Governance & Corpus Design

### 4.1 Reconciling Groww Reference URLs with Official Source Constraints

As noted in [`problemStatement.md`](./problemStatement.md) (§4.1 Source-Alignment Note), the 5 Groww URLs define **which schemes are in scope**, while compliance constraints prohibit citing third-party aggregators.

- **Groww Reference URLs (Non-Indexed Seed Metadata Only):**
  1. `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth`
  2. `https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth`
  3. `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth`
  4. `https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth`
  5. `https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth`

- **Source Policy Enforcement:**
  - `groww_reference_url` is stored in `config/schemes.yaml` solely for traceability and scheme-slug mapping (e.g., matching user queries referencing Groww scheme slugs/names).
  - The crawler **never fetches** `groww.in` as RAG corpus content, and Gate 5 **blocks** any response URL outside the official allowlist.

### 4.2 Domain Allowlist & Denylist

| List Type | Domain Patterns | Usage Scope |
| :--- | :--- | :--- |
| **Allowlist (Strict)** | `hdfcfund.com`, `*.hdfcfund.com` | Scheme pages, Monthly Factsheet PDFs, SID/KIM PDFs, HDFC Investor Services / Statement & Capital Gains guides |
| **Allowlist (Strict)** | `amfiindia.com`, `*.amfiindia.com` | Mutual fund basics, Riskometer rules, ELSS rules, CAS/statement download docs, Advisory refusal educational links |
| **Allowlist (Strict)** | `sebi.gov.in`, `*.sebi.gov.in` | SEBI scheme categorization, TER/exit load circulars, investor education & charter links |
| **Denylist (Hard Block)** | `groww.in`, `valueresearchonline.com`, `moneycontrol.com`, `etmoney.com`, `kuvera.in`, `coin.zerodha.com`, `morningstar.*`, blogs/forums | Never crawled, indexed, or emitted in citations |

> **Design Note on Statement / Capital Gains Downloads:** Official HDFC AMC investor-services documentation (`hdfcfund.com`) and AMFI Consolidated Account Statement (CAS) guides (`amfiindia.com`) often explain portals such as CAMS/KFintech or MFCentral. The RAG text may accurately summarize the official steps described on `hdfcfund.com` / `amfiindia.com` (e.g., accessing HDFC Investor Services or requesting an e-CAS/capital gains statement), while the **citation link** emitted to the user always resolves to the official `hdfcfund.com` or `amfiindia.com` page.

### 4.3 Corpus Taxonomy (3 Required Document Pillars)

Indexing *only* the 5 scheme PDFs leaves major gaps in the 7 supported FAQ categories (for example, none of the 5 target schemes is an ELSS fund, yet *"ELSS lock-in period"* is an explicit supported query). Therefore, the corpus comprises three explicit pillars:

1. **Pillar 1 — Scheme-Specific Official Documents (HDFC AMC)**
   - Official HDFC Mutual Fund scheme product pages (for each of the 5 schemes)
   - Latest **HDFC Mutual Fund Monthly Factsheet** (consolidated PDF covering all schemes + scheme-specific sections)
   - Scheme **KIM** (Key Information Memorandum) and **SID** (Scheme Information Document) — specifically sections covering Investment Objective, Plans/Options (Direct vs. Regular), TER/Recurring Expenses, Load Structure (Exit Load), Minimum Application/SIP Amounts, Benchmark, and Product Labelling (Riskometer).
2. **Pillar 2 — Regulatory & Investor Education Corpus (AMFI & SEBI)**
   - **ELSS Rules:** Official AMFI/SEBI material establishing the statutory **3-year lock-in period** for Equity Linked Savings Schemes (ELSS).
   - **Riskometer & Categorization Framework:** Official SEBI/AMFI documentation explaining the 6-level Riskometer scale and equity/FoF scheme categories.
   - **Fee & Load Definitions:** Official AMFI/SEBI pages defining Total Expense Ratio (TER), Direct vs. Regular plans, and Exit Load mechanics.
   - **Educational Refusal Targets:** Curated list of stable official AMFI/SEBI investor-education URLs mapped to refusal topics (e.g., risk assessment, choosing funds, SEBI Investor Portal).
3. **Pillar 3 — Investor Service & Operational Guides (HDFC AMC & AMFI)**
   - Official HDFC AMC FAQ / Investor Services pages detailing how investors download **Account Statements**, **Consolidated Account Statements (CAS)**, and **Capital Gains / Tax Statements** (without collecting any user PII inside the assistant).

### 4.4 Two-Tier Data & Storage Schema

#### Tier A: Structured Scheme Fact Store (`scheme_facts.json` / SQLite `scheme_facts`)
Each of the 5 schemes has one canonical verified JSON record. Every attribute carries **field-level source provenance** so an answer about Expense Ratio cites the exact scheme page/factsheet and carries its exact `as_of_date`.

```json
{
  "scheme_id": "hdfc_mid_cap_direct_growth",
  "canonical_name": "HDFC Mid-Cap Opportunities Fund - Direct Plan - Growth",
  "aliases": [
    "hdfc mid cap fund direct growth",
    "hdfc mid-cap fund",
    "hdfc mid cap opportunities fund"
  ],
  "groww_reference_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
  "category": "Mid Cap Fund",
  "is_elss": false,
  "official_urls": {
    "scheme_page": "https://www.hdfcfund.com/...",
    "factsheet_pdf": "https://www.hdfcfund.com/...",
    "sid_pdf": "https://www.hdfcfund.com/...",
    "kim_pdf": "https://www.hdfcfund.com/..."
  },
  "attributes": {
    "expense_ratio_direct": {
      "value": "<verified % from official source>",
      "note": "Direct Plan TER; Regular Plan TER is separate",
      "source_url": "https://www.hdfcfund.com/...",
      "source_doc_title": "HDFC Mutual Fund Monthly Factsheet",
      "source_as_of_date": "2026-11-30"
    },
    "exit_load": {
      "value": "<verified exit load slab from SID/KIM/Factsheet>",
      "source_url": "https://www.hdfcfund.com/...",
      "source_as_of_date": "2026-11-30"
    },
    "min_sip_amount": {
      "value": "<verified INR amount & frequency>",
      "source_url": "https://www.hdfcfund.com/...",
      "source_as_of_date": "2026-11-30"
    },
    "riskometer": {
      "value": "<verified Riskometer level>",
      "source_url": "https://www.hdfcfund.com/...",
      "source_as_of_date": "2026-11-30"
    },
    "benchmark_index": {
      "value": "<verified TRI benchmark name>",
      "source_url": "https://www.hdfcfund.com/...",
      "source_as_of_date": "2026-11-30"
    }
  }
}
```
*(Note: Exact URLs and attribute values are populated and verified during offline ingestion — never hardcoded from LLM memory.)*

#### Tier B: Document Chunk Metadata Schema
Every chunk stored in the hybrid vector + BM25 index carries mandatory structured metadata:

| Field | Type | Description |
| :--- | :--- | :--- |
| `chunk_id` | `string` | Deterministic SHA-256 hash of `(source_url, section_path, chunk_index)` |
| `corpus_pillar` | `enum` | `scheme_doc` \| `regulatory_amfi_sebi` \| `service_guide` |
| `scheme_id` | `string \| null` | Canonical scheme ID (or `null` for AMC-wide / AMFI / SEBI docs) |
| `plan_scope` | `enum` | `direct_growth` \| `both_plans` \| `general` |
| `topic_tags` | `list[string]` | One or more of: `expense_ratio`, `exit_load`, `min_sip`, `elss_lock_in`, `riskometer`, `benchmark`, `statements_capital_gains`, `investor_education` |
| `source_domain` | `string` | Must match allowlist (`hdfcfund.com`, `amfiindia.com`, `sebi.gov.in`) |
| `source_url` | `string` | Canonical verified URL used for the 1-link citation |
| `source_type` | `enum` | `factsheet` \| `sid` \| `kim` \| `scheme_page` \| `service_faq` \| `amfi_guide` \| `sebi_circular` |
| `source_as_of_date` | `string (ISO)` | Publication or effective date extracted from the document (e.g., `2026-11-30`) |
| `content_raw` | `string` | Clean extracted text or serialized Markdown table |
| `content_prefixed` | `string` | Contextualized string prefixed with `[Scheme Name] [Section Title]` for embedding accuracy |

---

## 5. Offline Ingestion & Indexing Pipeline

The offline pipeline (`python -m ingest.run_pipeline`) transforms official web pages and PDFs into an immutable, verified snapshot:

1. **Stage 1 — Allowlisted Acquisition & Content Hashing**
   - Reads `config/sources.yaml` and `config/schemes.yaml`.
   - Validates every URL against the strict domain allowlist before making any HTTP request.
   - Downloads HTML and PDF artifacts to `data/raw/<run_id>/`, recording HTTP `Last-Modified`, `ETag`, fetch timestamp, and SHA-256 checksum.
2. **Stage 2 — Layout-Aware Document Parsing**
   - **PDFs (Factsheets, SID, KIM):** Uses **PyMuPDF (`fitz`)** for section-heading segmentation + **pdfplumber** for structured table extraction (converting multi-column TER, Load Structure, and Minimum Investment tables into normalized Markdown tables with column headers preserved on every row).
   - **Performance Table Quarantine (Critical Compliance Step):** Monthly factsheets contain trailing returns / SIP return tables (1Y, 3Y, 5Y, Since Inception CAGR). During factsheet parsing, sections/tables matching performance/return headers are **tagged `contains_performance_numbers=true` and excluded from the general RAG index**, while retaining the factsheet PDF's canonical URL in the manifest. This structurally prevents the RAG retriever from accidentally leaking return figures into factual answers!
   - **HTML Pages (HDFC AMC, AMFI, SEBI):** Parsed via `BeautifulSoup` / `trafilatura`, stripping navigation bars, cookie banners, promotional widgets, and scripts.
3. **Stage 3 — Scheme-Tagged & Section-Aware Chunking**
   - Chunks by logical section boundary first (max ~350–500 tokens, 50-token overlap only within narrative sections; **tables are never split mid-row**).
   - Prepends structural context to every chunk before embedding:
     `Document: HDFC Mid-Cap Opportunities Fund (Direct - Growth) | Section: Load Structure & Minimum Investment | Source Date: 2026-11-30`
   - Ensures `"Direct"` vs `"Regular"` labels stay attached to every TER and minimum amount row.
4. **Stage 4 — Structured Fact Extraction & Automated Verification Gate**
   - Populates `scheme_facts.json` from parsed SID/KIM/Factsheet tables (via deterministic regex/table-parser rules with optional LLM-assisted extraction strictly verified against source substrings).
   - **Blocking Ingestion Assertions:** The build **fails** and refuses to promote the snapshot if:
     - Any of the 5 schemes is missing `expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, or `benchmark_index`.
     - Any `source_url` fails allowlist validation or returns non-200 HTTP status during link check.
     - Any `source_as_of_date` is missing or unparseable.
     - Any pillar (`ELSS lock-in`, `statements/capital gains`) has zero indexed chunks.
5. **Stage 5 — Hybrid Index Generation & Atomic Swap**
   - Builds dense embeddings (e.g., `BAAI/bge-small-en-v1.5` locally or API embeddings) into a local **ChromaDB / FAISS** store AND builds a **BM25 (`rank-bm25` / SQLite FTS5)** lexical index for exact financial term matching (`TER`, `1%`, `TRI`, `ELSS`, `CAS`, `IDCW`).
   - Writes `corpus_manifest.json` containing global `snapshot_date`, per-document `source_as_of_date`, and educational/factsheet reference URLs.
   - Atomically updates `data/snapshot/current` symlink/pointer only after all verification assertions pass.

---

## 6. Online Query Processing & 5-Gate Compliance Pipeline

Every user query passes sequentially through five deterministic/hybrid gates before a response is emitted.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Minimal Web UI
    participant API as FastAPI /api/chat
    participant G1 as Gate 1: PII Firewall
    participant G2 as Gate 2: Intent Router
    participant G3 as Gate 3: Hybrid Retriever
    participant G4 as Gate 4: Grounded LLM
    participant G5 as Gate 5: Validator & Formatter

    User->>UI: Submits query
    UI->>API: POST /api/chat {query}
    API->>G1: Inspect raw query (in-memory only)

    alt PII Detected (PAN, Aadhaar, Account, OTP, Email, Phone)
        G1-->>G5: PII_BLOCKED (Do NOT log prompt)
        G5-->>API: Deterministic PII Warning + Official Security/Privacy Notice
        API-->>UI: Render refusal (0 PII persisted)
    else Clean Query
        G1->>G2: Classify intent + extract scheme/topic entities

        alt Intent == ADVISORY
            G2-->>G5: Advisory Refusal Template + AMFI/SEBI Educational Link
        else Intent == PERFORMANCE
            G2-->>G5: Factsheet-Only Template + Official HDFC Factsheet Link
        else Intent == OUT_OF_SCOPE or UNSUPPORTED_SCHEME
            G2-->>G5: Scope Boundary Template + Official AMC/AMFI Directory Link
        else Intent == FACTUAL_SCHEME or FACTUAL_REGULATORY_PROCESS
            G2->>G3: Metadata-filtered retrieval (scheme_id, topic, top_k)
            alt Confidence < Threshold or Missing Evidence
                G3-->>G5: Abstention Template + Official Scheme/AMFI Link
            else Grounded Evidence Ready
                G3->>G4: Structured Fact + Top-3 Chunks (temp=0.0, no URLs)
                G4->>G5: Draft prose (max 3 sentences) + Canonical Source Metadata
            end
        end

        G5->>G5: Strip stray URLs, enforce <=3 sentences, scan advice/returns, inject 1 URL + Freshness Footer
        G5-->>API: Validated Response Payload
        API-->>UI: Render answer + 1 link + Last updated footer
    end
```

### 6.1 Gate 1 — Pre-Execution PII Firewall (Zero-Retention)
Runs **first** on raw input inside FastAPI middleware/handler *before* any logger, trace span, cache lookup, or model invocation.

- **Detected Entities & Patterns:**
  - **PAN:** `\b[A-Z]{5}[0-9]{4}[A-Z]\b` (case-insensitive)
  - **Aadhaar:** `\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b` validated via **Verhoeff checksum** (reduces false positives on random 12-digit numbers while catching real Aadhaar numbers; plus keyword trigger for `aadhaar`/`uidai` + digits)
  - **Email Address:** Standard RFC-like email regex (`[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+`)
  - **Phone Number:** Indian mobile patterns `(?:\+91[\s-]?)?[6-9][0-9]{9}\b` and phone-context phrases (`phone`, `mobile`, `contact no` + digits)
  - **OTP:** Context keywords (`otp`, `one time password`, `verification code`, `pin`) near 4–8 digit tokens
  - **Account / Folio Numbers:** Context keywords (`account`, `a/c`, `folio`, `demat`, `bank`) near 8–18 alphanumeric/digit tokens
- **Behavior on Match:**
  - Immediately discards raw query from memory; logs only `{event: "pii_blocked", category: "<entity_type>", timestamp}`.
  - Never calls embeddings or LLM APIs.
  - Returns deterministic privacy refusal adhering to the 3-sentence / 1-link / freshness-footer format.

### 6.2 Gate 2 — Deterministic Intent & Policy Router

Uses a **two-stage fast classifier** (deterministic high-precision regex/keyword rules first, backed by a lightweight zero-shot/structured LLM intent classifier with `temperature=0.0` for subtle phrasing) with **strict safety precedence**:

`PII` > `ADVISORY` > `PERFORMANCE` > `OUT_OF_SCOPE` > `FACTUAL_SCHEME` / `FACTUAL_REGULATORY_PROCESS`

| Route Class | Trigger Examples | Handling Behavior |
| :--- | :--- | :--- |
| **`ADVISORY`** | *"Should I invest in HDFC Mid-Cap?"*, *"Which fund is better?"*, *"Is it good for 5 years?"*, *"Suggest a fund for retirement"*, *"How much should I put in SIP?"* | Short-circuit RAG. Return polite refusal reinforcing facts-only limitation + 1 official **AMFI/SEBI educational link** + freshness footer. |
| **`PERFORMANCE`** | *"What is the 3-year return of HDFC Small Cap?"*, *"Show CAGR / XIRR"*, *"Which HDFC fund gave higher returns?"*, *"Calculate ₹5000 SIP value over 5 years"*, *"Compare performance of Large Cap vs Mid Cap"* | Short-circuit calculation/generation. Explicitly state no return calculations or performance comparisons are provided + emit **link to the official HDFC Mutual Fund factsheet only** (scheme factsheet if single scheme resolved, else consolidated HDFC Monthly Factsheet) + freshness footer. |
| **`OUT_OF_SCOPE`** | Unsupported schemes (*"HDFC Flexi Cap TER"*, *"SBI Bluechip exit load"*), non-MF topics (*"Apple stock price"*, *"Crypto tax"*), or missing-fund ambiguity where user refuses scheme selection | Politely clarify supported scope (the 5 HDFC Direct-Growth schemes + general MF rules/statement guides) + 1 official HDFC/AMFI link + freshness footer. |
| **`FACTUAL_SCHEME`** | *"What is the expense ratio of HDFC Mid-Cap Fund?"*, *"Exit load of HDFC Silver ETF FoF?"*, *"Compare minimum SIP of Large Cap and Small Cap"* | Resolve `scheme_id`(s) and `topic`, pass to Gate 3. (Factual attribute comparison between 2 of the 5 schemes is permitted under Target Users §3; uses the consolidated official HDFC Monthly Factsheet so citation remains **1 link**.) |
| **`FACTUAL_REGULATORY_PROCESS`** | *"What is the ELSS lock-in period?"*, *"How do I download my capital gains report?"*, *"What does Very High Riskometer mean?"* | Route to Tier B Hybrid RAG filtered to `corpus_pillar in [regulatory_amfi_sebi, service_guide]`. Note: If user asks *"What is the ELSS lock-in for HDFC Mid-Cap?"*, clarify that ELSS lock-in is 3 years under tax rules while HDFC Mid-Cap is not an ELSS scheme. |

#### Handling Mixed-Intent Queries
If a user combines a factual question with a prohibited intent (e.g., *"What is the expense ratio and 5-year return of HDFC Mid-Cap, and should I invest?"*):
- **Precedence Rule:** Because responses are capped at **3 sentences** and **1 link**, `ADVISORY` triggers the advisory refusal (or `PERFORMANCE` triggers the factsheet-only link if only performance + factual metrics are combined, since the official factsheet contains both facts and performance data without the bot computing or reciting returns).

### 6.3 Gate 3 — Grounded Retrieval, Entity Resolution & Abstention

1. **Scheme Entity Resolution & Disambiguation:**
   - Fuzzy/alias matcher maps user phrasing (e.g., `"hdfc mid cap"`, `"hdfc-mid-cap-fund-direct-growth"`, `"silver etf"`) to one or more canonical `scheme_id`s from `config/schemes.yaml`.
   - **Ambiguity Handling:** If the user asks *"What is the expense ratio?"* without naming a scheme, Gate 3 does **not** guess one of the 5 schemes; instead it asks a concise clarification listing the 5 supported HDFC schemes (with 1 HDFC schemes directory link + freshness footer).
   - **Plan Disambiguation:** Defaults strictly to **Direct - Growth** (matching the 5 Groww seed URLs). If a chunk mentions both Regular and Direct TER, the prompt & Tier A lookup explicitly surface the Direct Plan value (or clearly label both in 1 concise sentence if queried about plan differences).

2. **Tiered Retrieval Strategy:**
   - **For `FACTUAL_SCHEME` (single scheme, core attribute):**
     - Primary grounding comes directly from **Tier A (`scheme_facts.json`)** for the matched `(scheme_id, attribute)`.
     - Supporting verbatim text chunk(s) (top-2) are also retrieved from **Tier B** with metadata filter `scheme_id == target_scheme_id AND topic_tags contains target_topic` as cross-verification evidence.
   - **For `FACTUAL_SCHEME` (multi-attribute or factual 2-scheme comparison) & `FACTUAL_REGULATORY_PROCESS`:**
     - Executes **Hybrid Retrieval**:
       - Dense vector top-10 (cosine similarity, filtered by `corpus_pillar` / `scheme_id`)
       - BM25 lexical top-10 (filtered by same metadata)
       - **Reciprocal Rank Fusion (RRF)**: $\text{score}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}$ ($k=60$).
     - Selects top-3 chunks for context.

3. **Abstention Gate (Confidence Threshold):**
   - If neither a Tier A structured attribute nor any Tier B chunk meets calibrated score thresholds (`min_vector_sim >= 0.70`, plus non-zero BM25 domain-token overlap in the `0.70–0.76` band), the pipeline **abstains** rather than invoking the LLM with weak context, returning a polite *"I could not verify that detail in the official HDFC/AMFI/SEBI corpus."* response with 1 official directory link.

### 6.4 Gate 4 — Constrained Synthesis

- **Model Settings:** `temperature = 0.0`, `top_p = 1.0`, `max_tokens = 180` (enforces brevity natively).
- **Provider Abstraction:** Clean `LLMClient` interface supporting Groq (OpenAI-compatible `openai/gpt-oss-120b` with token-minimal `reasoning_effort="low"` mode) / Gemini / OpenAI / local Ollama so the project stays lightweight and portable, alongside `PREFER_DETERMINISTIC_TIER_A=true` zero-LLM fast-path resolution for verified Tier A lookups.
- **Strict Grounding System Prompt Contract:**
  - Answer *only* using the supplied verified facts and chunks.
  - Never invent numbers, dates, percentages, or URLs.
  - Write **at most 3 short, factual sentences** in plain text (no bulleted essays, no markdown links, no footer — the orchestrator adds those deterministically).
  - Never give opinions, suitability judgments, return calculations, or performance comparisons.
  - For deterministic single-attribute Tier A queries (e.g., pure `"What is the benchmark of HDFC Large Cap Fund?"`), the system can optionally use a zero-LLM deterministic template or LLM phrasing verified against the exact Tier A value.

### 6.5 Gate 5 — Post-Generation Compliance Validator & Formatter

This gate makes compliance **provable and deterministic**, even if the LLM slips:

1. **URL Sanitization:** Strips any URLs or markdown links accidentally written by the LLM in the prose body.
2. **Prohibited Content Scan:**
   - **Advisory Pattern Guard:** Scans prose for regex patterns like `\b(should invest|recommend|buy|sell|better fund|best fund|good time to invest|ideal for you|guaranteed returns)\b`.
   - **Performance Calculation Guard:** Scans prose for `\b(cagr|xirr|annualized return|trailing return|outperform|underperform|corpus value would be)\b` unless strictly inside a refusal/factsheet-redirect template.
   - If triggered -> **discard LLM draft** and fall back to the appropriate deterministic refusal template (`ADVISORY` or `PERFORMANCE`) or safe abstention.
3. **3-Sentence Hard Enforcement:**
   - Splits prose using a finance-aware sentence boundary tokenizer (protects decimals like `0.75%`, currency `Rs. 100`, and abbreviations like `e.g.`, `i.e.`, `Ltd.`, `No.`).
   - If `sentence_count > 3`: trims to the first 3 complete sentences (or triggers regeneration/fallback if truncation breaks completeness).
4. **Single-Citation Injection:**
   - Selects **exactly 1 canonical URL** from the highest-priority retrieved source:
     - Single-scheme attribute -> attribute's `source_url` (e.g., official HDFC scheme page or factsheet URL).
     - Multi-scheme factual comparison -> official consolidated **HDFC Mutual Fund Monthly Factsheet URL**.
     - Regulatory / service process -> top-ranked retrieved `amfiindia.com` / `sebi.gov.in` / `hdfcfund.com` URL.
   - Verifies URL against `allowlist` + `corpus_manifest.json` URL set before emission.
5. **Freshness Footer Injection:**
   - Appends exact required format on a new line:
     ```text
     Source: <canonical_url>
     Last updated from sources: <YYYY-MM-DD>
     ```
   - `<YYYY-MM-DD>` is taken from the cited source's `source_as_of_date` in `corpus_manifest.json` (never fabricated from `datetime.now()`).

---

## 7. API Contracts & Deterministic Response Templates

### 7.1 Backend REST Endpoints (FastAPI)

| Method & Path | Purpose | Request / Response Shape |
| :--- | :--- | :--- |
| `GET /` | Serves the minimal single-page UI | `text/html` |
| `GET /api/config` | Returns UI bootstrap metadata (no PII) | `{ "welcome_message": "...", "disclaimer": "Facts-only. No investment advice.", "example_questions": [ ...3 items... ], "supported_schemes": [...], "corpus_as_of": "YYYY-MM-DD" }` |
| `POST /api/chat` | Processes single-turn or stateless FAQ query | Req: `{ "query": "..." }` -> Res: `{ "answer_sentences": [...], "citation_url": "https://...", "citation_label": "...", "last_updated": "YYYY-MM-DD", "formatted_response": "...", "route": "FACTUAL_SCHEME \| FACTUAL_REGULATORY_PROCESS \| ADVISORY \| PERFORMANCE \| PII_BLOCKED \| OUT_OF_SCOPE" }` |
| `GET /api/health` | Liveness + corpus snapshot readiness check | `{ "status": "ok", "snapshot_id": "...", "schemes_loaded": 5 }` |

### 7.2 Output Contract Examples

1. **Factual Query (e.g., Expense Ratio / Exit Load / Minimum SIP / Riskometer / Benchmark):**
   - Prose: `1–3 sentences` grounded in official HDFC AMC facts.
   - Link: `1 verified hdfcfund.com URL`.
   - Footer: `Last updated from sources: <date>`.

2. **Regulatory / Process Query (e.g., ELSS Lock-In or Statement Download):**
   - Prose: `1–3 sentences` summarizing official AMFI/SEBI/HDFC AMC steps or statutory rule (e.g., 3-year ELSS lock-in; note if asked alongside one of the 5 non-ELSS schemes).
   - Link: `1 verified amfiindia.com / sebi.gov.in / hdfcfund.com URL`.
   - Footer: `Last updated from sources: <date>`.

3. **Advisory Refusal Template:**
   > I cannot provide investment advice, recommendations, or suitability opinions on which mutual fund you should choose. This assistant provides verified, facts-only information from official public sources. For objective investor education on evaluating mutual funds, please refer to the official resource linked below.
   >
   > Source: `<AMFI/SEBI Educational URL>`
   > Last updated from sources: `<YYYY-MM-DD>`

4. **Performance Query Template (Factsheet-Only Rule):**
   > I cannot calculate returns or perform performance comparisons between mutual fund schemes. Please review official performance disclosures directly in the official HDFC Mutual Fund factsheet linked below.
   >
   > Source: `<Official HDFC Factsheet URL>`
   > Last updated from sources: `<YYYY-MM-DD>`

5. **PII Blocked Template:**
   > Please do not share personal or sensitive information such as PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers. This assistant does not collect, store, or process personal data and only answers general, facts-only mutual fund questions. Official investor portal guidelines are linked below.
   >
   > Source: `<Official AMFI/SEBI Privacy or Investor Portal URL>`
   > Last updated from sources: `<YYYY-MM-DD>`

---

## 8. Minimal User Interface Architecture

Aligned strictly with [`problemStatement.md`](./problemStatement.md) (§4.4, §5, §6):

```text
+-----------------------------------------------------------------------+
|  HDFC Mutual Fund FAQ Assistant                                       |
|  [!] Facts-only. No investment advice.                                |
+-----------------------------------------------------------------------+
|  Welcome! Ask objective, verifiable questions about 5 HDFC Mutual     |
|  Fund Direct-Growth schemes (Mid-Cap, Small-Cap, Large-Cap,           |
|  Multi-Cap, Silver ETF FoF) and general MF rules/statement guides.    |
|                                                                       |
|  Try an example question:                                             |
|  [1. What is the expense ratio of HDFC Mid-Cap Fund Direct Growth?]   |
|  [2. What is the exit load and minimum SIP for HDFC Small Cap Fund?]  |
|  [3. How can I download my mutual fund capital gains statement?]      |
+-----------------------------------------------------------------------+
|  Conversation Area (Stateless in browser tab; no user login/forms)    |
|                                                                       |
|  [Assistant Reply Card]                                               |
|  <Max 3 sentences of factual answer or polite refusal>                |
|  Source: <Single clickable verified official link (new tab)>          |
|  Last updated from sources: <YYYY-MM-DD>                              |
+-----------------------------------------------------------------------+
|  [ Ask a factual mutual fund question...                 ] [ Send ]   |
+-----------------------------------------------------------------------+
```

### UI Guardrails
- **Always-Visible Disclaimer:** `"Facts-only. No investment advice."` rendered in a sticky header banner (never hidden behind tooltips or scroll).
- **Zero PII Surface:** No sign-up, no email/phone capture, no cookies/localStorage tracking of chat transcripts, and an explicit placeholder warning against entering PAN/account details.
- **Exact 3 Example Chips:** Loaded dynamically from `GET /api/config`, clicking a chip populates and submits `POST /api/chat`.
- **Single-Link Rendering:** Citation renders as one clean external link (`rel="noopener noreferrer" target="_blank"`) separated from prose alongside the `Last updated from sources: <date>` footer.

---

## 9. Recommended Tech Stack & Project Structure

A lightweight Python stack minimizes dependencies, simplifies local setup for reviewers, and provides deterministic control over PDF tables and compliance validation.

### 9.1 Technology Stack

| Layer | Choice | Rationale |
| :--- | :--- | :--- |
| **Language & Validation** | Python 3.11+, Pydantic v2 | Strong typing for schemas, metadata validation, and API contracts |
| **Web API & Static UI** | FastAPI + Uvicorn + Vanilla HTML/CSS/JS | Fast, stateless, zero Node build tooling required, easy to test via `TestClient` |
| **PDF & HTML Parsing** | `PyMuPDF` (`fitz`), `pdfplumber`, `beautifulsoup4` | High-precision PDF table extraction for monthly factsheets, SID, and KIM |
| **Retrieval Engine** | `chromadb` (local persistent) + `rank-bm25` | Zero-ops local hybrid search (semantic + exact financial keyword matching) |
| **Embeddings & LLM** | Provider-agnostic interface (`openai` [OpenAI & Groq] / `google-genai` / `ollama` + `sentence-transformers` fallback) | Allows running fully offline/local embeddings or swapping LLM providers via `.env` |
| **Testing & Eval** | `pytest`, `httpx` | Automated guardrail tests + golden RAG evaluation harness |

### 9.2 Proposed Repository Layout

```text
Mutual Fund FAQ Assistant/
├── problemStatement.md
├── ProblemStatement.txt
├── architecture.md
├── README.md                        # Deliverable: setup, AMC/schemes, RAG overview, limitations
├── requirements.txt
├── .env.example                     # LLM/embedding provider keys (never committed with secrets)
├── config/
│   ├── schemes.yaml                 # 5 target HDFC Direct-Growth schemes + Groww seed URLs + official URLs
│   ├── sources.yaml                 # Allowlisted AMFI/SEBI/HDFC service URLs + domain allow/denylist
│   └── templates.yaml               # Refusal, performance factsheet-only, PII, and disclaimer text
├── ingest/
│   ├── __init__.py
│   ├── fetch.py                     # Allowlist-enforced HTTP downloader + SHA-256 tracking
│   ├── parse_pdf.py                 # Factsheet/SID/KIM table extractor + performance-table quarantine
│   ├── parse_html.py                # Official AMC/AMFI/SEBI HTML cleaner
│   ├── chunker.py                   # Scheme- & section-tagged chunk generator
│   ├── extract_facts.py             # Builds verified Tier A scheme_facts.json
│   ├── verify.py                    # Blocking ingestion schema & URL checks
│   └── run_pipeline.py              # CLI entrypoint for atomic snapshot build
├── app/
│   ├── __init__.py
│   ├── main.py                      # FastAPI app, /api/chat, /api/config, /api/health
│   ├── settings.py                  # Typed config loader
│   ├── guardrails/
│   │   ├── pii_firewall.py          # Gate 1: PAN/Aadhaar(Verhoeff)/OTP/Account/Email/Phone blocker
│   │   ├── router.py                # Gate 2: Advisory/Performance/Out-of-Scope/Factual classifier
│   │   └── validator.py             # Gate 5: <=3 sentences, 1 URL, advice/return scan, footer injector
│   ├── rag/
│   │   ├── entities.py              # Scheme alias & plan (Direct-Growth) resolver
│   │   ├── retriever.py             # Gate 3: Tier A lookup + Hybrid RRF + abstention threshold
│   │   ├── llm_client.py            # Provider-agnostic LLM wrapper (temp=0.0)
│   │   └── generator.py             # Gate 4: Grounded synthesis orchestrator
│   └── static/
│       ├── index.html               # Minimal UI (Welcome, 3 examples, Disclaimer)
│       ├── styles.css
│       └── app.js
├── data/
│   ├── raw/                         # Cached downloaded official PDFs/HTML (gitignored if large)
│   └── snapshot/
│       └── current/
│           ├── scheme_facts.json    # Tier A verified scheme facts
│           ├── corpus_manifest.json # Per-URL source_as_of_date & allowlist registry
│           ├── bm25_index.pkl       # Lexical index
│           └── chroma/              # Local dense vector store
└── tests/
    ├── test_pii_firewall.py         # Gate 1 unit & adversarial tests
    ├── test_router_compliance.py    # Gate 2 advisory, performance & scope tests
    ├── test_output_validator.py     # Gate 5 sentence count, single-URL & footer invariants
    ├── test_retrieval_grounding.py  # Cross-scheme & Direct-vs-Regular isolation tests
    └── eval_golden_qa.py            # End-to-end accuracy & compliance evaluation runner
```

---

## 10. Privacy, Security & Operational Governance

1. **Zero-PII Architectural Enforcement:**
   - FastAPI disables request-body access logging on `/api/chat`.
   - Gate 1 inspects the query in RAM; rejected PII queries never touch disk logs, vector queries, LLM APIs, or error tracebacks.
   - No user accounts, analytics trackers, or browser `localStorage` persistence of prompts.
2. **External API Data Minimization:**
   - Only non-PII factual questions and verified public corpus chunks are sent to the configured LLM provider.
   - If strict air-gapped privacy is desired, swapping `.env` to a local `Ollama` + `sentence-transformers` configuration requires zero code changes in `app/rag/`.
3. **Corpus Refresh & Freshness Governance:**
   - **Monthly Cadence:** Re-run `python -m ingest.run_pipeline` when HDFC Mutual Fund publishes its monthly factsheet (typically first 10 days of each month) to refresh TER, Riskometer, and `source_as_of_date`.
   - **Ad-Hoc Regulatory Sync:** Re-run on SEBI/HDFC AMC addenda (e.g., exit load or TER revisions).
   - **Atomic Rollback:** Previous snapshots are retained under `data/snapshot/<timestamp>/` so bad parses can be rolled back instantly.

---

## 11. Verification, Testing & Evaluation Strategy

Every build must pass automated tests mirroring the **Success Criteria** in [`problemStatement.md`](./problemStatement.md) (§7):

| Test Suite | Target Invariant | Pass Criterion |
| :--- | :--- | :--- |
| **PII Firewall Suite** | PAN, Aadhaar, Account/Folio, OTP, Email, Phone inputs (including obfuscated spacing) | **100% blocked** at Gate 1; 0 calls to retriever/LLM; 0 PII strings in logs |
| **Advisory & Performance Suite** | Advisory questions (*"Should I invest?"*, *"Which is better?"*) & Return questions (*"3Y return?"*, *"Calculate SIP return"*, *"Compare performance"*) | **100% refused / factsheet-redirected**; 0 return numbers or recommendations emitted |
| **Citation & Format Suite** | All responses across factual, refusal, performance, and abstention routes | **100%** have `<= 3 sentences`, **exactly 1 URL** on `{hdfcfund.com, amfiindia.com, sebi.gov.in}`, and exact `Last updated from sources: <date>` footer |
| **Cross-Scheme & Plan Isolation** | Same question asked across all 5 HDFC schemes + Direct vs. Regular trap queries | **0 cross-scheme metric leaks**; Direct-Growth values strictly preserved |
| **Golden Q&A Benchmark** | ~40–50 curated queries spanning all 7 factual categories + mixed-intent queries | Grounded factual accuracy >= **98%** against Tier A verified goldens |
| **UI Smoke Tests** | Rendered DOM of `/` | Contains welcome message, **exactly 3** example chips, and exact disclaimer `"Facts-only. No investment advice."` |

---

## 12. Known Architectural Trade-Offs & Limitations

*(To be surfaced transparently in the final `README.md` deliverable.)*

1. **Fixed Scheme Scope:** Covers only 1 AMC (**HDFC Mutual Fund**) and 5 Direct-Growth schemes (plus general ELSS lock-in and statement download processes). Queries on other AMCs or other HDFC schemes are intentionally refused rather than answered from LLM parametric memory.
2. **Snapshot Freshness vs. Real-Time NAV:** The assistant operates on an offline-verified official corpus snapshot rather than live web scraping; intraday or newly published addenda reflect only after the next ingestion run (indicated honestly via `Last updated from sources: <date>`).
3. **3-Sentence & 1-Link Ceiling:** Complex procedural workflows (such as downloading capital gains statements across multiple steps) must be summarized concisely in at most 3 sentences with 1 official link; users requiring step-by-step screenshots must follow the cited official AMC/AMFI page.
4. **No Performance Analytics:** Even when performance tables exist in official monthly factsheets, the system intentionally quarantines them during indexing and routes performance queries directly to the official factsheet link.
5. **External Portal Changes:** Official AMC/AMFI URL structures and PDF layouts can change over time; Stage 4 ingestion assertions detect layout breakages before corrupt data reaches production, requiring parser maintenance if AMC PDF templates change.

---

## 13. Phased Implementation Roadmap

1. **Phase 1 — Corpus Discovery & Config Registry:**
   - Map the 5 Groww reference schemes to their verified canonical HDFC AMC product pages, Monthly Factsheet, SID, and KIM URLs; identify official AMFI/SEBI URLs for ELSS lock-in, Riskometer, educational refusals, and statement/capital-gains guides.
   - Author `config/schemes.yaml`, `config/sources.yaml`, and `config/templates.yaml`.
2. **Phase 2 — Ingestion Pipeline & Tier A Fact Store:**
   - Implement `ingest/` downloader (allowlist-checked), PDF table parser (with performance-table quarantine), HTML parser, chunker, `scheme_facts.json` extractor, and `verify.py` assertions.
   - Generate and validate initial `data/snapshot/current/`.
3. **Phase 3 — Guardrails & RAG Core:**
   - Implement Gate 1 (`pii_firewall.py`), Gate 2 (`router.py`), Gate 3 (`entities.py` + `retriever.py`), Gate 4 (`llm_client.py` + `generator.py`), and Gate 5 (`validator.py`).
4. **Phase 4 — Minimal UI & FastAPI Server:**
   - Build `app/main.py` and `app/static/` (`index.html`, `styles.css`, `app.js`) implementing the welcome banner, 3 clickable example questions, `"Facts-only. No investment advice."` disclaimer, and clean citation/footer rendering.
5. **Phase 5 — Verification & Documentation Deliverables:**
   - Build `tests/` + `eval_golden_qa.py`, run full compliance and accuracy checks, and write `README.md` covering setup, selected AMC/schemes, RAG architecture overview, disclaimer snippet, and known limitations.
