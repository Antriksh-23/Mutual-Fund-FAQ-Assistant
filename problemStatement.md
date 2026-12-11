# Problem Statement: Mutual Fund FAQ Assistant (Facts-Only Q&A)

> **Source Reference:** Structured from [`ProblemStatement.txt`](./ProblemStatement.txt) as the canonical project context document.

---

## 1. Overview

The objective of this project is to build a **facts-only FAQ assistant** for mutual fund schemes, using **Groww** as the reference product context.

- The assistant answers **objective, verifiable queries** related to mutual funds by retrieving information exclusively from **official public sources**—such as Asset Management Company (AMC) websites, **AMFI**, and **SEBI**.
- The system must **strictly avoid** providing investment advice, opinions, or recommendations.
- Every response must include **a single, clear source link** and adhere to strict constraints around **clarity, accuracy, and compliance**.
- **Guiding Principle:** Build a trustworthy, transparent, and compliant mutual fund FAQ assistant that **prioritizes accuracy over intelligence**, ensuring users receive only verified, source-backed financial information without advisory bias or speculative content.

---

## 2. Objective

Design and implement a lightweight **Retrieval-Augmented Generation (RAG)**-based assistant that:

1. Answers factual queries about mutual fund schemes.
2. Uses a curated corpus of official documents.
3. Provides concise, source-backed responses.

---

## 3. Target Users

- **Retail investors** comparing mutual fund schemes.
- **Customer support and content teams** handling repetitive mutual fund queries.

---

## 4. Scope of Work

### 4.1 Corpus Definition & Reference Schemes

- **AMC Selection:** Select **one** Asset Management Company (AMC).
- **Reference Context & Seed URLs:** Use the following scheme URLs from Groww as the reference scheme set (the problem statement notes scheme categories such as large-cap, flexi-cap, and ELSS by way of example, and specifies these 5 **HDFC Mutual Fund** Direct Growth schemes):
  1. `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth`
  2. `https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth`
  3. `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth`
  4. `https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth`
  5. `https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth`

> **Source-Alignment Note (Derived from Constraints vs. Reference URLs):**
> While Groww serves as the reference product context and defines the 5 target HDFC Mutual Fund schemes above, **Constraints → Data and Sources** mandates using *only official public sources (AMC, AMFI, SEBI)* and *not using third-party blogs or aggregator websites*. During implementation, treat the Groww URLs as the scheme reference list and ground retrieved facts and citation links in official **HDFC Mutual Fund** (factsheets, SID, KIM, product pages), **AMFI**, and **SEBI** documents.

---

### 4.2 FAQ Assistant Requirements

#### Supported Factual Query Categories
The assistant must answer facts-only queries, including:
- **Expense ratio** of a scheme
- **Exit load** details
- **Minimum SIP amount**
- **ELSS lock-in period**
- **Riskometer classification**
- **Benchmark index**
- **Process to download statements or capital gains reports**

#### Mandatory Response Format & Rules
Every factual answer must enforce all three rules:
1. **Length limit:** Maximum of **3 sentences** per response.
2. **Citation limit:** Exactly **1 citation link** per response.
3. **Freshness footer:** Must include the footer:
   ```text
   Last updated from sources: <date>
   ```

---

### 4.3 Refusal & Non-Advisory Handling

The assistant must refuse **non-factual** or **advisory** queries, such as:
- *"Should I invest in this fund?"*
- *"Which fund is better?"*

#### Required Refusal Behavior
Refusal responses must:
1. Be **polite** and **clearly worded**.
2. Reinforce the **facts-only limitation**.
3. Provide a **relevant educational link** (e.g., an **AMFI** or **SEBI** resource).

#### Performance Queries Rule
- Do **not** perform performance comparisons or return calculations.
- For performance-related queries, **provide a link to the official factsheet only**.

---

### 4.4 Minimal User Interface Requirements

The solution must include a simple, clean user interface containing:
- A **welcome message**
- **Three example questions**
- A **visible disclaimer**:
  > *"Facts-only. No investment advice."*

---

## 5. Constraints & Compliance Guardrails

| Category | Mandatory Rules |
| :--- | :--- |
| **Data & Sources** | • Use **only** official public sources (**AMC**, **AMFI**, **SEBI**).<br>• Do **not** use third-party blogs or aggregator websites. |
| **Privacy & Security** | Do **not** collect, store, or process any PII/sensitive user data:<br>• PAN or Aadhaar numbers<br>• Account numbers<br>• OTPs<br>• Email addresses or phone numbers |
| **Content Restrictions** | • **No** investment advice or recommendations.<br>• **No** performance comparisons or return calculations.<br>• For performance-related queries, provide a link to the **official factsheet only**. |
| **Transparency** | • Responses must be **short, factual, and verifiable**.<br>• Every answer must include a **source link** and **last updated date**. |

---

## 6. Expected Deliverables

1. **README Document** covering:
   - Setup instructions
   - Selected AMC and schemes
   - Architecture overview (RAG approach)
   - Known limitations
2. **Disclaimer Snippet**:
   - `"Facts-only. No investment advice."`

---

## 7. Success Criteria

The completed system will be evaluated against the following criteria:
- **Accurate retrieval** of factual mutual fund information.
- **Strict adherence** to facts-only responses.
- **Consistent inclusion** of valid source citations (exactly one source link + last updated date footer).
- **Proper refusal** of advisory queries (polite, reinforces facts-only scope, educational AMFI/SEBI link).
- **Clean, minimal, and user-friendly interface** (welcome message, three example questions, visible disclaimer).

---

## 8. Current Workspace Baseline

At the time this document was created, the workspace contains only:
- `ProblemStatement.txt` — Original problem statement specification.
- `problemStatement.md` — This structured project context specification.

Implementation artifacts (corpus ingestion pipeline, RAG retrieval/generation logic, guardrails for PII/refusals/performance queries, minimal UI, and `README.md`) remain to be designed and built against the requirements above.
