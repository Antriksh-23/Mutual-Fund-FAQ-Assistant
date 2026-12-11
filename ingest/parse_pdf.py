"""Stage 2 — Layout-aware PDF parser with Performance Table Quarantine (`ingest/parse_pdf.py`).

Uses `PyMuPDF` (`pymupdf`) for section-heading segmentation and publication-date
extraction, and `pdfplumber` for structured table extraction into normalized
Markdown tables. Quarantines any trailing-return or SIP-return tables/sections
by marking `contains_performance_numbers=True` so Stage 3/5 exclude them from
the Tier B RAG index.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import unquote

import pdfplumber
import pymupdf

from app.schemas import CorpusPillar, PlanScope, SchemeConfigEntry, SourceType, TopicTag
from ingest.fetch import FetchedArtifact, resolve_artifact_path
from ingest.models import ParsedDocument, ParsedSection

logger = logging.getLogger(__name__)

_MONTH_DATE_RE = re.compile(
    r"\b("
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r",?\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)

# Performance / return table quarantine patterns (Critical Compliance Guard)
_PERFORMANCE_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bFUND\s+PERFORMANCE\b", re.IGNORECASE),
    re.compile(r"\bSIP\s+PERFORMANCE\b", re.IGNORECASE),
    re.compile(r"\bScheme\s+performance\s+summary\b", re.IGNORECASE),
    re.compile(r"\bPerformance\s+details\s+of\s+Schemes\b", re.IGNORECASE),
    re.compile(r"\bPerformance\s+of\s+the\s+Scheme\b", re.IGNORECASE),
    re.compile(r"\bCompounded\s+Annuali[sz]ed\s+Returns\b", re.IGNORECASE),
    re.compile(r"\bAbsolute\s+returns\s+for\s+each\s+(?:F\.Y\.|financial\s+year\b)", re.IGNORECASE),
    re.compile(r"\bScheme\s+Returns\s*%", re.IGNORECASE),
    re.compile(r"\bBenchmark\s+Returns\s*\(?%", re.IGNORECASE),
    re.compile(r"\bAdditional\s+Benchmark\s+Returns\b", re.IGNORECASE),
    re.compile(r"\bValue\s+of\s+(?:Rs\.?|INR|₹)\s*10,000\s+invested\b", re.IGNORECASE),
    re.compile(r"\bTotal\s+Amount\s+Invested\b", re.IGNORECASE),
    re.compile(r"\bMarket\s+Value\s+as\s+on\b", re.IGNORECASE),
    re.compile(r"\bSince\s+Inception\s+SIP\b", re.IGNORECASE),
    re.compile(r"\bReturns\s+before\s+expenses\b", re.IGNORECASE),
    re.compile(r"\bReturns\s+after\s+expenses\b", re.IGNORECASE),
    re.compile(r"\b(?:CAGR|XIRR)\s+(?:returns|method)\b", re.IGNORECASE),
)

_PERFORMANCE_HEADER_TOKENS = re.compile(
    r"\b(?:1\s*year|3\s*years?|5\s*years?|10\s*years?|15\s*years?|Since\s*Inception)\b",
    re.IGNORECASE,
)
_RETURNS_COL_TOKEN = re.compile(r"\bReturns?\s*(?:\(%\)|%)|\bCAGR\b|\bXIRR\b", re.IGNORECASE)


def contains_performance_content(text: str, section_path: str = "") -> bool:
    """Return True if *text* or *section_path* represents trailing/SIP return tables or figures."""
    combined = f"{section_path}\n{text}"
    if any(pat.search(combined) for pat in _PERFORMANCE_TEXT_PATTERNS):
        return True
    if _PERFORMANCE_HEADER_TOKENS.search(combined) and _RETURNS_COL_TOKEN.search(combined):
        return True
    return False


def _parse_date_phrase(raw: str) -> str | None:
    """Normalize English date phrases like '31st Oct 2026' or 'November 25, 2026' to ISO YYYY-MM-DD."""
    cleaned = re.sub(r"(\d{1,2})(?:st|nd|rd|th)\b", r"\1", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned.replace(",", " ")).strip()
    cleaned = re.sub(r"\bSept\b", "Sep", cleaned, flags=re.IGNORECASE)
    for fmt in ("%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_http_last_modified(header_val: str | None) -> str | None:
    """Convert an HTTP Last-Modified header string into ISO YYYY-MM-DD."""
    if not header_val:
        return None
    try:
        dt = parsedate_to_datetime(header_val)
        return dt.date().isoformat()
    except (TypeError, ValueError):
        return None


def extract_pdf_as_of_date(doc: pymupdf.Document, artifact: FetchedArtifact) -> str:
    """Extract authoritative ISO YYYY-MM-DD publication / as-of date from a PDF."""
    first_pages_text = "\n".join(doc[i].get_text("text") for i in range(min(3, len(doc))))
    decoded_url = unquote(artifact.source_url)

    # 1. Explicit priority patterns in first pages / title / URL
    priority_patterns = [
        r"(?:Addendum\s+dated)\s+([A-Za-z0-9,\s]+\d{4})",
        r"This\s+(?:Scheme\s+Information\s+Document|Key\s+Information\s+Memorandum)\s+is\s+dated\s+([A-Za-z0-9,\s]+\d{4})",
        r"(?:Timelines\s+updated\s+upto|updated\s+as\s+on|As\s+On|As\s+at)\s+([A-Za-z0-9,\s]+\d{4})",
        r"CIRCULAR[\s\S]{0,120}?([A-Za-z]+\s+\d{1,2},?\s+\d{4})",
        r"dated\s+([A-Za-z0-9,\s]+\d{4})",
    ]

    for haystack in (f"{artifact.title}\n{decoded_url}", first_pages_text):
        for pat in priority_patterns:
            match = re.search(pat, haystack, flags=re.IGNORECASE)
            if match:
                parsed = _parse_date_phrase(match.group(1))
                if parsed:
                    return parsed

    # 2. For Factsheet, first line on page 1 is typically "October 31, 2026"
    if len(doc) > 0:
        for line in doc[0].get_text("text").splitlines()[:8]:
            m = _MONTH_DATE_RE.search(line)
            if m:
                parsed = _parse_date_phrase(m.group(1))
                if parsed:
                    return parsed

    # 3. Configured fallback_as_of_date with audit log
    if artifact.fallback_as_of_date:
        logger.info(
            "Using fallback_as_of_date=%s for PDF %s",
            artifact.fallback_as_of_date,
            artifact.source_url,
        )
        return artifact.fallback_as_of_date

    # 4. HTTP Last-Modified header
    http_date = parse_http_last_modified(artifact.last_modified)
    if http_date:
        logger.info(
            "Using HTTP Last-Modified date=%s for PDF %s",
            http_date,
            artifact.source_url,
        )
        return http_date

    # 5. PDF internal modDate metadata (D:YYYYMMDD...)
    mod_date = (doc.metadata or {}).get("modDate", "")
    m_pdf = re.match(r"D:(\d{4})(\d{2})(\d{2})", mod_date)
    if m_pdf:
        iso = f"{m_pdf.group(1)}-{m_pdf.group(2)}-{m_pdf.group(3)}"
        datetime.strptime(iso, "%Y-%m-%d")
        return iso

    raise ValueError(f"Could not extract source_as_of_date for PDF {artifact.source_url!r}")


def _clean_cell(cell: str | None) -> str:
    if not cell:
        return ""
    return " ".join(cell.replace("|", "\\|").split())


def table_to_markdown(raw_table: list[list[str | None]]) -> str:
    """Convert a `pdfplumber` table into a normalized Markdown table.

    - Strips completely empty rows and completely empty spacer columns.
    - Forward-fills vertically merged value cells in 2-column key/value tables
      (such as `MINIMUM INVESTMENT` -> `Lump sum Amount` / `SIP Amount`).
    - Ensures every Markdown table has a header separator row.
    """
    if not raw_table:
        return ""

    # Clean all cells and drop totally blank rows
    cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_table]
    cleaned_rows = [row for row in cleaned_rows if any(cell for cell in row)]
    if not cleaned_rows:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop completely empty columns (common pdfplumber spacer artifact)
    non_empty_cols = [
        col_idx
        for col_idx in range(max_cols)
        if any(row[col_idx] for row in padded)
    ]
    if not non_empty_cols:
        return ""
    rows = [[row[c] for c in non_empty_cols] for row in padded]
    ncols = len(rows[0])

    # Forward-fill vertically merged value cell in 2-column attribute tables
    # (e.g. Row 0: ['Lump sum Amount', 'Rs. 100 and any amount thereafter.'], Row 1: ['SIP Amount', ''])
    if ncols == 2 and len(rows) >= 2:
        for idx in range(1, len(rows)):
            if rows[idx][0] and not rows[idx][1] and rows[idx - 1][1]:
                rows[idx][1] = rows[idx - 1][1]

    # Merge multi-line header rows when row 0/1 look like split headers (e.g. "Previous Month" + "(September 2026)")
    if len(rows) >= 3 and any("month" in c.lower() for c in rows[0]):
        if any(c.startswith("(") and c.endswith(")") for c in rows[1] if c):
            merged_hdr = [
                " ".join(part for part in (rows[0][i], rows[1][i]) if part).strip()
                for i in range(ncols)
            ]
            rows = [merged_hdr, *rows[2:]]

    # Ensure non-empty header labels
    header = [cell or f"Column {idx + 1}" for idx, cell in enumerate(rows[0])]
    sep = ["---"] * ncols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for data_row in rows[1:]:
        lines.append("| " + " | ".join(data_row) + " |")
    return "\n".join(lines)


def _infer_plan_scope(text: str, default: PlanScope = PlanScope.GENERAL) -> PlanScope:
    low = text.lower()
    has_direct = "direct" in low
    has_regular = "regular" in low
    if has_direct and has_regular:
        return PlanScope.BOTH_PLANS
    if has_direct:
        return PlanScope.DIRECT_GROWTH
    return default


def _infer_topic_tags(
    section_path: str,
    text: str,
    fallback_tags: list[TopicTag],
) -> list[TopicTag]:
    combined = f"{section_path}\n{text}".lower()
    tags: list[TopicTag] = []

    if re.search(
        r"\b(?:expense ratio|recurring expenses|total expense|base expense ratio|ter)\b",
        combined,
    ):
        tags.append(TopicTag.EXPENSE_RATIO)
    if re.search(r"\b(?:exit load|load structure|entry load)\b", combined):
        tags.append(TopicTag.EXIT_LOAD)
    if re.search(
        r"\b(?:sip|systematic investment|minimum investment|minimum application|lump sum)\b",
        combined,
    ):
        tags.append(TopicTag.MIN_SIP)
    if re.search(
        r"\b(?:elss|equity[\s-]+linked savings|lock[\s-]+in|section 80c)\b",
        combined,
    ):
        tags.append(TopicTag.ELSS_LOCK_IN)
    if re.search(
        r"\b(?:riskometer|risk-o-meter|very high risk|very high|moderately high|risk ratio)\b",
        combined,
    ):
        tags.append(TopicTag.RISKOMETER)
    if re.search(
        r"\b(?:benchmark|total returns index|tri|nifty\s*\d*|sensex|bse\s*250|physical silver)\b",
        combined,
    ):
        tags.append(TopicTag.BENCHMARK)
    if re.search(
        r"\b(?:consolidated account statement|account statements?|e-cas|ecas|cas|capital gains?|mfcentral|mf central|eservices|edocs)\b",
        combined,
    ):
        tags.append(TopicTag.STATEMENTS_CAPITAL_GAINS)

    if not tags:
        tags = list(fallback_tags) or [TopicTag.INVESTOR_EDUCATION]
    return list(dict.fromkeys(tags))


def _base_scheme_title(scheme: SchemeConfigEntry) -> str:
    """Return scheme name without '- Direct Plan - Growth' suffix."""
    return re.split(r"\s*-\s*Direct\s+Plan", scheme.canonical_name, maxsplit=1, flags=re.IGNORECASE)[0].strip()


def _find_factsheet_scheme_pages(
    doc: pymupdf.Document,
    schemes: list[SchemeConfigEntry],
) -> dict[int, SchemeConfigEntry]:
    """Map 0-based Factsheet page indices to their matching supported SchemeConfigEntry."""
    page_to_scheme: dict[int, SchemeConfigEntry] = {}
    base_names = {s.scheme_id: _base_scheme_title(s).lower() for s in schemes}
    scheme_by_id = {s.scheme_id: s for s in schemes}

    for page_idx, page in enumerate(doc):
        lines = [line.strip() for line in page.get_text("text").splitlines() if line.strip()]
        if not lines:
            continue
        top_block = " | ".join(lines[:6]).lower()
        # Skip TOC / glossary / riskometer summary / performance summary pages
        if any(
            skip in top_block
            for skip in (
                "contents",
                "performance details of schemes",
                "scheme performance summary",
                "benchmark and scheme riskometers",
                "glossary",
            )
        ):
            continue

        # Look for exact scheme title line among the top 5 non-empty lines
        for line in lines[:5]:
            norm_line = re.sub(r"\s+", " ", line.strip().lower())
            for sid, base_name in base_names.items():
                if norm_line == base_name:
                    page_to_scheme[page_idx] = scheme_by_id[sid]
                    break
            if page_idx in page_to_scheme:
                break

    return page_to_scheme


def _extract_factsheet_scheme_page_sections(
    page_text: str,
    tables: list[list[list[str | None]]],
    scheme: SchemeConfigEntry,
    page_number: int,
) -> list[ParsedSection]:
    """Segment one page of a scheme's Factsheet spread into clean sections and quarantined tables."""
    sections: list[ParsedSection] = []
    base_name = _base_scheme_title(scheme)

    # 1. Extract structured tables via pdfplumber and quarantine performance tables
    for tbl_idx, raw_tbl in enumerate(tables):
        md = table_to_markdown(raw_tbl)
        if not md:
            continue
        low_md = md.lower()
        is_perf = contains_performance_content(md)
        if "compounded" in low_md or "scheme returns" in low_md:
            sec_title = f"{base_name} - Fund Performance (Quarantined)"
        elif "sip performance" in low_md or "total amount invested" in low_md:
            sec_title = f"{base_name} - SIP Performance (Quarantined)"
        elif "lump sum amount" in low_md or "sip amount" in low_md:
            sec_title = f"{base_name} - Minimum Investment (Table)"
        elif "exit load" in low_md:
            sec_title = f"{base_name} - Load Structure / Exit Load (Table)"
        elif "base expense ratio" in low_md or ("regular:" in low_md and "direct:" in low_md):
            sec_title = f"{base_name} - Expense Ratio (Table)"
        elif "changes in" in low_md or ("previous month" in low_md and ("direct" in low_md or "very high" in low_md)):
            if "very high" in low_md or "high" in low_md or "moderate" in low_md or "low" in low_md:
                sec_title = f"{base_name} - Monthly Riskometer Disclosure (Table)"
            else:
                sec_title = f"{base_name} - Monthly Expense Ratio Disclosure (Table)"
        elif "nav" in low_md:
            sec_title = f"{base_name} - NAV Snapshot (Table)"
        elif "top 10 holdings" in low_md or "large cap" in low_md:
            sec_title = f"{base_name} - Portfolio Snapshot (Table)"
        else:
            sec_title = f"{base_name} - Factsheet Table {tbl_idx + 1}"

        # Skip noisy partial/split table headers from pdfplumber (1-column header stubs)
        if md.count("\n") < 4 and all(line.count("|") <= 2 for line in md.splitlines()) and len(md) < 110:
            continue

        tags = _infer_topic_tags(sec_title, md, [TopicTag.INVESTOR_EDUCATION])
        sections.append(
            ParsedSection(
                section_path=sec_title,
                text=md,
                page_number=page_number,
                contains_performance_numbers=is_perf,
                is_table=True,
                scheme_id=scheme.scheme_id,
                plan_scope=_infer_plan_scope(md, PlanScope.BOTH_PLANS),
                topic_tags=tags,
            )
        )

    # 2. Extract clean text blocks from PyMuPDF text, splitting at known Factsheet headings
    heading_markers = (
        "CATEGORY OF SCHEME",
        "CATEGORY OF FOF",
        "Product Labelling:",
        "FUND DETAILS",
        "#Benchmark Name",
        "MINIMUM INVESTMENT",
        "LOAD STRUCTURE",
        "EXPENSE RATIO",
        "QUANTITATIVE MEASURES/RISK",
        "FUND PERFORMANCE",
        "Absolute Returns",
        "PORTFOLIO DATA:",
        "Major Changes w.r.t previous month",
        "Additional Disclosure by AMC",
        "SIP PERFORMANCE",
        "PLANS & OPTIONS",
        "IDCW History",
        "SEGMENT-WISE BREAK-UP",
    )

    lines = [re.sub(r"\s+", " ", line).strip() for line in page_text.splitlines()]
    lines = [line for line in lines if line]

    current_heading = f"{base_name} - Scheme Details"
    buffer: list[str] = []

    def _flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        buffer = []
        if len(body) < 25:
            return
        is_perf = contains_performance_content(body, current_heading)
        tags = _infer_topic_tags(current_heading, body, [TopicTag.INVESTOR_EDUCATION])
        sections.append(
            ParsedSection(
                section_path=current_heading,
                text=body,
                page_number=page_number,
                contains_performance_numbers=is_perf,
                is_table=False,
                scheme_id=scheme.scheme_id,
                plan_scope=_infer_plan_scope(body, PlanScope.BOTH_PLANS),
                topic_tags=tags,
            )
        )

    for line in lines:
        matched_heading = next(
            (m for m in heading_markers if line.lower().startswith(m.lower())),
            None,
        )
        if matched_heading is not None:
            _flush()
            current_heading = f"{base_name} - {matched_heading.rstrip(':').title()}"
        buffer.append(line)
    _flush()

    return sections


def _parse_consolidated_factsheet(
    doc: pymupdf.Document,
    plumber_pdf: pdfplumber.PDF,
    artifact: FetchedArtifact,
    as_of_date: str,
    schemes: list[SchemeConfigEntry],
) -> ParsedDocument:
    page_to_scheme = _find_factsheet_scheme_pages(doc, schemes)
    sections: list[ParsedSection] = []
    raw_texts: list[str] = []

    for page_idx, scheme in sorted(page_to_scheme.items()):
        page_text = doc[page_idx].get_text("text")
        raw_texts.append(page_text)
        tables = plumber_pdf.pages[page_idx].extract_tables() or []
        sections.extend(
            _extract_factsheet_scheme_page_sections(
                page_text,
                tables,
                scheme,
                page_number=page_idx + 1,
            )
        )

    # Quarantine Factsheet performance summary pages (e.g., pages 118-126) explicitly
    for page_idx, page in enumerate(doc):
        if page_idx in page_to_scheme:
            continue
        txt = page.get_text("text")
        top_norm = " ".join(txt.splitlines()[:6]).lower()
        if (
            "performance details of schemes" in top_norm
            or "scheme performance summary" in top_norm
            or "value of ₹10,000 invested" in txt.lower()
            or "value of rs. 10,000 invested" in txt.lower()
        ):
            # Extract general $$ EXIT LOAD & Stamp Duty footnotes on p119 if present (safe non-return text)
            if "$$ exit load" in txt.lower():
                footnote_lines = [
                    line.strip()
                    for line in txt.splitlines()
                    if any(
                        k in line.lower()
                        for k in ("$$ exit load", "exit load", "stamp duty", "tax benefits")
                    )
                ]
                if footnote_lines:
                    sections.append(
                        ParsedSection(
                            section_path="HDFC Factsheet - General Exit Load & Stamp Duty Notes",
                            text="\n".join(footnote_lines),
                            page_number=page_idx + 1,
                            contains_performance_numbers=False,
                            scheme_id=None,
                            plan_scope=PlanScope.GENERAL,
                            topic_tags=[TopicTag.EXIT_LOAD, TopicTag.INVESTOR_EDUCATION],
                        )
                    )
            sections.append(
                ParsedSection(
                    section_path=f"HDFC Factsheet - Performance Summary Page {page_idx + 1} (Quarantined)",
                    text=txt.strip()[:2000],
                    page_number=page_idx + 1,
                    contains_performance_numbers=True,
                    scheme_id=None,
                    plan_scope=PlanScope.BOTH_PLANS,
                    topic_tags=[TopicTag.INVESTOR_EDUCATION],
                )
            )
        elif "quantitative/risk measures description" in top_norm:
            sections.append(
                ParsedSection(
                    section_path="HDFC Factsheet - Quantitative & Risk Measures Glossary",
                    text=re.sub(r"\s+\n", "\n", txt).strip(),
                    page_number=page_idx + 1,
                    contains_performance_numbers=False,
                    scheme_id=None,
                    plan_scope=PlanScope.GENERAL,
                    topic_tags=[TopicTag.RISKOMETER, TopicTag.INVESTOR_EDUCATION],
                )
            )

    return ParsedDocument(
        source_id=artifact.source_id,
        title=artifact.title,
        source_url=artifact.source_url,
        corpus_pillar=CorpusPillar(artifact.corpus_pillar),
        source_type=SourceType(artifact.source_type),
        source_as_of_date=as_of_date,
        scheme_ids=list(artifact.scheme_ids),
        default_topic_tags=[TopicTag(t) for t in artifact.topic_tags],
        sections=sections,
        is_consolidated_factsheet=True,
        raw_full_text="\n".join(raw_texts),
    )


def _extract_sid_or_kim_sections(
    doc: pymupdf.Document,
    plumber_pdf: pdfplumber.PDF,
    artifact: FetchedArtifact,
    as_of_date: str,
    scheme_name: str,
) -> ParsedDocument:
    """Parse SID/KIM focusing on core scheme disclosures and quarantining performance sections."""
    scheme_id = artifact.scheme_ids[0] if artifact.scheme_ids else None
    default_tags = [TopicTag(t) for t in artifact.topic_tags]
    sections: list[ParsedSection] = []
    raw_texts: list[str] = []

    # High-signal topic headings in HDFC SIDs and KIMs
    relevant_markers = (
        "highlights/summary of the scheme",
        "name of the scheme",
        "benchmark",
        "plans and options",
        "load structure",
        "minimum application",
        "minimum amount",
        "systematic investment plan",
        "recurring expenses",
        "expenses of the scheme",
        "actual expenses",
        "investment objective",
        "asset allocation",
        "accounts statements",
        "consolidated account statement",
        "performance of the scheme",
        "product labelling",
        "riskometer",
    )

    heading_re = re.compile(
        r"^(?:"
        r"(?:PART\s+[IVX]+\.\s*.+)"
        r"|(?:[IVX]+\.\s+(?:Name of the Scheme|Category|Benchmark|Plans and Options|Load Structure|Minimum Application|Minimum Additional|Minimum Redemption|Special Product).*)"
        r"|(?:\d{1,2}\.\s*(?:Load Structure|Recurring Expenses|Benchmark Index|Minimum Application|Performance of the Scheme|Plans and Options).*)"
        r"|(?:[A-Z]\.\s+(?:LOAD STRUCTURE|ANNUAL SCHEME RECURRING EXPENSES|BENCHMARK|PLANS AND OPTIONS).*)"
        r"|(?:SYSTEMATIC INVESTMENT PLAN \(SIP\)|Accounts Statements|Minimum amount for purchase.*)"
        r")$",
        re.IGNORECASE,
    )

    for page_idx, page in enumerate(doc):
        txt = page.get_text("text")
        raw_texts.append(txt)
        low = txt.lower()
        # Skip Table of Contents pages so dot-leader lines do not pollute Tier B retrieval
        if "table of contents" in low or txt.count(".......") >= 3:
            continue
        if not any(marker in low for marker in relevant_markers):
            continue

        # Run pdfplumber on pages with performance tables, minimum application tables,
        # load structure tables, or recurring expense tables
        if any(
            k in low
            for k in (
                "minimum application",
                "load structure",
                "actual expenses",
                "recurring expenses",
                "performance of the scheme",
                "absolute returns",
            )
        ):
            for raw_tbl in plumber_pdf.pages[page_idx].extract_tables() or []:
                md = table_to_markdown(raw_tbl)
                if len(md) < 40:
                    continue
                is_perf = contains_performance_content(md)
                sec_title = f"{scheme_name} - {artifact.source_type.upper()} Table (p.{page_idx + 1})"
                sections.append(
                    ParsedSection(
                        section_path=sec_title,
                        text=md,
                        page_number=page_idx + 1,
                        contains_performance_numbers=is_perf,
                        is_table=True,
                        scheme_id=scheme_id,
                        plan_scope=_infer_plan_scope(md, PlanScope.BOTH_PLANS),
                        topic_tags=_infer_topic_tags(sec_title, md, default_tags),
                    )
                )

        # Segment page text cleanly
        current_heading = f"{scheme_name} - {artifact.source_type.upper()} p.{page_idx + 1}"
        buf: list[str] = []

        def _flush_page_buf() -> None:
            nonlocal buf
            body = "\n".join(buf).strip()
            buf = []
            if len(body) < 40:
                return
            is_perf = contains_performance_content(body, current_heading)
            tags = _infer_topic_tags(current_heading, body, default_tags)
            sections.append(
                ParsedSection(
                    section_path=current_heading,
                    text=body,
                    page_number=page_idx + 1,
                    contains_performance_numbers=is_perf,
                    is_table=False,
                    scheme_id=scheme_id,
                    plan_scope=_infer_plan_scope(body, PlanScope.BOTH_PLANS),
                    topic_tags=tags,
                )
            )

        for raw_line in txt.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line or re.fullmatch(r"\d{1,3}", line):
                continue
            if heading_re.match(line):
                _flush_page_buf()
                current_heading = f"{scheme_name} - {line[:80]}"
            buf.append(line)
        _flush_page_buf()

    return ParsedDocument(
        source_id=artifact.source_id,
        title=artifact.title,
        source_url=artifact.source_url,
        corpus_pillar=CorpusPillar(artifact.corpus_pillar),
        source_type=SourceType(artifact.source_type),
        source_as_of_date=as_of_date,
        scheme_ids=list(artifact.scheme_ids),
        default_topic_tags=default_tags,
        sections=sections,
        is_consolidated_factsheet=False,
        raw_full_text="\n".join(raw_texts),
    )


def _extract_general_pdf_sections(
    doc: pymupdf.Document,
    plumber_pdf: pdfplumber.PDF,
    artifact: FetchedArtifact,
    as_of_date: str,
) -> ParsedDocument:
    """Parse Pillar 2/3 regulatory & service PDFs (SEBI circulars, FAQs, HDFC SAI, Investor Charter)."""
    default_tags = [TopicTag(t) for t in artifact.topic_tags] or [TopicTag.INVESTOR_EDUCATION]
    sections: list[ParsedSection] = []
    raw_texts: list[str] = []

    is_sai = artifact.source_id == "hdfc_sai_investor_services"
    sai_relevant_markers = (
        "systematic investment plan",
        "sip frequency",
        "electronic services",
        "eservices",
        "edocs",
        "mf central",
        "mfcentral",
        "consolidated account statement",
        "accounts statements",
        "account statement",
        "rights of unitholders",
        "download various",
    )

    faq_question_re = re.compile(r"^\d{1,2}\)\s+.+\?$")

    for page_idx, page in enumerate(doc):
        txt = page.get_text("text")
        raw_texts.append(txt)
        low = txt.lower()

        if is_sai and not any(marker in low for marker in sai_relevant_markers):
            continue

        # Extract tables on relevant pages (e.g. SAI SIP frequency table, Investor Charter timelines)
        if any(k in low for k in ("sip frequency", "minimum amount", "consolidated account statement", "service", "timelines")):
            for raw_tbl in plumber_pdf.pages[page_idx].extract_tables() or []:
                md = table_to_markdown(raw_tbl)
                if len(md) < 40:
                    continue
                is_perf = contains_performance_content(md)
                sec_title = f"{artifact.title} - Table (p.{page_idx + 1})"
                sections.append(
                    ParsedSection(
                        section_path=sec_title,
                        text=md,
                        page_number=page_idx + 1,
                        contains_performance_numbers=is_perf,
                        is_table=True,
                        scheme_id=None,
                        plan_scope=_infer_plan_scope(md, PlanScope.GENERAL),
                        topic_tags=_infer_topic_tags(sec_title, md, default_tags),
                    )
                )

        current_heading = f"{artifact.title} (p.{page_idx + 1})"
        buf: list[str] = []

        def _flush_reg() -> None:
            nonlocal buf
            body = "\n".join(buf).strip()
            buf = []
            if len(body) < 40:
                return
            is_perf = contains_performance_content(body, current_heading)
            tags = _infer_topic_tags(current_heading, body, default_tags)
            sections.append(
                ParsedSection(
                    section_path=current_heading,
                    text=body,
                    page_number=page_idx + 1,
                    contains_performance_numbers=is_perf,
                    is_table=False,
                    scheme_id=None,
                    plan_scope=_infer_plan_scope(body, PlanScope.GENERAL),
                    topic_tags=tags,
                )
            )

        for raw_line in txt.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            if faq_question_re.match(line) or (
                line.isupper() and 5 <= len(line) <= 75 and not line.startswith("HTTP")
            ):
                _flush_reg()
                current_heading = f"{artifact.title} - {line[:90]}"
            buf.append(line)
        _flush_reg()

    return ParsedDocument(
        source_id=artifact.source_id,
        title=artifact.title,
        source_url=artifact.source_url,
        corpus_pillar=CorpusPillar(artifact.corpus_pillar),
        source_type=SourceType(artifact.source_type),
        source_as_of_date=as_of_date,
        scheme_ids=[],
        default_topic_tags=default_tags,
        sections=sections,
        is_consolidated_factsheet=False,
        raw_full_text="\n".join(raw_texts),
    )


def parse_pdf_artifact(
    artifact: FetchedArtifact,
    schemes: list[SchemeConfigEntry],
) -> ParsedDocument:
    """Parse a fetched PDF artifact into structured sections + performance-quarantined tags."""
    pdf_path = resolve_artifact_path(artifact.local_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Fetched PDF not found at {pdf_path}")

    scheme_map = {s.scheme_id: s for s in schemes}
    with pymupdf.open(pdf_path) as doc, pdfplumber.open(pdf_path) as plumber_pdf:
        as_of_date = extract_pdf_as_of_date(doc, artifact)

        if artifact.is_consolidated_factsheet or artifact.source_type == SourceType.FACTSHEET.value:
            return _parse_consolidated_factsheet(doc, plumber_pdf, artifact, as_of_date, schemes)

        if artifact.source_type in {SourceType.SID.value, SourceType.KIM.value}:
            scheme_id = artifact.scheme_ids[0] if artifact.scheme_ids else None
            scheme_name = (
                _base_scheme_title(scheme_map[scheme_id])
                if scheme_id and scheme_id in scheme_map
                else artifact.title
            )
            return _extract_sid_or_kim_sections(doc, plumber_pdf, artifact, as_of_date, scheme_name)

        return _extract_general_pdf_sections(doc, plumber_pdf, artifact, as_of_date)
