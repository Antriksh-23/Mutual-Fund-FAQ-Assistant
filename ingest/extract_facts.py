"""Stage 4 — Deterministic Tier A scheme fact extractor (`ingest/extract_facts.py`).

Populates `SchemeFactsStore` (`scheme_facts.json`) for all configured HDFC Mutual
Fund Direct-Growth schemes across the 5 required attributes:
`expense_ratio_direct`, `exit_load`, `min_sip_amount`, `riskometer`, and
`benchmark_index`, carrying field-level official `source_url`, `source_doc_title`,
and `source_as_of_date` provenance.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.schemas import (
    SchemeAttribute,
    SchemeAttributes,
    SchemeConfigEntry,
    SchemeFactsStore,
    SchemeRecord,
    SourceType,
)
from ingest.models import ParsedDocument, ParsedSection

_RISKOMETER_CANONICAL: dict[str, str] = {
    "low": "Low",
    "low to moderate": "Low to Moderate",
    "moderate": "Moderate",
    "moderately high": "Moderately High",
    "high": "High",
    "very high": "Very High",
}


def _scheme_docs_by_type(
    parsed_docs: Sequence[ParsedDocument],
    scheme_id: str,
) -> dict[SourceType, ParsedDocument]:
    result: dict[SourceType, ParsedDocument] = {}
    for doc in parsed_docs:
        if doc.is_consolidated_factsheet or scheme_id in doc.scheme_ids:
            # Keep newest doc if multiple exist for a source type
            existing = result.get(doc.source_type)
            if existing is None or doc.source_as_of_date >= existing.source_as_of_date:
                result[doc.source_type] = doc
    return result


def _scheme_sections(doc: ParsedDocument, scheme_id: str) -> list[ParsedSection]:
    return [
        sec
        for sec in doc.sections
        if not sec.contains_performance_numbers and sec.scheme_id == scheme_id
    ]


def _extract_expense_ratio(
    scheme: SchemeConfigEntry,
    docs_by_type: dict[SourceType, ParsedDocument],
) -> SchemeAttribute:
    fs_doc = docs_by_type.get(SourceType.FACTSHEET)
    if fs_doc is None:
        raise ValueError(f"Missing Factsheet document for {scheme.scheme_id}")

    sections = _scheme_sections(fs_doc, scheme.scheme_id)
    combined = "\n".join(sec.text for sec in sections)

    m = re.search(
        r"Regular\s*:\s*([0-9]+(?:\.[0-9]+)?%)\s*[\|\s]+Direct\s*:\s*([0-9]+(?:\.[0-9]+)?%)",
        combined,
        flags=re.IGNORECASE,
    )
    if not m:
        raise ValueError(f"Could not extract Direct/Regular TER from Factsheet for {scheme.scheme_id}")

    regular_ter = m.group(1).strip()
    direct_ter = m.group(2).strip()

    note = f"Direct Plan TER; Regular Plan TER is {regular_ter}."
    if "bear the recurring expenses of the scheme in addition" in combined.lower():
        note += " Investors also bear recurring expenses of the underlying ETF scheme (subject to regulatory limits)."

    return SchemeAttribute(
        value=direct_ter,
        note=note,
        source_url=fs_doc.source_url,
        source_doc_title=fs_doc.title,
        source_as_of_date=fs_doc.source_as_of_date,
    )


def _extract_exit_load_from_sections(sections: Sequence[ParsedSection]) -> tuple[str, str, str] | None:
    """Extract (formatted_exit_load, pct, within_period) from non-quarantined sections."""
    # Prefer detailed Load Structure sections (Section II.C / 19.1 Load Structure) over Part I summary
    ordered = sorted(
        sections,
        key=lambda s: (
            "type of load" in s.text.lower() or "1. load structure" in s.section_path.lower() or "c. load structure" in s.section_path.lower(),
            "load structure" in s.section_path.lower(),
        ),
        reverse=True,
    )
    for sec in ordered:
        low = sec.text.lower()
        if "exit load" not in low:
            continue
        flat = re.sub(r"\s+", " ", sec.text).strip()
        pct_match = re.search(
            r"Exit Load\s+of\s+([0-9]+(?:\.[0-9]+)?%)\s+is\s+payable\s+if\s+Units\s+are\s+"
            r"redeemed\s*/?\s*switched-out\s+within\s+([0-9]+\s+(?:years?|months?|days?))\b",
            flat,
            flags=re.IGNORECASE,
        )
        nil_match = re.search(
            r"No\s+Exit\s+Load\s+is\s+payable\s+if\s+Units\s+are\s+redeemed\s*/?\s*switched-out\s+"
            r"((?:on\s+or\s+)?after\s+[0-9]+\s+(?:years?|months?|days?))\b",
            flat,
            flags=re.IGNORECASE,
        )
        if pct_match:
            pct = pct_match.group(1).strip()
            within_period = pct_match.group(2).strip()
            after_clause = (
                f"No Exit Load is payable {nil_match.group(1).strip()} from the date of allotment."
                if nil_match
                else f"No Exit Load is payable after {within_period} from the date of allotment."
            )
            value = (
                f"{pct} if Units are redeemed or switched out within {within_period} "
                f"from the date of allotment; {after_clause}"
            )
            return value, pct, within_period
    return None


def _extract_exit_load(
    scheme: SchemeConfigEntry,
    docs_by_type: dict[SourceType, ParsedDocument],
) -> SchemeAttribute:
    # Prefer the newest disclosure among KIM, SID, and Factsheet so updated load terms
    # (e.g. Nov 25, 2026 KIM/SID Section II.C vs Oct 31, 2026 Factsheet) take precedence.
    candidates = [
        docs_by_type[st]
        for st in (SourceType.KIM, SourceType.SID, SourceType.FACTSHEET)
        if st in docs_by_type
    ]
    candidates.sort(
        key=lambda d: (
            d.source_as_of_date,
            {SourceType.KIM: 3, SourceType.SID: 2, SourceType.FACTSHEET: 1}.get(d.source_type, 0),
        ),
        reverse=True,
    )

    fs_parsed = (
        _extract_exit_load_from_sections(_scheme_sections(docs_by_type[SourceType.FACTSHEET], scheme.scheme_id))
        if SourceType.FACTSHEET in docs_by_type
        else None
    )

    for doc in candidates:
        extracted = _extract_exit_load_from_sections(_scheme_sections(doc, scheme.scheme_id))
        if extracted is None:
            continue
        value, _pct, within_period = extracted
        note = "No Entry Load is charged. No Exit Load applies to intra-scheme Plan/Option switches."
        if (
            fs_parsed is not None
            and fs_parsed[2].lower() != within_period.lower()
            and doc.source_type != SourceType.FACTSHEET
        ):
            fs_doc = docs_by_type[SourceType.FACTSHEET]
            note += (
                f" Updated to {within_period} in the {doc.source_as_of_date} {doc.source_type.value.upper()} "
                f"(the {fs_doc.source_as_of_date} Factsheet reflected {fs_parsed[2]})."
            )
        return SchemeAttribute(
            value=value,
            note=note,
            source_url=doc.source_url,
            source_doc_title=doc.title,
            source_as_of_date=doc.source_as_of_date,
        )

    raise ValueError(f"Could not extract exit load for {scheme.scheme_id}")


def _extract_min_sip_amount(
    scheme: SchemeConfigEntry,
    docs_by_type: dict[SourceType, ParsedDocument],
    parsed_docs: Sequence[ParsedDocument],
) -> SchemeAttribute:
    fs_doc = docs_by_type.get(SourceType.FACTSHEET)
    if fs_doc is None:
        raise ValueError(f"Missing Factsheet document for {scheme.scheme_id}")

    fs_sections = _scheme_sections(fs_doc, scheme.scheme_id)
    fs_text = "\n".join(sec.text for sec in fs_sections)

    sip_match = re.search(
        r"SIP\s+Amount\s*\|\s*(Rs\.?\s*[0-9,]+(?:/-)?\s+and\s+any\s+amount\s+thereafter\.?)",
        fs_text,
        flags=re.IGNORECASE,
    )
    if not sip_match:
        sip_match = re.search(
            r"Lump\s+sum\s+Amount\s*\|\s*(Rs\.?\s*[0-9,]+(?:/-)?\s+and\s+any\s+amount\s+thereafter\.?)",
            fs_text,
            flags=re.IGNORECASE,
        )
    if not sip_match:
        raise ValueError(f"Could not extract Minimum Investment / SIP Amount for {scheme.scheme_id}")

    raw_amt = sip_match.group(1).rstrip(".").strip()
    amt_num_match = re.search(r"Rs\.?\s*([0-9,]+)", raw_amt, flags=re.IGNORECASE)
    min_inr = f"Rs. {amt_num_match.group(1)}" if amt_num_match else raw_amt

    # Cross-check HDFC SAI SIP frequency schedule if available in parsed corpus
    sai_note = ""
    for doc in parsed_docs:
        if doc.source_id == "hdfc_sai_investor_services":
            sai_text = "\n".join(s.text for s in doc.sections)
            if "daily, weekly & monthly" in sai_text.lower() and "100" in sai_text:
                sai_note = (
                    "HDFC SAI specifies Rs. 100 minimum per installment (minimum 6 installments, "
                    "in multiples of Rs. 1/- thereafter) for Daily, Weekly, and Monthly SIP; "
                    "Quarterly SIP starts at Rs. 1,500 (min 4 installments)."
                )
            break

    value = f"{min_inr} (Daily, Weekly & Monthly SIP; {raw_amt})"
    return SchemeAttribute(
        value=value,
        note=sai_note or f"Verified from Monthly Factsheet MINIMUM INVESTMENT table ({raw_amt}).",
        source_url=fs_doc.source_url,
        source_doc_title=fs_doc.title,
        source_as_of_date=fs_doc.source_as_of_date,
    )


def _extract_riskometer(
    scheme: SchemeConfigEntry,
    docs_by_type: dict[SourceType, ParsedDocument],
) -> SchemeAttribute:
    fs_doc = docs_by_type.get(SourceType.FACTSHEET)
    if fs_doc is None:
        raise ValueError(f"Missing Factsheet document for {scheme.scheme_id}")

    sections = _scheme_sections(fs_doc, scheme.scheme_id)
    for sec in sections:
        low = sec.text.lower()
        if "risk-o-meter" in low or "riskometer" in low:
            # Look for "Direct <prev> <curr>" row in Monthly Changes section or table
            m = re.search(
                r"Direct\s+(?:\|\s*)?"
                r"(very high|moderately high|low to moderate|high|moderate|low)\s+"
                r"(?:\|\s*)?(very high|moderately high|low to moderate|high|moderate|low)\b",
                low,
                flags=re.IGNORECASE,
            )
            if m:
                raw_level = m.group(2).strip().lower()
                canonical = _RISKOMETER_CANONICAL[raw_level]
                return SchemeAttribute(
                    value=f"{canonical} Risk",
                    note=(
                        f"Direct Plan Riskometer classification ('{canonical}') as on "
                        f"{fs_doc.source_as_of_date} under SEBI's 6-level Riskometer scale."
                    ),
                    source_url=fs_doc.source_url,
                    source_doc_title=fs_doc.title,
                    source_as_of_date=fs_doc.source_as_of_date,
                )

    raise ValueError(f"Could not extract Direct Plan Riskometer level for {scheme.scheme_id}")


def _extract_benchmark(
    scheme: SchemeConfigEntry,
    docs_by_type: dict[SourceType, ParsedDocument],
) -> SchemeAttribute:
    sid_doc = docs_by_type.get(SourceType.SID)
    if sid_doc is not None:
        for sec in _scheme_sections(sid_doc, scheme.scheme_id):
            flat = re.sub(r"\s+", " ", sec.text).strip()
            if "benchmark (total return index)" not in flat.lower():
                continue
            m = re.search(
                r"The\s+benchmark\s+of\s+the\s+scheme\s+is\s+([^.]+?)\.",
                flat,
                flags=re.IGNORECASE,
            )
            if m:
                bench = m.group(1).strip()
                return SchemeAttribute(
                    value=bench,
                    note="Total Return Index (TRI) Tier I benchmark as disclosed in SID Part I.",
                    source_url=sid_doc.source_url,
                    source_doc_title=sid_doc.title,
                    source_as_of_date=sid_doc.source_as_of_date,
                )
            m_silver = re.search(
                r"(Domestic\s+Prices\s+of\s+physical\s+Silver\s*\(derived\s+as\s+per\s+regulatory\s+norms\))",
                flat,
                flags=re.IGNORECASE,
            )
            if m_silver:
                return SchemeAttribute(
                    value=m_silver.group(1).strip(),
                    note="Benchmark as disclosed in SID Part I under regulatory norms.",
                    source_url=sid_doc.source_url,
                    source_doc_title=sid_doc.title,
                    source_as_of_date=sid_doc.source_as_of_date,
                )

    # Fallback to Factsheet `#Benchmark Name`
    fs_doc = docs_by_type.get(SourceType.FACTSHEET)
    if fs_doc is not None:
        for sec in _scheme_sections(fs_doc, scheme.scheme_id):
            m = re.search(
                r"#Benchmark Name\s+([^\n]+(?:\n(?!NAV\b)[^\n]+)?)",
                sec.text,
                flags=re.IGNORECASE,
            )
            if m:
                bench = re.sub(r"\s+", " ", m.group(1)).strip()
                return SchemeAttribute(
                    value=bench,
                    note="Benchmark index disclosed in HDFC Monthly Factsheet.",
                    source_url=fs_doc.source_url,
                    source_doc_title=fs_doc.title,
                    source_as_of_date=fs_doc.source_as_of_date,
                )

    raise ValueError(f"Could not extract benchmark index for {scheme.scheme_id}")


def extract_scheme_facts(
    *,
    snapshot_id: str,
    snapshot_date: str,
    schemes: Sequence[SchemeConfigEntry],
    parsed_docs: Sequence[ParsedDocument],
) -> SchemeFactsStore:
    """Build a schema-validated `SchemeFactsStore` for all configured schemes."""
    records: dict[str, SchemeRecord] = {}
    for scheme in schemes:
        docs_by_type = _scheme_docs_by_type(parsed_docs, scheme.scheme_id)
        attrs = SchemeAttributes(
            expense_ratio_direct=_extract_expense_ratio(scheme, docs_by_type),
            exit_load=_extract_exit_load(scheme, docs_by_type),
            min_sip_amount=_extract_min_sip_amount(scheme, docs_by_type, parsed_docs),
            riskometer=_extract_riskometer(scheme, docs_by_type),
            benchmark_index=_extract_benchmark(scheme, docs_by_type),
        )
        records[scheme.scheme_id] = SchemeRecord(
            scheme_id=scheme.scheme_id,
            canonical_name=scheme.canonical_name,
            aliases=list(scheme.aliases),
            groww_reference_url=scheme.groww_reference_url,
            category=scheme.category,
            is_elss=scheme.is_elss,
            official_urls=scheme.official_urls,
            attributes=attrs,
        )

    return SchemeFactsStore(
        snapshot_id=snapshot_id,
        snapshot_date=snapshot_date,
        schemes=records,
    )
