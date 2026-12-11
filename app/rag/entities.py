"""Gate 3a — Entity Resolution, Alias Matching, Plan Defaulting & Topic Mapping (`app/rag/entities.py`).

Resolves Groww URLs/slugs, official names, former names (e.g. HDFC Top 100 /
HDFC Mid-Cap Opportunities), and short aliases to canonical `scheme_id`s from
`config/schemes.yaml`, detects unsupported AMCs/schemes and missing-scheme
ambiguity, enforces Direct - Growth plan defaulting, maps query keywords to
`SchemeAttributeKey` / `TopicTag` (with synonym expansion), and flags
temporal/live-NAV phrasing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.schemas import SchemeAttributeKey, SchemeConfigEntry, TopicTag

# Short aliases permitted only when no unsupported AMC/scheme is present and
# the query exhibits scheme-specific / comparison context (not generic "what is a mid cap fund?").
_SHORT_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    "hdfc_mid_cap_direct_growth": ("mid cap", "mid-cap", "midcap"),
    "hdfc_small_cap_direct_growth": ("small cap", "small-cap", "smallcap"),
    "hdfc_large_cap_direct_growth": ("large cap", "large-cap", "largecap", "top 100"),
    "hdfc_silver_etf_fof_direct_growth": (
        "silver etf fof",
        "silver etf fund of fund",
        "silver etf fund of funds",
        "silver etf",
        "silver fof",
    ),
    "hdfc_multi_cap_direct_growth": ("multi cap", "multi-cap", "multicap"),
}

_UNSUPPORTED_AMC_RE = re.compile(
    r"\b(?:"
    r"sbi|icici|axis|nippon|mirae|parag\s+parikh|ppfas|kotak|dsp|tata|uti|quant|"
    r"motilal|oswal|aditya\s+birla|absl|bandhan|canara|robeco|edelweiss|franklin|"
    r"templeton|hsbc|invesco|lic\s+mf|mahindra|manulife|pgim|sundaram|union\s+mf|"
    r"whiteoak|360\s*one|zerodha|navi|baroda|bajaj\s+finserv|samco|helios|old\s+bridge|"
    r"groww\s+(?:nifty|index|mutual\s+fund|large|mid|small|flexi|elss|total)"
    r")\b",
    re.IGNORECASE,
)

# Specific well-known unsupported HDFC schemes (plus generic "hdfc <other> fund" check)
_UNSUPPORTED_HDFC_SCHEMES_RE = re.compile(
    r"\bhdfc\s+(?:"
    r"flexi\s*cap|balanced\s+advantage|baf|hybrid\s+equity|liquid|nifty|sensex|index|"
    r"elss|tax\s*saver|taxsaver|gold|defence|infrastructure|focused|dividend\s+yield|"
    r"arbitrage|corporate\s+bond|short\s+term|retirement|children|manufacturing|"
    r"pharma|technology|banking|overnight|money\s+market|dynamic|credit\s+risk|"
    r"gilt|value|capital\s+builder|equity\s+savings|multi\s+asset|ultra\s+short|"
    r"low\s+duration|medium\s+term|floating\s+rate|bluechip|top\s+200"
    r")\b",
    re.IGNORECASE,
)

_GENERIC_HDFC_FUND_RE = re.compile(
    r"\bhdfc\s+([a-z0-9&-]+(?:\s+[a-z0-9&-]+){0,4})\s+(?:fund|fof|etf|plan|scheme)\b",
    re.IGNORECASE,
)

_NON_MF_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:"
    r"stock\s+price|share\s+price|equity\s+share|nse\s+stock|bse\s+stock|"
    r"apple\s+stock|tesla\s+stock|reliance\s+share|tcs\s+share|infosys\s+share|nvidia|"
    r"dividend\s+yield|ipo\s+allotment|crypto|cryptocurrency|bitcoin|ethereum|dogecoin|nft|"
    r"fixed\s+deposit|fd\s+rate|ppf\s+interest|epf|nps\s+tier|sovereign\s+gold\s+bond|sgb|"
    r"term\s+insurance|health\s+insurance|car\s+loan|home\s+loan|"
    r"weather|cricket|recipe|movie|horoscope"
    r")\b",
    re.IGNORECASE,
)

# Plan difference / Regular vs Direct triggers
_PLAN_DIFF_RE = re.compile(
    r"\b(?:"
    r"regular\s+plan|regular\s+vs\.?\s+direct|direct\s+vs\.?\s+regular|"
    r"direct\s+and\s+regular|regular\s+and\s+direct|plan\s+difference|"
    r"difference\s+between\s+(?:regular|direct)|regular\s+(?:ter|expense\s+ratio)|"
    r"why\s+(?:is\s+)?direct\s+(?:cheaper|lower)"
    r")\b",
    re.IGNORECASE,
)

# Temporal / Live NAV triggers
_LIVE_NAV_RE = re.compile(
    r"\b(?:"
    r"(?:today'?s?|todays|live|current|latest|present|real[\s-]?time|intraday)\s+nav|"
    r"nav\s+(?:today|right\s+now|currently|as\s+of\s+today|live)"
    r")\b",
    re.IGNORECASE,
)

# Conceptual / regulatory phrasing that must NOT trigger missing-scheme ambiguity
_CONCEPTUAL_PHRASING_RE = re.compile(
    r"\b(?:"
    r"what\s+is\s+(?:an?|the\s+meaning\s+of|meant\s+by)\b|"
    r"what\s+is\s+(?:total\s+expense\s+ratio|expense\s+ratio|ter|exit\s+load|riskometer|benchmark|direct\s+plan|regular\s+plan|elss|cas)\b|"
    r"in\s+(?:a\s+)?mutual\s+funds?\b|"
    r"what\s+does\s+.+?\s+mean\b|"
    r"explain\b|define\b|definition\s+of\b|meaning\s+of\b|"
    r"how\s+does\b|how\s+is\s+.+?\s+calculated\b|"
    r"sebi\s+(?:rule|guideline|circular|categorization|scale|levels?)\b|"
    r"amfi\s+(?:rule|guideline|guide)\b|"
    r"(?:6|six)[-\s]?level\b|riskometer\s+scale\b|types\s+of\s+riskometer\b"
    r")",
    re.IGNORECASE,
)

# Attribute / Topic keyword patterns
_EXPENSE_RATIO_RE = re.compile(
    r"\b(?:expense\s+ratio|total\s+expense\s+ratio|\bter\b|annual\s+fee|recurring\s+expenses?)\b",
    re.IGNORECASE,
)
_EXIT_LOAD_RE = re.compile(
    r"\b(?:exit\s+load|redemption\s+(?:fee|charge|load)|switching\s+load|load\s+structure)\b",
    re.IGNORECASE,
)
_MIN_SIP_RE = re.compile(
    r"\b(?:min(?:imum)?\s+sip|sip\s+min(?:imum)?|min(?:imum)?\s+(?:monthly\s+)?(?:investment|installment|instalment|amount)|starting\s+sip|lowest\s+sip)\b",
    re.IGNORECASE,
)
_RISKOMETER_RE = re.compile(
    r"\b(?:riskometer|risk[\s-]?o[\s-]?meter|risk\s+(?:level|profile|category|rating|classification|meter))\b",
    re.IGNORECASE,
)
_BENCHMARK_RE = re.compile(
    r"\b(?:benchmark(?:\s+index)?|tier\s*i\s+benchmark|\btri\b|total\s+returns?\s+index)\b",
    re.IGNORECASE,
)
_ELSS_RE = re.compile(
    r"\b(?:elss|equity[\s-]?linked\s+savings\s+scheme|lock[\s-]?in(?:\s+period)?|section\s+80c|tax[\s-]?saving\s+lock)\b",
    re.IGNORECASE,
)
_STATEMENTS_RE = re.compile(
    r"\b(?:"
    r"capital\s+gains?\s+(?:statement|report|summary|certificate|details)|"
    r"(?:download|get|fetch|obtain|generate|request|view|access)\b.{0,35}?\bcapital\s+gains?\b|"
    r"tax\s+(?:statement|report|certificate)|"
    r"account\s+statement|statement\s+of\s+account|\bsoa\b|"
    r"consolidated\s+account\s+statement|\be?-?cas\b|\becas\b|"
    r"holding\s+statement|folio\s+statement|transaction\s+statement|"
    r"download\s+(?:my\s+|mutual\s+fund\s+)?(?:statement|report|cas)|"
    r"get\s+(?:my\s+)?(?:statement|cas)|"
    r"cams|kfintech|mfcentral"
    r")\b",
    re.IGNORECASE,
)
_INVESTOR_EDU_RE = re.compile(
    r"\b(?:direct\s+(?:plan|vs\.?\s+regular)|regular\s+plan|mutual\s+fund\s+(?:basics|categorization)|investor\s+charter|kyc)\b",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    """Lowercase and collapse non-alphanumeric delimiters into single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _extract_groww_slug(query: str) -> str | None:
    m = re.search(r"groww\.in/mutual-funds/([a-z0-9-]+)", query.lower())
    return m.group(1) if m else None


@dataclass(slots=True)
class EntityResolution:
    """Structured entity, topic, plan, and scope resolution produced before retrieval."""

    matched_scheme_ids: list[str] = field(default_factory=list)
    target_attributes: list[SchemeAttributeKey] = field(default_factory=list)
    target_topics: list[TopicTag] = field(default_factory=list)
    plan_preference: Literal["direct_growth", "regular_vs_direct"] = "direct_growth"
    is_live_nav_query: bool = False
    is_scheme_ambiguous: bool = False
    is_elss_scheme_trap: bool = False
    unsupported_scheme_mentioned: bool = False
    unsupported_reason: str | None = None
    expanded_query: str = ""


def _build_expanded_query(
    raw_query: str,
    topics: Sequence[TopicTag],
    scheme_names_by_id: dict[str, str],
    matched_scheme_ids: Sequence[str],
) -> str:
    """Append domain synonym terms for sparse/dense recall without altering user wording."""
    expansions: list[str] = []
    if TopicTag.STATEMENTS_CAPITAL_GAINS in topics:
        expansions.append(
            "Consolidated Account Statement CAS e-CAS account statement MFCentral CAMS KFintech eServices"
        )
    if TopicTag.ELSS_LOCK_IN in topics:
        expansions.append("Equity Linked Savings Scheme ELSS statutory lock-in period three years 3 years Section 80C")
    if TopicTag.EXPENSE_RATIO in topics:
        expansions.append("Total Expense Ratio TER Direct Plan Regular Plan")
    if TopicTag.EXIT_LOAD in topics:
        expansions.append("Exit Load Load Structure redeemed switched out")
    if TopicTag.MIN_SIP in topics:
        expansions.append("Minimum SIP amount Systematic Investment Plan Rs 100")
    if TopicTag.RISKOMETER in topics:
        expansions.append("Riskometer Risk-o-meter SEBI 6 levels Very High")
    if TopicTag.BENCHMARK in topics:
        expansions.append("Benchmark Tier I Total Return Index TRI")

    for sid in matched_scheme_ids:
        if sid in scheme_names_by_id:
            expansions.append(scheme_names_by_id[sid])

    if not expansions:
        return raw_query.strip()
    return f"{raw_query.strip()} | {' ; '.join(expansions)}"


def resolve_entities(
    query: str,
    schemes: Sequence[SchemeConfigEntry],
) -> EntityResolution:
    """Resolve schemes, target attributes/topics, ambiguity, plan preference, and scope."""
    norm_query = _normalize_text(query)
    padded_query = f" {norm_query} "

    # Build alias table (longest aliases first for greedy exact span matching)
    alias_entries: list[tuple[str, str]] = []
    scheme_by_id = {s.scheme_id: s for s in schemes}
    for scheme in schemes:
        candidates = {
            scheme.canonical_name,
            scheme.scheme_id.replace("_", " "),
            *scheme.aliases,
        }
        groww_slug = _extract_groww_slug(scheme.groww_reference_url)
        if groww_slug:
            candidates.add(groww_slug)
        for cand in candidates:
            norm_alias = _normalize_text(cand)
            if norm_alias:
                alias_entries.append((norm_alias, scheme.scheme_id))

    # Deduplicate keeping longest alias match priority
    alias_entries.sort(key=lambda item: len(item[0]), reverse=True)

    # Track matched character spans in padded_query to avoid partial double-matches
    matched_positions: list[tuple[int, str]] = []
    occupied_spans: list[tuple[int, int]] = []

    def _span_overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_spans)

    for norm_alias, scheme_id in alias_entries:
        needle = f" {norm_alias} "
        search_start = 0
        while True:
            idx = padded_query.find(needle, search_start)
            if idx == -1:
                break
            span_start = idx + 1
            span_end = idx + len(needle) - 1
            if not _span_overlaps(span_start, span_end):
                occupied_spans.append((span_start, span_end))
                matched_positions.append((span_start, scheme_id))
            search_start = idx + 1

    # Detect unsupported AMCs / unsupported HDFC schemes / non-MF topics
    unsupported_reason: str | None = None
    if _UNSUPPORTED_AMC_RE.search(query):
        unsupported_reason = "unsupported_amc"
    elif _UNSUPPORTED_HDFC_SCHEMES_RE.search(query):
        unsupported_reason = "unsupported_hdfc_scheme"
    else:
        _non_scheme_hdfc_modifiers = {"mutual", "mf", "direct", "regular", "growth", "idcw", "dividend", "equity", "debt"}
        for m in _GENERIC_HDFC_FUND_RE.finditer(query):
            phrase = _normalize_text(m.group(0))
            inner = _normalize_text(m.group(1))
            if (
                phrase in {"hdfc mutual fund", "hdfc mutual fund scheme", "hdfc mf"}
                or all(tok in _non_scheme_hdfc_modifiers for tok in inner.split())
            ):
                continue
            # Check whether this phrase matched any known alias of our 5 schemes
            span_known = any(
                norm_alias in phrase or phrase in norm_alias
                for norm_alias, _ in alias_entries
                if len(norm_alias) >= 8
            )
            if not span_known:
                unsupported_reason = "unsupported_hdfc_scheme"
                break

    if unsupported_reason is None and _NON_MF_OUT_OF_SCOPE_RE.search(query):
        # Do not flag "silver etf" as gold/non-MF if Silver ETF FoF is matched
        if not any(sid == "hdfc_silver_etf_fof_direct_growth" for _, sid in matched_positions):
            unsupported_reason = "non_mf_topic"

    # Secondary short-category fallback (e.g. "Compare min SIP of Large Cap and Small Cap")
    has_hdfc_mention = bool(re.search(r"\bhdfc\b", query, re.IGNORECASE))
    has_scheme_metric_context = bool(
        _EXPENSE_RATIO_RE.search(query)
        or _EXIT_LOAD_RE.search(query)
        or _MIN_SIP_RE.search(query)
        or _RISKOMETER_RE.search(query)
        or _BENCHMARK_RE.search(query)
        or _LIVE_NAV_RE.search(query)
        or re.search(r"\b(?:compare|vs\.?|versus|nav|performance|returns?)\b", query, re.IGNORECASE)
    )
    is_generic_category_definition = bool(
        re.search(
            r"\b(?:what\s+is\s+(?:a|an)\s+(?:mid|small|large|multi)[-\s]?cap\s+fund|sebi\s+categorization)\b",
            query,
            re.IGNORECASE,
        )
    )
    if (
        unsupported_reason is None
        and (has_hdfc_mention or has_scheme_metric_context)
        and not is_generic_category_definition
    ):
        short_candidates: list[tuple[str, str]] = []
        for sid, aliases in _SHORT_CATEGORY_ALIASES.items():
            for alias in aliases:
                short_candidates.append((_normalize_text(alias), sid))
        short_candidates.sort(key=lambda item: len(item[0]), reverse=True)
        for norm_alias, sid in short_candidates:
            needle = f" {norm_alias} "
            idx = padded_query.find(needle)
            if idx != -1:
                span_start = idx + 1
                span_end = idx + len(needle) - 1
                if not _span_overlaps(span_start, span_end):
                    occupied_spans.append((span_start, span_end))
                    matched_positions.append((span_start, sid))

    matched_positions.sort(key=lambda item: item[0])
    matched_scheme_ids: list[str] = []
    for _, sid in matched_positions:
        if sid not in matched_scheme_ids:
            matched_scheme_ids.append(sid)

    # Map query keywords to target attributes & topics
    target_attributes: list[SchemeAttributeKey] = []
    target_topics: list[TopicTag] = []

    def _add_attr(attr: SchemeAttributeKey, topic: TopicTag) -> None:
        if attr not in target_attributes:
            target_attributes.append(attr)
        if topic not in target_topics:
            target_topics.append(topic)

    def _add_topic(topic: TopicTag) -> None:
        if topic not in target_topics:
            target_topics.append(topic)

    if _EXPENSE_RATIO_RE.search(query):
        _add_attr(SchemeAttributeKey.EXPENSE_RATIO_DIRECT, TopicTag.EXPENSE_RATIO)
    if _EXIT_LOAD_RE.search(query):
        _add_attr(SchemeAttributeKey.EXIT_LOAD, TopicTag.EXIT_LOAD)
    if _MIN_SIP_RE.search(query):
        _add_attr(SchemeAttributeKey.MIN_SIP_AMOUNT, TopicTag.MIN_SIP)
    if _RISKOMETER_RE.search(query):
        _add_attr(SchemeAttributeKey.RISKOMETER, TopicTag.RISKOMETER)
    if _BENCHMARK_RE.search(query):
        _add_attr(SchemeAttributeKey.BENCHMARK_INDEX, TopicTag.BENCHMARK)
    if _ELSS_RE.search(query):
        _add_topic(TopicTag.ELSS_LOCK_IN)
    if _STATEMENTS_RE.search(query):
        _add_topic(TopicTag.STATEMENTS_CAPITAL_GAINS)
    if _INVESTOR_EDU_RE.search(query):
        _add_topic(TopicTag.INVESTOR_EDUCATION)

    plan_preference: Literal["direct_growth", "regular_vs_direct"] = (
        "regular_vs_direct" if _PLAN_DIFF_RE.search(query) else "direct_growth"
    )
    is_live_nav_query = bool(_LIVE_NAV_RE.search(query))

    # Determine missing-scheme ambiguity on scheme-attribute queries
    has_regulatory_process_topic = any(
        t in target_topics for t in (TopicTag.ELSS_LOCK_IN, TopicTag.STATEMENTS_CAPITAL_GAINS)
    )
    is_conceptual = bool(_CONCEPTUAL_PHRASING_RE.search(query)) or (
        plan_preference == "regular_vs_direct" and not matched_scheme_ids
    )
    is_scheme_ambiguous = (
        unsupported_reason is None
        and not matched_scheme_ids
        and not has_regulatory_process_topic
        and not is_conceptual
        and (bool(target_attributes) or is_live_nav_query)
    )

    # Detect non-ELSS trap (e.g., "What is the ELSS lock-in for HDFC Mid-Cap?")
    is_elss_scheme_trap = (
        TopicTag.ELSS_LOCK_IN in target_topics
        and bool(matched_scheme_ids)
        and all(not scheme_by_id[sid].is_elss for sid in matched_scheme_ids if sid in scheme_by_id)
    )

    scheme_names_by_id = {s.scheme_id: s.canonical_name for s in schemes}
    expanded_query = _build_expanded_query(
        query,
        target_topics,
        scheme_names_by_id,
        matched_scheme_ids,
    )

    return EntityResolution(
        matched_scheme_ids=matched_scheme_ids,
        target_attributes=target_attributes,
        target_topics=target_topics,
        plan_preference=plan_preference,
        is_live_nav_query=is_live_nav_query,
        is_scheme_ambiguous=is_scheme_ambiguous,
        is_elss_scheme_trap=is_elss_scheme_trap,
        unsupported_scheme_mentioned=unsupported_reason is not None,
        unsupported_reason=unsupported_reason,
        expanded_query=expanded_query,
    )
