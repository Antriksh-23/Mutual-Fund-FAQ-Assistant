"""Gate 5 — Post-Generation Compliance Validator & Formatter (`app/guardrails/validator.py`).

Executes deterministic post-processing on every response (both LLM drafts and
deterministic templates):
1. URL & markdown-link sanitization from prose body.
2. Prohibited Advisory & Performance Calculation content scan (with deterministic
   template substitution if triggered on non-template prose).
3. Finance-aware 3-sentence enforcement (protecting decimals, Rs./INR, abbreviations).
4. Single-citation allowlist + `corpus_manifest.json` verified URL enforcement.
5. Exact `Source:` + `Last updated from sources: YYYY-MM-DD` footer injection.
"""

from __future__ import annotations

import logging
import re

from app.schemas import (
    ChatResponse,
    CorpusManifest,
    QueryRoute,
    TemplatesConfig,
    is_allowlisted_domain,
)

logger = logging.getLogger(__name__)

# Strip markdown links `[label](url)` -> `label`, bare URLs, and stray footers
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\(\s*https?://[^)\s]+\s*\)", re.IGNORECASE)
_BARE_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_STRAY_FOOTER_RE = re.compile(
    r"(?:^|\n)\s*(?:Source\s*:.*|Last\s+updated\s+from\s+sources\s*:.*)$",
    re.IGNORECASE | re.MULTILINE,
)

# Prohibited content patterns (architecture.md §6.5 / implementation-plan.md §5)
_ADVISORY_OUTPUT_RE = re.compile(
    r"\b(?:should\s+invest|recommend(?:ed|s|ing)?|buy|sell|better\s+fund|"
    r"best\s+fund|good\s+time\s+to\s+invest|ideal\s+for\s+you|"
    r"guaranteed\s+returns?|suitable\s+for\s+you|you\s+should\s+(?:choose|pick|invest))\b",
    re.IGNORECASE,
)
_PERFORMANCE_OUTPUT_RE = re.compile(
    r"\b(?:cagr|xirr|annuali[sz]ed\s+returns?|trailing\s+returns?|"
    r"outperform(?:ed|s|ing)?|underperform(?:ed|s|ing)?|corpus\s+value\s+would\s+be)\b",
    re.IGNORECASE,
)

# Finance-aware sentence boundary protection
_PROTECTED_ABBREV_RE = re.compile(
    r"\b(e\.g|i\.e|etc|vs|rs|no|ltd|pvt|inc|co|corp|dr|mr|ms|mrs|prof|sr|jr|st|"
    r"w\.e\.f|p\.a|viz|jan|feb|mar|apr|aug|sept|sep|oct|nov|dec)\.",
    re.IGNORECASE,
)
_LEADING_LIST_NUM_RE = re.compile(r"(?:(?<=^)|(?<=\s))(\d{1,2})\.(?=\s)")


def strip_urls_and_footers(text: str) -> str:
    """Remove markdown links, markdown emphasis, bare URLs, and stray footers from prose."""
    cleaned = _STRAY_FOOTER_RE.sub("", text)
    cleaned = _MARKDOWN_LINK_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _BARE_URL_RE.sub("", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    # Remove dangling empty parentheses or redundant spaces left after URL stripping
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def split_sentences_finance_aware(text: str) -> list[str]:
    """Split prose into sentences while protecting financial decimals, currency, and abbreviations."""
    stripped = re.sub(r"\s+", " ", text).strip()
    if not stripped:
        return []

    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DEC>", stripped)
    protected = _PROTECTED_ABBREV_RE.sub(lambda m: f"{m.group(1)}<ABBR>", protected)
    protected = _LEADING_LIST_NUM_RE.sub(lambda m: f"{m.group(1)}<NUM>", protected)

    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
    sentences = [
        part.replace("<DEC>", ".").replace("<ABBR>", ".").replace("<NUM>", ".").strip()
        for part in raw_parts
    ]
    return [s for s in sentences if s]


def _ensure_terminal_punctuation(sentence: str) -> str:
    s = sentence.strip()
    if not s:
        return s
    if s[-1] not in ".!?":
        s += "."
    return s


def _resolve_verified_citation(
    candidate_url: str | None,
    candidate_label: str | None,
    manifest: CorpusManifest,
    *,
    fallback_url: str,
    fallback_label: str,
) -> tuple[str, str, str]:
    """Verify URL against strict allowlist AND `corpus_manifest.json` verified URL set."""
    verified_set = manifest.verified_urls()
    if (
        candidate_url
        and is_allowlisted_domain(candidate_url, require_scheme=True)
        and candidate_url in verified_set
    ):
        as_of = manifest.get_source_as_of_date(candidate_url) or manifest.snapshot_date
        label = (candidate_label or "").strip() or fallback_label
        return candidate_url, label, as_of

    if candidate_url:
        logger.warning(
            "Gate 5 rejected unverified or non-allowlisted candidate URL; falling back to verified manifest URL."
        )
    safe_url = (
        fallback_url
        if is_allowlisted_domain(fallback_url, require_scheme=True) and fallback_url in verified_set
        else manifest.schemes_directory_url
    )
    as_of = manifest.get_source_as_of_date(safe_url) or manifest.snapshot_date
    return safe_url, fallback_label, as_of


def validate_and_format_response(
    *,
    draft_text: str,
    route: QueryRoute,
    citation_url: str | None,
    citation_label: str | None,
    manifest: CorpusManifest,
    templates: TemplatesConfig,
    is_deterministic_template: bool = False,
    fallback_prose: str | None = None,
) -> ChatResponse:
    """Gate 5 entrypoint: sanitize, scan, enforce <=3 sentences, inject 1 URL & freshness footer."""
    active_route = route
    active_url = citation_url
    active_label = citation_label
    body = strip_urls_and_footers(draft_text)

    # Prohibited content scan on non-template generated prose
    if not is_deterministic_template:
        if _ADVISORY_OUTPUT_RE.search(body):
            logger.warning("Gate 5 advisory pattern triggered in draft; substituting advisory refusal template.")
            tpl = templates.advisory_refusal
            body = strip_urls_and_footers(tpl.body)
            active_route = QueryRoute.ADVISORY
            active_url = tpl.citation_url
            active_label = tpl.citation_label
            is_deterministic_template = True
        elif _PERFORMANCE_OUTPUT_RE.search(body):
            logger.warning("Gate 5 performance pattern triggered in draft; substituting factsheet-only template.")
            tpl = templates.performance_factsheet_only
            body = strip_urls_and_footers(tpl.body)
            active_route = QueryRoute.PERFORMANCE
            active_url = tpl.citation_url or manifest.consolidated_factsheet_url
            active_label = tpl.citation_label
            is_deterministic_template = True

    sentences = split_sentences_finance_aware(body)

    # Check completeness; fall back cleanly if URL stripping emptied or broke prose
    def _is_usable(sents: list[str]) -> bool:
        if not sents:
            return False
        joined_len = sum(len(s) for s in sents)
        return joined_len >= 12 and any(any(ch.isalpha() for ch in s) for s in sents)

    if not _is_usable(sentences) and fallback_prose:
        fb_clean = strip_urls_and_footers(fallback_prose)
        sentences = split_sentences_finance_aware(fb_clean)

    if not _is_usable(sentences):
        tpl = templates.low_confidence_abstain
        sentences = split_sentences_finance_aware(strip_urls_and_footers(tpl.body))
        active_url = tpl.citation_url or manifest.schemes_directory_url
        active_label = tpl.citation_label

    # Trim cleanly to max 3 complete sentences
    capped_sentences = [_ensure_terminal_punctuation(s) for s in sentences[:3] if s.strip()]
    if not capped_sentences:
        capped_sentences = [_ensure_terminal_punctuation(templates.low_confidence_abstain.body)]

    verified_url, verified_label, last_updated = _resolve_verified_citation(
        active_url,
        active_label,
        manifest,
        fallback_url=manifest.schemes_directory_url,
        fallback_label=templates.low_confidence_abstain.citation_label,
    )

    prose_body = " ".join(capped_sentences)
    formatted_response = (
        f"{prose_body}\n"
        f"Source: {verified_url}\n"
        f"Last updated from sources: {last_updated}"
    )

    return ChatResponse(
        answer_sentences=capped_sentences,
        citation_url=verified_url,
        citation_label=verified_label,
        last_updated=last_updated,
        formatted_response=formatted_response,
        route=active_route,
    )
