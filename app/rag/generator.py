"""Gate 4b — Grounded Synthesis Orchestrator (`app/rag/generator.py`).

Builds the strict grounding prompt from Gate 3 `RetrievalResult`, invokes the
configured `LLMClient` at `temperature=0.0`, `top_p=1.0`, `max_tokens=180`,
enforces Direct-Growth plan isolation unless plan differences are requested,
and supports deterministic zero-LLM Tier A phrasing & graceful fallback.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.guardrails.validator import split_sentences_finance_aware
from app.rag.llm_client import LLMClient, LLMClientError
from app.rag.retriever import RetrievalResult
from app.schemas import QueryRoute, SchemeAttribute, SchemeAttributeKey, SchemeRecord
from app.settings import Settings, get_settings

logger = logging.getLogger(__name__)

GROUNDED_SYSTEM_PROMPT = (
    "You are a facts-only mutual fund FAQ assistant for selected HDFC Mutual Fund schemes "
    "and AMFI/SEBI regulations.\n"
    "RULES:\n"
    "1. Answer ONLY from TIER A FACTS and TIER B EXCERPTS below.\n"
    "2. Never invent numbers, dates, percentages, scheme names, or URLs.\n"
    "3. Write 1 to 3 concise plain-text factual sentences (no bullets, links, URLs, or footer).\n"
    "4. Never give investment advice, recommendations, return calculations, or performance comparisons.\n"
    "5. Default to Direct Plan - Growth unless PLAN_MODE is regular_vs_direct.\n"
    "6. If ELSS_TRAP_NOTE is present, state the 3-year ELSS lock-in rule AND clarify the named scheme is not an ELSS fund."
)

_URL_STRIP_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "fund", "funds", "get", "hdfc", "how", "i", "in", "is",
        "it", "me", "mutual", "my", "of", "on", "or", "please", "tell", "the",
        "this", "to", "what", "when", "where", "which", "who", "why", "will",
        "with", "you", "your",
    }
)


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    """Draft prose produced by Gate 4 before Gate 5 validation & formatting."""

    draft_text: str
    used_llm: bool
    citation_url: str
    citation_label: str
    last_updated: str
    route: QueryRoute


def _sanitize_note_for_plan(
    attr_key: SchemeAttributeKey,
    attr: SchemeAttribute,
    plan_preference: str,
) -> str | None:
    """Hide Regular Plan TER figures unless the user explicitly asked about plan differences."""
    if not attr.note:
        return None
    if attr_key == SchemeAttributeKey.EXPENSE_RATIO_DIRECT and plan_preference != "regular_vs_direct":
        cleaned = re.sub(
            r"Direct Plan TER;\s*Regular Plan TER is\s*[0-9]+(?:\.[0-9]+)?%\.?\s*",
            "",
            attr.note,
            flags=re.IGNORECASE,
        ).strip()
        return cleaned or None
    return attr.note


def _format_single_fact_sentence(
    scheme: SchemeRecord,
    attr_key: SchemeAttributeKey,
    attr: SchemeAttribute,
    plan_preference: str,
) -> str:
    name = scheme.canonical_name
    if attr_key == SchemeAttributeKey.EXPENSE_RATIO_DIRECT:
        if plan_preference == "regular_vs_direct" and attr.note:
            return (
                f"The Total Expense Ratio (TER) of {name} is {attr.value} "
                f"({attr.note.rstrip('.')}) as of {attr.source_as_of_date}."
            )
        extra = _sanitize_note_for_plan(attr_key, attr, plan_preference)
        suffix = f" ({extra.rstrip('.')})" if extra else ""
        return (
            f"The Direct Plan - Growth Total Expense Ratio (TER) of {name} is "
            f"{attr.value}{suffix} as of {attr.source_as_of_date}."
        )

    if attr_key == SchemeAttributeKey.EXIT_LOAD:
        return f"The exit load for {name} is {attr.value.rstrip('.')}."

    if attr_key == SchemeAttributeKey.MIN_SIP_AMOUNT:
        return f"The minimum SIP amount for {name} is {attr.value.rstrip('.')}."

    if attr_key == SchemeAttributeKey.RISKOMETER:
        return (
            f"The Riskometer classification for {name} is {attr.value} "
            f"under SEBI's 6-level Riskometer scale."
        )

    if attr_key == SchemeAttributeKey.BENCHMARK_INDEX:
        return f"The benchmark index for {name} is {attr.value}."

    return f"For {name}, {attr_key.value} is {attr.value}."


def format_tier_a_deterministic_answer(retrieval: RetrievalResult) -> str:
    """Synthesize a compliant 1–3 sentence factual response directly from Tier A facts."""
    if retrieval.is_live_nav_query:
        names = ", ".join(s.canonical_name for s in retrieval.matched_schemes) or "the selected scheme"
        return (
            f"This assistant uses an offline verified corpus snapshot (last updated "
            f"{retrieval.canonical_as_of_date}) and does not fetch real-time or today's live NAV. "
            f"Please check the official HDFC Mutual Fund disclosure linked below for the latest NAV of {names}."
        )

    sentences: list[str] = []
    for scheme, attr_key, attr in retrieval.tier_a_facts[:3]:
        sentences.append(
            _format_single_fact_sentence(scheme, attr_key, attr, retrieval.plan_preference)
        )
    return " ".join(sentences).strip()


def _extract_focus_terms(query: str) -> set[str]:
    """Extract query terms plus key regulatory/statement synonyms for tight excerpt selection."""
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", query.lower())
        if len(tok) >= 3 and tok not in _QUERY_STOPWORDS
    }
    low = query.lower()
    if any(k in low for k in ("capital gains", "tax", "statement", "cas", "download")):
        tokens.update({"cas", "e-cas", "consolidated", "statement", "cams", "kfintech", "mfcentral", "capital"})
    if any(k in low for k in ("elss", "lock", "80c")):
        tokens.update({"elss", "lock", "three", "years", "80c", "allotment"})
    if "risk" in low:
        tokens.update({"riskometer", "six", "levels", "very", "high", "risk"})
    if any(k in low for k in ("direct", "regular", "expense", "ter")):
        tokens.update({"direct", "regular", "expense", "ratio", "ter", "distributor", "commission"})
    return tokens


def _compact_chunk_excerpt(raw_text: str, query: str, char_limit: int) -> str:
    """Select the highest-relevance sentences inside `char_limit` to minimize LLM prompt tokens."""
    stripped = _URL_STRIP_RE.sub("", raw_text)
    clean = re.sub(r"\s+", " ", stripped).strip()
    if len(clean) <= char_limit:
        return clean

    sentences = split_sentences_finance_aware(clean)
    if not sentences:
        return clean[:char_limit].rsplit(" ", 1)[0].strip()

    focus_terms = _extract_focus_terms(query)
    scored = sorted(
        enumerate(sentences),
        key=lambda item: (
            sum(1 for term in focus_terms if term in item[1].lower()),
            1 if len(item[1]) <= char_limit else 0,
            -item[0],
        ),
        reverse=True,
    )

    chosen_indices: list[int] = []
    used_chars = 0
    for idx, sent in scored:
        sep = 1 if chosen_indices else 0
        if used_chars + sep + len(sent) <= char_limit:
            chosen_indices.append(idx)
            used_chars += sep + len(sent)

    if chosen_indices:
        chosen_indices.sort()
        return " ".join(sentences[i] for i in chosen_indices)

    top_sent = scored[0][1]
    if len(top_sent) <= char_limit:
        return top_sent
    return top_sent[:char_limit].rsplit(" ", 1)[0].strip()


def build_grounding_user_prompt(
    query: str,
    retrieval: RetrievalResult,
    *,
    settings: Settings | None = None,
) -> str:
    """Assemble token-compact grounding context without exposing raw URLs to the LLM."""
    resolved = settings or get_settings()
    lines: list[str] = [
        f"QUESTION: {query.strip()}",
        f"PLAN_MODE: {retrieval.plan_preference}",
    ]
    if retrieval.is_elss_scheme_trap and retrieval.elss_trap_scheme_name:
        lines.append(
            f"ELSS_TRAP_NOTE: {retrieval.elss_trap_scheme_name} is NOT an ELSS scheme (is_elss=false). "
            "State the statutory 3-year ELSS lock-in rule and explicitly clarify that this scheme is not an ELSS fund."
        )

    if retrieval.tier_a_facts:
        lines.append("TIER_A_VERIFIED_FACTS:")
        for scheme, attr_key, attr in retrieval.tier_a_facts:
            fact_str = _format_single_fact_sentence(
                scheme,
                attr_key,
                attr,
                retrieval.plan_preference,
            )
            lines.append(f"- FACT: {fact_str}")
    elif retrieval.supporting_chunks:
        max_chunks = 1 if retrieval.is_elss_scheme_trap else resolved.llm_tier_b_max_chunks
        total_budget = 280 if retrieval.is_elss_scheme_trap else resolved.llm_tier_b_total_char_budget
        per_chunk_cap = resolved.llm_tier_b_chunk_char_limit
        remaining = total_budget

        lines.append("TIER_B_OFFICIAL_EXCERPTS:")
        for item in retrieval.supporting_chunks[:max_chunks]:
            if remaining < 80:
                break
            budget = min(per_chunk_cap, remaining)
            compact = _compact_chunk_excerpt(item.chunk.content_raw, query, budget)
            if not compact:
                continue
            remaining -= len(compact)
            lines.append(
                f"- CHUNK: [{item.chunk.metadata.section_path} | Source Date: {item.chunk.metadata.source_as_of_date}] {compact}"
            )

    lines.append(
        "INSTRUCTION: Answer QUESTION in 1-3 short plain-text factual sentences using ONLY the facts/excerpts above. No URLs or footers."
    )
    return "\n".join(lines)


def _deterministic_tier_b_fallback(retrieval: RetrievalResult) -> str:
    """Clean fallback summary when LLM is unavailable for Tier B regulatory/process queries."""
    parts: list[str] = []
    if retrieval.is_elss_scheme_trap and retrieval.elss_trap_scheme_name:
        parts.append(
            f"Under SEBI mutual fund rules, Equity Linked Savings Schemes (ELSS) carry a statutory 3-year lock-in period from the date of unit allotment. "
            f"However, {retrieval.elss_trap_scheme_name} is not an ELSS scheme."
        )
        return " ".join(parts)

    if retrieval.supporting_chunks:
        top_text = _URL_STRIP_RE.sub("", retrieval.supporting_chunks[0].chunk.content_raw)
        clean = re.sub(r"\s+", " ", top_text).strip()
        # Extract up to 2 complete sentences cleanly
        candidate_sents = re.split(r"(?<=[.!?])\s+", clean)
        picked = [s.strip() for s in candidate_sents if len(s.strip()) > 15][:2]
        if picked:
            return " ".join(picked)
    return "Verified information is available in the official mutual fund source linked below."


def generate_grounded_draft(
    query: str,
    retrieval: RetrievalResult,
    *,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    prefer_deterministic_tier_a: bool = False,
) -> GenerationOutput:
    """Gate 4 entrypoint: synthesize 1–3 factual sentences from verified Gate 3 evidence."""
    resolved_settings = settings or get_settings()

    # Live-NAV query: always use deterministic honest snapshot disclosure
    if retrieval.is_live_nav_query:
        return GenerationOutput(
            draft_text=format_tier_a_deterministic_answer(retrieval),
            used_llm=False,
            citation_url=retrieval.canonical_citation_url,
            citation_label=retrieval.canonical_citation_label,
            last_updated=retrieval.canonical_as_of_date,
            route=retrieval.route,
        )

    # Zero-LLM fast path for authoritative Tier A lookups (1 to 3 verified facts)
    is_straightforward_tier_a = 1 <= len(retrieval.tier_a_facts) <= 3
    if prefer_deterministic_tier_a and is_straightforward_tier_a:
        return GenerationOutput(
            draft_text=format_tier_a_deterministic_answer(retrieval),
            used_llm=False,
            citation_url=retrieval.canonical_citation_url,
            citation_label=retrieval.canonical_citation_label,
            last_updated=retrieval.canonical_as_of_date,
            route=retrieval.route,
        )

    if llm_client is not None:
        user_prompt = build_grounding_user_prompt(query, retrieval, settings=resolved_settings)
        try:
            draft = llm_client.generate(
                GROUNDED_SYSTEM_PROMPT,
                user_prompt,
                temperature=resolved_settings.llm_temperature,
                top_p=resolved_settings.llm_top_p,
                max_tokens=resolved_settings.llm_max_tokens,
            )
            return GenerationOutput(
                draft_text=draft,
                used_llm=True,
                citation_url=retrieval.canonical_citation_url,
                citation_label=retrieval.canonical_citation_label,
                last_updated=retrieval.canonical_as_of_date,
                route=retrieval.route,
            )
        except LLMClientError as exc:
            logger.warning("Gate 4 LLM call failed (%s); falling back to deterministic synthesis.", exc)

    # Deterministic fallback if LLM client is absent or unavailable
    if retrieval.tier_a_facts:
        draft = format_tier_a_deterministic_answer(retrieval)
    else:
        draft = _deterministic_tier_b_fallback(retrieval)

    return GenerationOutput(
        draft_text=draft,
        used_llm=False,
        citation_url=retrieval.canonical_citation_url,
        citation_label=retrieval.canonical_citation_label,
        last_updated=retrieval.canonical_as_of_date,
        route=retrieval.route,
    )
