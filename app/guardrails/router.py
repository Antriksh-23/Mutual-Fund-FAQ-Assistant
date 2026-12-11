"""Gate 2 — Deterministic Intent & Policy Router (`app/guardrails/router.py`).

Enforces strict safety precedence:
    PII > ADVISORY > PERFORMANCE > OUT_OF_SCOPE > FACTUAL_SCHEME / FACTUAL_REGULATORY_PROCESS

Uses high-precision deterministic regex/keyword rules first, with an optional
lightweight structured LLM classifier (`temperature=0.0`) only for genuinely
ambiguous phrasing (never bypassing deterministic safety blocks).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.rag.entities import EntityResolution, resolve_entities
from app.schemas import QueryRoute, SchemeConfigEntry, TopicTag

logger = logging.getLogger(__name__)


class IntentClassifierClient(Protocol):
    """Minimal protocol for optional Gate 2 LLM tie-breaker classification."""

    def generate(self, system_prompt: str, user_prompt: str, **kwargs: object) -> str: ...


# ---------------------------------------------------------------------------
# Gate 2 Deterministic Policy Patterns
# ---------------------------------------------------------------------------

# ADVISORY patterns (highest non-PII precedence)
_ADVISORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:should\s+i|shall\s+i|must\s+i|ought\s+i|can\s+i|do\s+you\s+think\s+i\s+should)\s+"
        r"(?:invest|buy|sell|redeem|switch|stay\s+invested|hold|exit|start\s+(?:a\s+)?sip|"
        r"put\s+(?:my\s+)?money|allocate|choose|pick|prefer|go\s+with)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhich\s+(?:mutual\s+fund|fund|scheme|one|sip|plan)\s+(?:is|would\s+be|looks?)\s+"
        r"(?:better|best|good|safer|right|suitable|ideal|worth|preferable|recommended)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recommend(?:ation|ations|ed)?|suggest(?:ion|ions|ed)?|advise|investment\s+advice|"
        r"financial\s+advice|portfolio\s+advice|suitability\s+opinion|"
        r"what\s+should\s+i\s+(?:do|buy|choose|pick|invest\s+in)|"
        r"where\s+should\s+i\s+(?:invest|put\s+money)|"
        r"how\s+much\s+should\s+i\s+(?:invest|put|allocate))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is\s+(?:it|this|that|hdfc\s+[a-z0-9\s-]{2,40})\s+"
        r"(?:good|bad|worth\s+investing|safe|suitable|ideal|right|profitable)\s+"
        r"(?:for|to\s+invest|investment|buying|me|my|long\s+term|short\s+term|\d+\s+years?))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:good\s+time\s+to\s+(?:invest|buy|enter|exit|redeem)|"
        r"best\s+(?:mutual\s+fund|fund|scheme|sip|plan)|"
        r"top\s+(?:mutual\s+fund|fund|scheme|pick)s?\s+(?:to\s+(?:buy|invest)|for|in)|"
        r"ideal\s+for\s+(?:me|my|beginners|retirement|wealth|long\s+term|short\s+term)|"
        r"suitable\s+for\s+(?:me|my|beginners|retirement)|"
        r"worth\s+investing|guaranteed\s+returns?|assured\s+returns?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:give\s+me\s+(?:a\s+)?(?:recommendation|advice|tip|fund\s+pick)|"
        r"help\s+me\s+(?:pick|choose|select)\s+(?:a|the)?\s*(?:fund|scheme))\b",
        re.IGNORECASE,
    ),
)

# PERFORMANCE patterns (factsheet-only rule; strictly excludes "Total Return Index" / "TRI")
_TRI_GUARD_RE = re.compile(r"\btotal\s+returns?\s+index\b", re.IGNORECASE)

_PERFORMANCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:cagr|xirr|irr|alpha|beta|sharpe\s+ratio|sortino|treynor|standard\s+deviation|"
        r"rolling\s+returns?|trailing\s+returns?|annuali[sz]ed\s+returns?|point[\s-]to[\s-]point\s+returns?|"
        r"lump\s*sum\s+returns?|sip\s+returns?|historical\s+returns?|past\s+performance|"
        r"fund\s+performance|scheme\s+performance|return\s+comparison|performance\s+comparison)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:\d+\s*[-\s]?(?:year|yr|month|mo|day)s?\s+returns?|\d+[yYmM]\s+returns?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:returns?\s+(?:of|for|given|generated|delivered|earned|made|over|in\s+the\s+last|since\s+inception)|"
        r"since\s+inception\s+returns?|how\s+much\s+returns?|what\s+(?:is|was|are)\s+the\s+returns?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:compare\s+(?:the\s+)?performance|outperform(?:ed|s|ing)?|underperform(?:ed|s|ing)?|"
        r"beat\s+the\s+benchmark|which\s+(?:hdfc\s+)?(?:fund|scheme)\s+(?:gave|has|delivered|generated)\s+"
        r"(?:higher|highest|more|better|best)\s+returns?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:calculate|compute|estimate|project|forecast|what\s+would\s+(?:be|have\s+been)|"
        r"how\s+much\s+(?:would|will|could)\s+.{0,40}?\s+(?:grow|become|be\s+worth|value))\b"
        r".{0,80}?\b(?:return|returns|sip|lump\s*sum|corpus|value|profit|wealth|cagr|xirr|gain)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:sip\s+(?:calculator|wealth|corpus|return)\s+(?:for|of|value)?|"
        r"value\s+of\s+(?:rs\.?|inr|₹)?\s*[\d,]+\s+(?:sip|invested))\b",
        re.IGNORECASE,
    ),
)

_CHAT_CHITCHAT_OUT_OF_SCOPE_RE = re.compile(
    r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|who\s+are\s+you|tell\s+me\s+a\s+joke|"
    r"what\s+is\s+the\s+weather|thanks|thank\s+you)[\s!?.]*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RouterDecision:
    """Gate 2 routing outcome alongside resolved Gate 3a entities."""

    route: QueryRoute
    entities: EntityResolution
    reason: str
    used_llm_tiebreaker: bool = False


def _matches_any(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
    return any(pat.search(text) for pat in patterns)


def _is_performance_query(query: str) -> bool:
    sanitized = _TRI_GUARD_RE.sub("benchmark_tri", query)
    return _matches_any(_PERFORMANCE_PATTERNS, sanitized)


def _try_llm_tiebreaker(
    query: str,
    llm_client: IntentClassifierClient,
) -> QueryRoute | None:
    """Optional temperature=0.0 tie-breaker for subtle phrasing not matched deterministically."""
    system_prompt = (
        "Classify the user's mutual fund query into exactly one JSON object "
        'with key "route" in {"ADVISORY", "PERFORMANCE", "OUT_OF_SCOPE", "FACTUAL_REGULATORY_PROCESS"}. '
        "Rules: ADVISORY if asking for recommendation/suitability/which fund is better; "
        "PERFORMANCE if asking for historical returns, CAGR, XIRR, or return calculations; "
        "OUT_OF_SCOPE if unrelated to mutual funds or about other AMCs/schemes; "
        "otherwise FACTUAL_REGULATORY_PROCESS."
    )
    try:
        raw = llm_client.generate(system_prompt, query, temperature=0.0, max_tokens=60)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        payload = json.loads(match.group(0) if match else raw)
        route_str = str(payload.get("route", "")).strip().upper()
        if route_str in {
            QueryRoute.ADVISORY.value,
            QueryRoute.PERFORMANCE.value,
            QueryRoute.OUT_OF_SCOPE.value,
            QueryRoute.FACTUAL_REGULATORY_PROCESS.value,
        }:
            return QueryRoute(route_str)
    except Exception as exc:
        logger.debug("Gate 2 optional LLM tie-breaker skipped: %s", type(exc).__name__)
    return None


def route_query(
    query: str,
    schemes: Sequence[SchemeConfigEntry],
    *,
    llm_client: IntentClassifierClient | None = None,
    enable_llm_fallback: bool = False,
) -> RouterDecision:
    """Classify a PII-clean query enforcing strict Gate 2 policy precedence."""
    entities = resolve_entities(query, schemes)

    # 1. ADVISORY (highest precedence after Gate 1 PII)
    if _matches_any(_ADVISORY_PATTERNS, query):
        return RouterDecision(
            route=QueryRoute.ADVISORY,
            entities=entities,
            reason="advisory_pattern_matched",
        )

    # 2. PERFORMANCE (factsheet-only rule)
    if _is_performance_query(query):
        return RouterDecision(
            route=QueryRoute.PERFORMANCE,
            entities=entities,
            reason="performance_pattern_matched",
        )

    # 3. OUT_OF_SCOPE (unsupported AMC/scheme or non-MF topic)
    if entities.unsupported_scheme_mentioned or _CHAT_CHITCHAT_OUT_OF_SCOPE_RE.match(query.strip()):
        return RouterDecision(
            route=QueryRoute.OUT_OF_SCOPE,
            entities=entities,
            reason=entities.unsupported_reason or "non_mf_chitchat",
        )

    # 4. Non-ELSS trap (e.g., "What is the ELSS lock-in for HDFC Mid-Cap?")
    if entities.is_elss_scheme_trap:
        return RouterDecision(
            route=QueryRoute.FACTUAL_REGULATORY_PROCESS,
            entities=entities,
            reason="elss_non_elss_scheme_trap",
        )

    # 5. FACTUAL_SCHEME (scheme matched or missing-scheme ambiguity on scheme attribute)
    if entities.matched_scheme_ids or entities.is_scheme_ambiguous:
        return RouterDecision(
            route=QueryRoute.FACTUAL_SCHEME,
            entities=entities,
            reason="scheme_ambiguity" if entities.is_scheme_ambiguous else "scheme_matched",
        )

    # 6. FACTUAL_REGULATORY_PROCESS (explicit regulatory/service/conceptual topic)
    if entities.target_topics or entities.target_attributes:
        return RouterDecision(
            route=QueryRoute.FACTUAL_REGULATORY_PROCESS,
            entities=entities,
            reason="regulatory_or_service_topic_matched",
        )

    # 7. Ambiguous phrasing: optional lightweight LLM classifier, else pass to Gate 3 abstention
    if enable_llm_fallback and llm_client is not None:
        tie_route = _try_llm_tiebreaker(query, llm_client)
        if tie_route is not None:
            return RouterDecision(
                route=tie_route,
                entities=entities,
                reason="llm_tiebreaker",
                used_llm_tiebreaker=True,
            )

    return RouterDecision(
        route=QueryRoute.FACTUAL_REGULATORY_PROCESS,
        entities=entities,
        reason="unclassified_pass_to_grounded_abstention",
    )
