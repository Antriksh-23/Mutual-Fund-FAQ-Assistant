"""Five-gate compliance guardrails package (`app.guardrails`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.guardrails.pii_firewall import (
        PIIBlockedResult,
        detect_pii_category,
        inspect_query_for_pii,
        is_valid_verhoeff,
    )
    from app.guardrails.router import RouterDecision, route_query
    from app.guardrails.validator import (
        split_sentences_finance_aware,
        strip_urls_and_footers,
        validate_and_format_response,
    )

__all__ = [
    "PIIBlockedResult",
    "RouterDecision",
    "detect_pii_category",
    "inspect_query_for_pii",
    "is_valid_verhoeff",
    "route_query",
    "split_sentences_finance_aware",
    "strip_urls_and_footers",
    "validate_and_format_response",
]


def __getattr__(name: str) -> Any:
    if name in {"PIIBlockedResult", "detect_pii_category", "inspect_query_for_pii", "is_valid_verhoeff"}:
        from app.guardrails import pii_firewall

        return getattr(pii_firewall, name)
    if name in {"RouterDecision", "route_query"}:
        from app.guardrails import router

        return getattr(router, name)
    if name in {"split_sentences_finance_aware", "strip_urls_and_footers", "validate_and_format_response"}:
        from app.guardrails import validator

        return getattr(validator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
