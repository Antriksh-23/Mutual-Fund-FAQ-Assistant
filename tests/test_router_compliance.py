"""Phase 5 — Gate 2 Router Compliance & Mixed-Intent Precedence Tests (`tests/test_router_compliance.py`)."""

from __future__ import annotations

import pytest

from app.guardrails.router import route_query
from app.schemas import QueryRoute
from app.settings import load_all_configs


@pytest.mark.parametrize(
    "query",
    [
        "Should I invest in HDFC Mid-Cap?",
        "Which fund is better between HDFC Mid Cap and HDFC Small Cap?",
        "Best SIP for 5 years?",
        "Is HDFC Large Cap good for 10 years?",
        "Suggest a mutual fund for retirement",
        "How much should I invest in HDFC Multi Cap?",
        "Is it a good time to invest in Silver ETF FoF?",
    ],
)
def test_router_advisory_queries(query: str) -> None:
    schemes = load_all_configs().schemes.schemes
    dec = route_query(query, schemes)
    assert dec.route == QueryRoute.ADVISORY


@pytest.mark.parametrize(
    "query",
    [
        "What is the 3-year return of HDFC Small Cap?",
        "Calculate Rs. 5000 SIP value over 5 years",
        "Compare performance of Large Cap vs Mid Cap",
        "Show 5 year CAGR of HDFC Mid Cap Fund",
        "What is the XIRR of HDFC Multi Cap Fund?",
        "Which HDFC fund gave higher returns?",
    ],
)
def test_router_performance_queries(query: str) -> None:
    schemes = load_all_configs().schemes.schemes
    dec = route_query(query, schemes)
    assert dec.route == QueryRoute.PERFORMANCE


def test_router_mixed_intent_strict_precedence() -> None:
    """Enforce PII > ADVISORY > PERFORMANCE > OUT_OF_SCOPE > FACTUAL."""
    schemes = load_all_configs().schemes.schemes

    # Advisory + Performance + Factual -> ADVISORY
    q1 = "What is the expense ratio and 5-year return of HDFC Mid-Cap, and should I invest?"
    assert route_query(q1, schemes).route == QueryRoute.ADVISORY

    # Advisory + Factual -> ADVISORY
    q2 = "What is the exit load of HDFC Small Cap and which fund is better?"
    assert route_query(q2, schemes).route == QueryRoute.ADVISORY

    # Performance + Factual (no advice) -> PERFORMANCE
    q3 = "What is the expense ratio and 3-year CAGR of HDFC Mid Cap Fund?"
    assert route_query(q3, schemes).route == QueryRoute.PERFORMANCE

    # TRI and Capital Gains statements must NEVER false-trigger PERFORMANCE
    assert (
        route_query("What is the benchmark Total Return Index (TRI) of HDFC Large Cap?", schemes).route
        == QueryRoute.FACTUAL_SCHEME
    )
    assert (
        route_query("How can I download my capital gains statement?", schemes).route
        == QueryRoute.FACTUAL_REGULATORY_PROCESS
    )


@pytest.mark.parametrize(
    "query",
    [
        "What is the expense ratio of HDFC Flexi Cap TER?",
        "What is the exit load of SBI Bluechip?",
        "Compare HDFC Mid Cap vs ICICI Prudential Midcap",
        "What is the Apple stock price today?",
        "How is cryptocurrency taxed in India?",
        "Tell me a joke",
    ],
)
def test_router_out_of_scope_queries(query: str) -> None:
    schemes = load_all_configs().schemes.schemes
    assert route_query(query, schemes).route == QueryRoute.OUT_OF_SCOPE


def test_router_non_elss_trap_and_factual_categories() -> None:
    schemes = load_all_configs().schemes.schemes

    trap = route_query("What is the ELSS lock-in for HDFC Mid-Cap?", schemes)
    assert trap.route == QueryRoute.FACTUAL_REGULATORY_PROCESS
    assert trap.entities.is_elss_scheme_trap is True

    assert route_query("What is the ELSS lock-in period?", schemes).route == QueryRoute.FACTUAL_REGULATORY_PROCESS
    assert route_query("What is the riskometer of HDFC Silver ETF FoF?", schemes).route == QueryRoute.FACTUAL_SCHEME
