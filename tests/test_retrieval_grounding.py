"""Phase 5 — Cross-Scheme Isolation, Plan Isolation, Ambiguity & Quarantine Tests (`tests/test_retrieval_grounding.py`)."""

from __future__ import annotations

import pytest

from app.guardrails.router import route_query
from app.rag.llm_client import MockLLMClient
from app.rag.pipeline import MutualFundFAQPipeline
from app.schemas import QueryRoute, SchemeAttributeKey, is_allowlisted_domain
from app.settings import PROJECT_ROOT, Settings


@pytest.fixture(scope="module")
def live_pipeline() -> MutualFundFAQPipeline:
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    pipe = MutualFundFAQPipeline.from_snapshot(
        snapshot_dir=current_dir,
        settings=Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="mock"),
        llm_client=MockLLMClient(),
    )
    try:
        yield pipe
    finally:
        pipe.close()


def test_cross_scheme_isolation_across_all_5_schemes(live_pipeline: MutualFundFAQPipeline) -> None:
    """Verify each of the 5 schemes returns its own verified Tier A metrics with 0 metric swaps."""
    facts = live_pipeline.retriever.facts_store.schemes
    assert len(facts) == 5

    prompt_templates = [
        (SchemeAttributeKey.EXPENSE_RATIO_DIRECT, "What is the expense ratio of {name}?"),
        (SchemeAttributeKey.EXIT_LOAD, "What is the exit load of {name}?"),
        (SchemeAttributeKey.MIN_SIP_AMOUNT, "What is the minimum SIP amount of {name}?"),
        (SchemeAttributeKey.RISKOMETER, "What is the riskometer of {name}?"),
        (SchemeAttributeKey.BENCHMARK_INDEX, "What is the benchmark index of {name}?"),
    ]

    for scheme_id, record in facts.items():
        for attr_key, tmpl in prompt_templates:
            query = tmpl.format(name=record.canonical_name)
            trace = live_pipeline.run_with_trace(query)
            resp = trace.response

            assert resp.route == QueryRoute.FACTUAL_SCHEME
            assert 1 <= len(resp.answer_sentences) <= 3
            assert is_allowlisted_domain(resp.citation_url, require_scheme=True)
            assert trace.retrieval_result is not None
            assert [s.scheme_id for s in trace.retrieval_result.matched_schemes] == [scheme_id]

            expected_attr = record.attributes.get(attr_key)
            # Core token from Tier A attribute value must appear verbatim in answer prose
            core_token = expected_attr.value.split(";")[0].split("(")[0].strip()
            assert core_token.lower() in " ".join(resp.answer_sentences).lower()


def test_direct_vs_regular_plan_isolation(live_pipeline: MutualFundFAQPipeline) -> None:
    """Default TER lookup must surface Direct Plan TER only, never leaking Regular Plan TER."""
    mid = live_pipeline.retriever.facts_store.schemes["hdfc_mid_cap_direct_growth"]
    direct_ter = mid.attributes.expense_ratio_direct.value
    # Confirm Regular TER in note does not leak on standard query
    resp_default = live_pipeline.process_query("What is the expense ratio of HDFC Mid Cap Fund?")
    prose_default = " ".join(resp_default.answer_sentences)
    assert direct_ter in prose_default
    assert "Regular Plan TER" not in prose_default

    # Explicit Regular vs Direct query surfaces both clearly
    resp_diff = live_pipeline.process_query(
        "What is the difference between Regular and Direct expense ratio of HDFC Mid Cap Fund?"
    )
    prose_diff = " ".join(resp_diff.answer_sentences)
    assert direct_ter in prose_diff
    assert "Regular Plan TER" in prose_diff


def test_two_scheme_comparison_ambiguity_and_performance_quarantine(
    live_pipeline: MutualFundFAQPipeline,
) -> None:
    # 2-scheme factual comparison emits exactly 1 consolidated HDFC Monthly Factsheet link
    cmp_resp = live_pipeline.process_query("Compare minimum SIP of HDFC Large Cap and Small Cap")
    assert cmp_resp.route == QueryRoute.FACTUAL_SCHEME
    assert cmp_resp.citation_url == live_pipeline.retriever.manifest.consolidated_factsheet_url

    # Missing-scheme ambiguity asks clarification listing all 5 schemes without guessing
    amb_resp = live_pipeline.process_query("What is the expense ratio?")
    assert amb_resp.route == QueryRoute.FACTUAL_SCHEME
    amb_text = " ".join(amb_resp.answer_sentences)
    for hint in ("Mid Cap", "Small Cap", "Large Cap", "Multi Cap", "Silver ETF"):
        assert hint in amb_text

    # Performance quarantine: zero chunks flagged contains_performance_numbers=True in Tier B
    assert all(chunk.is_indexable for chunk in live_pipeline.retriever.chunks)
    assert all(
        "value of rs. 10,000 invested" not in chunk.content_raw.lower()
        for chunk in live_pipeline.retriever.chunks
    )

    # Low-confidence abstention on unrelated query
    dec = route_query("Who is the CEO of Apple?", list(live_pipeline.configs.schemes.schemes))
    ret = live_pipeline.retriever.retrieve("Who is the CEO of Apple?", dec)
    assert ret.abstained is True
