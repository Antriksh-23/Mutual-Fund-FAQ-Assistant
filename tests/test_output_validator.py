"""Phase 5 — Gate 5 Output Validator & Formatting Compliance Tests (`tests/test_output_validator.py`)."""

from __future__ import annotations

from app.guardrails.validator import (
    split_sentences_finance_aware,
    strip_urls_and_footers,
    validate_and_format_response,
)
from app.schemas import CorpusManifest, QueryRoute, is_allowlisted_domain
from app.settings import load_all_configs


def _sample_manifest() -> CorpusManifest:
    configs = load_all_configs()
    return CorpusManifest(
        snapshot_id="phase5_test",
        snapshot_date="2026-11-25",
        documents=[],
        consolidated_factsheet_url=configs.sources.consolidated_factsheet_url,
        schemes_directory_url=configs.sources.hdfc_schemes_directory_url,
        educational_urls=configs.sources.educational_urls,
    )


def test_validator_sentence_splitting_preserves_financial_notation() -> None:
    prose = (
        "The Direct Plan TER is 0.70% (e.g., Rs. 100 minimum SIP applies w.e.f. Nov. 25, 2026). "
        "No. 1 exit load slab is 1.00% for Ltd. units (i.e., Rs. 5,000 lumpsum). "
        "The benchmark is Nifty Midcap 150 (TRI). "
        "Fourth extra sentence must be trimmed."
    )
    parts = split_sentences_finance_aware(prose)
    assert len(parts) == 4
    assert "0.70%" in parts[0]
    assert "Rs. 100" in parts[0]
    assert "Rs. 5,000" in parts[1]


def test_validator_strips_leaked_urls_and_enforces_three_sentences() -> None:
    configs = load_all_configs()
    manifest = _sample_manifest()

    rogue_draft = (
        "Check [Groww](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth) for 0.70% TER. "
        "See https://www.moneycontrol.com/mf for Rs. 100 SIP. "
        "Benchmark is NIFTY Midcap 150 TRI. "
        "Extra fourth sentence that exceeds the three sentence cap.\n"
        "Source: https://evil.example.com\n"
        "Last updated from sources: 1990-01-01"
    )
    resp = validate_and_format_response(
        draft_text=rogue_draft,
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url=manifest.consolidated_factsheet_url,
        citation_label="HDFC Mutual Fund Monthly Factsheet",
        manifest=manifest,
        templates=configs.templates,
    )

    assert 1 <= len(resp.answer_sentences) <= 3
    body = " ".join(resp.answer_sentences).lower()
    assert "groww.in" not in body
    assert "moneycontrol.com" not in body
    assert "evil.example.com" not in resp.formatted_response
    assert resp.citation_url == manifest.consolidated_factsheet_url
    assert is_allowlisted_domain(resp.citation_url, require_scheme=True)
    assert resp.citation_url in manifest.verified_urls()
    assert resp.formatted_response.endswith(
        f"Source: {manifest.consolidated_factsheet_url}\nLast updated from sources: {resp.last_updated}"
    )


def test_validator_prohibited_advice_and_return_scan_overrides_draft() -> None:
    configs = load_all_configs()
    manifest = _sample_manifest()

    adv_override = validate_and_format_response(
        draft_text="You should invest in HDFC Mid Cap Fund as it is the best fund for you.",
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url=manifest.consolidated_factsheet_url,
        citation_label="Factsheet",
        manifest=manifest,
        templates=configs.templates,
    )
    assert adv_override.route == QueryRoute.ADVISORY
    assert adv_override.citation_url == configs.templates.advisory_refusal.citation_url
    assert 1 <= len(adv_override.answer_sentences) <= 3

    perf_override = validate_and_format_response(
        draft_text="The trailing return shows a 5-year CAGR of 21.4% and corpus value would be Rs. 4,50,000.",
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url=manifest.consolidated_factsheet_url,
        citation_label="Factsheet",
        manifest=manifest,
        templates=configs.templates,
    )
    assert perf_override.route == QueryRoute.PERFORMANCE
    assert perf_override.citation_url == manifest.consolidated_factsheet_url
    assert 1 <= len(perf_override.answer_sentences) <= 3


def test_validator_rejects_unverified_citation_url_and_strips_markdown() -> None:
    configs = load_all_configs()
    manifest = _sample_manifest()

    resp = validate_and_format_response(
        draft_text="The Direct Plan TER is 0.70%.",
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        citation_label="Third Party",
        manifest=manifest,
        templates=configs.templates,
    )
    assert is_allowlisted_domain(resp.citation_url, require_scheme=True)
    assert resp.citation_url in manifest.verified_urls()
    assert strip_urls_and_footers("**Direct Plan** TER is 0.70%.. https://groww.in") == "Direct Plan TER is 0.70%."
