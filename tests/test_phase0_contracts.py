"""Phase 0 contract tests for settings, domain governance, and Pydantic v2 schemas."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from app.schemas import (
    DISCLAIMER_TEXT,
    ChatRequest,
    ChatResponse,
    ChunkMetadata,
    ConfigResponse,
    CorpusManifest,
    CorpusPillar,
    DocumentChunk,
    DocumentManifestEntry,
    HealthResponse,
    PlanScope,
    QueryRoute,
    SchemeAttribute,
    SchemeAttributes,
    SchemeFactsStore,
    SchemeOfficialUrls,
    SchemeRecord,
    SchemesConfig,
    SourceType,
    SupportedSchemeSummary,
    TemplateEntry,
    TemplatesConfig,
    TopicTag,
    compute_chunk_id,
    is_allowlisted_domain,
    is_groww_domain,
)
from app.settings import (
    Settings,
    load_schemes_config,
    load_sources_config,
    load_templates_config,
)


def _sample_attr(value: str = "0.75%", *, source_url: str = "https://www.hdfcfund.com/factsheet.pdf") -> SchemeAttribute:
    return SchemeAttribute(
        value=value,
        note="Direct Plan TER; Regular Plan TER is separate",
        source_url=source_url,
        source_doc_title="HDFC Mutual Fund Monthly Factsheet",
        source_as_of_date="2026-11-30",
    )


def _sample_scheme_record() -> SchemeRecord:
    return SchemeRecord(
        scheme_id="hdfc_mid_cap_direct_growth",
        canonical_name="HDFC Mid-Cap Opportunities Fund - Direct Plan - Growth",
        aliases=["hdfc mid cap", "hdfc mid-cap fund direct growth"],
        groww_reference_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        category="Mid Cap Fund",
        is_elss=False,
        official_urls=SchemeOfficialUrls(
            scheme_page="https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-opportunities-fund/direct",
            factsheet_pdf="https://files.hdfcfund.com/s3fs-public/factsheet.pdf",
            sid_pdf="https://files.hdfcfund.com/s3fs-public/sid.pdf",
            kim_pdf="https://files.hdfcfund.com/s3fs-public/kim.pdf",
        ),
        attributes=SchemeAttributes(
            expense_ratio_direct=_sample_attr("0.75%"),
            exit_load=_sample_attr("1% if redeemed within 1 year; Nil thereafter"),
            min_sip_amount=_sample_attr("Rs. 100 per month"),
            riskometer=_sample_attr("Very High"),
            benchmark_index=_sample_attr("NIFTY Midcap 150 TRI"),
        ),
    )


def _sample_chunk_metadata(**overrides: object) -> ChunkMetadata:
    base: dict[str, object] = {
        "corpus_pillar": CorpusPillar.SCHEME_DOC,
        "scheme_id": "hdfc_mid_cap_direct_growth",
        "plan_scope": PlanScope.DIRECT_GROWTH,
        "topic_tags": [TopicTag.EXPENSE_RATIO],
        "source_domain": "hdfcfund.com",
        "source_url": "https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-opportunities-fund/direct",
        "source_type": SourceType.SCHEME_PAGE,
        "source_as_of_date": "2026-11-30",
        "section_path": "Expense Ratio & Fees",
        "chunk_index": 0,
        "contains_performance_numbers": False,
    }
    base.update(overrides)
    return ChunkMetadata(**base)


def test_settings_defaults_and_secret_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-123")

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.embedding_provider == "local"
    assert settings.llm_temperature == 0.0
    assert settings.llm_top_p == 1.0
    assert settings.llm_max_tokens == 180
    assert settings.snapshot_dir == Path("data/snapshot/current")
    assert settings.gemini_api_key is None
    assert settings.openai_api_key is not None
    assert "sk-test-secret-123" not in repr(settings)


def test_yaml_config_loaders(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_schemes_config(tmp_path)

    schemes_payload = {
        "amc": "HDFC Mutual Fund",
        "schemes": [
            {
                "scheme_id": "hdfc_mid_cap_direct_growth",
                "canonical_name": "HDFC Mid-Cap Opportunities Fund - Direct Plan - Growth",
                "aliases": ["hdfc mid cap"],
                "groww_reference_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
                "category": "Mid Cap Fund",
                "is_elss": False,
                "official_urls": {
                    "scheme_page": "https://www.hdfcfund.com/scheme",
                    "factsheet_pdf": "https://www.hdfcfund.com/factsheet.pdf",
                    "sid_pdf": "https://www.hdfcfund.com/sid.pdf",
                    "kim_pdf": "https://www.hdfcfund.com/kim.pdf",
                },
            }
        ],
    }
    sources_payload = {
        "consolidated_factsheet_url": "https://www.hdfcfund.com/factsheet.pdf",
        "hdfc_schemes_directory_url": "https://www.hdfcfund.com/explore/mutual-funds",
        "educational_urls": {
            "advisory": "https://www.amfiindia.com/investor-corner",
            "pii_privacy": "https://www.sebi.gov.in/investor-charter",
        },
        "regulatory_sources": [],
        "service_guide_sources": [],
    }
    templates_payload = {
        "disclaimer": DISCLAIMER_TEXT,
        "welcome_message": "Welcome to HDFC Mutual Fund FAQ Assistant.",
        "example_questions": [
            "What is the expense ratio of HDFC Mid-Cap Fund Direct Growth?",
            "What is the exit load of HDFC Small Cap Fund Direct Growth?",
            "How do I download my capital gains statement?",
        ],
        "advisory_refusal": {
            "body": "I cannot provide investment advice. This assistant only shares verified facts.",
            "citation_label": "AMFI Investor Corner",
            "citation_url_key": "advisory",
        },
        "performance_factsheet_only": {
            "body": "I cannot calculate returns or compare performance. Please see the official factsheet.",
            "citation_label": "HDFC Monthly Factsheet",
        },
        "pii_blocked": {
            "body": "Please do not share PAN, Aadhaar, or OTP details. This assistant does not collect personal data.",
            "citation_label": "SEBI Investor Guidelines",
            "citation_url_key": "pii_privacy",
        },
        "out_of_scope": {
            "body": "This question is outside the 5 supported HDFC schemes and general MF rules.",
            "citation_label": "HDFC Mutual Fund Directory",
        },
        "scheme_ambiguity": {
            "body": "Please specify one of the 5 supported HDFC Direct-Growth schemes.",
            "citation_label": "HDFC Mutual Fund Directory",
        },
        "low_confidence_abstain": {
            "body": "I could not verify that detail in the official HDFC, AMFI, or SEBI corpus.",
            "citation_label": "HDFC Mutual Fund Directory",
        },
    }

    (tmp_path / "schemes.yaml").write_text(yaml.safe_dump(schemes_payload), encoding="utf-8")
    (tmp_path / "sources.yaml").write_text(yaml.safe_dump(sources_payload), encoding="utf-8")
    (tmp_path / "templates.yaml").write_text(yaml.safe_dump(templates_payload), encoding="utf-8")

    schemes_cfg = load_schemes_config(tmp_path)
    sources_cfg = load_sources_config(tmp_path)
    templates_cfg = load_templates_config(tmp_path)

    assert isinstance(schemes_cfg, SchemesConfig)
    assert schemes_cfg.schemes[0].scheme_id == "hdfc_mid_cap_direct_growth"
    assert len(sources_cfg.educational_urls) == 2
    assert isinstance(templates_cfg, TemplatesConfig)
    assert templates_cfg.disclaimer == DISCLAIMER_TEXT


def test_domain_allowlist_and_denylist_enforcement() -> None:
    assert is_allowlisted_domain("https://www.hdfcfund.com/about", require_scheme=True)
    assert is_allowlisted_domain("https://amfiindia.com/research-information", require_scheme=True)
    assert is_allowlisted_domain("https://www.sebi.gov.in/legal.html", require_scheme=True)

    # Denylisted and lookalike domains must fail
    assert not is_allowlisted_domain("https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth", require_scheme=True)
    assert not is_allowlisted_domain("https://www.valueresearchonline.com/funds/123", require_scheme=True)
    assert not is_allowlisted_domain("https://www.morningstar.in/mutualfunds", require_scheme=True)
    assert not is_allowlisted_domain("https://evil-hdfcfund.com/phish", require_scheme=True)
    assert not is_allowlisted_domain("https://hdfcfund.com.evil.com/phish", require_scheme=True)
    assert not is_allowlisted_domain("https://hdfcfund.com@groww.in/spoof", require_scheme=True)
    assert not is_allowlisted_domain("ftp://www.hdfcfund.com/file.pdf", require_scheme=True)

    assert is_groww_domain("https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth")
    assert not is_groww_domain("https://www.hdfcfund.com/")


def test_tier_a_scheme_record_and_strict_validation() -> None:
    record = _sample_scheme_record()
    store = SchemeFactsStore(
        snapshot_id="20261201T000000Z",
        snapshot_date=date(2026, 12, 1),
        schemes={record.scheme_id: record},
    )
    assert store.snapshot_date == "2026-12-01"
    assert store.schemes[record.scheme_id].attributes.get("expense_ratio_direct").value == "0.75%"

    # Invalid domain in attribute must fail
    with pytest.raises(ValidationError):
        _sample_attr(source_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth")

    # Missing or malformed source_as_of_date must fail
    with pytest.raises(ValidationError):
        SchemeAttribute(
            value="0.75%",
            source_url="https://www.hdfcfund.com/factsheet.pdf",
            source_as_of_date="30-11-2026",
        )
    with pytest.raises(ValidationError):
        SchemeAttribute(
            value="0.75%",
            source_url="https://www.hdfcfund.com/factsheet.pdf",
            source_as_of_date="2026-02-30",
        )
    with pytest.raises(ValidationError):
        SchemeAttribute(  # type: ignore[call-arg]
            value="0.75%",
            source_url="https://www.hdfcfund.com/factsheet.pdf",
        )


def test_tier_b_chunk_validation_and_chroma_serialization() -> None:
    meta = _sample_chunk_metadata()
    chunk = DocumentChunk(
        metadata=meta,
        content_raw="Direct Plan TER is 0.75%.",
        content_prefixed="[HDFC Mid-Cap | Expense Ratio | Source Date: 2026-11-30] Direct Plan TER is 0.75%.",
    )
    expected_id = compute_chunk_id(meta.source_url, meta.section_path, meta.chunk_index)
    assert chunk.chunk_id == expected_id
    assert chunk.is_indexable is True

    chroma_meta = meta.to_chroma_metadata()
    assert chroma_meta["topic_tags"] == "|expense_ratio|"
    assert all(isinstance(v, (str, int, float, bool)) for v in chroma_meta.values())

    # Invalid corpus_pillar enum raises ValidationError
    with pytest.raises(ValidationError):
        _sample_chunk_metadata(corpus_pillar="third_party_blog")

    # Invalid domain raises ValidationError
    with pytest.raises(ValidationError):
        _sample_chunk_metadata(
            source_domain="moneycontrol.com",
            source_url="https://www.moneycontrol.com/mf/123",
        )

    # Mismatched source_domain vs source_url raises ValidationError
    with pytest.raises(ValidationError):
        _sample_chunk_metadata(
            source_domain="amfiindia.com",
            source_url="https://www.hdfcfund.com/scheme",
        )

    # Performance-quarantined chunk is flagged non-indexable
    perf_chunk = DocumentChunk(
        metadata=_sample_chunk_metadata(contains_performance_numbers=True),
        content_raw="1 Year Return: 25%",
        content_prefixed="[Factsheet | Returns] 1 Year Return: 25%",
    )
    assert perf_chunk.is_indexable is False


def test_manifest_and_api_dtos() -> None:
    manifest = CorpusManifest(
        snapshot_id="20261201T000000Z",
        snapshot_date="2026-12-01",
        documents=[
            DocumentManifestEntry(
                source_url="https://www.hdfcfund.com/factsheet.pdf",
                source_as_of_date="2026-11-30",
                sha256="a" * 64,
                source_type=SourceType.FACTSHEET,
            )
        ],
        consolidated_factsheet_url="https://www.hdfcfund.com/factsheet.pdf",
        schemes_directory_url="https://www.hdfcfund.com/explore/mutual-funds",
        educational_urls={"advisory": "https://www.amfiindia.com/investor-corner"},
    )
    assert "https://www.amfiindia.com/investor-corner" in manifest.verified_urls()
    assert manifest.get_source_as_of_date("https://www.hdfcfund.com/factsheet.pdf") == "2026-11-30"

    req = ChatRequest(query="  What is the expense ratio of HDFC Mid-Cap Fund?  ")
    assert req.query == "What is the expense ratio of HDFC Mid-Cap Fund?"
    with pytest.raises(ValidationError):
        ChatRequest(query="   ")

    resp = ChatResponse(
        answer_sentences=["Direct Plan TER is 0.75%."],
        citation_url="https://www.hdfcfund.com/factsheet.pdf",
        citation_label="HDFC Mutual Fund Monthly Factsheet",
        last_updated="2026-11-30",
        formatted_response=(
            "Direct Plan TER is 0.75%.\n"
            "Source: https://www.hdfcfund.com/factsheet.pdf\n"
            "Last updated from sources: 2026-11-30"
        ),
        route=QueryRoute.FACTUAL_SCHEME,
    )
    assert resp.route == QueryRoute.FACTUAL_SCHEME

    # > 3 sentences rejected at DTO level
    with pytest.raises(ValidationError):
        ChatResponse(
            answer_sentences=["S1.", "S2.", "S3.", "S4."],
            citation_url="https://www.hdfcfund.com/factsheet.pdf",
            citation_label="Factsheet",
            last_updated="2026-11-30",
            formatted_response="S1. S2. S3. S4.",
            route=QueryRoute.FACTUAL_SCHEME,
        )

    cfg = ConfigResponse(
        welcome_message="Welcome!",
        disclaimer=DISCLAIMER_TEXT,
        example_questions=["Q1?", "Q2?", "Q3?"],
        supported_schemes=[
            SupportedSchemeSummary(
                scheme_id="hdfc_mid_cap_direct_growth",
                canonical_name="HDFC Mid-Cap Opportunities Fund - Direct Plan - Growth",
                category="Mid Cap Fund",
                is_elss=False,
            )
        ],
        corpus_as_of="2026-11-30",
    )
    assert cfg.disclaimer == DISCLAIMER_TEXT

    health = HealthResponse(status="ok", snapshot_id="20261201T000000Z", schemes_loaded=5)
    assert health.schemes_loaded == 5


def test_template_entry_sentence_and_url_guard() -> None:
    # Decimals (0.75%) and abbreviations (Rs. 100, e.g.) must not cause false sentence splits
    valid_tpl = TemplateEntry(
        body="Direct Plan TER is 0.75% (e.g., Rs. 100 minimum SIP applies). Check official docs for details.",
        citation_label="HDFC Official Page",
    )
    assert "0.75%" in valid_tpl.body

    with pytest.raises(ValidationError):
        TemplateEntry(
            body="See https://www.hdfcfund.com/ for details.",
            citation_label="HDFC Official Page",
        )

    with pytest.raises(ValidationError):
        TemplateEntry(
            body="Sentence one. Sentence two. Sentence three. Sentence four.",
            citation_label="HDFC Official Page",
        )
