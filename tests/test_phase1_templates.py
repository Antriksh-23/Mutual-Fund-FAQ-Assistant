"""Phase 1 Task 3 tests verifying `config/templates.yaml` compliance and consistency."""

from __future__ import annotations

from app.schemas import (
    DISCLAIMER_TEXT,
    TemplatesConfig,
    _count_sentences_finance_aware,
    _INLINE_URL_RE,
    is_allowlisted_domain,
)
from app.settings import load_sources_config, load_templates_config


def test_templates_yaml_loads_and_matches_ui_contract() -> None:
    cfg = load_templates_config()
    assert isinstance(cfg, TemplatesConfig)
    assert cfg.disclaimer == DISCLAIMER_TEXT
    assert len(cfg.example_questions) == 3

    for scheme_hint in ("Mid Cap", "Small Cap", "Large Cap", "Multi Cap", "Silver ETF"):
        assert scheme_hint in cfg.welcome_message


def test_templates_yaml_entries_satisfy_sentence_and_citation_invariants() -> None:
    templates = load_templates_config()
    sources = load_sources_config()

    entries = {
        "advisory_refusal": templates.advisory_refusal,
        "performance_factsheet_only": templates.performance_factsheet_only,
        "pii_blocked": templates.pii_blocked,
        "out_of_scope": templates.out_of_scope,
        "scheme_ambiguity": templates.scheme_ambiguity,
        "low_confidence_abstain": templates.low_confidence_abstain,
    }

    for name, entry in entries.items():
        assert not _INLINE_URL_RE.search(entry.body), f"{name} contains inline URL"
        count = _count_sentences_finance_aware(entry.body)
        assert 1 <= count <= 3, f"{name} sentence count={count} outside 1..3"
        assert entry.citation_url is not None, f"{name} missing citation_url"
        assert is_allowlisted_domain(entry.citation_url, require_scheme=True)

        if entry.citation_url_key is not None:
            assert entry.citation_url_key in sources.educational_urls
            assert entry.citation_url == sources.educational_urls[entry.citation_url_key]

    assert templates.performance_factsheet_only.citation_url == sources.consolidated_factsheet_url
    assert templates.out_of_scope.citation_url == sources.hdfc_schemes_directory_url
    assert templates.scheme_ambiguity.citation_url == sources.hdfc_schemes_directory_url
    assert templates.low_confidence_abstain.citation_url == sources.hdfc_schemes_directory_url

    # Ensure PII notice explicitly mentions all 6 required PII types
    pii_body = templates.pii_blocked.body.lower()
    for pii_term in ("pan", "aadhaar", "account", "otp", "email", "phone"):
        assert pii_term in pii_body
