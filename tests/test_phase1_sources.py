"""Phase 1 Task 2 tests verifying `config/sources.yaml` governance and 3-pillar coverage."""

from __future__ import annotations

from app.schemas import (
    DEFAULT_ALLOWLIST_DOMAINS,
    DEFAULT_DENYLIST_DOMAINS,
    CorpusPillar,
    SourcesConfig,
    TopicTag,
    extract_hostname,
    is_allowlisted_domain,
)
from app.settings import load_sources_config


def test_sources_yaml_loads_and_enforces_domain_governance() -> None:
    cfg = load_sources_config()
    assert isinstance(cfg, SourcesConfig)

    # Exact allowlist & denylist governance rules from implementation-plan.md
    assert "hdfcfund.com" in cfg.allowlist_domains
    assert "*.hdfcfund.com" in cfg.allowlist_domains
    assert "amfiindia.com" in cfg.allowlist_domains
    assert "*.amfiindia.com" in cfg.allowlist_domains
    assert "sebi.gov.in" in cfg.allowlist_domains
    assert "*.sebi.gov.in" in cfg.allowlist_domains

    for required_denied in DEFAULT_DENYLIST_DOMAINS:
        assert required_denied in cfg.denylist_domains

    # Fallback and educational URLs must pass allowlist + denylist checks
    assert is_allowlisted_domain(cfg.consolidated_factsheet_url, require_scheme=True)
    assert is_allowlisted_domain(cfg.hdfc_schemes_directory_url, require_scheme=True)
    assert "advisory" in cfg.educational_urls
    assert "pii_privacy" in cfg.educational_urls
    for edu_url in cfg.educational_urls.values():
        assert is_allowlisted_domain(
            edu_url,
            allowlist=DEFAULT_ALLOWLIST_DOMAINS,
            denylist=DEFAULT_DENYLIST_DOMAINS,
            require_scheme=True,
        )


def test_sources_yaml_covers_pillar2_and_pillar3_required_topics() -> None:
    cfg = load_sources_config()
    assert len(cfg.regulatory_sources) >= 5
    assert len(cfg.service_guide_sources) >= 3

    all_entries = [*cfg.regulatory_sources, *cfg.service_guide_sources]
    ids = [entry.id for entry in all_entries]
    assert len(ids) == len(set(ids)), "Duplicate source entry id in config/sources.yaml"

    urls = [entry.url for entry in all_entries]
    assert len(urls) == len(set(urls)), "Duplicate source URL across entries in config/sources.yaml"

    for entry in cfg.regulatory_sources:
        assert entry.corpus_pillar == CorpusPillar.REGULATORY_AMFI_SEBI
        host = extract_hostname(entry.url, require_scheme=True)
        assert host.endswith("amfiindia.com") or host.endswith("sebi.gov.in")
        assert is_allowlisted_domain(entry.url, require_scheme=True)

    for entry in cfg.service_guide_sources:
        assert entry.corpus_pillar == CorpusPillar.SERVICE_GUIDE
        assert is_allowlisted_domain(entry.url, require_scheme=True)

    # Required Pillar 2 topics: ELSS lock-in, Riskometer, Expense Ratio (TER), Exit Load, Investor Education
    reg_tags = {tag for entry in cfg.regulatory_sources for tag in entry.topic_tags}
    assert TopicTag.ELSS_LOCK_IN in reg_tags
    assert TopicTag.RISKOMETER in reg_tags
    assert TopicTag.EXPENSE_RATIO in reg_tags
    assert TopicTag.EXIT_LOAD in reg_tags
    assert TopicTag.INVESTOR_EDUCATION in reg_tags

    # Required Pillar 3 topic: Statements / CAS / Capital Gains
    svc_tags = {tag for entry in cfg.service_guide_sources for tag in entry.topic_tags}
    assert TopicTag.STATEMENTS_CAPITAL_GAINS in svc_tags
    svc_hosts = {extract_hostname(entry.url, require_scheme=True) for entry in cfg.service_guide_sources}
    assert any(h.endswith("hdfcfund.com") for h in svc_hosts)
    assert any(h.endswith("amfiindia.com") for h in svc_hosts)
