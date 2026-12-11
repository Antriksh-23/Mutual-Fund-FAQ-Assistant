"""Phase 1 Task 1 tests verifying `config/schemes.yaml` completeness and domain compliance."""

from __future__ import annotations

from app.schemas import SchemesConfig, extract_hostname, is_allowlisted_domain, is_groww_domain
from app.settings import load_schemes_config

EXPECTED_GROWW_SEED_URLS = {
    "hdfc_mid_cap_direct_growth": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    "hdfc_small_cap_direct_growth": "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth",
    "hdfc_large_cap_direct_growth": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    "hdfc_silver_etf_fof_direct_growth": "https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth",
    "hdfc_multi_cap_direct_growth": "https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth",
}


def test_schemes_yaml_loads_and_matches_schema() -> None:
    cfg = load_schemes_config()
    assert isinstance(cfg, SchemesConfig)
    assert cfg.amc == "HDFC Mutual Fund"
    assert len(cfg.schemes) == 5

    by_id = {scheme.scheme_id: scheme for scheme in cfg.schemes}
    assert set(by_id) == set(EXPECTED_GROWW_SEED_URLS)

    for scheme_id, expected_groww_url in EXPECTED_GROWW_SEED_URLS.items():
        scheme = by_id[scheme_id]
        assert scheme.groww_reference_url == expected_groww_url
        assert is_groww_domain(scheme.groww_reference_url)
        assert scheme.is_elss is False
        assert "Direct" in scheme.canonical_name
        assert "Growth" in scheme.canonical_name


def test_schemes_yaml_official_urls_strictly_hdfc_allowlisted() -> None:
    cfg = load_schemes_config()
    for scheme in cfg.schemes:
        urls = (
            scheme.official_urls.scheme_page,
            scheme.official_urls.factsheet_pdf,
            scheme.official_urls.sid_pdf,
            scheme.official_urls.kim_pdf,
        )
        for url in urls:
            assert is_allowlisted_domain(url, require_scheme=True)
            host = extract_hostname(url, require_scheme=True)
            assert host == "hdfcfund.com" or host.endswith(".hdfcfund.com")
            assert not is_groww_domain(url)

        assert scheme.official_urls.factsheet_pdf.lower().endswith(".pdf")
        assert scheme.official_urls.sid_pdf.lower().endswith(".pdf")
        assert scheme.official_urls.kim_pdf.lower().endswith(".pdf")


def test_schemes_yaml_aliases_are_comprehensive_and_disjoint() -> None:
    cfg = load_schemes_config()
    seen_aliases: dict[str, str] = {}

    for scheme in cfg.schemes:
        normalized = [alias.strip().lower() for alias in scheme.aliases]
        assert len(normalized) == len(set(normalized)), f"Duplicate alias within {scheme.scheme_id}"

        # Groww slug from groww_reference_url must be included for slug resolution
        groww_slug = scheme.groww_reference_url.rsplit("/", 1)[-1].lower()
        assert groww_slug in normalized

        for alias in normalized:
            assert alias not in seen_aliases, (
                f"Alias {alias!r} overlaps between {seen_aliases[alias]} and {scheme.scheme_id}"
            )
            seen_aliases[alias] = scheme.scheme_id

    # Verify required example aliases from implementation-plan.md
    assert "hdfc mid cap" in seen_aliases
    assert "hdfc mid-cap opportunities" in seen_aliases
    assert "silver etf fof" in seen_aliases
    assert "hdfc top 100" in seen_aliases
