"""Phase 2 offline unit and integration tests for `ingest/*` stages 1–5."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import chromadb
import httpx
import pytest
import yaml

from app.schemas import (
    ChunkMetadata,
    CorpusManifest,
    CorpusPillar,
    DocumentChunk,
    DocumentManifestEntry,
    PlanScope,
    SchemeAttribute,
    SchemeAttributes,
    SchemeConfigEntry,
    SchemeFactsStore,
    SchemeOfficialUrls,
    SchemeRecord,
    SourceType,
    TopicTag,
)
from app.settings import PROJECT_ROOT, AppConfigs, Settings, load_all_configs
from ingest.chunker import chunk_corpus, chunk_document, estimate_tokens
from ingest.extract_facts import extract_scheme_facts
from ingest.fetch import (
    DomainGovernanceError,
    FetchError,
    FetchedArtifact,
    assert_url_allowed,
    fetch_one,
)
from ingest.models import ParsedDocument, ParsedSection
from ingest.parse_html import parse_html_artifact
from ingest.parse_pdf import contains_performance_content, table_to_markdown
from ingest.run_pipeline import (
    CHROMA_COLLECTION_NAME,
    CURRENT_POINTER_FILENAME,
    promote_snapshot_atomically,
    rollback_snapshot,
    run_pipeline,
    tokenize_financial_text,
)
from ingest.verify import IngestionVerificationError, verify_ingestion_outputs


def _dummy_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic lightweight 8-d unit vector embedder for offline tests."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * 8
        for idx, ch in enumerate(text.encode("utf-8")):
            vec[idx % 8] += (ch % 31) + 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def _sample_configs(tmp_path: Path) -> AppConfigs:
    schemes_yaml = {
        "amc": "HDFC Mutual Fund",
        "schemes": [
            {
                "scheme_id": "hdfc_mid_cap_direct_growth",
                "canonical_name": "HDFC Mid Cap Fund - Direct Plan - Growth",
                "aliases": ["hdfc mid cap", "hdfc-mid-cap-fund-direct-growth"],
                "groww_reference_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
                "category": "Mid Cap Fund",
                "is_elss": False,
                "official_urls": {
                    "scheme_page": "https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-fund/direct",
                    "factsheet_pdf": "https://files.hdfcfund.com/s3fs-public/2026-11/factsheet.pdf",
                    "sid_pdf": "https://files.hdfcfund.com/s3fs-public/SID/sid_mid.pdf",
                    "kim_pdf": "https://files.hdfcfund.com/s3fs-public/KIM/kim_mid.pdf",
                },
            }
        ],
    }
    sources_yaml = {
        "consolidated_factsheet_url": "https://files.hdfcfund.com/s3fs-public/2026-11/factsheet.pdf",
        "hdfc_schemes_directory_url": "https://www.hdfcfund.com/explore/mutual-funds",
        "educational_urls": {
            "advisory": "https://investor.sebi.gov.in/understanding_mf.html",
            "pii_privacy": "https://investor.sebi.gov.in/Investor-charter.html",
        },
        "regulatory_sources": [
            {
                "id": "sebi_elss_guide",
                "title": "SEBI ELSS Guide",
                "url": "https://investor.sebi.gov.in/elss.html",
                "corpus_pillar": "regulatory_amfi_sebi",
                "source_type": "sebi_circular",
                "topic_tags": ["elss_lock_in", "investor_education"],
                "fallback_as_of_date": "2026-02-19",
            }
        ],
        "service_guide_sources": [
            {
                "id": "amfi_download_cas",
                "title": "AMFI Download CAS Guide",
                "url": "https://www.amfiindia.com/online-center/download-cas",
                "corpus_pillar": "service_guide",
                "source_type": "amfi_guide",
                "topic_tags": ["statements_capital_gains"],
                "fallback_as_of_date": "2025-12-31",
            }
        ],
    }
    templates_yaml = {
        "disclaimer": "Facts-only. No investment advice.",
        "welcome_message": "Welcome to HDFC Mutual Fund FAQ Assistant.",
        "example_questions": ["Q1?", "Q2?", "Q3?"],
        "advisory_refusal": {
            "body": "I cannot provide investment advice. Please check official docs.",
            "citation_label": "SEBI",
            "citation_url_key": "advisory",
            "citation_url": "https://investor.sebi.gov.in/understanding_mf.html",
        },
        "performance_factsheet_only": {
            "body": "I cannot calculate returns. Please check the official factsheet.",
            "citation_label": "Factsheet",
            "citation_url": "https://files.hdfcfund.com/s3fs-public/2026-11/factsheet.pdf",
        },
        "pii_blocked": {
            "body": "Please do not share PAN, Aadhaar, account, OTP, email, or phone info.",
            "citation_label": "SEBI",
            "citation_url_key": "pii_privacy",
            "citation_url": "https://investor.sebi.gov.in/Investor-charter.html",
        },
        "out_of_scope": {
            "body": "Out of scope. Check HDFC directory.",
            "citation_label": "Directory",
            "citation_url": "https://www.hdfcfund.com/explore/mutual-funds",
        },
        "scheme_ambiguity": {
            "body": "Please specify the scheme.",
            "citation_label": "Directory",
            "citation_url": "https://www.hdfcfund.com/explore/mutual-funds",
        },
        "low_confidence_abstain": {
            "body": "Could not verify in official sources.",
            "citation_label": "Directory",
            "citation_url": "https://www.hdfcfund.com/explore/mutual-funds",
        },
    }
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "schemes.yaml").write_text(yaml.safe_dump(schemes_yaml), encoding="utf-8")
    (cfg_dir / "sources.yaml").write_text(yaml.safe_dump(sources_yaml), encoding="utf-8")
    (cfg_dir / "templates.yaml").write_text(yaml.safe_dump(templates_yaml), encoding="utf-8")
    return load_all_configs(cfg_dir)


# ---------------------------------------------------------------------------
# Stage 1: Fetcher Governance & Resilience
# ---------------------------------------------------------------------------


def test_assert_url_allowed_blocks_groww_and_aggregators() -> None:
    configs = load_all_configs()
    assert_url_allowed("https://files.hdfcfund.com/sample.pdf", configs.sources)
    assert_url_allowed("https://investor.sebi.gov.in/elss.html", configs.sources)

    for bad in (
        "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        "https://www.moneycontrol.com/mutual-funds/",
        "https://evil-hdfcfund.com/file.pdf",
        "ftp://files.hdfcfund.com/file.pdf",
    ):
        with pytest.raises(DomainGovernanceError):
            assert_url_allowed(bad, configs.sources)


def test_fetch_one_blocks_disallowed_redirect_and_soft404(tmp_path: Path) -> None:
    configs = load_all_configs()
    from ingest.fetch import CrawlSourceSpec

    spec = CrawlSourceSpec(
        source_id="test_redirect",
        title="Test",
        url="https://www.amfiindia.com/redirect-test",
        expected_kind="html",
        corpus_pillar=CorpusPillar.REGULATORY_AMFI_SEBI,
        source_type=SourceType.AMFI_GUIDE,
    )

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        if "amfiindia.com" in str(request.url):
            return httpx.Response(302, headers={"location": "https://groww.in/phish"})
        return httpx.Response(200, text="<html><body>bad</body></html>")

    with httpx.Client(transport=httpx.MockTransport(redirect_handler), follow_redirects=True) as client:
        with pytest.raises(DomainGovernanceError):
            fetch_one(client, spec, configs.sources, tmp_path / "out.html", backoff_seconds=0.0)


# ---------------------------------------------------------------------------
# Stage 2 & 3: Parsers, Table Normalization, Performance Quarantine, Chunker
# ---------------------------------------------------------------------------


def test_table_to_markdown_forward_fills_merged_sip_cell_and_drops_empty_cols() -> None:
    raw = [
        ["Lump sum Amount", None, "Rs. 100 and any amount\nthereafter."],
        ["SIP Amount", None, None],
    ]
    md = table_to_markdown(raw)
    lines = md.splitlines()
    assert lines[0] == "| Lump sum Amount | Rs. 100 and any amount thereafter. |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| SIP Amount | Rs. 100 and any amount thereafter. |"


def test_performance_quarantine_detects_returns_and_excludes_from_indexable_chunks() -> None:
    assert contains_performance_content(
        "FUND PERFORMANCE^: As On OCTOBER 30, 2026\nCompounded Annualised Returns\nLast 1 year: -2.50% Last 3 years: 15.54%"
    )
    assert contains_performance_content("Absolute Returns for each F.Y. for last 5 years")
    assert not contains_performance_content(
        "EXIT LOAD: 1.00% if Units are redeemed within 1 year from the date of allotment."
    )

    scheme = load_all_configs().schemes.schemes[0]
    doc = ParsedDocument(
        source_id="fs",
        title="HDFC Factsheet",
        source_url="https://files.hdfcfund.com/s3fs-public/2026-11/factsheet.pdf",
        corpus_pillar=CorpusPillar.SCHEME_DOC,
        source_type=SourceType.FACTSHEET,
        source_as_of_date="2026-10-31",
        scheme_ids=[scheme.scheme_id],
        default_topic_tags=[TopicTag.EXPENSE_RATIO],
        sections=[
            ParsedSection(
                section_path="Expense Ratio",
                text="Regular: 1.26% | Direct: 0.70%",
                scheme_id=scheme.scheme_id,
                plan_scope=PlanScope.BOTH_PLANS,
                topic_tags=[TopicTag.EXPENSE_RATIO],
                contains_performance_numbers=False,
            ),
            ParsedSection(
                section_path="Fund Performance (Quarantined)",
                text="Last 1 year: -2.50% | Last 3 years: 15.54% | CAGR",
                scheme_id=scheme.scheme_id,
                plan_scope=PlanScope.BOTH_PLANS,
                topic_tags=[TopicTag.BENCHMARK],
                contains_performance_numbers=True,
            ),
        ],
    )
    indexable, quarantined = chunk_corpus([doc], [scheme])
    assert len(indexable) == 1
    assert len(quarantined) == 1
    assert indexable[0].metadata.contains_performance_numbers is False
    assert quarantined[0].metadata.contains_performance_numbers is True
    assert "[HDFC Mid Cap Fund - Direct Plan - Growth | Expense Ratio | Source Date: 2026-10-31]" in indexable[0].content_prefixed


def test_chunker_splits_large_markdown_table_preserving_headers_without_mid_row_breaks() -> None:
    scheme = load_all_configs().schemes.schemes[0]
    rows = "\n".join(f"| Row {i} Plan Direct | Value {i} percent info extra text |" for i in range(40))
    big_table = f"| Plan Header | Detail Value |\n| --- | --- |\n{rows}"
    doc = ParsedDocument(
        source_id="big_tbl",
        title="Big Table Doc",
        source_url="https://files.hdfcfund.com/s3fs-public/2026-11/factsheet.pdf",
        corpus_pillar=CorpusPillar.SCHEME_DOC,
        source_type=SourceType.FACTSHEET,
        source_as_of_date="2026-10-31",
        scheme_ids=[scheme.scheme_id],
        default_topic_tags=[TopicTag.EXPENSE_RATIO],
        sections=[
            ParsedSection(
                section_path="Large Table",
                text=big_table,
                is_table=True,
                scheme_id=scheme.scheme_id,
                plan_scope=PlanScope.BOTH_PLANS,
                topic_tags=[TopicTag.EXPENSE_RATIO],
            )
        ],
    )
    chunks = chunk_document(doc, [scheme], max_tokens=120)
    assert len(chunks) > 2
    for chunk in chunks:
        lines = chunk.content_raw.splitlines()
        assert lines[0] == "| Plan Header | Detail Value |"
        assert lines[1] == "| --- | --- |"
        for row_line in lines[2:]:
            assert row_line.startswith("| Row ") and row_line.endswith("|")
            assert estimate_tokens(chunk.content_raw) <= 135


def test_parse_html_artifact_strips_noise_sanitizes_external_urls_and_resolves_date(tmp_path: Path) -> None:
    html_file = tmp_path / "amfi_cas.html"
    html_file.write_text(
        """
        <html>
          <head><title>AMFI Download CAS</title></head>
          <body>
            <nav>Home | About | Contact</nav>
            <div class="cookie-banner">Accept cookies</div>
            <main>
              <h1>Download Consolidated Account Statement</h1>
              <p>Investors can download their mutual fund Consolidated Account Statement (CAS)
              through CAMS, KFintech mail-back e-CAS, or MFCentral (https://www.mfcentral.com/).</p>
              <p>Summary CAS and Detailed CAS can be generated for the current or previous financial year.</p>
            </main>
            <footer>Copyright AMFI</footer>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    artifact = FetchedArtifact(
        source_id="amfi_download_cas",
        title="AMFI Download CAS Guide",
        source_url="https://www.amfiindia.com/online-center/download-cas",
        expected_kind="html",
        corpus_pillar=CorpusPillar.SERVICE_GUIDE.value,
        source_type=SourceType.AMFI_GUIDE.value,
        scheme_ids=[],
        topic_tags=[TopicTag.STATEMENTS_CAPITAL_GAINS.value],
        fallback_as_of_date="2025-12-31",
        is_consolidated_factsheet=False,
        http_status=200,
        content_type="text/html",
        last_modified=None,
        etag=None,
        fetched_at="2026-12-11T00:00:00+00:00",
        sha256="a" * 64,
        byte_length=500,
        local_path=str(html_file),
    )
    parsed = parse_html_artifact(artifact)
    assert parsed.source_as_of_date == "2025-12-31"
    combined = "\n".join(s.text for s in parsed.sections)
    assert "MFCentral" in combined
    assert "https://www.mfcentral.com" not in combined
    assert "Accept cookies" not in combined


# ---------------------------------------------------------------------------
# Stage 4: Tier A Extraction & Blocking Verification
# ---------------------------------------------------------------------------


def test_extract_facts_prefers_newer_kim_exit_load_over_older_factsheet() -> None:
    scheme = SchemeConfigEntry(
        scheme_id="hdfc_multi_cap_direct_growth",
        canonical_name="HDFC Multi Cap Fund - Direct Plan - Growth",
        aliases=["hdfc multi cap"],
        groww_reference_url="https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth",
        category="Multi Cap Fund",
        is_elss=False,
        official_urls=SchemeOfficialUrls(
            scheme_page="https://www.hdfcfund.com/explore/mutual-funds/hdfc-multi-cap-fund/direct",
            factsheet_pdf="https://files.hdfcfund.com/s3fs-public/2026-11/factsheet.pdf",
            sid_pdf="https://files.hdfcfund.com/s3fs-public/SID/sid_multi.pdf",
            kim_pdf="https://files.hdfcfund.com/s3fs-public/KIM/kim_multi.pdf",
        ),
    )
    fs_doc = ParsedDocument(
        source_id="fs",
        title="HDFC Mutual Fund Monthly Factsheet",
        source_url=scheme.official_urls.factsheet_pdf,
        corpus_pillar=CorpusPillar.SCHEME_DOC,
        source_type=SourceType.FACTSHEET,
        source_as_of_date="2026-10-31",
        scheme_ids=[scheme.scheme_id],
        default_topic_tags=[TopicTag.EXPENSE_RATIO],
        is_consolidated_factsheet=True,
        sections=[
            ParsedSection(
                section_path="Expense Ratio",
                text="Regular: 1.66% | Direct: 0.83%",
                scheme_id=scheme.scheme_id,
                topic_tags=[TopicTag.EXPENSE_RATIO],
            ),
            ParsedSection(
                section_path="Minimum Investment",
                text="| Lump sum Amount | Rs. 100 and any amount thereafter. |\n| --- | --- |\n| SIP Amount | Rs. 100 and any amount thereafter. |",
                scheme_id=scheme.scheme_id,
                is_table=True,
                topic_tags=[TopicTag.MIN_SIP],
            ),
            ParsedSection(
                section_path="Load Structure",
                text="Exit Load of 1.00% is payable if Units are redeemed / switched-out within 1 year from the date of allotment. No Exit Load is payable if Units are redeemed / switched-out after 1 year from the date of allotment.",
                scheme_id=scheme.scheme_id,
                topic_tags=[TopicTag.EXIT_LOAD],
            ),
            ParsedSection(
                section_path="Riskometer",
                text="3. Changes in Risk-o-Meter of scheme\nDirect very high very high",
                scheme_id=scheme.scheme_id,
                topic_tags=[TopicTag.RISKOMETER],
            ),
        ],
    )
    kim_doc = ParsedDocument(
        source_id="kim",
        title="KIM - HDFC Multi Cap Fund",
        source_url=scheme.official_urls.kim_pdf,
        corpus_pillar=CorpusPillar.SCHEME_DOC,
        source_type=SourceType.KIM,
        source_as_of_date="2026-11-25",
        scheme_ids=[scheme.scheme_id],
        default_topic_tags=[TopicTag.EXIT_LOAD],
        sections=[
            ParsedSection(
                section_path="1. Load Structure",
                text="Exit Load of 1.00% is payable if Units are redeemed/ switched-out within 30 days from the date of allotment. No Exit Load is payable if Units are redeemed / switched-out after 30 days from the date of allotment.",
                scheme_id=scheme.scheme_id,
                topic_tags=[TopicTag.EXIT_LOAD],
            ),
        ],
    )
    sid_doc = ParsedDocument(
        source_id="sid",
        title="SID - HDFC Multi Cap Fund",
        source_url=scheme.official_urls.sid_pdf,
        corpus_pillar=CorpusPillar.SCHEME_DOC,
        source_type=SourceType.SID,
        source_as_of_date="2026-11-25",
        scheme_ids=[scheme.scheme_id],
        default_topic_tags=[TopicTag.BENCHMARK],
        sections=[
            ParsedSection(
                section_path="VII. Benchmark (Total Return Index)",
                text="VII. Benchmark (Total Return Index)\nThe benchmark of the scheme is Nifty 500 MULTICAP 50:25:25 (TRI).",
                scheme_id=scheme.scheme_id,
                topic_tags=[TopicTag.BENCHMARK],
            ),
        ],
    )
    store = extract_scheme_facts(
        snapshot_id="20261211T000000Z",
        snapshot_date="2026-11-25",
        schemes=[scheme],
        parsed_docs=[fs_doc, kim_doc, sid_doc],
    )
    attrs = store.schemes[scheme.scheme_id].attributes
    assert attrs.expense_ratio_direct.value == "0.83%"
    assert "within 30 days" in attrs.exit_load.value
    assert attrs.exit_load.source_url == scheme.official_urls.kim_pdf
    assert attrs.exit_load.source_as_of_date == "2026-11-25"
    assert "Factsheet reflected 1 year" in (attrs.exit_load.note or "")
    assert attrs.riskometer.value == "Very High Risk"
    assert attrs.benchmark_index.value == "Nifty 500 MULTICAP 50:25:25 (TRI)"


def test_verify_blocks_missing_pillar_non_200_and_quarantined_leak(tmp_path: Path) -> None:
    configs = _sample_configs(tmp_path)
    scheme = configs.schemes.schemes[0]

    def _attr(url: str, val: str = "0.70%") -> SchemeAttribute:
        return SchemeAttribute(
            value=val,
            source_url=url,
            source_doc_title="Doc",
            source_as_of_date="2026-11-25",
        )

    facts = SchemeFactsStore(
        snapshot_id="s1",
        snapshot_date="2026-11-25",
        schemes={
            scheme.scheme_id: SchemeRecord(
                **scheme.model_dump(),
                attributes=SchemeAttributes(
                    expense_ratio_direct=_attr(scheme.official_urls.factsheet_pdf, "0.70%"),
                    exit_load=_attr(scheme.official_urls.kim_pdf, "1% within 1 year"),
                    min_sip_amount=_attr(scheme.official_urls.factsheet_pdf, "Rs. 100"),
                    riskometer=_attr(scheme.official_urls.factsheet_pdf, "Very High Risk"),
                    benchmark_index=_attr(scheme.official_urls.sid_pdf, "Nifty Midcap 150 (TRI)"),
                ),
            )
        },
    )
    docs = [
        DocumentManifestEntry(
            source_url=scheme.official_urls.factsheet_pdf,
            source_as_of_date="2026-10-31",
            sha256="a" * 64,
            source_type=SourceType.FACTSHEET,
            http_status=200,
        ),
        DocumentManifestEntry(
            source_url=scheme.official_urls.kim_pdf,
            source_as_of_date="2026-11-25",
            sha256="b" * 64,
            source_type=SourceType.KIM,
            http_status=200,
        ),
        DocumentManifestEntry(
            source_url=scheme.official_urls.sid_pdf,
            source_as_of_date="2026-11-25",
            sha256="c" * 64,
            source_type=SourceType.SID,
            http_status=200,
        ),
        DocumentManifestEntry(
            source_url="https://investor.sebi.gov.in/elss.html",
            source_as_of_date="2026-02-19",
            sha256="d" * 64,
            source_type=SourceType.SEBI_CIRCULAR,
            http_status=200,
        ),
        DocumentManifestEntry(
            source_url="https://www.amfiindia.com/online-center/download-cas",
            source_as_of_date="2025-12-31",
            sha256="e" * 64,
            source_type=SourceType.AMFI_GUIDE,
            http_status=200,
        ),
    ]
    manifest = CorpusManifest(
        snapshot_id="s1",
        snapshot_date="2026-11-25",
        documents=docs,
        consolidated_factsheet_url=configs.sources.consolidated_factsheet_url,
        schemes_directory_url=configs.sources.hdfc_schemes_directory_url,
        educational_urls=configs.sources.educational_urls,
    )

    valid_chunks = [
        DocumentChunk(
            metadata=ChunkMetadata(
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                scheme_id=scheme.scheme_id,
                plan_scope=PlanScope.DIRECT_GROWTH,
                topic_tags=[
                    TopicTag.EXPENSE_RATIO,
                    TopicTag.EXIT_LOAD,
                    TopicTag.MIN_SIP,
                    TopicTag.RISKOMETER,
                    TopicTag.BENCHMARK,
                ],
                source_domain="hdfcfund.com",
                source_url=scheme.official_urls.factsheet_pdf,
                source_type=SourceType.FACTSHEET,
                source_as_of_date="2026-10-31",
                section_path="Core",
            ),
            content_raw="Direct Plan TER is 0.70%.",
            content_prefixed="[Mid Cap] Direct Plan TER is 0.70%.",
        ),
        DocumentChunk(
            metadata=ChunkMetadata(
                corpus_pillar=CorpusPillar.REGULATORY_AMFI_SEBI,
                scheme_id=None,
                plan_scope=PlanScope.GENERAL,
                topic_tags=[TopicTag.ELSS_LOCK_IN, TopicTag.INVESTOR_EDUCATION],
                source_domain="sebi.gov.in",
                source_url="https://investor.sebi.gov.in/elss.html",
                source_type=SourceType.SEBI_CIRCULAR,
                source_as_of_date="2026-02-19",
                section_path="ELSS",
            ),
            content_raw="ELSS has a statutory 3-year lock-in period.",
            content_prefixed="[SEBI] ELSS has a statutory 3-year lock-in period.",
        ),
        DocumentChunk(
            metadata=ChunkMetadata(
                corpus_pillar=CorpusPillar.SERVICE_GUIDE,
                scheme_id=None,
                plan_scope=PlanScope.GENERAL,
                topic_tags=[TopicTag.STATEMENTS_CAPITAL_GAINS],
                source_domain="amfiindia.com",
                source_url="https://www.amfiindia.com/online-center/download-cas",
                source_type=SourceType.AMFI_GUIDE,
                source_as_of_date="2025-12-31",
                section_path="CAS",
            ),
            content_raw="Download e-CAS from CAMS, KFintech, or MFCentral.",
            content_prefixed="[AMFI] Download e-CAS from CAMS, KFintech, or MFCentral.",
        ),
    ]

    # Baseline passes
    rep = verify_ingestion_outputs(
        configs=configs,
        facts_store=facts,
        manifest=manifest,
        indexable_chunks=valid_chunks,
    )
    assert rep.passed is True

    # Missing service_guide pillar fails
    with pytest.raises(IngestionVerificationError, match="service_guide"):
        verify_ingestion_outputs(
            configs=configs,
            facts_store=facts,
            manifest=manifest,
            indexable_chunks=valid_chunks[:2],
        )

    # Leaked performance chunk fails
    leaked = DocumentChunk(
        metadata=ChunkMetadata(
            corpus_pillar=CorpusPillar.SCHEME_DOC,
            scheme_id=scheme.scheme_id,
            plan_scope=PlanScope.BOTH_PLANS,
            topic_tags=[TopicTag.BENCHMARK],
            source_domain="hdfcfund.com",
            source_url=scheme.official_urls.factsheet_pdf,
            source_type=SourceType.FACTSHEET,
            source_as_of_date="2026-10-31",
            section_path="Perf",
            contains_performance_numbers=True,
        ),
        content_raw="1 Year return 20%",
        content_prefixed="[Perf] 1 Year return 20%",
    )
    with pytest.raises(IngestionVerificationError, match="Performance-quarantined"):
        verify_ingestion_outputs(
            configs=configs,
            facts_store=facts,
            manifest=manifest,
            indexable_chunks=[*valid_chunks, leaked],
        )

    # Non-200 HTTP status during live verification fails
    def failing_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == scheme.official_urls.factsheet_pdf:
            return httpx.Response(404)
        if str(request.url).endswith(".pdf"):
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.7\n%ok\n")
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body>" + ("Verified official HDFC AMFI SEBI page. " * 6) + "</body></html>",
        )

    with httpx.Client(transport=httpx.MockTransport(failing_handler)) as live_client:
        with pytest.raises(IngestionVerificationError, match="Non-200 HTTP status"):
            verify_ingestion_outputs(
                configs=configs,
                facts_store=facts,
                manifest=manifest,
                indexable_chunks=valid_chunks,
                verify_live_urls=True,
                http_client=live_client,
            )


# ---------------------------------------------------------------------------
# Stage 5: Tokenizer, Atomic Snapshot Promotion & Rollback
# ---------------------------------------------------------------------------


def test_tokenize_financial_text_preserves_financial_tokens() -> None:
    tokens = tokenize_financial_text("Direct Plan TER is 0.70%; Exit Load 1.00% on TRI, ELSS, e-CAS.")
    for expected in ("ter", "0.70%", "1.00%", "1%", "tri", "elss", "e-cas", "cas"):
        assert expected in tokens


def test_atomic_snapshot_promotion_and_rollback(tmp_path: Path) -> None:
    snapshot_root = tmp_path / "snapshot"

    def _make_valid_staging(snap_id: str, ter_value: str) -> Path:
        st = snapshot_root / f"_staging_{snap_id}"
        st.mkdir(parents=True, exist_ok=True)
        cfg = _sample_configs(tmp_path)
        s = cfg.schemes.schemes[0]
        attr = lambda val: SchemeAttribute(  # noqa: E731
            value=val,
            source_url=s.official_urls.factsheet_pdf,
            source_doc_title="Factsheet",
            source_as_of_date="2026-10-31",
        )
        facts = SchemeFactsStore(
            snapshot_id=snap_id,
            snapshot_date="2026-10-31",
            schemes={
                s.scheme_id: SchemeRecord(
                    **s.model_dump(),
                    attributes=SchemeAttributes(
                        expense_ratio_direct=attr(ter_value),
                        exit_load=attr("1% within 1 year"),
                        min_sip_amount=attr("Rs. 100"),
                        riskometer=attr("Very High Risk"),
                        benchmark_index=attr("Nifty Midcap 150 (TRI)"),
                    ),
                )
            },
        )
        manifest = CorpusManifest(
            snapshot_id=snap_id,
            snapshot_date="2026-10-31",
            documents=[],
            consolidated_factsheet_url=cfg.sources.consolidated_factsheet_url,
            schemes_directory_url=cfg.sources.hdfc_schemes_directory_url,
            educational_urls=cfg.sources.educational_urls,
        )
        (st / "scheme_facts.json").write_text(facts.model_dump_json(), encoding="utf-8")
        (st / "corpus_manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        with (st / "bm25_index.pkl").open("wb") as fh:
            pickle.dump({"chunks": []}, fh)
        client = chromadb.PersistentClient(path=str(st / "chroma"))
        client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        from ingest.run_pipeline import _close_chroma_client

        _close_chroma_client(client)
        return st

    st1 = _make_valid_staging("20261101T000000Z", "0.70%")
    cur = promote_snapshot_atomically(
        staging_dir=st1,
        snapshot_root=snapshot_root,
        snapshot_id="20261101T000000Z",
    )
    assert (snapshot_root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "20261101T000000Z"
    assert json.loads((cur / "scheme_facts.json").read_text(encoding="utf-8"))["snapshot_id"] == "20261101T000000Z"

    st2 = _make_valid_staging("20261201T000000Z", "0.68%")
    promote_snapshot_atomically(
        staging_dir=st2,
        snapshot_root=snapshot_root,
        snapshot_id="20261201T000000Z",
    )
    assert (snapshot_root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "20261201T000000Z"
    assert json.loads((cur / "scheme_facts.json").read_text(encoding="utf-8"))["schemes"]["hdfc_mid_cap_direct_growth"]["attributes"]["expense_ratio_direct"]["value"] == "0.68%"

    rollback_snapshot("20261101T000000Z", snapshot_root=snapshot_root)
    assert (snapshot_root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "20261101T000000Z"
    assert json.loads((cur / "scheme_facts.json").read_text(encoding="utf-8"))["schemes"]["hdfc_mid_cap_direct_growth"]["attributes"]["expense_ratio_direct"]["value"] == "0.70%"


def test_live_current_snapshot_integrity_when_present() -> None:
    """Verify the promoted `data/snapshot/current/` snapshot satisfies all Phase 2 contracts."""
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    facts = SchemeFactsStore.model_validate_json((current_dir / "scheme_facts.json").read_text(encoding="utf-8"))
    manifest = CorpusManifest.model_validate_json((current_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    assert len(facts.schemes) == 5
    assert len(manifest.documents) >= 25

    with (current_dir / "bm25_index.pkl").open("rb") as fh:
        bm25_payload = pickle.load(fh)
    chunks = [DocumentChunk.model_validate(c) for c in bm25_payload["chunks"]]
    assert len(chunks) > 50
    assert all(c.is_indexable for c in chunks)
    assert all(not contains_performance_content(c.content_raw, c.metadata.section_path) for c in chunks)

    client = chromadb.PersistentClient(path=str(current_dir / "chroma"))
    try:
        col = client.get_collection(name=CHROMA_COLLECTION_NAME)
        assert col.count() == len(chunks)
    finally:
        from ingest.run_pipeline import _close_chroma_client

        _close_chroma_client(client)
