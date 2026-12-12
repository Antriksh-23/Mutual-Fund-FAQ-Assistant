"""Phase 6 unit and integration tests for pipeline orchestration, discovery,
conditional refresh, Golden Eval Gate, snapshot hot-reload, and freshness health.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from datetime import date
from pathlib import Path

import chromadb
import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import _evaluate_health, create_app, reload_pipeline_on_app
from app.rag.llm_client import MockLLMClient
from app.schemas import (
    CorpusManifest,
    CorpusPillar,
    DocumentManifestEntry,
    OrchestrationRunRecord,
    SchemeAttribute,
    SchemeAttributes,
    SchemeFactsStore,
    SchemeRecord,
    SourceType,
)
from app.settings import Settings, load_all_configs
from ingest.discover import (
    apply_discovered_updates,
    detect_upstream_changes,
    discover_hdfc_document_updates,
    extract_allowlisted_pdf_links,
)
from ingest.fetch import FetchManifest, FetchedArtifact
from ingest.orchestrate import (
    ORCHESTRATION_HISTORY_FILENAME,
    EvalGateError,
    orchestrate_refresh,
)
from ingest.run_pipeline import (
    CHROMA_COLLECTION_NAME,
    CURRENT_POINTER_FILENAME,
    _close_chroma_client,
    promote_snapshot_atomically,
)
from tests.eval_golden_qa import GoldenEvalReport


def _dummy_embed_fn(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * 8
        for idx, ch in enumerate(text.encode("utf-8")):
            vec[idx % 8] += (ch % 31) + 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def _write_minimal_configs(config_dir: Path, *, scheme_count: int = 1) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    all_schemes = [
        (
            "hdfc_mid_cap_direct_growth",
            "HDFC Mid Cap Fund - Direct Plan - Growth",
            ["hdfc mid cap", "hdfc-mid-cap-fund-direct-growth"],
            "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            "Mid Cap Fund",
            "https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-fund/direct",
            "https://files.hdfcfund.com/s3fs-public/SID/2026-11/SID_HDFC%20Mid%20Cap%20Fund.pdf",
            "https://files.hdfcfund.com/s3fs-public/KIM/2026-11/KIM_HDFC%20Mid%20Cap%20Fund.pdf",
        ),
        (
            "hdfc_small_cap_direct_growth",
            "HDFC Small Cap Fund - Direct Plan - Growth",
            ["hdfc small cap", "hdfc-small-cap-fund-direct-growth"],
            "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth",
            "Small Cap Fund",
            "https://www.hdfcfund.com/explore/mutual-funds/hdfc-small-cap-fund/direct",
            "https://files.hdfcfund.com/s3fs-public/SID/2026-11/SID_HDFC%20Small%20Cap%20Fund.pdf",
            "https://files.hdfcfund.com/s3fs-public/KIM/2026-11/KIM_HDFC%20Small%20Cap%20Fund.pdf",
        ),
        (
            "hdfc_large_cap_direct_growth",
            "HDFC Large Cap Fund - Direct Plan - Growth",
            ["hdfc large cap", "hdfc-large-cap-fund-direct-growth"],
            "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
            "Large Cap Fund",
            "https://www.hdfcfund.com/explore/mutual-funds/hdfc-large-cap-fund/direct",
            "https://files.hdfcfund.com/s3fs-public/SID/2026-11/SID_HDFC%20Large%20Cap%20Fund.pdf",
            "https://files.hdfcfund.com/s3fs-public/KIM/2026-11/KIM_HDFC%20Large%20Cap%20Fund.pdf",
        ),
        (
            "hdfc_silver_etf_fof_direct_growth",
            "HDFC Silver ETF Fund of Fund - Direct Plan - Growth",
            ["hdfc silver etf fof", "hdfc-silver-etf-fof-direct-growth"],
            "https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth",
            "Fund of Fund (Domestic)",
            "https://www.hdfcfund.com/explore/mutual-funds/hdfc-silver-etf-fund-fund/direct",
            "https://files.hdfcfund.com/s3fs-public/SID/2026-11/SID_HDFC%20Silver%20ETF%20FoF.pdf",
            "https://files.hdfcfund.com/s3fs-public/KIM/2026-11/KIM_HDFC%20Silver%20ETF%20FoF.pdf",
        ),
        (
            "hdfc_multi_cap_direct_growth",
            "HDFC Multi Cap Fund - Direct Plan - Growth",
            ["hdfc multi cap", "hdfc-multi-cap-fund-direct-growth"],
            "https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth",
            "Multi Cap Fund",
            "https://www.hdfcfund.com/explore/mutual-funds/hdfc-multi-cap-fund/direct",
            "https://files.hdfcfund.com/s3fs-public/SID/2026-11/SID_HDFC%20Multi%20Cap%20Fund.pdf",
            "https://files.hdfcfund.com/s3fs-public/KIM/2026-11/KIM_HDFC%20Multi%20Cap%20Fund.pdf",
        ),
    ]
    schemes_yaml = {
        "amc": "HDFC Mutual Fund",
        "schemes": [
            {
                "scheme_id": sid,
                "canonical_name": name,
                "aliases": aliases,
                "groww_reference_url": groww_url,
                "category": cat,
                "is_elss": False,
                "official_urls": {
                    "scheme_page": page_url,
                    "factsheet_pdf": "https://files.hdfcfund.com/s3fs-public/2026-11/HDFC%20MF%20Factsheet.pdf",
                    "sid_pdf": sid_url,
                    "kim_pdf": kim_url,
                },
            }
            for sid, name, aliases, groww_url, cat, page_url, sid_url, kim_url in all_schemes[:scheme_count]
        ],
    }
    sources_yaml = {
        "consolidated_factsheet_url": "https://files.hdfcfund.com/s3fs-public/2026-11/HDFC%20MF%20Factsheet.pdf",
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
        "example_questions": [
            "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
            "What is the exit load of HDFC Mid Cap Fund?",
            "How can I download my capital gains statement?",
        ],
        "advisory_refusal": {
            "body": "I cannot provide investment advice. Please refer to official investor education.",
            "citation_label": "SEBI Investor Portal",
            "citation_url_key": "advisory",
            "citation_url": "https://investor.sebi.gov.in/understanding_mf.html",
        },
        "performance_factsheet_only": {
            "body": "I cannot calculate returns or compare performance. Please check the official factsheet.",
            "citation_label": "HDFC Monthly Factsheet",
            "citation_url": "https://files.hdfcfund.com/s3fs-public/2026-11/HDFC%20MF%20Factsheet.pdf",
        },
        "pii_blocked": {
            "body": "Please do not share PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.",
            "citation_label": "SEBI Investor Charter",
            "citation_url_key": "pii_privacy",
            "citation_url": "https://investor.sebi.gov.in/Investor-charter.html",
        },
        "out_of_scope": {
            "body": "This assistant only covers supported HDFC Direct-Growth schemes and general MF rules.",
            "citation_label": "HDFC Schemes Directory",
            "citation_url": "https://www.hdfcfund.com/explore/mutual-funds",
        },
        "scheme_ambiguity": {
            "body": "Please specify which supported HDFC Mutual Fund scheme you are asking about.",
            "citation_label": "HDFC Schemes Directory",
            "citation_url": "https://www.hdfcfund.com/explore/mutual-funds",
        },
        "low_confidence_abstain": {
            "body": "I could not verify that detail in the official corpus.",
            "citation_label": "HDFC Schemes Directory",
            "citation_url": "https://www.hdfcfund.com/explore/mutual-funds",
        },
    }
    (config_dir / "schemes.yaml").write_text(yaml.safe_dump(schemes_yaml, sort_keys=False), encoding="utf-8")
    (config_dir / "sources.yaml").write_text(yaml.safe_dump(sources_yaml, sort_keys=False), encoding="utf-8")
    (config_dir / "templates.yaml").write_text(yaml.safe_dump(templates_yaml, sort_keys=False), encoding="utf-8")


def _write_staged_snapshot_files(
    staging_dir: Path,
    *,
    config_dir: Path,
    snapshot_id: str,
    snapshot_date: str,
    ter_value: str,
) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_all_configs(config_dir)
    scheme = cfg.schemes.schemes[0]

    def _attr(val: str) -> SchemeAttribute:
        return SchemeAttribute(
            value=val,
            source_url=scheme.official_urls.factsheet_pdf,
            source_doc_title="HDFC Mutual Fund Monthly Factsheet",
            source_as_of_date=snapshot_date,
        )

    facts = SchemeFactsStore(
        snapshot_id=snapshot_id,
        snapshot_date=snapshot_date,
        schemes={
            s.scheme_id: SchemeRecord(
                **s.model_dump(),
                attributes=SchemeAttributes(
                    expense_ratio_direct=_attr(ter_value),
                    exit_load=_attr("1.00% if redeemed within 1 year"),
                    min_sip_amount=_attr("Rs. 100"),
                    riskometer=_attr("Very High Risk"),
                    benchmark_index=_attr("Nifty Midcap 150 (TRI)"),
                ),
            )
            for s in cfg.schemes.schemes
        },
    )
    manifest = CorpusManifest(
        snapshot_id=snapshot_id,
        snapshot_date=snapshot_date,
        documents=[
            DocumentManifestEntry(
                source_url=scheme.official_urls.factsheet_pdf,
                source_as_of_date=snapshot_date,
                sha256="a" * 64,
                source_type=SourceType.FACTSHEET,
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                scheme_id=scheme.scheme_id,
                title="HDFC Monthly Factsheet",
                http_status=200,
                fetched_at="2026-12-12T00:00:00+00:00",
                local_path=None,
            )
        ],
        consolidated_factsheet_url=cfg.sources.consolidated_factsheet_url,
        schemes_directory_url=cfg.sources.hdfc_schemes_directory_url,
        educational_urls=cfg.sources.educational_urls,
    )
    (staging_dir / "scheme_facts.json").write_text(facts.model_dump_json(indent=2), encoding="utf-8")
    (staging_dir / "corpus_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # Populate minimal non-empty BM25 + Chroma artifacts
    from app.schemas import ChunkMetadata, DocumentChunk, PlanScope, TopicTag

    chunk = DocumentChunk(
        metadata=ChunkMetadata(
            corpus_pillar=CorpusPillar.REGULATORY_AMFI_SEBI,
            scheme_id=None,
            plan_scope=PlanScope.GENERAL,
            topic_tags=[TopicTag.ELSS_LOCK_IN],
            source_domain="sebi.gov.in",
            source_url="https://investor.sebi.gov.in/elss.html",
            source_type=SourceType.SEBI_CIRCULAR,
            source_as_of_date=snapshot_date,
            section_path="ELSS",
        ),
        content_raw="ELSS mutual funds have a statutory lock-in period of 3 years.",
        content_prefixed=f"[SEBI | ELSS | Source Date: {snapshot_date}] ELSS mutual funds have a statutory lock-in period of 3 years.",
    )
    from ingest.run_pipeline import build_bm25_index, build_chroma_index

    build_bm25_index([chunk], snapshot_id=snapshot_id, dest_path=staging_dir / "bm25_index.pkl")
    build_chroma_index(
        [chunk],
        chroma_dir=staging_dir / "chroma",
        embed_fn=_dummy_embed_fn,
        collection_name=CHROMA_COLLECTION_NAME,
    )


def _create_raw_manifest_fixture(
    tmp_path: Path,
    config_dir: Path,
) -> Path:
    """Create minimal valid local raw HTML/PDF artifacts and `fetch_manifest.json`."""
    import fitz

    cfg = load_all_configs(config_dir)
    scheme = cfg.schemes.schemes[0]
    raw_dir = tmp_path / "raw" / "run1"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create a real minimal PDF via PyMuPDF containing all 5 Tier A fields in HDFC format
    pdf_path = raw_dir / "factsheet.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (40, 60),
        "\n".join(
            [
                "HDFC Mid Cap Fund",
                "HDFC Mutual Fund Monthly Factsheet",
                "As on October 31, 2026",
                "EXPENSE RATIO",
                "Regular: 1.38% | Direct: 0.70%",
                "LOAD STRUCTURE",
                "Exit Load of 1.00% is payable if Units are",
                "redeemed / switched-out within 1 year from the",
                "date of allotment. No Exit Load is payable",
                "after 1 year from the date of allotment.",
                "MINIMUM INVESTMENT",
                "SIP Amount | Rs. 100 and any amount thereafter.",
                "Major Changes w.r.t previous month",
                "Risk-o-meter",
                "Direct Very High Very High",
                "#Benchmark Name Nifty Midcap 150 (TRI)",
            ]
        ),
    )
    doc.save(str(pdf_path))
    doc.close()

    sid_path = raw_dir / "sid.pdf"
    sid_doc = fitz.open()
    sid_page = sid_doc.new_page()
    sid_page.insert_text(
        (40, 60),
        "\n".join(
            [
                "Scheme Information Document dated November 25, 2026",
                "HDFC Mid Cap Fund",
                "Benchmark (Total Return Index)",
                "The benchmark of the scheme is Nifty Midcap 150 (TRI).",
                "C. Load Structure",
                "Exit Load of 1.00% is payable if Units are",
                "redeemed / switched-out within 1 year from the",
                "date of allotment. No Exit Load is payable",
                "after 1 year from the date of allotment.",
            ]
        ),
    )
    sid_doc.save(str(sid_path))
    sid_doc.close()

    kim_path = raw_dir / "kim.pdf"
    kim_path.write_bytes(sid_path.read_bytes())

    elss_html = raw_dir / "elss.html"
    elss_html.write_text(
        "<html><body><h1>ELSS Lock-in</h1><p>Equity Linked Savings Schemes (ELSS) carry a mandatory statutory lock-in period of 3 years from allotment.</p></body></html>",
        encoding="utf-8",
    )
    cas_html = raw_dir / "cas.html"
    cas_html.write_text(
        "<html><body><h1>Download Consolidated Account Statement (CAS)</h1><p>Investors can download their CAS and capital gains statement via AMFI or MFCentral portals.</p></body></html>",
        encoding="utf-8",
    )
    edu_html = raw_dir / "edu.html"
    edu_html.write_text(
        "<html><body><h1>Investor Education</h1><p>Mutual fund investments are subject to market risks. Read scheme documents carefully.</p></body></html>",
        encoding="utf-8",
    )

    def _artifact(
        *,
        source_id: str,
        title: str,
        url: str,
        kind: str,
        pillar: str,
        source_type: str,
        scheme_ids: list[str],
        topic_tags: list[str],
        path: Path,
        fallback_date: str | None = None,
        consolidated: bool = False,
    ) -> FetchedArtifact:
        data = path.read_bytes()
        return FetchedArtifact(
            source_id=source_id,
            title=title,
            source_url=url,
            expected_kind=kind,  # type: ignore[arg-type]
            corpus_pillar=pillar,
            source_type=source_type,
            scheme_ids=scheme_ids,
            topic_tags=topic_tags,
            fallback_as_of_date=fallback_date,
            is_consolidated_factsheet=consolidated,
            http_status=200,
            content_type="application/pdf" if kind == "pdf" else "text/html",
            last_modified=None,
            etag=None,
            fetched_at="2026-12-12T00:00:00+00:00",
            sha256=hashlib.sha256(data).hexdigest(),
            byte_length=len(data),
            local_path=str(path),
        )

    artifacts = [
        _artifact(
            source_id="hdfc_consolidated_factsheet",
            title="HDFC Monthly Factsheet",
            url=scheme.official_urls.factsheet_pdf,
            kind="pdf",
            pillar="scheme_doc",
            source_type="factsheet",
            scheme_ids=[scheme.scheme_id],
            topic_tags=["expense_ratio", "exit_load", "min_sip", "riskometer", "benchmark"],
            path=pdf_path,
            fallback_date="2026-10-31",
            consolidated=True,
        ),
        _artifact(
            source_id=f"{scheme.scheme_id}_sid",
            title="SID",
            url=scheme.official_urls.sid_pdf,
            kind="pdf",
            pillar="scheme_doc",
            source_type="sid",
            scheme_ids=[scheme.scheme_id],
            topic_tags=["expense_ratio", "exit_load", "min_sip", "riskometer", "benchmark"],
            path=sid_path,
            fallback_date="2026-11-25",
        ),
        _artifact(
            source_id=f"{scheme.scheme_id}_kim",
            title="KIM",
            url=scheme.official_urls.kim_pdf,
            kind="pdf",
            pillar="scheme_doc",
            source_type="kim",
            scheme_ids=[scheme.scheme_id],
            topic_tags=["expense_ratio", "exit_load", "min_sip", "riskometer", "benchmark"],
            path=kim_path,
            fallback_date="2026-11-25",
        ),
        _artifact(
            source_id="sebi_elss_guide",
            title="SEBI ELSS",
            url="https://investor.sebi.gov.in/elss.html",
            kind="html",
            pillar="regulatory_amfi_sebi",
            source_type="sebi_circular",
            scheme_ids=[],
            topic_tags=["elss_lock_in", "investor_education"],
            path=elss_html,
            fallback_date="2026-02-19",
        ),
        _artifact(
            source_id="amfi_download_cas",
            title="AMFI CAS",
            url="https://www.amfiindia.com/online-center/download-cas",
            kind="html",
            pillar="service_guide",
            source_type="amfi_guide",
            scheme_ids=[],
            topic_tags=["statements_capital_gains"],
            path=cas_html,
            fallback_date="2025-12-31",
        ),
        _artifact(
            source_id="edu_advisory",
            title="SEBI Edu",
            url="https://investor.sebi.gov.in/understanding_mf.html",
            kind="html",
            pillar="regulatory_amfi_sebi",
            source_type="sebi_circular",
            scheme_ids=[],
            topic_tags=["investor_education"],
            path=edu_html,
            fallback_date="2026-02-19",
        ),
    ]
    fm = FetchManifest(
        run_id="run1",
        fetched_at="2026-12-12T00:00:00+00:00",
        raw_dir=str(raw_dir),
        artifacts=artifacts,
    )
    fm_path = raw_dir / "fetch_manifest.json"
    fm_path.write_text(json.dumps(fm.to_json_dict(), indent=2), encoding="utf-8")
    return fm_path


# ---------------------------------------------------------------------------
# 1. Source Discovery & Change Detection Tests
# ---------------------------------------------------------------------------


def test_extract_allowlisted_pdf_links_filters_denylist_and_non_pdfs(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir)
    configs = load_all_configs(cfg_dir)

    html = """
    <html><body>
      <a href="https://groww.in/files/factsheet-2026-12.pdf">Groww Mirror</a>
      <a href="https://www.valueresearchonline.com/hdfc.pdf">VR Mirror</a>
      <a href="https://www.hdfcfund.com/explore/mutual-funds">HTML Page</a>
      <a href="/s3fs-public/2026-12/HDFC%20MF%20Factsheet%20-%2030th%20Nov%202026.pdf">Monthly Factsheet Nov 2026</a>
      <a href="https://files.hdfcfund.com/s3fs-public/SID/2026-12/SID_HDFC%20Mid%20Cap%20Fund.pdf">SID HDFC Mid Cap</a>
    </body></html>
    """
    links = extract_allowlisted_pdf_links(
        html,
        "https://files.hdfcfund.com/disclosures",
        configs.sources,
    )
    urls = [u for u, _ in links]
    assert len(urls) == 2
    assert "https://files.hdfcfund.com/s3fs-public/2026-12/HDFC%20MF%20Factsheet%20-%2030th%20Nov%202026.pdf" in urls
    assert "https://files.hdfcfund.com/s3fs-public/SID/2026-12/SID_HDFC%20Mid%20Cap%20Fund.pdf" in urls


def test_discover_hdfc_updates_and_apply_to_yaml(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir)
    configs = load_all_configs(cfg_dir)

    new_factsheet = "https://files.hdfcfund.com/s3fs-public/2026-12/HDFC%20MF%20Factsheet%20-%2030th%20Nov%202026.pdf"
    new_sid = "https://files.hdfcfund.com/s3fs-public/SID/2026-12/SID_HDFC%20Mid%20Cap%20Fund.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == configs.sources.hdfc_schemes_directory_url:
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    f'<html><body>'
                    f'<a href="{new_factsheet}">HDFC MF Factsheet Nov 2026</a>'
                    f'<a href="https://groww.in/mutual-funds/factsheet.pdf">Decoy</a>'
                    f'</body></html>'
                ),
            )
        if url == configs.schemes.schemes[0].official_urls.scheme_page:
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=f'<html><body><a href="{new_sid}">SID HDFC Mid Cap Fund</a></body></html>',
            )
        if url in {new_factsheet, new_sid}:
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.7\n%mock\n",
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        candidates = discover_hdfc_document_updates(configs, client=client)

    candidate_urls = {c.candidate_url for c in candidates}
    assert candidate_urls == {new_factsheet, new_sid}

    # Dry run does not mutate config files
    dry_count = apply_discovered_updates(cfg_dir, candidates, dry_run=True)
    assert dry_count == 2
    assert load_all_configs(cfg_dir).sources.consolidated_factsheet_url != new_factsheet

    # Real apply writes valid YAML validated against Pydantic models
    applied = apply_discovered_updates(cfg_dir, candidates, dry_run=False)
    assert applied == 2
    reloaded = load_all_configs(cfg_dir)
    assert reloaded.sources.consolidated_factsheet_url == new_factsheet
    assert reloaded.schemes.schemes[0].official_urls.factsheet_pdf == new_factsheet
    assert reloaded.schemes.schemes[0].official_urls.sid_pdf == new_sid


def test_detect_upstream_changes_etag_and_sha256(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir)
    configs = load_all_configs(cfg_dir)

    from ingest.fetch import collect_crawl_sources

    specs = collect_crawl_sources(configs)
    body_bytes = b"%PDF-1.7\nsame\n"
    same_sha = hashlib.sha256(body_bytes).hexdigest()

    manifest = CorpusManifest(
        snapshot_id="snap1",
        snapshot_date="2026-11-25",
        documents=[
            DocumentManifestEntry(
                source_url=spec.url,
                source_as_of_date="2026-11-25",
                sha256=same_sha,
                source_type=spec.source_type,
                corpus_pillar=spec.corpus_pillar,
                title=spec.title,
                http_status=200,
                fetched_at="2026-12-12T00:00:00+00:00",
            )
            for spec in specs
        ],
        consolidated_factsheet_url=configs.sources.consolidated_factsheet_url,
        schemes_directory_url=configs.sources.hdfc_schemes_directory_url,
        educational_urls=configs.sources.educational_urls,
    )
    prev_fetch = FetchManifest(
        run_id="snap1",
        fetched_at="2026-12-12T00:00:00+00:00",
        raw_dir="raw",
        artifacts=[
            FetchedArtifact(
                source_id=spec.source_id,
                title=spec.title,
                source_url=spec.url,
                expected_kind=spec.expected_kind,
                corpus_pillar=spec.corpus_pillar.value,
                source_type=spec.source_type.value,
                scheme_ids=[],
                topic_tags=[],
                fallback_as_of_date=None,
                is_consolidated_factsheet=False,
                http_status=200,
                content_type="application/pdf",
                last_modified=None,
                etag=f'"etag-{idx}"',
                fetched_at="2026-12-12T00:00:00+00:00",
                sha256=same_sha,
                byte_length=len(body_bytes),
                local_path="dummy",
            )
            for idx, spec in enumerate(specs)
        ],
    )
    etag_by_url = {art.source_url: art.etag for art in prev_fetch.artifacts}

    def unchanged_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"etag": etag_by_url[str(request.url)] or ""})

    with httpx.Client(transport=httpx.MockTransport(unchanged_handler)) as client:
        res_same = detect_upstream_changes(
            configs,
            manifest,
            previous_fetch_manifest=prev_fetch,
            client=client,
        )
    assert res_same.has_changes is False
    assert len(res_same.unchanged_urls) == len(specs)

    changed_target = specs[0].url

    def changed_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == changed_target:
            if request.method == "HEAD":
                return httpx.Response(200, headers={"etag": '"new-etag"'})
            return httpx.Response(200, content=b"%PDF-1.7\nupdated-content\n")
        return httpx.Response(200, headers={"etag": etag_by_url[url] or ""})

    with httpx.Client(transport=httpx.MockTransport(changed_handler)) as client:
        res_diff = detect_upstream_changes(
            configs,
            manifest,
            previous_fetch_manifest=prev_fetch,
            client=client,
        )
    assert res_diff.has_changes is True
    assert res_diff.changed_urls == [changed_target]


# ---------------------------------------------------------------------------
# 2. Staged Eval-Gated Orchestrator Tests
# ---------------------------------------------------------------------------


def test_orchestrate_skips_unchanged_without_rebuild(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir)
    snap_root = tmp_path / "snapshot"
    staging_v1 = snap_root / "_staging_20261101T000000Z"
    _write_staged_snapshot_files(
        staging_v1,
        config_dir=cfg_dir,
        snapshot_id="20261101T000000Z",
        snapshot_date="2026-10-31",
        ter_value="0.70%",
    )
    promote_snapshot_atomically(
        staging_dir=staging_v1,
        snapshot_root=snap_root,
        snapshot_id="20261101T000000Z",
    )

    from ingest.fetch import collect_crawl_sources

    configs = load_all_configs(cfg_dir)
    specs = collect_crawl_sources(configs)
    same_sha = "b" * 64

    # Replace active manifest with matching SHA-256 across all configured sources
    cur_manifest_path = snap_root / "current" / "corpus_manifest.json"
    cur_manifest = CorpusManifest(
        snapshot_id="20261101T000000Z",
        snapshot_date="2026-10-31",
        documents=[
            DocumentManifestEntry(
                source_url=spec.url,
                source_as_of_date="2026-10-31",
                sha256=same_sha,
                source_type=spec.source_type,
                corpus_pillar=spec.corpus_pillar,
                title=spec.title,
                http_status=200,
                fetched_at="2026-12-12T00:00:00+00:00",
            )
            for spec in specs
        ],
        consolidated_factsheet_url=configs.sources.consolidated_factsheet_url,
        schemes_directory_url=configs.sources.hdfc_schemes_directory_url,
        educational_urls=configs.sources.educational_urls,
    )
    cur_manifest_path.write_text(cur_manifest.model_dump_json(indent=2), encoding="utf-8")

    def same_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(405)
        return httpx.Response(200, content=b"same-bytes")

    # Align sha256 to b"same-bytes"
    real_sha = hashlib.sha256(b"same-bytes").hexdigest()
    for doc in cur_manifest.documents:
        doc.sha256 = real_sha
    cur_manifest_path.write_text(cur_manifest.model_dump_json(indent=2), encoding="utf-8")

    eval_called = False

    def should_not_run(**_: object) -> GoldenEvalReport:
        nonlocal eval_called
        eval_called = True
        return GoldenEvalReport(total_cases=1, factual_passed=1, compliance_passed=1, llm_calls=0, tier_a_zero_llm_queries=1)

    settings = Settings(_env_file=None, config_dir=cfg_dir, snapshot_dir=snap_root / "current")
    with httpx.Client(transport=httpx.MockTransport(same_handler)) as client:
        outcome = orchestrate_refresh(
            config_dir=cfg_dir,
            snapshot_root_dir=snap_root,
            http_client=client,
            eval_fn=should_not_run,
            settings=settings,
        )

    assert outcome.record.status == "skipped_unchanged"
    assert outcome.promoted_dir is None
    assert eval_called is False
    assert (snap_root / ORCHESTRATION_HISTORY_FILENAME).is_file()


def test_orchestrate_eval_gate_blocks_bad_staging_and_promotes_good_staging(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir)
    snap_root = tmp_path / "snapshot"
    raw_manifest = _create_raw_manifest_fixture(tmp_path, cfg_dir)

    # Seed existing active snapshot first
    st_old = snap_root / "_staging_20261101T000000Z"
    _write_staged_snapshot_files(
        st_old,
        config_dir=cfg_dir,
        snapshot_id="20261101T000000Z",
        snapshot_date="2026-10-31",
        ter_value="0.72%",
    )
    promote_snapshot_atomically(
        staging_dir=st_old,
        snapshot_root=snap_root,
        snapshot_id="20261101T000000Z",
    )

    settings = Settings(_env_file=None, config_dir=cfg_dir, snapshot_dir=snap_root / "current")

    def failing_eval(**_: object) -> GoldenEvalReport:
        return GoldenEvalReport(
            total_cases=50,
            factual_passed=40,  # 80.0% < 98.0%
            compliance_passed=50,
            llm_calls=0,
            tier_a_zero_llm_queries=40,
        )

    with pytest.raises(EvalGateError, match="failed Golden Eval Gate"):
        orchestrate_refresh(
            config_dir=cfg_dir,
            snapshot_root_dir=snap_root,
            raw_manifest_path=raw_manifest,
            snapshot_id="20261212T010000Z",
            embed_fn=_dummy_embed_fn,
            eval_fn=failing_eval,
            settings=settings,
        )

    # Active snapshot remained untouched and staging dir was cleaned up
    assert (snap_root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "20261101T000000Z"
    assert not (snap_root / "_staging_20261212T010000Z").exists()

    # Now run with passing eval gate and reload callback verification
    reload_urls_called: list[str] = []

    def passing_eval(**kwargs: object) -> GoldenEvalReport:
        assert Path(str(kwargs["snapshot_dir"])).name == "_staging_20261212T020000Z"
        return GoldenEvalReport(
            total_cases=48,
            factual_passed=48,
            compliance_passed=48,
            llm_calls=4,
            tier_a_zero_llm_queries=25,
        )

    import ingest.orchestrate as orch_mod

    orig_notify = orch_mod._notify_api_reload
    try:
        orch_mod._notify_api_reload = lambda url, **kw: reload_urls_called.append(url) or True  # type: ignore[assignment]
        outcome = orchestrate_refresh(
            config_dir=cfg_dir,
            snapshot_root_dir=snap_root,
            raw_manifest_path=raw_manifest,
            snapshot_id="20261212T020000Z",
            embed_fn=_dummy_embed_fn,
            eval_fn=passing_eval,
            reload_url="http://127.0.0.1:8000/api/admin/reload",
            settings=settings,
        )
    finally:
        orch_mod._notify_api_reload = orig_notify

    assert outcome.record.status == "promoted"
    assert outcome.record.golden_factual_accuracy_pct == 100.0
    assert outcome.record.golden_compliance_rate_pct == 100.0
    assert outcome.reload_triggered is True
    assert reload_urls_called == ["http://127.0.0.1:8000/api/admin/reload"]
    assert (snap_root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8").strip() == "20261212T020000Z"

    # Verify zero-PII JSONL telemetry recorded both outcomes
    history_lines = (snap_root / ORCHESTRATION_HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(history_lines) == 2
    rec1 = OrchestrationRunRecord.model_validate_json(history_lines[0])
    rec2 = OrchestrationRunRecord.model_validate_json(history_lines[1])
    assert rec1.status == "failed_eval_gate"
    assert rec2.status == "promoted"


# ---------------------------------------------------------------------------
# 3. FastAPI Freshness Health & Zero-Downtime Hot-Reload Tests
# ---------------------------------------------------------------------------


def test_health_freshness_status_fresh_vs_stale(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir, scheme_count=5)
    snap_root = tmp_path / "snapshot"
    st = snap_root / "_staging_snap1"
    _write_staged_snapshot_files(
        st,
        config_dir=cfg_dir,
        snapshot_id="snap1",
        snapshot_date="2026-10-31",
        ter_value="0.70%",
    )
    cur_dir = promote_snapshot_atomically(
        staging_dir=st,
        snapshot_root=snap_root,
        snapshot_id="snap1",
    )

    from app.rag.pipeline import MutualFundFAQPipeline

    settings = Settings(_env_file=None, config_dir=cfg_dir, snapshot_dir=cur_dir, llm_provider="mock")
    pipe = MutualFundFAQPipeline.from_snapshot(
        snapshot_dir=cur_dir,
        config_dir=cfg_dir,
        settings=settings,
        llm_client=MockLLMClient(),
        embed_fn=_dummy_embed_fn,
    )
    try:
        fresh = _evaluate_health(
            pipe,
            pipe.configs,
            None,
            max_age_days=40,
            today=date(2026, 11, 20),
        )
        assert fresh.status == "ok"
        assert fresh.snapshot_date == "2026-10-31"
        assert fresh.snapshot_age_days == 20
        assert fresh.freshness_status == "fresh"

        stale = _evaluate_health(
            pipe,
            pipe.configs,
            None,
            max_age_days=40,
            today=date(2026, 12, 20),
        )
        assert stale.status == "ok"
        assert stale.snapshot_age_days == 50
        assert stale.freshness_status == "stale"
    finally:
        pipe.close()


def test_admin_reload_auth_and_zero_downtime_hot_reload(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    _write_minimal_configs(cfg_dir, scheme_count=5)
    snap_root = tmp_path / "snapshot"

    st1 = snap_root / "_staging_20261101T000000Z"
    _write_staged_snapshot_files(
        st1,
        config_dir=cfg_dir,
        snapshot_id="20261101T000000Z",
        snapshot_date="2026-10-31",
        ter_value="0.70%",
    )
    cur_dir = promote_snapshot_atomically(
        staging_dir=st1,
        snapshot_root=snap_root,
        snapshot_id="20261101T000000Z",
    )

    # Without admin token, /api/admin/reload returns 503
    disabled_app = create_app(
        settings=Settings(
            _env_file=None,
            config_dir=cfg_dir,
            snapshot_dir=cur_dir,
            llm_provider="mock",
            enable_snapshot_hot_reload=False,
        ),
        llm_client=MockLLMClient(),
        embed_fn=_dummy_embed_fn,
    )
    with TestClient(disabled_app) as client:
        assert client.post("/api/admin/reload").status_code == 503

    # With admin token, test auth + pointer-driven hot reload + live query update
    settings = Settings(
        _env_file=None,
        config_dir=cfg_dir,
        snapshot_dir=cur_dir,
        llm_provider="mock",
        enable_snapshot_hot_reload=False,
        admin_reload_token="super-secret-token",
    )
    app = create_app(settings=settings, llm_client=MockLLMClient(), embed_fn=_dummy_embed_fn)
    with TestClient(app) as client:
        assert client.post("/api/admin/reload").status_code == 403
        assert client.post("/api/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 403

        r1 = client.post("/api/chat", json={"query": "What is the expense ratio of HDFC Mid Cap Fund?"})
        assert r1.status_code == 200
        assert "0.70%" in " ".join(r1.json()["answer_sentences"])

        # Pointer check is a no-op before a new snapshot is promoted
        no_op = reload_pipeline_on_app(app, force=False)
        assert no_op.reloaded is False

        # Promote v2 snapshot while server stays running (active pipeline uses immutable v1 dir!)
        st2 = snap_root / "_staging_20261201T000000Z"
        _write_staged_snapshot_files(
            st2,
            config_dir=cfg_dir,
            snapshot_id="20261201T000000Z",
            snapshot_date="2026-11-30",
            ter_value="0.65%",
        )
        promote_snapshot_atomically(
            staging_dir=st2,
            snapshot_root=snap_root,
            snapshot_id="20261201T000000Z",
        )

        # Automatic pointer-change hot reload (force=False) swaps without downtime
        auto_res = reload_pipeline_on_app(app, force=False)
        assert auto_res.reloaded is True
        assert auto_res.snapshot_id == "20261201T000000Z"

        # Subsequent admin reload endpoint succeeds with valid token too
        reload_resp = client.post(
            "/api/admin/reload",
            headers={"X-Admin-Token": "super-secret-token"},
        )
        assert reload_resp.status_code == 200
        rdata = reload_resp.json()
        assert rdata["reloaded"] is True
        assert rdata["snapshot_id"] == "20261201T000000Z"
        assert rdata["snapshot_date"] == "2026-11-30"

        health = client.get("/api/health").json()
        assert health["snapshot_id"] == "20261201T000000Z"
        assert health["snapshot_date"] == "2026-11-30"

        r2 = client.post("/api/chat", json={"query": "What is the expense ratio of HDFC Mid Cap Fund?"})
        assert r2.status_code == 200
        assert "0.65%" in " ".join(r2.json()["answer_sentences"])
