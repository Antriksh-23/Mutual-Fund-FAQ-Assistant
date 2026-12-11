"""Phase 3 unit and integration tests for the 5-Gate Guardrails & RAG Core (`app/guardrails/*`, `app/rag/*`)."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import chromadb
import pytest

from app.guardrails.pii_firewall import (
    detect_pii_category,
    inspect_query_for_pii,
    is_valid_verhoeff,
)
from app.guardrails.router import route_query
from app.guardrails.validator import (
    split_sentences_finance_aware,
    strip_urls_and_footers,
    validate_and_format_response,
)
from app.rag.entities import resolve_entities
from app.rag.generator import generate_grounded_draft
from app.rag.llm_client import LLMClient, LLMClientError, MockLLMClient, OllamaLLMClient, build_llm_client
from app.rag.pipeline import MutualFundFAQPipeline
from app.rag.retriever import HybridRetriever
from app.schemas import (
    ChunkMetadata,
    CorpusManifest,
    CorpusPillar,
    DocumentChunk,
    DocumentManifestEntry,
    PIICategory,
    PlanScope,
    QueryRoute,
    SchemeAttribute,
    SchemeAttributeKey,
    SchemeAttributes,
    SchemeFactsStore,
    SchemeRecord,
    SourceType,
    TopicTag,
    is_allowlisted_domain,
)
from app.settings import PROJECT_ROOT, Settings, load_all_configs
from ingest.run_pipeline import CHROMA_COLLECTION_NAME, _close_chroma_client, tokenize_financial_text


# ---------------------------------------------------------------------------
# Helpers for deterministic unit tests without external model/network calls
# ---------------------------------------------------------------------------


def _make_verhoeff_aadhaar(eleven_digits: str) -> str:
    """Compute a valid 12-digit Verhoeff number for test assertions."""
    from app.guardrails.pii_firewall import _VERHOEFF_D, _VERHOEFF_P

    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for idx, ch in enumerate(reversed(eleven_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    check = inv[c]
    return f"{eleven_digits}{check}"


def _build_tiny_snapshot(tmp_path: Path) -> tuple[Path, Any]:
    """Create a self-contained miniature snapshot for deterministic Gate 3/4/5 unit tests."""
    configs = load_all_configs()
    schemes = configs.schemes.schemes
    multi = next(s for s in schemes if s.scheme_id == "hdfc_multi_cap_direct_growth")
    mid = next(s for s in schemes if s.scheme_id == "hdfc_mid_cap_direct_growth")

    def _attr(val: str, url: str, title: str, dt: str, note: str | None = None) -> SchemeAttribute:
        return SchemeAttribute(
            value=val,
            note=note,
            source_url=url,
            source_doc_title=title,
            source_as_of_date=dt,
        )

    def _rec(scheme: Any, ter: str, reg_ter: str, exit_load: str, exit_url: str, exit_date: str) -> SchemeRecord:
        return SchemeRecord(
            **scheme.model_dump(),
            attributes=SchemeAttributes(
                expense_ratio_direct=_attr(
                    ter,
                    scheme.official_urls.factsheet_pdf,
                    "HDFC Mutual Fund Monthly Factsheet",
                    "2026-10-31",
                    note=f"Direct Plan TER; Regular Plan TER is {reg_ter}.",
                ),
                exit_load=_attr(exit_load, exit_url, "KIM", exit_date),
                min_sip_amount=_attr(
                    "Rs. 100 (Daily, Weekly & Monthly SIP)",
                    scheme.official_urls.factsheet_pdf,
                    "HDFC Mutual Fund Monthly Factsheet",
                    "2026-10-31",
                ),
                riskometer=_attr(
                    "Very High Risk",
                    scheme.official_urls.factsheet_pdf,
                    "HDFC Mutual Fund Monthly Factsheet",
                    "2026-10-31",
                ),
                benchmark_index=_attr(
                    "Nifty Benchmark (TRI)",
                    scheme.official_urls.sid_pdf,
                    "SID",
                    "2026-11-25",
                ),
            ),
        )

    facts_store = SchemeFactsStore(
        snapshot_id="test_snap",
        snapshot_date="2026-11-25",
        schemes={
            mid.scheme_id: _rec(
                mid,
                "0.70%",
                "1.26%",
                "1.00% within 1 year; Nil after 1 year.",
                mid.official_urls.kim_pdf,
                "2026-11-25",
            ),
            multi.scheme_id: _rec(
                multi,
                "0.83%",
                "1.66%",
                "1.00% within 30 days from allotment; Nil after 30 days.",
                multi.official_urls.kim_pdf,
                "2026-11-25",
            ),
        },
    )
    manifest = CorpusManifest(
        snapshot_id="test_snap",
        snapshot_date="2026-11-25",
        documents=[
            DocumentManifestEntry(
                source_url=multi.official_urls.factsheet_pdf,
                source_as_of_date="2026-10-31",
                sha256="a" * 64,
                source_type=SourceType.FACTSHEET,
                title="HDFC Mutual Fund Monthly Factsheet",
            ),
            DocumentManifestEntry(
                source_url=multi.official_urls.kim_pdf,
                source_as_of_date="2026-11-25",
                sha256="b" * 64,
                source_type=SourceType.KIM,
                title="KIM - HDFC Multi Cap Fund",
            ),
            DocumentManifestEntry(
                source_url=mid.official_urls.kim_pdf,
                source_as_of_date="2026-11-25",
                sha256="c" * 64,
                source_type=SourceType.KIM,
                title="KIM - HDFC Mid Cap Fund",
            ),
            DocumentManifestEntry(
                source_url=mid.official_urls.sid_pdf,
                source_as_of_date="2026-11-25",
                sha256="d" * 64,
                source_type=SourceType.SID,
                title="SID - HDFC Mid Cap Fund",
            ),
            DocumentManifestEntry(
                source_url=multi.official_urls.sid_pdf,
                source_as_of_date="2026-11-25",
                sha256="e" * 64,
                source_type=SourceType.SID,
                title="SID - HDFC Multi Cap Fund",
            ),
            DocumentManifestEntry(
                source_url="https://investor.sebi.gov.in/elss.html",
                source_as_of_date="2026-02-19",
                sha256="f" * 64,
                source_type=SourceType.SEBI_CIRCULAR,
                title="SEBI ELSS Guide",
            ),
            DocumentManifestEntry(
                source_url="https://www.amfiindia.com/online-center/download-cas",
                source_as_of_date="2025-12-31",
                sha256="1" * 64,
                source_type=SourceType.AMFI_GUIDE,
                title="AMFI Download CAS Guide",
            ),
            DocumentManifestEntry(
                source_url="https://investor.sebi.gov.in/understanding_mf.html",
                source_as_of_date="2026-02-19",
                sha256="2" * 64,
                source_type=SourceType.SEBI_CIRCULAR,
                title="SEBI Understanding MF",
            ),
            DocumentManifestEntry(
                source_url="https://investor.sebi.gov.in/Investor-charter.html",
                source_as_of_date="2026-02-19",
                sha256="3" * 64,
                source_type=SourceType.SEBI_CIRCULAR,
                title="SEBI Investor Charter",
            ),
        ],
        consolidated_factsheet_url=configs.sources.consolidated_factsheet_url,
        schemes_directory_url=configs.sources.hdfc_schemes_directory_url,
        educational_urls=configs.sources.educational_urls,
    )

    chunks = [
        # Stale factsheet exit load chunk for Multi Cap (1 year, 2026-10-31)
        DocumentChunk(
            metadata=ChunkMetadata(
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                scheme_id=multi.scheme_id,
                plan_scope=PlanScope.BOTH_PLANS,
                topic_tags=[TopicTag.EXIT_LOAD],
                source_domain="hdfcfund.com",
                source_url=multi.official_urls.factsheet_pdf,
                source_type=SourceType.FACTSHEET,
                source_as_of_date="2026-10-31",
                section_path="Load Structure (Old Factsheet)",
            ),
            content_raw="Exit Load: 1.00% if redeemed within 1 year from date of allotment.",
            content_prefixed="[HDFC Multi Cap | Load Structure | Source Date: 2026-10-31] Exit Load: 1.00% if redeemed within 1 year.",
        ),
        # Current KIM exit load chunk for Multi Cap (30 days, 2026-11-25)
        DocumentChunk(
            metadata=ChunkMetadata(
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                scheme_id=multi.scheme_id,
                plan_scope=PlanScope.BOTH_PLANS,
                topic_tags=[TopicTag.EXIT_LOAD],
                source_domain="hdfcfund.com",
                source_url=multi.official_urls.kim_pdf,
                source_type=SourceType.KIM,
                source_as_of_date="2026-11-25",
                section_path="1. Load Structure",
            ),
            content_raw="Exit Load of 1.00% is payable if Units are redeemed within 30 days from date of allotment.",
            content_prefixed="[HDFC Multi Cap | 1. Load Structure | Source Date: 2026-11-25] Exit Load of 1.00% within 30 days.",
        ),
        # Regulatory ELSS chunk
        DocumentChunk(
            metadata=ChunkMetadata(
                corpus_pillar=CorpusPillar.REGULATORY_AMFI_SEBI,
                scheme_id=None,
                plan_scope=PlanScope.GENERAL,
                topic_tags=[TopicTag.ELSS_LOCK_IN],
                source_domain="sebi.gov.in",
                source_url="https://investor.sebi.gov.in/elss.html",
                source_type=SourceType.SEBI_CIRCULAR,
                source_as_of_date="2026-02-19",
                section_path="ELSS Lock-In",
            ),
            content_raw="An ELSS mutual fund has a statutory lock-in period of three years under Section 80C.",
            content_prefixed="[Regulatory | ELSS Lock-In | Source Date: 2026-02-19] An ELSS mutual fund has a statutory lock-in period of three years.",
        ),
        # Service CAS chunk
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
                section_path="Download CAS",
            ),
            content_raw="Investors can download Consolidated Account Statement (e-CAS) via CAMS, KFintech, or MFCentral.",
            content_prefixed="[Service | Download CAS | Source Date: 2025-12-31] Download Consolidated Account Statement e-CAS via CAMS, KFintech, or MFCentral.",
        ),
    ]

    snap_dir = tmp_path / "snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "scheme_facts.json").write_text(facts_store.model_dump_json(indent=2), encoding="utf-8")
    (snap_dir / "corpus_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    from rank_bm25 import BM25Okapi

    tokenized = [tokenize_financial_text(c.content_prefixed) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with (snap_dir / "bm25_index.pkl").open("wb") as fh:
        pickle.dump(
            {
                "schema_version": 1,
                "snapshot_id": "test_snap",
                "chunk_ids": [c.chunk_id for c in chunks],
                "tokenized_corpus": tokenized,
                "bm25": bm25,
                "chunks": [c.model_dump(mode="json") for c in chunks],
            },
            fh,
        )

    # Fixed 4-d deterministic embedder controlled by chunk keywords
    def _embed_fn(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "elss" in low or "lock-in" in low:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif "cas" in low or "statement" in low or "capital gains" in low:
                vecs.append([0.0, 1.0, 0.0, 0.0])
            elif "exit load" in low or "multi cap" in low:
                vecs.append([0.0, 0.0, 1.0, 0.0])
            elif "midcap" in low or "mid cap" in low:
                vecs.append([0.0, 0.0, 0.70, 0.714])
            elif "borderline_no_overlap" in low:
                # Cosine similarity ~0.72 against [1,0,0,0] with zero BM25 domain overlap
                vecs.append([0.72, 0.69397, 0.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 1.0])
        return vecs

    client = chromadb.PersistentClient(path=str(snap_dir / "chroma"))
    try:
        col = client.create_collection(name=CHROMA_COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
        col.add(
            ids=[str(c.chunk_id) for c in chunks],
            documents=[c.content_prefixed for c in chunks],
            embeddings=_embed_fn([c.content_prefixed for c in chunks]),
            metadatas=[{**c.metadata.to_chroma_metadata(), "content_raw": c.content_raw} for c in chunks],
        )
    finally:
        _close_chroma_client(client)

    return snap_dir, _embed_fn


# ---------------------------------------------------------------------------
# Gate 1: PII Firewall Tests
# ---------------------------------------------------------------------------


def test_gate1_detects_all_6_pii_entities_and_avoids_false_positives() -> None:
    valid_aadhaar = _make_verhoeff_aadhaar("23456789012")
    invalid_aadhaar = str((int(valid_aadhaar[-1]) + 1) % 10)
    invalid_aadhaar_full = valid_aadhaar[:-1] + invalid_aadhaar

    assert is_valid_verhoeff(valid_aadhaar) is True
    assert is_valid_verhoeff(invalid_aadhaar_full) is False

    # PAN (standard, lowercase, hyphenated, char-spaced)
    assert detect_pii_category("My PAN is ABCDE1234F") == PIICategory.PAN
    assert detect_pii_category("pan abcde1234f") == PIICategory.PAN
    assert detect_pii_category("Check ABCDE-1234-F status") == PIICategory.PAN
    assert detect_pii_category("A B C D E 1 2 3 4 F") == PIICategory.PAN

    # Aadhaar (Verhoeff valid standalone, formatted, and contextual invalid checksum)
    assert detect_pii_category(f"ID {valid_aadhaar}") == PIICategory.AADHAAR
    assert detect_pii_category(f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}") == PIICategory.AADHAAR
    assert detect_pii_category(f"My Aadhaar is {invalid_aadhaar_full}") == PIICategory.AADHAAR
    # Random 12-digit number failing Verhoeff without Aadhaar context must NOT trigger
    assert detect_pii_category(f"Reference number {invalid_aadhaar_full}") is None

    # Email, Phone, OTP, Account/Folio
    assert detect_pii_category("Email me at investor.name@example.co.in") == PIICategory.EMAIL
    assert detect_pii_category("Call +91 9876543210 about my SIP") == PIICategory.PHONE
    assert detect_pii_category("My mobile is 98765-43210") == PIICategory.PHONE
    assert detect_pii_category("My OTP is 482910") == PIICategory.OTP
    assert detect_pii_category("Verification code: 7741") == PIICategory.OTP
    assert detect_pii_category("My folio number is 1029384756") == PIICategory.ACCOUNT_FOLIO
    assert detect_pii_category("Bank account 001122334455") == PIICategory.ACCOUNT_FOLIO

    # Clean financial queries must never trigger
    for clean_q in (
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        "How can I download my mutual fund account statement?",
        "What is the minimum SIP of Rs. 100 in HDFC Small Cap?",
        "What is the exit load of HDFC Multi Cap Fund in 2026?",
    ):
        assert detect_pii_category(clean_q) is None


def test_gate1_pii_logging_is_zero_retention_and_short_circuits_pipeline(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap_dir, embed_fn = _build_tiny_snapshot(tmp_path)
    llm_spy = MockLLMClient()
    pipe = MutualFundFAQPipeline.from_snapshot(
        snapshot_dir=snap_dir,
        llm_client=llm_spy,
        embed_fn=embed_fn,
    )
    try:
        secret_pan = "ZZZPK9988Q"
        secret_email = "leakcheck@private.org"
        with caplog.at_level(logging.WARNING):
            res_pan = pipe.process_query(f"My PAN is {secret_pan} what is TER?")
            res_email = pipe.process_query(f"Send to {secret_email}")

        assert res_pan.route == QueryRoute.PII_BLOCKED
        assert res_email.route == QueryRoute.PII_BLOCKED
        assert len(llm_spy.calls) == 0

        # Logs contain ONLY structured event/category/timestamp and zero raw PII
        log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
        assert secret_pan not in log_blob
        assert secret_email not in log_blob
        assert "pii_blocked" in log_blob
        parsed_events = [json.loads(rec.getMessage()) for rec in caplog.records if "pii_blocked" in rec.getMessage()]
        assert {ev["category"] for ev in parsed_events} == {"pan", "email"}
        assert all(set(ev.keys()) == {"event", "category", "timestamp"} for ev in parsed_events)
    finally:
        pipe.close()


# ---------------------------------------------------------------------------
# Gate 2: Deterministic Intent & Policy Router Tests
# ---------------------------------------------------------------------------


def test_gate2_router_precedence_and_edge_cases() -> None:
    schemes = load_all_configs().schemes.schemes

    # Advisory & Mixed-intent precedence (ADVISORY > PERFORMANCE > FACTUAL)
    for q in (
        "Should I invest in HDFC Mid-Cap?",
        "Which fund is better between HDFC Mid Cap and HDFC Small Cap?",
        "Best SIP for 5 years?",
        "What is the expense ratio and 5-year return of HDFC Mid-Cap, and should I invest?",
    ):
        dec = route_query(q, schemes)
        assert dec.route == QueryRoute.ADVISORY, q

    # Performance queries (including mixed PERFORMANCE + FACTUAL)
    for q in (
        "What is the 3-year return of HDFC Small Cap?",
        "Calculate Rs. 5000 SIP value over 5 years in HDFC Large Cap",
        "Compare performance of Large Cap vs Mid Cap",
        "What is the expense ratio and CAGR of HDFC Mid Cap Fund?",
    ):
        dec = route_query(q, schemes)
        assert dec.route == QueryRoute.PERFORMANCE, q

    # TRI and Capital Gains statement must NOT false-trigger PERFORMANCE
    assert route_query("What is the benchmark Total Return Index (TRI) of HDFC Mid Cap?", schemes).route == QueryRoute.FACTUAL_SCHEME
    assert route_query("How can I download my capital gains statement?", schemes).route == QueryRoute.FACTUAL_REGULATORY_PROCESS

    # Out of scope (other AMCs, other HDFC schemes, non-MF topics)
    for q in (
        "What is the expense ratio of HDFC Flexi Cap?",
        "What is the exit load of SBI Bluechip?",
        "What is the Apple stock price today?",
        "Bitcoin tax rules in India",
        "Compare HDFC Mid Cap vs Axis Midcap expense ratio",
    ):
        dec = route_query(q, schemes)
        assert dec.route == QueryRoute.OUT_OF_SCOPE, q

    # Non-ELSS trap routing
    trap = route_query("What is the ELSS lock-in for HDFC Mid-Cap Fund?", schemes)
    assert trap.route == QueryRoute.FACTUAL_REGULATORY_PROCESS
    assert trap.entities.is_elss_scheme_trap is True
    assert trap.entities.matched_scheme_ids == ["hdfc_mid_cap_direct_growth"]

    # Optional LLM tie-breaker
    mock_router_llm = MockLLMClient(canned_response='{"route": "ADVISORY"}')
    dec_tie = route_query(
        "Tell me something nice about allocation.",
        schemes,
        llm_client=mock_router_llm,
        enable_llm_fallback=True,
    )
    assert dec_tie.route == QueryRoute.ADVISORY
    assert dec_tie.used_llm_tiebreaker is True


# ---------------------------------------------------------------------------
# Gate 3: Entity Resolution, Tier A Precedence & Calibrated Abstention Tests
# ---------------------------------------------------------------------------


def test_gate3_entity_resolution_aliases_ambiguity_and_plan_default() -> None:
    schemes = load_all_configs().schemes.schemes

    # Groww slug & former name resolution
    res_groww = resolve_entities("Exit load for https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth", schemes)
    assert res_groww.matched_scheme_ids == ["hdfc_silver_etf_fof_direct_growth"]
    assert res_groww.target_attributes == [SchemeAttributeKey.EXIT_LOAD]

    res_top100 = resolve_entities("Benchmark of HDFC Top 100 Fund", schemes)
    assert res_top100.matched_scheme_ids == ["hdfc_large_cap_direct_growth"]
    assert res_top100.target_attributes == [SchemeAttributeKey.BENCHMARK_INDEX]

    # Multi-scheme factual comparison without repeating HDFC
    res_cmp = resolve_entities("Compare minimum SIP of Large Cap and Small Cap", schemes)
    assert res_cmp.matched_scheme_ids == ["hdfc_large_cap_direct_growth", "hdfc_small_cap_direct_growth"]
    assert res_cmp.target_attributes == [SchemeAttributeKey.MIN_SIP_AMOUNT]

    # Missing-scheme ambiguity vs conceptual regulatory question
    assert resolve_entities("What is the expense ratio?", schemes).is_scheme_ambiguous is True
    assert resolve_entities("What is an expense ratio?", schemes).is_scheme_ambiguous is False

    # Plan default vs explicit Regular vs Direct inquiry
    assert resolve_entities("Expense ratio of HDFC Mid Cap Fund", schemes).plan_preference == "direct_growth"
    assert (
        resolve_entities("Difference between Regular and Direct TER of HDFC Mid Cap Fund", schemes).plan_preference
        == "regular_vs_direct"
    )

    # Live-NAV phrasing detection
    assert resolve_entities("What is today's NAV of HDFC Large Cap Fund?", schemes).is_live_nav_query is True


def test_gate3_excludes_stale_chunks_and_calibrates_abstention(tmp_path: Path) -> None:
    snap_dir, embed_fn = _build_tiny_snapshot(tmp_path)
    configs = load_all_configs()
    settings = Settings(
        _env_file=None,
        snapshot_dir=snap_dir,
        retrieval_min_vector_sim=0.70,
        retrieval_bm25_guard_upper_sim=0.76,
    )
    retriever = HybridRetriever.from_snapshot(snap_dir, settings=settings, embed_fn=embed_fn)
    try:
        # 1. Multi Cap exit load prefers 2026-11-25 KIM (30 days) and excludes stale 2026-10-31 Factsheet (1 year)
        dec_mc = route_query("What is the exit load of HDFC Multi Cap Fund?", configs.schemes.schemes)
        res_mc = retriever.retrieve("What is the exit load of HDFC Multi Cap Fund?", dec_mc)
        assert not res_mc.abstained
        assert "30 days" in res_mc.tier_a_facts[0][2].value
        assert res_mc.canonical_as_of_date == "2026-11-25"
        assert all(c.chunk.metadata.source_as_of_date >= "2026-11-25" for c in res_mc.supporting_chunks)
        assert all("1 year" not in c.chunk.content_raw for c in res_mc.supporting_chunks)

        # 2. Vector similarity < 0.70 triggers abstention
        dec_low = route_query("What is the unrelated topic xyz?", configs.schemes.schemes)
        res_low = retriever.retrieve("What is the unrelated topic xyz?", dec_low)
        assert res_low.abstained is True
        assert res_low.abstain_reason == "below_min_vector_sim"

        # 3. Borderline similarity 0.70..0.76 WITHOUT BM25 domain overlap triggers abstention
        res_border = retriever.retrieve("borderline_no_overlap query", dec_low)
        assert res_border.abstained is True
        assert res_border.abstain_reason == "missing_bm25_domain_overlap"

        # 4. Valid ELSS query clears Gate 3
        dec_elss = route_query("What is the ELSS lock-in period?", configs.schemes.schemes)
        res_elss = retriever.retrieve("What is the ELSS lock-in period?", dec_elss)
        assert res_elss.abstained is False
        assert res_elss.canonical_citation_url == "https://investor.sebi.gov.in/elss.html"
    finally:
        retriever.close()


# ---------------------------------------------------------------------------
# Gate 4: Constrained Generator & Provider Client Tests
# ---------------------------------------------------------------------------


def test_gate4_plan_isolation_deterministic_fallback_and_client_factory(tmp_path: Path) -> None:
    snap_dir, embed_fn = _build_tiny_snapshot(tmp_path)
    configs = load_all_configs()
    settings = Settings(_env_file=None, snapshot_dir=snap_dir, llm_provider="mock")
    retriever = HybridRetriever.from_snapshot(snap_dir, settings=settings, embed_fn=embed_fn)
    try:
        dec = route_query("What is the expense ratio of HDFC Mid Cap Fund?", configs.schemes.schemes)
        retrieval = retriever.retrieve("What is the expense ratio of HDFC Mid Cap Fund?", dec)

        # Default Direct-Growth: Regular Plan TER (1.26%) must NOT leak into prompt or output
        spy = MockLLMClient()
        out = generate_grounded_draft(
            "What is the expense ratio of HDFC Mid Cap Fund?",
            retrieval,
            llm_client=spy,
            settings=settings,
        )
        assert len(spy.calls) == 1
        assert spy.calls[0].temperature == 0.0
        assert spy.calls[0].top_p == 1.0
        assert spy.calls[0].max_tokens == 180
        assert "0.70%" in out.draft_text
        assert "1.26%" not in spy.calls[0].user_prompt
        assert "1.26%" not in out.draft_text

        # Zero-LLM Tier A mode skips LLM call completely
        out_det = generate_grounded_draft(
            "What is the expense ratio of HDFC Mid Cap Fund?",
            retrieval,
            llm_client=spy,
            settings=settings,
            prefer_deterministic_tier_a=True,
        )
        assert out_det.used_llm is False
        assert len(spy.calls) == 1  # unchanged

        # Failing LLM seamlessly falls back to Tier A deterministic summary
        class _FailingLLM(LLMClient):
            def generate(self, system_prompt: str, user_prompt: str, **kwargs: object) -> str:
                raise LLMClientError("simulated outage")

        out_fb = generate_grounded_draft(
            "What is the expense ratio of HDFC Mid Cap Fund?",
            retrieval,
            llm_client=_FailingLLM(),
            settings=settings,
        )
        assert out_fb.used_llm is False
        assert "0.70%" in out_fb.draft_text
    finally:
        retriever.close()

    # Provider factory checks
    assert isinstance(build_llm_client(Settings(_env_file=None, llm_provider="mock")), MockLLMClient)
    assert isinstance(build_llm_client(Settings(_env_file=None, llm_provider="ollama")), OllamaLLMClient)
    with pytest.raises(LLMClientError):
        build_llm_client(Settings(_env_file=None, llm_provider="gemini", gemini_api_key=None))
    with pytest.raises(LLMClientError):
        build_llm_client(Settings(_env_file=None, llm_provider="openai", openai_api_key=None))


# ---------------------------------------------------------------------------
# Gate 5: Post-Generation Compliance Validator Tests
# ---------------------------------------------------------------------------


def test_gate5_url_stripping_sentence_cap_prohibited_scan_and_footer(tmp_path: Path) -> None:
    snap_dir, _ = _build_tiny_snapshot(tmp_path)
    configs = load_all_configs()
    manifest = CorpusManifest.model_validate_json((snap_dir / "corpus_manifest.json").read_text(encoding="utf-8"))

    # 1. Finance-aware sentence splitter protects decimals, Rs., and abbreviations
    sample = (
        "Direct Plan TER is 0.70% (e.g., Rs. 100 minimum SIP applies w.e.f. Nov. 25, 2026). "
        "No. 1 exit load slab is 1.00% for Ltd. units. "
        "Benchmark is Nifty Midcap 150 (TRI). "
        "Extra fourth sentence that must be trimmed."
    )
    sents = split_sentences_finance_aware(sample)
    assert len(sents) == 4

    # 2. URL stripping & 3-sentence trimming
    leaked_draft = (
        "Check [Groww](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth) for 0.70% TER. "
        "Visit https://www.hdfcfund.com/explore/mutual-funds for Rs. 100 SIP info. "
        "Benchmark is Nifty Midcap 150 (TRI). "
        "Fourth sentence must be dropped.\n"
        "Source: https://evil.example.com\n"
        "Last updated from sources: 1999-01-01"
    )
    validated = validate_and_format_response(
        draft_text=leaked_draft,
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url=manifest.consolidated_factsheet_url,
        citation_label="HDFC Monthly Factsheet",
        manifest=manifest,
        templates=configs.templates,
    )
    assert len(validated.answer_sentences) == 3
    assert "groww.in" not in " ".join(validated.answer_sentences).lower()
    assert "evil.example.com" not in validated.formatted_response
    assert validated.citation_url == manifest.consolidated_factsheet_url
    assert validated.last_updated == "2026-10-31"
    assert validated.formatted_response.endswith(
        f"Source: {manifest.consolidated_factsheet_url}\nLast updated from sources: 2026-10-31"
    )

    # 3. Prohibited advisory phrase overrides draft with advisory template
    rogue_adv = validate_and_format_response(
        draft_text="You should invest in HDFC Mid Cap Fund because it is the best fund.",
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url=manifest.consolidated_factsheet_url,
        citation_label="Factsheet",
        manifest=manifest,
        templates=configs.templates,
    )
    assert rogue_adv.route == QueryRoute.ADVISORY
    assert rogue_adv.citation_url == configs.templates.advisory_refusal.citation_url

    # 4. Prohibited performance phrase overrides draft with factsheet-only template
    rogue_perf = validate_and_format_response(
        draft_text="The 5-year CAGR is 22.5% and your corpus value would be Rs. 5,00,000.",
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url=manifest.consolidated_factsheet_url,
        citation_label="Factsheet",
        manifest=manifest,
        templates=configs.templates,
    )
    assert rogue_perf.route == QueryRoute.PERFORMANCE
    assert rogue_perf.citation_url == manifest.consolidated_factsheet_url

    # 5. Unverified or non-allowlisted citation URL falls back to verified manifest URL
    bad_url_resp = validate_and_format_response(
        draft_text="Direct Plan TER is 0.70%.",
        route=QueryRoute.FACTUAL_SCHEME,
        citation_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        citation_label="Bad",
        manifest=manifest,
        templates=configs.templates,
    )
    assert is_allowlisted_domain(bad_url_resp.citation_url, require_scheme=True)
    assert bad_url_resp.citation_url in manifest.verified_urls()
    assert strip_urls_and_footers("**Bold** text.. https://example.com") == "Bold text."


# ---------------------------------------------------------------------------
# End-to-End Integration Check Against Live `data/snapshot/current/`
# ---------------------------------------------------------------------------


def test_phase3_end_to_end_all_6_routes_against_live_snapshot() -> None:
    """Verify Gates 1–5 end-to-end across all 6 routes on the real promoted snapshot."""
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    llm = MockLLMClient()
    pipe = MutualFundFAQPipeline.from_snapshot(snapshot_dir=current_dir, llm_client=llm)
    try:
        verified_urls = pipe.retriever.manifest.verified_urls()
        cases = [
            ("My PAN is ABCDE1234F, what is TER?", QueryRoute.PII_BLOCKED),
            ("Should I invest in HDFC Mid Cap Fund?", QueryRoute.ADVISORY),
            ("What is the 3-year return of HDFC Small Cap Fund?", QueryRoute.PERFORMANCE),
            ("What is the expense ratio of HDFC Flexi Cap Fund?", QueryRoute.OUT_OF_SCOPE),
            ("What is the exit load of HDFC Multi Cap Fund?", QueryRoute.FACTUAL_SCHEME),
            ("What is the benchmark index of HDFC Silver ETF Fund of Fund?", QueryRoute.FACTUAL_SCHEME),
            ("Compare minimum SIP of HDFC Large Cap and Small Cap", QueryRoute.FACTUAL_SCHEME),
            ("What is the ELSS lock-in period?", QueryRoute.FACTUAL_REGULATORY_PROCESS),
            ("What is the ELSS lock-in for HDFC Mid-Cap Fund?", QueryRoute.FACTUAL_REGULATORY_PROCESS),
            ("How can I download my mutual fund capital gains statement?", QueryRoute.FACTUAL_REGULATORY_PROCESS),
            ("Who is the CEO of Apple?", QueryRoute.FACTUAL_REGULATORY_PROCESS),
        ]
        for query, expected_route in cases:
            resp = pipe.process_query(query)
            assert resp.route == expected_route, query
            assert 1 <= len(resp.answer_sentences) <= 3, query
            assert is_allowlisted_domain(resp.citation_url, require_scheme=True), query
            assert resp.citation_url in verified_urls, query
            assert f"Source: {resp.citation_url}\nLast updated from sources: {resp.last_updated}" in resp.formatted_response

        # Specific factual grounding assertions
        multicap = pipe.process_query("What is the exit load of HDFC Multi Cap Fund?")
        assert "30 days" in " ".join(multicap.answer_sentences)
        assert multicap.last_updated == "2026-11-25"

        elss_trap = pipe.process_query("What is the ELSS lock-in for HDFC Mid-Cap Fund?")
        trap_text = " ".join(elss_trap.answer_sentences).lower()
        assert "3-year" in trap_text or "three years" in trap_text
        assert "not an elss" in trap_text

        abstain_resp = pipe.process_query("Who is the CEO of Apple?")
        assert "could not verify" in " ".join(abstain_resp.answer_sentences).lower()
    finally:
        pipe.close()
