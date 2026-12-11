"""Stage 4 — Blocking ingestion verification gate (`ingest/verify.py`).

Refuses snapshot promotion if any required scheme attribute, official domain
allowlist / HTTP-200 verification, ISO `YYYY-MM-DD` date, pillar/topic chunk
coverage, or performance-table quarantine invariant fails.
"""

from __future__ import annotations

import json
import pickle
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import chromadb
import httpx

from app.schemas import (
    CorpusManifest,
    CorpusPillar,
    DocumentChunk,
    SchemeAttributeKey,
    SchemeFactsStore,
    TopicTag,
)
from app.settings import AppConfigs
from ingest.fetch import FetchManifest, assert_url_allowed
from ingest.parse_pdf import contains_performance_content
from ingest.preflight import URLTarget, check_url_live

REQUIRED_PILLARS: tuple[CorpusPillar, ...] = (
    CorpusPillar.SCHEME_DOC,
    CorpusPillar.REGULATORY_AMFI_SEBI,
    CorpusPillar.SERVICE_GUIDE,
)

REQUIRED_TOPICS: tuple[TopicTag, ...] = (
    TopicTag.EXPENSE_RATIO,
    TopicTag.EXIT_LOAD,
    TopicTag.MIN_SIP,
    TopicTag.ELSS_LOCK_IN,
    TopicTag.RISKOMETER,
    TopicTag.BENCHMARK,
    TopicTag.STATEMENTS_CAPITAL_GAINS,
    TopicTag.INVESTOR_EDUCATION,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Strict defense-in-depth scan to detect unquarantined trailing-return tables
_LEAKED_PERF_TABLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bFUND\s+PERFORMANCE\b", re.IGNORECASE),
    re.compile(r"\bSIP\s+PERFORMANCE\b", re.IGNORECASE),
    re.compile(r"\bCompounded\s+Annuali[sz]ed\s+Returns\b", re.IGNORECASE),
    re.compile(r"\bScheme\s+Returns\s*%", re.IGNORECASE),
    re.compile(r"\bBenchmark\s+Returns\s*\(?%", re.IGNORECASE),
    re.compile(r"\bValue\s+of\s+(?:Rs\.?|INR|₹)\s*10,000\s+invested\b", re.IGNORECASE),
    re.compile(r"\bTotal\s+Amount\s+Invested\b", re.IGNORECASE),
    re.compile(r"\bReturns\s+before\s+expenses\b", re.IGNORECASE),
)


class IngestionVerificationError(RuntimeError):
    """Raised when one or more blocking ingestion assertions fail."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        joined = "\n  - ".join(self.errors)
        super().__init__(f"Ingestion verification failed ({len(self.errors)} error(s)):\n  - {joined}")


@dataclass(slots=True)
class VerificationReport:
    """Summary of blocking verification checks."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    schemes_verified: int = 0
    indexable_chunks: int = 0
    quarantined_chunks: int = 0
    pillar_counts: dict[str, int] = field(default_factory=dict)
    topic_counts: dict[str, int] = field(default_factory=dict)


def _assert_iso_date(value: str | None, label: str, errors: list[str]) -> None:
    if not value or not isinstance(value, str) or not _ISO_DATE_RE.match(value.strip()):
        errors.append(f"Invalid or missing ISO YYYY-MM-DD date for {label}: {value!r}")
        return
    try:
        date.fromisoformat(value.strip())
    except ValueError:
        errors.append(f"Unparseable calendar date for {label}: {value!r}")


def _check_url(
    url: str,
    label: str,
    configs: AppConfigs,
    http_status_by_url: dict[str, int],
    errors: list[str],
) -> None:
    try:
        assert_url_allowed(url, configs.sources)
    except ValueError as exc:
        errors.append(f"Domain governance violation at {label}: {exc}")
        return

    status = http_status_by_url.get(url)
    if status is None:
        errors.append(f"Missing HTTP 200 fetch/verification status for {label}: {url}")
    elif not (200 <= status < 300):
        errors.append(f"Non-200 HTTP status ({status}) for {label}: {url}")


def _verify_live_urls(
    urls: Sequence[str],
    configs: AppConfigs,
    client: httpx.Client | None = None,
) -> dict[str, int]:
    """Perform live HTTP verification on unique cited URLs."""
    unique_urls = sorted(set(urls))
    statuses: dict[str, int] = {}

    def _run(http_client: httpx.Client) -> None:
        for url in unique_urls:
            kind = "pdf" if url.lower().split("?")[0].endswith(".pdf") else "html"
            res = check_url_live(
                http_client,
                URLTarget(url=url, expected_kind=kind, crawlable=True),
                configs.sources,
            )
            if res.valid and res.http_status is not None:
                statuses[url] = res.http_status
            elif res.http_status is not None:
                statuses[url] = res.http_status
            else:
                statuses[url] = 0

    if client is not None:
        _run(client)
    else:
        from ingest.fetch import DEFAULT_HTTP_HEADERS

        with httpx.Client(
            headers=DEFAULT_HTTP_HEADERS,
            timeout=45.0,
            follow_redirects=True,
        ) as owned:
            _run(owned)
    return statuses


def verify_ingestion_outputs(
    *,
    configs: AppConfigs,
    facts_store: SchemeFactsStore,
    manifest: CorpusManifest,
    indexable_chunks: Sequence[DocumentChunk],
    quarantined_chunks: Sequence[DocumentChunk] = (),
    fetch_manifest: FetchManifest | None = None,
    verify_live_urls: bool = False,
    http_client: httpx.Client | None = None,
) -> VerificationReport:
    """Run all blocking Stage 4 ingestion assertions; raise on any failure."""
    errors: list[str] = []

    # Build HTTP status map from manifest & fetch_manifest
    http_status_by_url: dict[str, int] = {
        doc.source_url: doc.http_status for doc in manifest.documents
    }
    if fetch_manifest is not None:
        for art in fetch_manifest.artifacts:
            http_status_by_url[art.source_url] = art.http_status

    # Collect all cited URLs across Tier A, Tier B, and manifest
    cited_urls: list[str] = []
    for record in facts_store.schemes.values():
        for attr_key in SchemeAttributeKey:
            cited_urls.append(record.attributes.get(attr_key).source_url)
    for chunk in indexable_chunks:
        cited_urls.append(chunk.metadata.source_url)

    if verify_live_urls or http_client is not None:
        live_statuses = _verify_live_urls(cited_urls, configs, client=http_client)
        http_status_by_url.update(live_statuses)

    # 1. All configured schemes present with all 5 non-null attributes
    expected_scheme_ids = {s.scheme_id for s in configs.schemes.schemes}
    actual_scheme_ids = set(facts_store.schemes.keys())
    missing_schemes = sorted(expected_scheme_ids - actual_scheme_ids)
    if missing_schemes:
        errors.append(f"Missing schemes in SchemeFactsStore: {missing_schemes}")

    _assert_iso_date(facts_store.snapshot_date, "SchemeFactsStore.snapshot_date", errors)
    _assert_iso_date(manifest.snapshot_date, "CorpusManifest.snapshot_date", errors)

    verified_manifest_urls = manifest.verified_urls()
    for doc_entry in manifest.documents:
        _assert_iso_date(
            doc_entry.source_as_of_date,
            f"CorpusManifest.documents[{doc_entry.source_url}]",
            errors,
        )
        _check_url(
            doc_entry.source_url,
            f"CorpusManifest.documents[{doc_entry.source_url}]",
            configs,
            http_status_by_url,
            errors,
        )

    for sid in sorted(expected_scheme_ids & actual_scheme_ids):
        rec = facts_store.schemes[sid]
        for attr_key in SchemeAttributeKey:
            try:
                attr = rec.attributes.get(attr_key)
            except Exception as exc:
                errors.append(f"{sid}.{attr_key.value} missing/invalid: {exc}")
                continue
            if not attr.value or not attr.value.strip():
                errors.append(f"{sid}.{attr_key.value}.value is empty")
            _assert_iso_date(attr.source_as_of_date, f"{sid}.{attr_key.value}.source_as_of_date", errors)
            _check_url(attr.source_url, f"{sid}.{attr_key.value}.source_url", configs, http_status_by_url, errors)
            if attr.source_url not in verified_manifest_urls:
                errors.append(f"{sid}.{attr_key.value}.source_url not in CorpusManifest.verified_urls()")

    # 2 & 3 & 5. Chunk validation: quarantine, allowlist, HTTP 200, ISO dates, duplicate IDs
    seen_chunk_ids: set[str] = set()
    pillar_counts: Counter[str] = Counter()
    topic_counts: Counter[str] = Counter()
    scheme_chunk_counts: Counter[str] = Counter()

    for idx, chunk in enumerate(indexable_chunks):
        meta = chunk.metadata
        if meta.contains_performance_numbers or not chunk.is_indexable:
            errors.append(
                f"Performance-quarantined chunk appeared in indexable_chunks: "
                f"chunk_id={chunk.chunk_id}, section={meta.section_path!r}"
            )
            continue

        if chunk.chunk_id is None:
            errors.append(f"Chunk at index {idx} has chunk_id=None")
        elif chunk.chunk_id in seen_chunk_ids:
            errors.append(f"Duplicate chunk_id detected: {chunk.chunk_id} ({meta.section_path!r})")
        else:
            seen_chunk_ids.add(chunk.chunk_id)

        _assert_iso_date(meta.source_as_of_date, f"chunk[{chunk.chunk_id}].source_as_of_date", errors)
        _check_url(meta.source_url, f"chunk[{chunk.chunk_id}].source_url", configs, http_status_by_url, errors)
        if meta.source_url not in verified_manifest_urls:
            errors.append(f"chunk[{chunk.chunk_id}].source_url not registered in CorpusManifest")

        if any(pat.search(chunk.content_raw) for pat in _LEAKED_PERF_TABLE_PATTERNS) or (
            contains_performance_content(chunk.content_raw, meta.section_path)
        ):
            errors.append(
                f"Unquarantined performance return content detected in indexable chunk "
                f"{chunk.chunk_id} ({meta.section_path!r})"
            )

        pillar_counts[meta.corpus_pillar.value] += 1
        for tag in meta.topic_tags:
            topic_counts[tag.value] += 1
        if meta.scheme_id:
            scheme_chunk_counts[meta.scheme_id] += 1

    # 4. Required pillar, scheme, and topic coverage (> 0 chunks)
    for pillar in REQUIRED_PILLARS:
        if pillar_counts[pillar.value] <= 0:
            errors.append(f"Required corpus pillar {pillar.value!r} has 0 indexed chunks.")

    for sid in sorted(expected_scheme_ids):
        if scheme_chunk_counts[sid] <= 0:
            errors.append(f"Scheme {sid!r} has 0 indexed Tier B chunks.")

    for topic in REQUIRED_TOPICS:
        if topic_counts[topic.value] <= 0:
            errors.append(f"Required topic {topic.value!r} has 0 indexed chunks.")

    report = VerificationReport(
        passed=len(errors) == 0,
        errors=errors,
        schemes_verified=len(expected_scheme_ids & actual_scheme_ids),
        indexable_chunks=len(indexable_chunks),
        quarantined_chunks=len(quarantined_chunks),
        pillar_counts=dict(pillar_counts),
        topic_counts=dict(topic_counts),
    )

    if errors:
        raise IngestionVerificationError(errors)
    return report


def verify_snapshot_artifacts(
    snapshot_dir: Path,
    *,
    chroma_collection_name: str,
    expected_chunk_count: int,
) -> None:
    """Verify staged snapshot files exist and are readable/non-empty before atomic promotion."""
    errors: list[str] = []
    required_files = (
        snapshot_dir / "scheme_facts.json",
        snapshot_dir / "corpus_manifest.json",
        snapshot_dir / "bm25_index.pkl",
    )
    for path in required_files:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty snapshot artifact: {path}")

    chroma_dir = snapshot_dir / "chroma"
    if not chroma_dir.is_dir():
        errors.append(f"Missing Chroma directory: {chroma_dir}")

    if errors:
        raise IngestionVerificationError(errors)

    # Validate JSON deserialization against strict Pydantic contracts
    SchemeFactsStore.model_validate_json((snapshot_dir / "scheme_facts.json").read_text(encoding="utf-8"))
    CorpusManifest.model_validate_json((snapshot_dir / "corpus_manifest.json").read_text(encoding="utf-8"))

    with (snapshot_dir / "bm25_index.pkl").open("rb") as fh:
        bm25_payload = pickle.load(fh)
    if len(bm25_payload.get("chunks", [])) != expected_chunk_count:
        errors.append(
            f"BM25 chunk count mismatch: expected {expected_chunk_count}, "
            f"found {len(bm25_payload.get('chunks', []))}"
        )

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=chroma_collection_name)
    if collection.count() != expected_chunk_count:
        errors.append(
            f"Chroma collection count mismatch: expected {expected_chunk_count}, "
            f"found {collection.count()}"
        )

    if errors:
        raise IngestionVerificationError(errors)
