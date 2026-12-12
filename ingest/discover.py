"""Phase 6 — Allowlisted source discovery and conditional change detection (`ingest/discover.py`).

Enforces strict `hdfcfund.com` / `amfiindia.com` / `sebi.gov.in` domain governance
prior to every HTTP request and redirect. Provides:
  1. `discover_hdfc_document_updates`: scans official HDFC AMC HTML pages for
     updated Monthly Factsheet, SID, or KIM PDF links and validates HTTP 200 + PDF.
  2. `apply_discovered_updates`: safely applies verified URL updates to
     `config/schemes.yaml` and `config/sources.yaml` with schema validation.
  3. `detect_upstream_changes`: compares current configs and upstream `ETag` /
     `Last-Modified` / `SHA-256` digests against the active `corpus_manifest.json`
     so unchanged runs can short-circuit cleanly.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import httpx
import yaml
from bs4 import BeautifulSoup

from app.schemas import CorpusManifest, is_allowlisted_domain
from app.settings import AppConfigs, SourcesConfig, load_all_configs
from ingest.fetch import (
    DEFAULT_HTTP_HEADERS,
    DomainGovernanceError,
    FetchManifest,
    assert_url_allowed,
    collect_crawl_sources,
    resolve_artifact_path,
)

_YEAR_MONTH_RE = re.compile(r"(20\d{2})[-_/]?(\d{2})?")


@dataclass(slots=True)
class DiscoveredUrlCandidate:
    """Verified newer official PDF URL discovered on an allowlisted HDFC AMC page."""

    target_type: Literal["consolidated_factsheet", "scheme_factsheet", "scheme_sid", "scheme_kim"]
    scheme_id: str | None
    current_url: str
    candidate_url: str
    source_page_url: str
    link_text: str
    http_status: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SourceChangeDetail:
    """Per-source change detection status against the active snapshot manifest."""

    url: str
    status: Literal["unchanged", "changed", "new", "removed"]
    reason: str


@dataclass(slots=True)
class ChangeDetectionResult:
    """Aggregate upstream change detection report."""

    has_changes: bool
    changed_urls: list[str] = field(default_factory=list)
    unchanged_urls: list[str] = field(default_factory=list)
    new_urls: list[str] = field(default_factory=list)
    removed_urls: list[str] = field(default_factory=list)
    details: list[SourceChangeDetail] = field(default_factory=list)


def extract_allowlisted_pdf_links(
    html_text: str,
    base_url: str,
    sources: SourcesConfig,
) -> list[tuple[str, str]]:
    """Extract deduplicated allowlisted `.pdf` `(url, anchor_text)` pairs from HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    seen: set[str] = set()
    results: list[tuple[str, str]] = []

    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href", "")).strip()
        if not href or href.startswith("#") or href.lower().startswith("javascript:"):
            continue
        abs_url = urljoin(base_url, href).split("#", 1)[0].strip()
        if not urlsplit(abs_url).path.lower().endswith(".pdf"):
            continue
        if not is_allowlisted_domain(
            abs_url,
            allowlist=sources.allowlist_domains,
            denylist=sources.denylist_domains,
            require_scheme=True,
        ):
            continue
        if abs_url in seen:
            continue
        seen.add(abs_url)
        label = " ".join(anchor.get_text(" ").split())
        results.append((abs_url, label))

    return results


def _scheme_match_tokens(canonical_name: str, scheme_id: str) -> tuple[str, ...]:
    """Derive distinctive lowercase tokens identifying one of the 5 HDFC schemes."""
    base = canonical_name.lower()
    for suffix in (" - direct plan - growth", " direct plan - growth", " fund"):
        base = base.replace(suffix, "")
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", base) if tok and tok not in {"hdfc", "of"}]
    if not tokens:
        tokens = [tok for tok in scheme_id.split("_") if tok not in {"hdfc", "direct", "growth"}]
    return tuple(tokens)


def _matches_scheme(haystack: str, tokens: Sequence[str]) -> bool:
    norm = re.sub(r"[^a-z0-9]+", " ", haystack.lower())
    return all(tok in norm for tok in tokens)


def _verify_candidate_pdf(
    client: httpx.Client,
    url: str,
    sources: SourcesConfig,
) -> int | None:
    """Verify candidate URL passes governance, returns HTTP 200, and serves a PDF."""
    assert_url_allowed(url, sources)
    try:
        resp = client.head(url)
        assert_url_allowed(str(resp.url), sources)
        if resp.status_code in {405, 501}:
            resp = client.get(url, headers={"Range": "bytes=0-1023"})
            assert_url_allowed(str(resp.url), sources)
    except DomainGovernanceError:
        raise
    except httpx.TransportError:
        return None

    if resp.status_code not in {200, 206}:
        return None
    content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type and "pdf" not in content_type and "octet-stream" not in content_type:
        return None
    if resp.content and not resp.content.startswith(b"%PDF-"):
        return None
    return 200


def _score_candidate_recency(url: str, label: str) -> tuple[int, int, str]:
    """Heuristic sort key preferring newer YYYY/MM tokens in URL or label."""
    combined = f"{url} {label}"
    matches = _YEAR_MONTH_RE.findall(combined)
    best_year = 0
    best_month = 0
    for year_str, month_str in matches:
        year = int(year_str)
        month = int(month_str) if month_str and 1 <= int(month_str) <= 12 else 0
        if (year, month) > (best_year, best_month):
            best_year, best_month = year, month
    return (best_year, best_month, url)


def discover_hdfc_document_updates(
    configs: AppConfigs,
    *,
    client: httpx.Client | None = None,
    discovery_pages: Sequence[str] | None = None,
    timeout_seconds: float = 30.0,
) -> list[DiscoveredUrlCandidate]:
    """Scan allowlisted HDFC AMC pages for newer Factsheet, SID, or KIM PDF links."""
    pages = (
        list(discovery_pages)
        if discovery_pages is not None
        else [
            configs.sources.hdfc_schemes_directory_url,
            *(scheme.official_urls.scheme_page for scheme in configs.schemes.schemes),
        ]
    )
    # Deduplicate pages while preserving order and enforcing domain allowlist pre-request.
    unique_pages: list[str] = []
    for page_url in pages:
        assert_url_allowed(page_url, configs.sources)
        if page_url not in unique_pages:
            unique_pages.append(page_url)

    def _scan(http_client: httpx.Client) -> list[DiscoveredUrlCandidate]:
        discovered_links: list[tuple[str, str, str]] = []
        for page_url in unique_pages:
            try:
                resp = http_client.get(page_url)
                assert_url_allowed(str(resp.url), configs.sources)
            except DomainGovernanceError:
                raise
            except httpx.TransportError:
                continue
            if resp.status_code != 200:
                continue
            for pdf_url, label in extract_allowlisted_pdf_links(resp.text, str(resp.url), configs.sources):
                discovered_links.append((pdf_url, label, page_url))

        candidates: list[DiscoveredUrlCandidate] = []
        seen_updates: set[tuple[str, str | None, str]] = set()

        # 1. Consolidated Factsheet candidates
        factsheet_matches: list[tuple[tuple[int, int, str], str, str, str]] = []
        for pdf_url, label, page_url in discovered_links:
            combined = f"{pdf_url} {label}".lower()
            if "factsheet" in combined and "sid_" not in combined and "kim_" not in combined:
                factsheet_matches.append(
                    (_score_candidate_recency(pdf_url, label), pdf_url, label, page_url)
                )
        if factsheet_matches:
            factsheet_matches.sort(key=lambda item: item[0], reverse=True)
            _, best_url, best_label, src_page = factsheet_matches[0]
            if best_url != configs.sources.consolidated_factsheet_url:
                status = _verify_candidate_pdf(http_client, best_url, configs.sources)
                if status == 200:
                    candidates.append(
                        DiscoveredUrlCandidate(
                            target_type="consolidated_factsheet",
                            scheme_id=None,
                            current_url=configs.sources.consolidated_factsheet_url,
                            candidate_url=best_url,
                            source_page_url=src_page,
                            link_text=best_label,
                            http_status=status,
                        )
                    )
                    seen_updates.add(("consolidated_factsheet", None, best_url))

        # 2. Per-scheme SID and KIM candidates
        for scheme in configs.schemes.schemes:
            tokens = _scheme_match_tokens(scheme.canonical_name, scheme.scheme_id)
            for doc_kind, current_url, target_type in (
                ("sid", scheme.official_urls.sid_pdf, "scheme_sid"),
                ("kim", scheme.official_urls.kim_pdf, "scheme_kim"),
            ):
                matches: list[tuple[tuple[int, int, str], str, str, str]] = []
                for pdf_url, label, page_url in discovered_links:
                    combined = f"{pdf_url} {label}"
                    lowered = combined.lower()
                    if not re.search(rf"\b{doc_kind}\b|{doc_kind}[_-]", lowered):
                        continue
                    if not _matches_scheme(combined, tokens):
                        continue
                    matches.append(
                        (_score_candidate_recency(pdf_url, label), pdf_url, label, page_url)
                    )
                if not matches:
                    continue
                matches.sort(key=lambda item: item[0], reverse=True)
                _, best_url, best_label, src_page = matches[0]
                if best_url == current_url:
                    continue
                key = (target_type, scheme.scheme_id, best_url)
                if key in seen_updates:
                    continue
                status = _verify_candidate_pdf(http_client, best_url, configs.sources)
                if status == 200:
                    candidates.append(
                        DiscoveredUrlCandidate(
                            target_type=target_type,  # type: ignore[arg-type]
                            scheme_id=scheme.scheme_id,
                            current_url=current_url,
                            candidate_url=best_url,
                            source_page_url=src_page,
                            link_text=best_label,
                            http_status=status,
                        )
                    )
                    seen_updates.add(key)

        return candidates

    if client is not None:
        return _scan(client)

    with httpx.Client(
        headers=DEFAULT_HTTP_HEADERS,
        timeout=timeout_seconds,
        follow_redirects=True,
    ) as owned_client:
        return _scan(owned_client)


def apply_discovered_updates(
    config_dir: Path,
    candidates: Sequence[DiscoveredUrlCandidate],
    *,
    dry_run: bool = False,
) -> int:
    """Apply discovered official PDF URL updates to `schemes.yaml` / `sources.yaml`."""
    if not candidates:
        return 0

    schemes_path = config_dir / "schemes.yaml"
    sources_path = config_dir / "sources.yaml"
    schemes_data = yaml.safe_load(schemes_path.read_text(encoding="utf-8"))
    sources_data = yaml.safe_load(sources_path.read_text(encoding="utf-8"))

    applied = 0
    for item in candidates:
        assert_url_allowed(item.candidate_url)
        if item.target_type == "consolidated_factsheet":
            if sources_data.get("consolidated_factsheet_url") != item.candidate_url:
                sources_data["consolidated_factsheet_url"] = item.candidate_url
                applied += 1
            for scheme_entry in schemes_data.get("schemes", []):
                urls = scheme_entry.get("official_urls", {})
                if urls.get("factsheet_pdf") == item.current_url:
                    urls["factsheet_pdf"] = item.candidate_url
        elif item.target_type in {"scheme_sid", "scheme_kim", "scheme_factsheet"}:
            field_name = {
                "scheme_sid": "sid_pdf",
                "scheme_kim": "kim_pdf",
                "scheme_factsheet": "factsheet_pdf",
            }[item.target_type]
            for scheme_entry in schemes_data.get("schemes", []):
                if scheme_entry.get("scheme_id") == item.scheme_id:
                    urls = scheme_entry.get("official_urls", {})
                    if urls.get(field_name) != item.candidate_url:
                        urls[field_name] = item.candidate_url
                        applied += 1

    if dry_run or applied == 0:
        return applied

    new_schemes_yaml = yaml.safe_dump(schemes_data, sort_keys=False, allow_unicode=True)
    new_sources_yaml = yaml.safe_dump(sources_data, sort_keys=False, allow_unicode=True)

    orig_schemes = schemes_path.read_text(encoding="utf-8")
    orig_sources = sources_path.read_text(encoding="utf-8")
    try:
        schemes_path.write_text(new_schemes_yaml, encoding="utf-8")
        sources_path.write_text(new_sources_yaml, encoding="utf-8")
        # Validate updated YAML against strict Pydantic schemas before keeping
        load_all_configs(config_dir)
    except Exception:
        schemes_path.write_text(orig_schemes, encoding="utf-8")
        sources_path.write_text(orig_sources, encoding="utf-8")
        raise

    return applied


def _load_previous_fetch_metadata(active_manifest: CorpusManifest) -> dict[str, tuple[str | None, str | None]]:
    """Best-effort load of `(etag, last_modified)` from the prior run's `fetch_manifest.json`."""
    for doc in active_manifest.documents:
        if not doc.local_path:
            continue
        raw_artifact_path = resolve_artifact_path(doc.local_path)
        fetch_manifest_file = raw_artifact_path.parent / "fetch_manifest.json"
        if fetch_manifest_file.is_file():
            try:
                fm = FetchManifest.from_file(fetch_manifest_file)
                return {art.source_url: (art.etag, art.last_modified) for art in fm.artifacts}
            except Exception:
                return {}
    return {}


def detect_upstream_changes(
    configs: AppConfigs,
    active_manifest: CorpusManifest | None,
    *,
    previous_fetch_manifest: FetchManifest | None = None,
    client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
) -> ChangeDetectionResult:
    """Determine whether any configured official source changed since `active_manifest`."""
    specs = collect_crawl_sources(configs)
    configured_urls = {spec.url for spec in specs}

    if active_manifest is None:
        return ChangeDetectionResult(
            has_changes=True,
            new_urls=sorted(configured_urls),
            details=[
                SourceChangeDetail(url=url, status="new", reason="No active snapshot manifest found.")
                for url in sorted(configured_urls)
            ],
        )

    manifest_docs = {doc.source_url: doc for doc in active_manifest.documents}
    manifest_urls = set(manifest_docs.keys())

    new_urls = sorted(configured_urls - manifest_urls)
    removed_urls = sorted(manifest_urls - configured_urls)
    common_urls = sorted(configured_urls & manifest_urls)

    details: list[SourceChangeDetail] = [
        SourceChangeDetail(url=u, status="new", reason="Added to configured source registry.")
        for u in new_urls
    ] + [
        SourceChangeDetail(url=u, status="removed", reason="Removed from configured source registry.")
        for u in removed_urls
    ]

    if previous_fetch_manifest is not None:
        header_cache = {art.source_url: (art.etag, art.last_modified) for art in previous_fetch_manifest.artifacts}
    else:
        header_cache = _load_previous_fetch_metadata(active_manifest)

    changed_urls: list[str] = []
    unchanged_urls: list[str] = []

    def _probe(http_client: httpx.Client) -> None:
        for url in common_urls:
            assert_url_allowed(url, configs.sources)
            prev_doc = manifest_docs[url]
            prev_etag, prev_last_mod = header_cache.get(url, (None, None))

            try:
                head_resp = http_client.head(url)
                assert_url_allowed(str(head_resp.url), configs.sources)
            except DomainGovernanceError:
                raise
            except httpx.TransportError as exc:
                changed_urls.append(url)
                details.append(
                    SourceChangeDetail(url=url, status="changed", reason=f"HEAD transport error: {type(exc).__name__}")
                )
                continue

            if head_resp.status_code == 200:
                etag = head_resp.headers.get("etag")
                last_mod = head_resp.headers.get("last-modified")
                if prev_etag and etag and etag == prev_etag:
                    unchanged_urls.append(url)
                    details.append(SourceChangeDetail(url=url, status="unchanged", reason="ETag matched."))
                    continue
                if prev_last_mod and last_mod and last_mod == prev_last_mod:
                    unchanged_urls.append(url)
                    details.append(SourceChangeDetail(url=url, status="unchanged", reason="Last-Modified matched."))
                    continue

            # Fall back to GET + SHA-256 comparison when cache headers are missing or differ
            try:
                get_resp = http_client.get(url)
                assert_url_allowed(str(get_resp.url), configs.sources)
            except DomainGovernanceError:
                raise
            except httpx.TransportError as exc:
                changed_urls.append(url)
                details.append(
                    SourceChangeDetail(url=url, status="changed", reason=f"GET transport error: {type(exc).__name__}")
                )
                continue

            if get_resp.status_code != 200:
                changed_urls.append(url)
                details.append(
                    SourceChangeDetail(url=url, status="changed", reason=f"Unexpected HTTP {get_resp.status_code}.")
                )
                continue

            digest = hashlib.sha256(get_resp.content).hexdigest()
            if digest == prev_doc.sha256:
                unchanged_urls.append(url)
                details.append(SourceChangeDetail(url=url, status="unchanged", reason="SHA-256 digest matched."))
            else:
                changed_urls.append(url)
                details.append(SourceChangeDetail(url=url, status="changed", reason="SHA-256 digest changed."))

    if client is not None:
        _probe(client)
    else:
        with httpx.Client(
            headers=DEFAULT_HTTP_HEADERS,
            timeout=timeout_seconds,
            follow_redirects=True,
        ) as owned_client:
            _probe(owned_client)

    has_changes = bool(new_urls or removed_urls or changed_urls)
    return ChangeDetectionResult(
        has_changes=has_changes,
        changed_urls=changed_urls,
        unchanged_urls=unchanged_urls,
        new_urls=new_urls,
        removed_urls=removed_urls,
        details=details,
    )
