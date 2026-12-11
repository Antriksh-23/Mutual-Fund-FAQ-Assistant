"""Stage 1 — Allowlisted HTTP acquisition & SHA-256 fetch manifest (`ingest/fetch.py`).

Downloads official PDF and HTML corpus sources defined in `config/schemes.yaml`
and `config/sources.yaml` after strict pre-request domain allowlist/denylist
validation. Saves raw artifacts under `data/raw/<run_id>/` alongside
`fetch_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

import httpx
from bs4 import BeautifulSoup

from app.schemas import (
    DEFAULT_ALLOWLIST_DOMAINS,
    DEFAULT_DENYLIST_DOMAINS,
    CorpusPillar,
    SourceType,
    TopicTag,
    is_allowlisted_domain,
    is_groww_domain,
)
from app.settings import PROJECT_ROOT, AppConfigs, SourcesConfig, get_settings, load_all_configs

DEFAULT_HTTP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_SOFT_404_MARKERS: tuple[str, ...] = (
    "oops!!!!",
    "the resource you are looking for is not available",
    "404 not found",
)


class DomainGovernanceError(ValueError):
    """Raised when a URL fails strict allowlist/denylist governance prior to HTTP."""


class FetchError(RuntimeError):
    """Raised when downloading or validating an official corpus document fails."""


@dataclass(slots=True)
class CrawlSourceSpec:
    """Deduplicated official source target to download during ingestion."""

    source_id: str
    title: str
    url: str
    expected_kind: Literal["pdf", "html"]
    corpus_pillar: CorpusPillar
    source_type: SourceType
    scheme_ids: list[str] = field(default_factory=list)
    topic_tags: list[TopicTag] = field(default_factory=list)
    fallback_as_of_date: str | None = None
    is_consolidated_factsheet: bool = False


@dataclass(slots=True)
class FetchedArtifact:
    """Metadata recorded for each downloaded raw artifact in `fetch_manifest.json`."""

    source_id: str
    title: str
    source_url: str
    expected_kind: Literal["pdf", "html"]
    corpus_pillar: str
    source_type: str
    scheme_ids: list[str]
    topic_tags: list[str]
    fallback_as_of_date: str | None
    is_consolidated_factsheet: bool
    http_status: int
    content_type: str
    last_modified: str | None
    etag: str | None
    fetched_at: str
    sha256: str
    byte_length: int
    local_path: str


@dataclass(slots=True)
class FetchManifest:
    """Complete Stage 1 acquisition manifest persisted to `data/raw/<run_id>/fetch_manifest.json`."""

    run_id: str
    fetched_at: str
    raw_dir: str
    artifacts: list[FetchedArtifact]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "fetched_at": self.fetched_at,
            "raw_dir": self.raw_dir,
            "artifacts": [asdict(a) for a in self.artifacts],
        }

    @classmethod
    def from_file(cls, path: Path) -> FetchManifest:
        payload = json.loads(path.read_text(encoding="utf-8"))
        artifacts = [FetchedArtifact(**item) for item in payload["artifacts"]]
        return cls(
            run_id=payload["run_id"],
            fetched_at=payload["fetched_at"],
            raw_dir=payload["raw_dir"],
            artifacts=artifacts,
        )


def assert_url_allowed(url: str, sources: SourcesConfig | None = None) -> None:
    """Enforce strict allowlist/denylist governance before issuing any HTTP request."""
    if is_groww_domain(url):
        raise DomainGovernanceError(
            f"Refusing to fetch non-indexed groww_reference_url: {url!r}"
        )
    if not is_allowlisted_domain(
        url,
        allowlist=DEFAULT_ALLOWLIST_DOMAINS,
        denylist=DEFAULT_DENYLIST_DOMAINS,
        require_scheme=True,
    ):
        raise DomainGovernanceError(
            f"URL failed strict baseline domain allowlist/denylist check: {url!r}"
        )
    if sources is not None and not is_allowlisted_domain(
        url,
        allowlist=sources.allowlist_domains,
        denylist=sources.denylist_domains,
        require_scheme=True,
    ):
        raise DomainGovernanceError(
            f"URL failed configured sources.yaml allowlist/denylist check: {url!r}"
        )


def _infer_expected_kind(url: str) -> Literal["pdf", "html"]:
    return "pdf" if urlsplit(url).path.lower().endswith(".pdf") else "html"


def _add_or_merge_spec(
    registry: dict[str, CrawlSourceSpec],
    spec: CrawlSourceSpec,
) -> None:
    existing = registry.get(spec.url)
    if existing is None:
        registry[spec.url] = spec
        return
    for sid in spec.scheme_ids:
        if sid not in existing.scheme_ids:
            existing.scheme_ids.append(sid)
    for tag in spec.topic_tags:
        if tag not in existing.topic_tags:
            existing.topic_tags.append(tag)
    existing.is_consolidated_factsheet = (
        existing.is_consolidated_factsheet or spec.is_consolidated_factsheet
    )
    if existing.fallback_as_of_date is None and spec.fallback_as_of_date is not None:
        existing.fallback_as_of_date = spec.fallback_as_of_date


def collect_crawl_sources(configs: AppConfigs) -> list[CrawlSourceSpec]:
    """Collect deduplicated crawlable Pillar 1, 2, and 3 official sources."""
    registry: dict[str, CrawlSourceSpec] = {}

    scheme_core_tags = [
        TopicTag.EXPENSE_RATIO,
        TopicTag.EXIT_LOAD,
        TopicTag.MIN_SIP,
        TopicTag.RISKOMETER,
        TopicTag.BENCHMARK,
    ]

    for scheme in configs.schemes.schemes:
        urls = scheme.official_urls
        _add_or_merge_spec(
            registry,
            CrawlSourceSpec(
                source_id="hdfc_consolidated_factsheet",
                title="HDFC Mutual Fund Monthly Factsheet",
                url=urls.factsheet_pdf,
                expected_kind="pdf",
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                source_type=SourceType.FACTSHEET,
                scheme_ids=[scheme.scheme_id],
                topic_tags=list(scheme_core_tags),
                is_consolidated_factsheet=(
                    urls.factsheet_pdf == configs.sources.consolidated_factsheet_url
                ),
            ),
        )
        _add_or_merge_spec(
            registry,
            CrawlSourceSpec(
                source_id=f"{scheme.scheme_id}_sid",
                title=f"SID - {scheme.canonical_name}",
                url=urls.sid_pdf,
                expected_kind="pdf",
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                source_type=SourceType.SID,
                scheme_ids=[scheme.scheme_id],
                topic_tags=list(scheme_core_tags),
            ),
        )
        _add_or_merge_spec(
            registry,
            CrawlSourceSpec(
                source_id=f"{scheme.scheme_id}_kim",
                title=f"KIM - {scheme.canonical_name}",
                url=urls.kim_pdf,
                expected_kind="pdf",
                corpus_pillar=CorpusPillar.SCHEME_DOC,
                source_type=SourceType.KIM,
                scheme_ids=[scheme.scheme_id],
                topic_tags=list(scheme_core_tags),
            ),
        )

    # Ensure consolidated factsheet is always present even if scheme factsheet URLs diverge
    _add_or_merge_spec(
        registry,
        CrawlSourceSpec(
            source_id="hdfc_consolidated_factsheet",
            title="HDFC Mutual Fund Monthly Factsheet",
            url=configs.sources.consolidated_factsheet_url,
            expected_kind="pdf",
            corpus_pillar=CorpusPillar.SCHEME_DOC,
            source_type=SourceType.FACTSHEET,
            scheme_ids=[s.scheme_id for s in configs.schemes.schemes],
            topic_tags=list(scheme_core_tags),
            is_consolidated_factsheet=True,
        ),
    )

    for entry in configs.sources.regulatory_sources:
        _add_or_merge_spec(
            registry,
            CrawlSourceSpec(
                source_id=entry.id,
                title=entry.title,
                url=entry.url,
                expected_kind=_infer_expected_kind(entry.url),
                corpus_pillar=entry.corpus_pillar,
                source_type=entry.source_type,
                topic_tags=list(entry.topic_tags) or [TopicTag.INVESTOR_EDUCATION],
                fallback_as_of_date=entry.fallback_as_of_date,
            ),
        )

    for entry in configs.sources.service_guide_sources:
        _add_or_merge_spec(
            registry,
            CrawlSourceSpec(
                source_id=entry.id,
                title=entry.title,
                url=entry.url,
                expected_kind=_infer_expected_kind(entry.url),
                corpus_pillar=entry.corpus_pillar,
                source_type=entry.source_type,
                topic_tags=list(entry.topic_tags) or [TopicTag.STATEMENTS_CAPITAL_GAINS],
                fallback_as_of_date=entry.fallback_as_of_date,
            ),
        )

    # Include any unique educational URLs not already covered above
    for edu_key, edu_url in configs.sources.educational_urls.items():
        if edu_url in registry:
            continue
        host = urlsplit(edu_url).netloc.lower()
        src_type = (
            SourceType.SEBI_CIRCULAR
            if host.endswith("sebi.gov.in")
            else SourceType.AMFI_GUIDE
            if host.endswith("amfiindia.com")
            else SourceType.SERVICE_FAQ
        )
        _add_or_merge_spec(
            registry,
            CrawlSourceSpec(
                source_id=f"edu_{edu_key}",
                title=f"Official Investor Education ({edu_key})",
                url=edu_url,
                expected_kind=_infer_expected_kind(edu_url),
                corpus_pillar=CorpusPillar.REGULATORY_AMFI_SEBI,
                source_type=src_type,
                topic_tags=[TopicTag.INVESTOR_EDUCATION],
            ),
        )

    return list(registry.values())


def _safe_filename(index: int, spec: CrawlSourceSpec) -> str:
    """Create a short, deterministic, Windows-safe filename for a raw artifact."""
    raw_slug = unquote(spec.source_id).lower()
    slug = re.sub(r"[^a-z0-9_-]+", "_", raw_slug).strip("_")[:56] or "document"
    ext = "pdf" if spec.expected_kind == "pdf" else "html"
    return f"{index:02d}_{slug}.{ext}"


def _format_local_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_artifact_path(local_path: str) -> Path:
    """Resolve an artifact's `local_path` stored in `fetch_manifest.json`."""
    candidate = Path(local_path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def _validate_fetched_payload(
    response: httpx.Response,
    expected_kind: Literal["pdf", "html"],
) -> str:
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if response.status_code != 200:
        raise FetchError(f"HTTP {response.status_code} for {str(response.url)!r}")

    if expected_kind == "pdf":
        if "pdf" not in content_type:
            raise FetchError(
                f"Expected PDF content-type for {str(response.url)!r}, got {content_type!r}"
            )
        if not response.content.startswith(b"%PDF-"):
            raise FetchError(f"Missing %PDF- file header for {str(response.url)!r}")
        return content_type

    if "html" not in content_type:
        raise FetchError(
            f"Expected HTML content-type for {str(response.url)!r}, got {content_type!r}"
        )
    text = " ".join(BeautifulSoup(response.text, "html.parser").get_text(" ").split())
    lowered = text.lower()
    if len(text) < 100 or any(marker in lowered for marker in _SOFT_404_MARKERS):
        raise FetchError(f"Empty or soft-404 HTML payload for {str(response.url)!r}")
    return content_type


def fetch_one(
    client: httpx.Client,
    spec: CrawlSourceSpec,
    sources: SourcesConfig,
    dest_path: Path,
    *,
    max_retries: int = 3,
    backoff_seconds: float = 0.75,
) -> FetchedArtifact:
    """Validate governance, download one source with retries, verify payload, and write file."""
    assert_url_allowed(spec.url, sources)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.get(spec.url)
            final_url = str(response.url)
            # Re-verify final redirect target against allowlist/denylist
            assert_url_allowed(final_url, sources)

            if response.status_code >= 500 and attempt < max_retries - 1:
                time.sleep(backoff_seconds * (2**attempt))
                continue

            content_type = _validate_fetched_payload(response, spec.expected_kind)
            payload = response.content
            digest = hashlib.sha256(payload).hexdigest()

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(payload)

            return FetchedArtifact(
                source_id=spec.source_id,
                title=spec.title,
                source_url=spec.url,
                expected_kind=spec.expected_kind,
                corpus_pillar=spec.corpus_pillar.value,
                source_type=spec.source_type.value,
                scheme_ids=list(spec.scheme_ids),
                topic_tags=[tag.value for tag in spec.topic_tags],
                fallback_as_of_date=spec.fallback_as_of_date,
                is_consolidated_factsheet=spec.is_consolidated_factsheet,
                http_status=response.status_code,
                content_type=content_type,
                last_modified=response.headers.get("last-modified"),
                etag=response.headers.get("etag"),
                fetched_at=datetime.now(UTC).replace(microsecond=0).isoformat(),
                sha256=digest,
                byte_length=len(payload),
                local_path=_format_local_path(dest_path),
            )
        except DomainGovernanceError:
            raise
        except (httpx.TransportError, FetchError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_seconds * (2**attempt))

    raise FetchError(f"Failed to fetch {spec.url!r} after {max_retries} attempts: {last_exc}")


def run_fetch(
    *,
    config_dir: Path | None = None,
    raw_root_dir: Path | None = None,
    run_id: str | None = None,
    client: httpx.Client | None = None,
    timeout_seconds: float = 60.0,
) -> FetchManifest:
    """Download all allowlisted corpus documents into `data/raw/<run_id>/`."""
    settings = get_settings()
    configs = load_all_configs(config_dir)
    specs = collect_crawl_sources(configs)

    # Pre-check governance across every target before issuing any network request.
    for spec in specs:
        assert_url_allowed(spec.url, configs.sources)

    resolved_raw_root = raw_root_dir if raw_root_dir is not None else settings.resolved_raw_data_dir
    resolved_run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = resolved_raw_root / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    artifacts: list[FetchedArtifact] = []
    if client is not None:
        for idx, spec in enumerate(specs, start=1):
            dest = run_dir / _safe_filename(idx, spec)
            artifacts.append(fetch_one(client, spec, configs.sources, dest))
    else:
        with httpx.Client(
            headers=DEFAULT_HTTP_HEADERS,
            timeout=timeout_seconds,
            follow_redirects=True,
        ) as owned_client:
            for idx, spec in enumerate(specs, start=1):
                dest = run_dir / _safe_filename(idx, spec)
                artifacts.append(fetch_one(owned_client, spec, configs.sources, dest))

    manifest = FetchManifest(
        run_id=resolved_run_id,
        fetched_at=datetime.now(UTC).replace(microsecond=0).isoformat(),
        raw_dir=_format_local_path(run_dir),
        artifacts=artifacts,
    )
    manifest_path = run_dir / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_json_dict(), indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 allowlisted corpus fetcher.")
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args(argv)

    manifest = run_fetch(
        config_dir=args.config_dir,
        raw_root_dir=args.raw_dir,
        run_id=args.run_id,
    )
    print(f"Fetched {len(manifest.artifacts)} official sources to {manifest.raw_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
