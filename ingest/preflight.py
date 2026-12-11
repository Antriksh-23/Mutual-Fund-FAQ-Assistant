"""Phase 1 Task 4 URL pre-flight validation across `config/*.yaml`.

Verifies that every official URL in `config/schemes.yaml`, `config/sources.yaml`,
and `config/templates.yaml` (excluding non-indexed `groww_reference_url` seed
metadata) passes strict domain allowlist/denylist governance and resolves cleanly
over HTTP with valid PDF or HTML content.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup

from app.schemas import is_allowlisted_domain, is_groww_domain
from app.settings import AppConfigs, SourcesConfig, load_all_configs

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


@dataclass(slots=True)
class URLTarget:
    """Unique URL collected from project configuration registries."""

    url: str
    expected_kind: Literal["pdf", "html"]
    crawlable: bool
    references: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PreflightResult:
    """Validation outcome for a single configuration URL."""

    url: str
    expected_kind: Literal["pdf", "html"]
    crawlable: bool
    allowlisted: bool
    http_status: int | None
    content_type: str
    valid: bool
    detail: str
    references: list[str]


def _infer_expected_kind(url: str) -> Literal["pdf", "html"]:
    path = urlsplit(url).path.lower()
    return "pdf" if path.endswith(".pdf") else "html"


def _add_target(
    registry: dict[str, URLTarget],
    url: str,
    expected_kind: Literal["pdf", "html"],
    crawlable: bool,
    reference: str,
) -> None:
    if url not in registry:
        registry[url] = URLTarget(
            url=url,
            expected_kind=expected_kind,
            crawlable=crawlable,
            references=[reference],
        )
        return
    target = registry[url]
    target.references.append(reference)
    # If any registry entry treats the URL as crawlable, keep crawlable=True
    target.crawlable = target.crawlable or crawlable


def collect_config_urls(configs: AppConfigs) -> list[URLTarget]:
    """Collect deduplicated official URLs from schemes, sources, and templates configs.

    `groww_reference_url` entries are verified as groww.in seed metadata and
    intentionally excluded from crawlable/citable URL checks.
    """
    registry: dict[str, URLTarget] = {}

    for scheme in configs.schemes.schemes:
        if not is_groww_domain(scheme.groww_reference_url):
            raise ValueError(
                f"Expected groww_reference_url on groww.in for {scheme.scheme_id}, "
                f"got {scheme.groww_reference_url!r}."
            )
        urls = scheme.official_urls
        _add_target(
            registry,
            urls.scheme_page,
            "html",
            False,
            f"schemes.yaml:{scheme.scheme_id}.scheme_page",
        )
        _add_target(
            registry,
            urls.factsheet_pdf,
            "pdf",
            True,
            f"schemes.yaml:{scheme.scheme_id}.factsheet_pdf",
        )
        _add_target(
            registry,
            urls.sid_pdf,
            "pdf",
            True,
            f"schemes.yaml:{scheme.scheme_id}.sid_pdf",
        )
        _add_target(
            registry,
            urls.kim_pdf,
            "pdf",
            True,
            f"schemes.yaml:{scheme.scheme_id}.kim_pdf",
        )

    sources = configs.sources
    _add_target(
        registry,
        sources.consolidated_factsheet_url,
        "pdf",
        True,
        "sources.yaml:consolidated_factsheet_url",
    )
    _add_target(
        registry,
        sources.hdfc_schemes_directory_url,
        "html",
        False,
        "sources.yaml:hdfc_schemes_directory_url",
    )
    for key, edu_url in sources.educational_urls.items():
        _add_target(
            registry,
            edu_url,
            _infer_expected_kind(edu_url),
            True,
            f"sources.yaml:educational_urls.{key}",
        )
    for entry in sources.regulatory_sources:
        _add_target(
            registry,
            entry.url,
            _infer_expected_kind(entry.url),
            True,
            f"sources.yaml:regulatory_sources.{entry.id}",
        )
    for entry in sources.service_guide_sources:
        _add_target(
            registry,
            entry.url,
            _infer_expected_kind(entry.url),
            True,
            f"sources.yaml:service_guide_sources.{entry.id}",
        )

    templates = configs.templates
    template_entries = {
        "advisory_refusal": templates.advisory_refusal,
        "performance_factsheet_only": templates.performance_factsheet_only,
        "pii_blocked": templates.pii_blocked,
        "out_of_scope": templates.out_of_scope,
        "scheme_ambiguity": templates.scheme_ambiguity,
        "low_confidence_abstain": templates.low_confidence_abstain,
    }
    for name, tpl in template_entries.items():
        resolved_url = tpl.citation_url
        if resolved_url is None and tpl.citation_url_key is not None:
            resolved_url = sources.educational_urls.get(tpl.citation_url_key)
        if resolved_url is None:
            raise ValueError(f"Template {name!r} has neither citation_url nor resolvable key.")
        _add_target(
            registry,
            resolved_url,
            _infer_expected_kind(resolved_url),
            False,
            f"templates.yaml:{name}",
        )

    return list(registry.values())


def validate_url_governance(url: str, sources: SourcesConfig) -> bool:
    """Check strict allowlist + denylist governance before making any HTTP call."""
    if is_groww_domain(url):
        return False
    return is_allowlisted_domain(
        url,
        allowlist=sources.allowlist_domains,
        denylist=sources.denylist_domains,
        require_scheme=True,
    )


def _validate_response_body(
    response: httpx.Response,
    expected_kind: Literal["pdf", "html"],
) -> tuple[bool, str]:
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if response.status_code != 200:
        if response.status_code == 403 and (
            "akamai-grn" in response.headers
            or "edgesuite.net" in response.text.lower()
        ):
            return False, "HTTP 403 (Akamai WAF blocks automated HTTP clients)"
        return False, f"HTTP {response.status_code}"

    if expected_kind == "pdf":
        if "pdf" not in content_type:
            return False, f"Expected PDF content-type, got {content_type!r}"
        if not response.content.startswith(b"%PDF-"):
            return False, "Missing %PDF- file signature"
        return True, "OK (PDF verified)"

    if "html" not in content_type:
        return False, f"Expected HTML content-type, got {content_type!r}"
    text = " ".join(BeautifulSoup(response.text, "html.parser").get_text(" ").split())
    lowered = text.lower()
    if len(text) < 100 or any(marker in lowered for marker in _SOFT_404_MARKERS):
        return False, "HTML soft-404 or empty response body"
    return True, "OK (HTML verified)"


def check_url_live(
    client: httpx.Client,
    target: URLTarget,
    sources: SourcesConfig,
    *,
    max_retries: int = 3,
    backoff_seconds: float = 0.5,
) -> PreflightResult:
    """Validate governance and perform HTTP 200 + content-type verification."""
    allowlisted = validate_url_governance(target.url, sources)
    if not allowlisted:
        return PreflightResult(
            url=target.url,
            expected_kind=target.expected_kind,
            crawlable=target.crawlable,
            allowlisted=False,
            http_status=None,
            content_type="",
            valid=False,
            detail="Failed strict domain allowlist/denylist check (request blocked)",
            references=list(target.references),
        )

    last_error: str | None = None
    for attempt in range(max_retries):
        try:
            response = client.get(target.url)
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            valid, detail = _validate_response_body(response, target.expected_kind)
            # Retry on transient 5xx responses
            if not valid and response.status_code >= 500 and attempt < max_retries - 1:
                time.sleep(backoff_seconds * (2**attempt))
                continue
            return PreflightResult(
                url=target.url,
                expected_kind=target.expected_kind,
                crawlable=target.crawlable,
                allowlisted=True,
                http_status=response.status_code,
                content_type=content_type,
                valid=valid,
                detail=detail,
                references=list(target.references),
            )
        except httpx.TransportError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries - 1:
                time.sleep(backoff_seconds * (2**attempt))

    return PreflightResult(
        url=target.url,
        expected_kind=target.expected_kind,
        crawlable=target.crawlable,
        allowlisted=True,
        http_status=None,
        content_type="",
        valid=False,
        detail=last_error or "HTTP request failed",
        references=list(target.references),
    )


def run_preflight(
    config_dir: Path | None = None,
    *,
    crawlable_only: bool = False,
    client: httpx.Client | None = None,
    timeout_seconds: float = 45.0,
) -> list[PreflightResult]:
    """Run governance and live HTTP verification for configured URLs."""
    configs = load_all_configs(config_dir)
    targets = collect_config_urls(configs)
    if crawlable_only:
        targets = [t for t in targets if t.crawlable]

    if client is not None:
        return [check_url_live(client, target, configs.sources) for target in targets]

    with httpx.Client(
        headers=DEFAULT_HTTP_HEADERS,
        timeout=timeout_seconds,
        follow_redirects=True,
    ) as owned_client:
        return [check_url_live(owned_client, target, configs.sources) for target in targets]


def _format_summary(results: list[PreflightResult]) -> str:
    lines: list[str] = []
    for res in results:
        status_str = str(res.http_status) if res.http_status is not None else "ERR"
        scope = "crawlable" if res.crawlable else "citation "
        flag = "PASS" if res.valid else "FAIL"
        lines.append(
            f"[{flag}] [{scope}] [{status_str:>3s}] [{res.expected_kind:<4s}] "
            f"{res.url} -- {res.detail}"
        )

    total = len(results)
    passed = sum(1 for r in results if r.valid)
    crawlable_total = sum(1 for r in results if r.crawlable)
    crawlable_passed = sum(1 for r in results if r.crawlable and r.valid)
    lines.append("")
    lines.append(
        f"Summary: {passed}/{total} URLs passed "
        f"(crawlable ingestion URLs: {crawlable_passed}/{crawlable_total})"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify allowlist compliance and HTTP 200 status for config/*.yaml URLs."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Optional override path to config directory (defaults to settings.config_dir).",
    )
    parser.add_argument(
        "--crawlable-only",
        action="store_true",
        help="Only check crawlable PDF/HTML ingestion & educational URLs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON results instead of human-readable table.",
    )
    args = parser.parse_args(argv)

    results = run_preflight(args.config_dir, crawlable_only=args.crawlable_only)
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(_format_summary(results))

    return 0 if all(r.valid for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
