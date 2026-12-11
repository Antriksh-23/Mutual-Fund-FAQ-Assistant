"""Phase 1 Task 4 offline unit tests for `ingest.preflight` URL governance & validation."""

from __future__ import annotations

import httpx

from app.schemas import is_groww_domain
from app.settings import load_all_configs
from ingest.preflight import (
    URLTarget,
    check_url_live,
    collect_config_urls,
    main,
    run_preflight,
    validate_url_governance,
)


def test_collect_config_urls_excludes_groww_and_deduplicates() -> None:
    configs = load_all_configs()
    targets = collect_config_urls(configs)
    urls = [t.url for t in targets]

    assert len(urls) == len(set(urls)), "Collected targets must be deduplicated by URL"
    assert all(not is_groww_domain(u) for u in urls)
    assert all(validate_url_governance(u, configs.sources) for u in urls)

    # All 5 scheme pages + consolidated factsheet + 5 SIDs + 5 KIMs + Pillar 2/3 URLs present
    crawlable = [t for t in targets if t.crawlable]
    non_crawlable = [t for t in targets if not t.crawlable]
    assert len(crawlable) >= 25
    assert len(non_crawlable) == 6  # 5 scheme_page URLs + hdfc_schemes_directory_url


def test_check_url_live_blocks_disallowed_domain_without_http_call() -> None:
    configs = load_all_configs()
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200)

    target = URLTarget(
        url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        expected_kind="html",
        crawlable=True,
        references=["test"],
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = check_url_live(client, target, configs.sources)

    assert calls == 0
    assert res.allowlisted is False
    assert res.valid is False
    assert res.http_status is None


def test_check_url_live_validates_pdf_html_soft404_and_retries() -> None:
    configs = load_all_configs()
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        url = str(request.url)
        if url.endswith("factsheet.pdf"):
            attempts += 1
            if attempts == 1:
                raise httpx.ReadTimeout("simulated transient timeout", request=request)
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.7\n%mock-pdf\n",
            )
        if url.endswith("bad.pdf"):
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html>not a pdf</html>",
            )
        if url.endswith("soft404.html"):
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><body>Oops!!!! The resource you are looking for is not available.</body></html>",
            )
        if url.endswith("/direct"):
            return httpx.Response(
                403,
                headers={"content-type": "text/html", "akamai-grn": "0.123"},
                text="<html><title>Access Denied</title>edgesuite.net</html>",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body>" + ("Official mutual fund disclosure content. " * 6) + "</body></html>",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pdf_ok = check_url_live(
            client,
            URLTarget("https://files.hdfcfund.com/factsheet.pdf", "pdf", True),
            configs.sources,
            backoff_seconds=0.0,
        )
        assert pdf_ok.valid is True
        assert pdf_ok.http_status == 200
        assert attempts == 2

        pdf_bad = check_url_live(
            client,
            URLTarget("https://files.hdfcfund.com/bad.pdf", "pdf", True),
            configs.sources,
            backoff_seconds=0.0,
        )
        assert pdf_bad.valid is False

        soft_404 = check_url_live(
            client,
            URLTarget("https://www.amfiindia.com/soft404.html", "html", True),
            configs.sources,
            backoff_seconds=0.0,
        )
        assert soft_404.valid is False

        waf_403 = check_url_live(
            client,
            URLTarget("https://www.hdfcfund.com/explore/mutual-funds/hdfc-mid-cap-fund/direct", "html", False),
            configs.sources,
            backoff_seconds=0.0,
        )
        assert waf_403.valid is False
        assert waf_403.http_status == 403
        assert "Akamai WAF" in waf_403.detail


def test_run_preflight_end_to_end_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.lower().endswith(".pdf"):
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.7\n%ok\n",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body>" + ("Verified official HDFC AMFI SEBI page. " * 6) + "</body></html>",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = run_preflight(client=client)
        assert len(results) >= 31
        assert all(r.valid for r in results)


def test_cli_help_exits_cleanly() -> None:
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
