"""Unit & integration tests for the Live & Manual Verification suite (`tests/verify_live_manual.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.settings import PROJECT_ROOT, Settings
from tests.verify_live_manual import (
    check_live_server,
    check_live_urls,
    check_snapshot_audit,
    run_live_manual_verification,
)


def test_snapshot_tier_a_and_quarantine_audit_passes() -> None:
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    outcome, spot_rows = check_snapshot_audit(snapshot_dir=current_dir)
    assert outcome.passed, outcome.errors
    assert len(spot_rows) == 25  # 5 schemes x 5 required attributes
    assert outcome.details["leaked_performance_chunks"] == 0
    assert outcome.details["tier_b_chunks_audited"] > 0


def test_live_url_preflight_wrapper_handles_mock_http() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.lower().endswith(".pdf"):
            return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"%PDF-1.7\n")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=(
                b"<html><body>"
                + (b"Official Mutual Fund Disclosure Content. " * 5)
                + b"</body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        outcome = check_live_urls(http_client=client)

    assert outcome.passed, outcome.errors
    assert outcome.details["failed_urls"] == 0
    assert outcome.details["passed_urls"] == outcome.details["total_urls"]


def test_live_server_embedded_uvicorn_and_zero_pii_logs(tmp_path: Path) -> None:
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    settings = Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="mock")
    outcome = check_live_server(
        snapshot_dir=current_dir,
        use_mock_llm=True,
        settings=settings,
    )
    assert outcome.passed, outcome.errors
    assert outcome.details["health"]["status"] == "ok"
    assert outcome.details["routes_observed"]["advisory_refusal"] == "ADVISORY"
    assert outcome.details["routes_observed"]["performance_redirect"] == "PERFORMANCE"
    assert outcome.details["routes_observed"]["out_of_scope"] == "OUT_OF_SCOPE"
    assert outcome.details["routes_observed"]["pii_pan_block"] == "PII_BLOCKED"
    assert (outcome.details["captured_log_lines"] or 0) >= 5

    # Verify full orchestrator wrapper in offline mode (skipping network/LLM)
    report = run_live_manual_verification(
        snapshot_dir=current_dir,
        verify_urls=False,
        verify_upstream=False,
        verify_live_llm=False,
        verify_server=True,
        use_mock_llm_for_server=True,
        settings=settings,
    )
    assert report.passed
    assert len(report.checks) == 5
    json_path = tmp_path / "live_report.json"
    json_path.write_text(json.dumps({"passed": report.passed}), encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["passed"] is True
