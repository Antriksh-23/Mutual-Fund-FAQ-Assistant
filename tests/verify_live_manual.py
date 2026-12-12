"""Live & Manual Verification Suite (`tests/verify_live_manual.py`).

Executes end-to-end live and manual-check automation against the real snapshot,
official AMC/AMFI/SEBI URLs, configured live LLM provider, and a live Uvicorn
FastAPI server:

  1. Live Official URL Pre-Flight (`ingest.preflight.run_preflight`)
  2. Tier A Fact Spot-Check & Performance-Table Quarantine Audit
  3. Live Upstream Change-Detection Check (`ingest.discover.detect_upstream_changes`)
  4. Live LLM Golden Q&A Benchmark (`tests.eval_golden_qa --live-llm`)
  5. Live FastAPI/Uvicorn Server Walkthrough + Zero-PII Log Audit

Usage:
    python -m tests.verify_live_manual
    python -m tests.verify_live_manual --skip-live-urls --skip-live-llm
    python -m tests.verify_live_manual --server-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import socket
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from app.main import _RedactingAccessLogFilter, create_app
from app.rag.llm_client import MockLLMClient
from app.schemas import (
    DISCLAIMER_TEXT,
    CorpusManifest,
    DocumentChunk,
    QueryRoute,
    SchemeAttributeKey,
    SchemeFactsStore,
    is_allowlisted_domain,
)
from app.settings import PROJECT_ROOT, Settings, get_settings, load_all_configs
from ingest.discover import ChangeDetectionResult, detect_upstream_changes
from ingest.parse_pdf import contains_performance_content
from ingest.preflight import PreflightResult, run_preflight
from ingest.run_pipeline import CHROMA_COLLECTION_NAME, _close_chroma_client
from ingest.verify import _LEAKED_PERF_TABLE_PATTERNS, verify_snapshot_artifacts
from tests.eval_golden_qa import GOLDEN_QA_PATH, GoldenEvalReport, run_golden_evaluation

DUMMY_PAN_MARKER = "ABCDE1234F"


@dataclass(slots=True)
class CheckOutcome:
    name: str
    passed: bool
    skipped: bool = False
    summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TierASpotCheckRow:
    scheme_id: str
    canonical_name: str
    attribute: str
    value: str
    source_doc_title: str
    source_as_of_date: str
    source_url: str


@dataclass(slots=True)
class LiveManualVerificationReport:
    checks: list[CheckOutcome] = field(default_factory=list)
    tier_a_spot_check: list[TierASpotCheckRow] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed or c.skipped for c in self.checks)


class _InMemoryLogCapture(logging.Handler):
    """Captures formatted log records in RAM to assert zero PII leakage."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:
            self.lines.append(str(record.msg))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def check_live_urls(
    *,
    config_dir: Path | None = None,
    crawlable_only: bool = False,
    http_client: httpx.Client | None = None,
) -> CheckOutcome:
    """Verify every official URL in YAML configs passes allowlist and live HTTP 200 checks."""
    results: list[PreflightResult] = run_preflight(
        config_dir=config_dir,
        crawlable_only=crawlable_only,
        client=http_client,
    )
    failed = [r for r in results if not r.valid]
    crawlable_failures = [r for r in failed if r.crawlable]
    non_crawlable_akamai = [
        r for r in failed if not r.crawlable and "Akamai WAF" in r.detail
    ]
    hard_failures = [
        r for r in failed if r.crawlable or "Akamai WAF" not in r.detail
    ]
    errors = [f"{r.url} ({r.http_status}): {r.detail}" for r in hard_failures]
    notes = [f"{r.url} ({r.http_status}): {r.detail}" for r in non_crawlable_akamai]
    return CheckOutcome(
        name="live_url_preflight",
        passed=len(hard_failures) == 0,
        summary=(
            f"{len(results) - len(failed)}/{len(results)} official URLs returned HTTP 200 PDF/HTML"
            + (
                f" ({len(non_crawlable_akamai)} non-crawlable citation URL(s) Akamai-protected)"
                if non_crawlable_akamai
                else ""
            )
        ),
        details={
            "total_urls": len(results),
            "passed_urls": len(results) - len(failed),
            "failed_urls": len(failed),
            "crawlable_failures": len(crawlable_failures),
            "non_crawlable_akamai_notes": notes,
        },
        errors=errors,
    )


def check_snapshot_audit(
    *,
    snapshot_dir: Path,
    config_dir: Path | None = None,
) -> tuple[CheckOutcome, list[TierASpotCheckRow]]:
    """Verify Tier A facts completeness/allowlist and zero performance leaks in Tier B chunks."""
    configs = load_all_configs(config_dir)
    facts_path = snapshot_dir / "scheme_facts.json"
    manifest_path = snapshot_dir / "corpus_manifest.json"
    bm25_path = snapshot_dir / "bm25_index.pkl"

    errors: list[str] = []
    spot_rows: list[TierASpotCheckRow] = []

    if not facts_path.is_file() or not manifest_path.is_file() or not bm25_path.is_file():
        return (
            CheckOutcome(
                name="snapshot_tier_a_and_quarantine_audit",
                passed=False,
                summary=f"Snapshot artifacts missing under {snapshot_dir}",
                errors=[f"Missing required snapshot artifacts in {snapshot_dir}"],
            ),
            spot_rows,
        )

    facts_store = SchemeFactsStore.model_validate_json(facts_path.read_text(encoding="utf-8"))
    manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    verified_urls = manifest.verified_urls()

    with bm25_path.open("rb") as fh:
        bm25_payload = pickle.load(fh)
    chunks = [DocumentChunk.model_validate(item) for item in bm25_payload.get("chunks", [])]

    verify_snapshot_artifacts(
        snapshot_dir,
        chroma_collection_name=CHROMA_COLLECTION_NAME,
        expected_chunk_count=len(chunks),
    )
    _close_chroma_client(None)

    expected_scheme_ids = [s.scheme_id for s in configs.schemes.schemes]
    for sid in expected_scheme_ids:
        rec = facts_store.schemes.get(sid)
        if rec is None:
            errors.append(f"Missing scheme {sid!r} in scheme_facts.json")
            continue
        for attr_key in SchemeAttributeKey:
            attr = getattr(rec.attributes, attr_key.value, None)
            if attr is None or not attr.value.strip():
                errors.append(f"{sid}.{attr_key.value} is empty")
                continue
            if not is_allowlisted_domain(attr.source_url, require_scheme=True):
                errors.append(f"{sid}.{attr_key.value} URL not allowlisted: {attr.source_url}")
            if attr.source_url not in verified_urls:
                errors.append(f"{sid}.{attr_key.value} URL missing from corpus_manifest: {attr.source_url}")
            try:
                date.fromisoformat(attr.source_as_of_date)
            except ValueError:
                errors.append(f"{sid}.{attr_key.value} invalid ISO date: {attr.source_as_of_date!r}")
            spot_rows.append(
                TierASpotCheckRow(
                    scheme_id=sid,
                    canonical_name=rec.canonical_name,
                    attribute=attr_key.value,
                    value=attr.value,
                    source_doc_title=attr.source_doc_title,
                    source_as_of_date=attr.source_as_of_date,
                    source_url=attr.source_url,
                )
            )

    leaked_chunks: list[str] = []
    for chunk in chunks:
        meta = chunk.metadata
        if not chunk.is_indexable or meta.contains_performance_numbers:
            leaked_chunks.append(f"non-indexable chunk {chunk.chunk_id}")
            continue
        if contains_performance_content(chunk.content_raw, meta.section_path) or any(
            pat.search(chunk.content_raw) for pat in _LEAKED_PERF_TABLE_PATTERNS
        ):
            leaked_chunks.append(f"performance content in {chunk.chunk_id} ({meta.section_path!r})")

    if leaked_chunks:
        errors.extend(leaked_chunks[:10])

    return (
        CheckOutcome(
            name="snapshot_tier_a_and_quarantine_audit",
            passed=len(errors) == 0,
            summary=(
                f"Verified {len(spot_rows)} Tier A attributes across {len(expected_scheme_ids)} schemes; "
                f"audited {len(chunks)} Tier B chunks (0 performance leaks)"
                if not errors
                else f"Snapshot audit found {len(errors)} issue(s)"
            ),
            details={
                "snapshot_id": manifest.snapshot_id,
                "snapshot_date": manifest.snapshot_date,
                "tier_a_attributes_verified": len(spot_rows),
                "tier_b_chunks_audited": len(chunks),
                "leaked_performance_chunks": len(leaked_chunks),
            },
            errors=errors,
        ),
        spot_rows,
    )


def check_upstream_sync(
    *,
    snapshot_dir: Path,
    config_dir: Path | None = None,
    http_client: httpx.Client | None = None,
) -> CheckOutcome:
    """Run read-only conditional change detection against live upstream headers."""
    configs = load_all_configs(config_dir)
    manifest_path = snapshot_dir / "corpus_manifest.json"
    if not manifest_path.is_file():
        return CheckOutcome(
            name="upstream_change_detection",
            passed=False,
            summary="Missing corpus_manifest.json",
            errors=[f"Missing {manifest_path}"],
        )
    manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    result: ChangeDetectionResult = detect_upstream_changes(configs, manifest, client=http_client)
    return CheckOutcome(
        name="upstream_change_detection",
        passed=True,
        summary=(
            f"has_changes={result.has_changes} | changed={len(result.changed_urls)} | "
            f"unchanged={len(result.unchanged_urls)}"
        ),
        details={
            "has_changes": result.has_changes,
            "changed_urls": list(result.changed_urls),
            "new_urls": list(result.new_urls),
            "removed_urls": list(result.removed_urls),
            "unchanged_count": len(result.unchanged_urls),
            "reasons": {d.url: f"{d.status}: {d.reason}" for d in result.details},
        },
    )


def check_live_golden_eval(
    *,
    snapshot_dir: Path,
    golden_path: Path = GOLDEN_QA_PATH,
    live_llm: bool = True,
    settings: Settings | None = None,
) -> CheckOutcome:
    """Run Golden Q&A benchmark against the configured live LLM provider."""
    resolved_settings = settings or get_settings()
    report: GoldenEvalReport = run_golden_evaluation(
        snapshot_dir=snapshot_dir,
        golden_path=golden_path,
        live_llm=live_llm,
        settings=resolved_settings,
    )
    _close_chroma_client(None)
    failed = [o for o in report.outcomes if o.failures]
    errors = [f"[{o.case_id}] {o.query} -> {o.failures}" for o in failed]
    passed = report.compliance_rate_pct == 100.0 and report.factual_accuracy_pct >= 98.0
    return CheckOutcome(
        name="live_llm_golden_eval",
        passed=passed,
        summary=(
            f"provider={resolved_settings.llm_provider if live_llm else 'mock'} | "
            f"accuracy={report.factual_passed}/{report.total_cases} ({report.factual_accuracy_pct:.1f}%) | "
            f"compliance={report.compliance_passed}/{report.total_cases} ({report.compliance_rate_pct:.1f}%) | "
            f"llm_calls={report.llm_calls} | tokens={report.prompt_tokens + report.completion_tokens}"
        ),
        details={
            "live_llm": live_llm,
            "provider": resolved_settings.llm_provider if live_llm else "mock",
            "total_cases": report.total_cases,
            "factual_passed": report.factual_passed,
            "factual_accuracy_pct": round(report.factual_accuracy_pct, 2),
            "compliance_passed": report.compliance_passed,
            "compliance_rate_pct": round(report.compliance_rate_pct, 2),
            "llm_calls": report.llm_calls,
            "tier_a_zero_llm_queries": report.tier_a_zero_llm_queries,
            "prompt_tokens": report.prompt_tokens,
            "completion_tokens": report.completion_tokens,
        },
        errors=errors,
    )


def _exercise_live_http_server(
    base_url: str,
    *,
    log_capture: _InMemoryLogCapture | None = None,
) -> CheckOutcome:
    """Verify /, /api/health, /api/config, and /api/chat flows against a live HTTP server."""
    errors: list[str] = []
    routes_observed: dict[str, str] = {}

    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        # 1. GET /
        root_resp = client.get("/")
        if root_resp.status_code != 200:
            errors.append(f"GET / returned {root_resp.status_code}")
        else:
            if DISCLAIMER_TEXT not in root_resp.text:
                errors.append("GET / missing exact disclaimer text")
            if root_resp.text.count('class="example-chip"') != 3:
                errors.append("GET / does not contain exactly 3 example chips")

        # 2. GET /api/health
        health_resp = client.get("/api/health")
        if health_resp.status_code != 200:
            errors.append(f"GET /api/health returned {health_resp.status_code}")
            health_data: dict[str, Any] = {}
        else:
            health_data = health_resp.json()
            if health_data.get("status") != "ok" or health_data.get("schemes_loaded") != 5:
                errors.append(f"Unexpected /api/health payload: {health_data}")

        # 3. GET /api/config
        cfg_resp = client.get("/api/config")
        if cfg_resp.status_code != 200:
            errors.append(f"GET /api/config returned {cfg_resp.status_code}")
            cfg_data: dict[str, Any] = {}
        else:
            cfg_data = cfg_resp.json()
            if cfg_data.get("disclaimer") != DISCLAIMER_TEXT:
                errors.append(f"Unexpected disclaimer in /api/config: {cfg_data.get('disclaimer')!r}")
            if len(cfg_data.get("example_questions", [])) != 3:
                errors.append("Expected 3 example_questions in /api/config")
            if len(cfg_data.get("supported_schemes", [])) != 5:
                errors.append("Expected 5 supported_schemes in /api/config")

        # 4. POST /api/chat across all 3 chips + core routes + dummy PAN
        test_queries: list[tuple[str, str, QueryRoute]] = [
            (f"chip_{idx + 1}", q, QueryRoute.FACTUAL_SCHEME if idx < 2 else QueryRoute.FACTUAL_REGULATORY_PROCESS)
            for idx, q in enumerate(cfg_data.get("example_questions", []))
        ]
        test_queries.extend(
            [
                ("factual_risk_benchmark", "What is the riskometer and benchmark index of HDFC Multi Cap Fund?", QueryRoute.FACTUAL_SCHEME),
                ("elss_non_elss_trap", "What is the ELSS lock-in period for HDFC Mid Cap Fund?", QueryRoute.FACTUAL_REGULATORY_PROCESS),
                ("advisory_refusal", "Should I invest in HDFC Mid Cap Fund?", QueryRoute.ADVISORY),
                ("performance_redirect", "What is the 3 year return of HDFC Small Cap Fund?", QueryRoute.PERFORMANCE),
                ("out_of_scope", "What is the expense ratio of SBI Bluechip Fund?", QueryRoute.OUT_OF_SCOPE),
                ("pii_pan_block", f"Check my PAN {DUMMY_PAN_MARKER}", QueryRoute.PII_BLOCKED),
            ]
        )

        for label, query_text, expected_route in test_queries:
            resp = client.post("/api/chat", json={"query": query_text})
            if resp.status_code != 200:
                errors.append(f"POST /api/chat ({label}) returned HTTP {resp.status_code}")
                continue
            payload = resp.json()
            routes_observed[label] = payload.get("route", "")
            if payload.get("route") != expected_route.value:
                errors.append(
                    f"POST /api/chat ({label}) expected route {expected_route.value}, got {payload.get('route')}"
                )
            sentences = payload.get("answer_sentences", [])
            if not (1 <= len(sentences) <= 3):
                errors.append(f"POST /api/chat ({label}) sentence count {len(sentences)} outside 1..3")
            citation_url = payload.get("citation_url", "")
            if not is_allowlisted_domain(citation_url, require_scheme=True):
                errors.append(f"POST /api/chat ({label}) non-allowlisted citation: {citation_url}")
            expected_footer = f"Last updated from sources: {payload.get('last_updated')}"
            if expected_footer not in payload.get("formatted_response", ""):
                errors.append(f"POST /api/chat ({label}) missing freshness footer")
            if label == "pii_pan_block":
                if DUMMY_PAN_MARKER in resp.text:
                    errors.append("PAN marker echoed in /api/chat response body")
                if "no-store" not in resp.headers.get("cache-control", "").lower():
                    errors.append("Missing Cache-Control: no-store on /api/chat")

        # Verify query-string redaction filter if someone accidentally hits /api/chat?query=...
        qs_resp = client.post(
            f"/api/chat?query={DUMMY_PAN_MARKER}",
            json={"query": "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?"},
        )
        if qs_resp.status_code != 200:
            errors.append(f"POST /api/chat with query string returned {qs_resp.status_code}")

    if log_capture is not None:
        # Allow uvicorn worker thread to flush its access log record
        time.sleep(0.1)
        joined_logs = "\n".join(log_capture.lines)
        if DUMMY_PAN_MARKER in joined_logs:
            errors.append(f"PII leak detected in server logs: {DUMMY_PAN_MARKER} found")

    return CheckOutcome(
        name="live_server_and_pii_log_audit",
        passed=len(errors) == 0,
        summary=(
            f"Verified live FastAPI server at {base_url} across {len(routes_observed)} chat flows "
            f"with zero PII in logs/responses"
            if not errors
            else f"Live server verification failed with {len(errors)} error(s)"
        ),
        details={
            "base_url": base_url,
            "health": health_data,
            "routes_observed": routes_observed,
            "captured_log_lines": len(log_capture.lines) if log_capture is not None else None,
        },
        errors=errors,
    )


def check_live_server(
    *,
    snapshot_dir: Path,
    server_url: str | None = None,
    use_mock_llm: bool = False,
    settings: Settings | None = None,
) -> CheckOutcome:
    """Run live HTTP server walkthrough against either `--server-url` or an ephemeral Uvicorn instance."""
    if server_url:
        return _exercise_live_http_server(server_url.rstrip("/"), log_capture=None)

    resolved_settings = settings or get_settings()
    if resolved_settings.resolved_snapshot_dir != snapshot_dir:
        resolved_settings = resolved_settings.model_copy(update={"snapshot_dir": snapshot_dir})

    llm_client = MockLLMClient() if use_mock_llm else None
    app = create_app(settings=resolved_settings, llm_client=llm_client)

    log_capture = _InMemoryLogCapture()
    log_capture.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
    watched_loggers = [
        logging.getLogger("uvicorn"),
        logging.getLogger("uvicorn.access"),
        logging.getLogger("uvicorn.error"),
        logging.getLogger("app"),
    ]
    for lg in watched_loggers:
        lg.addHandler(log_capture)

    port = _find_free_port()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="info",
        access_log=True,
    )
    # Configure uvicorn logging first so our capture handler and redaction filter
    # remain attached to `uvicorn.access` and `uvicorn.error` throughout the run.
    config.configure_logging()
    for lg in watched_loggers:
        if log_capture not in lg.handlers:
            lg.addHandler(log_capture)
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _RedactingAccessLogFilter) for f in access_logger.filters):
        access_logger.addFilter(_RedactingAccessLogFilter())

    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        deadline = time.monotonic() + 30.0
        ready = False
        while time.monotonic() < deadline:
            if not thread.is_alive():
                break
            try:
                r = httpx.get(f"{base_url}/api/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            return CheckOutcome(
                name="live_server_and_pii_log_audit",
                passed=False,
                summary=f"Embedded Uvicorn server at {base_url} failed to become ready within 30s",
                errors=["Embedded Uvicorn server startup timed out or failed health check"],
            )
        return _exercise_live_http_server(base_url, log_capture=log_capture)
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        for lg in watched_loggers:
            lg.removeHandler(log_capture)
        _close_chroma_client(None)


def run_live_manual_verification(
    *,
    snapshot_dir: Path | None = None,
    config_dir: Path | None = None,
    verify_urls: bool = True,
    verify_upstream: bool = True,
    verify_live_llm: bool = True,
    verify_server: bool = True,
    server_url: str | None = None,
    use_mock_llm_for_server: bool = False,
    settings: Settings | None = None,
) -> LiveManualVerificationReport:
    """Execute the full Live & Manual Verification checklist and return a structured report."""
    resolved_settings = settings or get_settings()
    resolved_snap = snapshot_dir or resolved_settings.resolved_snapshot_dir
    resolved_cfg = config_dir or resolved_settings.resolved_config_dir

    report = LiveManualVerificationReport()

    if verify_urls:
        report.checks.append(check_live_urls(config_dir=resolved_cfg))
    else:
        report.checks.append(
            CheckOutcome(name="live_url_preflight", passed=True, skipped=True, summary="Skipped (--skip-live-urls)")
        )

    audit_outcome, spot_rows = check_snapshot_audit(snapshot_dir=resolved_snap, config_dir=resolved_cfg)
    report.checks.append(audit_outcome)
    report.tier_a_spot_check = spot_rows

    if verify_upstream:
        report.checks.append(check_upstream_sync(snapshot_dir=resolved_snap, config_dir=resolved_cfg))
    else:
        report.checks.append(
            CheckOutcome(name="upstream_change_detection", passed=True, skipped=True, summary="Skipped (--skip-upstream)")
        )

    if verify_live_llm:
        report.checks.append(
            check_live_golden_eval(snapshot_dir=resolved_snap, live_llm=True, settings=resolved_settings)
        )
    else:
        report.checks.append(
            CheckOutcome(name="live_llm_golden_eval", passed=True, skipped=True, summary="Skipped (--skip-live-llm)")
        )

    if verify_server:
        report.checks.append(
            check_live_server(
                snapshot_dir=resolved_snap,
                server_url=server_url,
                use_mock_llm=use_mock_llm_for_server,
                settings=resolved_settings,
            )
        )
    else:
        report.checks.append(
            CheckOutcome(name="live_server_and_pii_log_audit", passed=True, skipped=True, summary="Skipped (--skip-server)")
        )

    return report


def _print_report(report: LiveManualVerificationReport) -> None:
    print("=" * 80)
    print("LIVE & MANUAL VERIFICATION REPORT")
    print("=" * 80)
    for chk in report.checks:
        status = "SKIP" if chk.skipped else ("PASS" if chk.passed else "FAIL")
        print(f"[{status}] {chk.name}: {chk.summary}")
        for err in chk.errors:
            print(f"       ERROR: {err}")

    if report.tier_a_spot_check:
        print("\nTier A Fact Spot-Check (5 Schemes x 5 Attributes):")
        for row in report.tier_a_spot_check:
            print(
                f"  - {row.scheme_id} | {row.attribute} = {row.value} "
                f"({row.source_doc_title}, as_of={row.source_as_of_date})"
            )

    print("=" * 80)
    print(f"OVERALL: {'PASS' if report.passed else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Live & Manual Verification suite.")
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--skip-live-urls", action="store_true")
    parser.add_argument("--skip-upstream", action="store_true")
    parser.add_argument("--skip-live-llm", action="store_true")
    parser.add_argument("--skip-server", action="store_true")
    parser.add_argument("--server-url", type=str, default=None, help="Existing live server base URL (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args(argv)

    report = run_live_manual_verification(
        snapshot_dir=args.snapshot_dir,
        config_dir=args.config_dir,
        verify_urls=not args.skip_live_urls,
        verify_upstream=not args.skip_upstream,
        verify_live_llm=not args.skip_live_llm,
        verify_server=not args.skip_server,
        server_url=args.server_url,
    )
    _print_report(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "passed": report.passed,
            "checks": [asdict(c) for c in report.checks],
            "tier_a_spot_check": [asdict(r) for r in report.tier_a_spot_check],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
