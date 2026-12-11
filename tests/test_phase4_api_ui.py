"""Phase 4 unit and integration tests for FastAPI backend (`app/main.py`) & Minimal Web UI (`app/static/*`)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import STATIC_DIR, _RedactingAccessLogFilter, create_app
from app.rag.llm_client import MockLLMClient
from app.schemas import DISCLAIMER_TEXT, QueryRoute, is_allowlisted_domain
from app.settings import PROJECT_ROOT, Settings, load_all_configs


def test_phase4_static_ui_assets_and_zero_pii_surface() -> None:
    """Verify static HTML/CSS/JS satisfy zero-PII and UI contract rules."""
    html_text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    js_text = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    configs = load_all_configs()

    # Disclaimer present verbatim and non-collapsible
    assert DISCLAIMER_TEXT in html_text
    assert configs.templates.disclaimer == DISCLAIMER_TEXT

    # Exactly 3 example chips in fallback HTML matching templates.yaml
    chip_matches = re.findall(r'class="example-chip"', html_text)
    assert len(chip_matches) == 3
    for q in configs.templates.example_questions:
        assert q in html_text

    # Zero-PII form hygiene
    assert 'autocomplete="off"' in html_text
    assert 'type="email"' not in html_text.lower()
    assert 'type="password"' not in html_text.lower()
    assert 'type="tel"' not in html_text.lower()

    # No client-side persistence of prompts/history
    assert "localStorage" not in js_text
    assert "sessionStorage" not in js_text
    assert "document.cookie" not in js_text
    assert "innerHTML" not in js_text

    # Sticky header & mobile media query present in CSS
    assert "position: sticky" in css_text
    assert "@media (max-width: 640px)" in css_text


def test_phase4_access_log_filter_strips_chat_querystring() -> None:
    """Ensure accidental `?query=...` on `/api/chat` is scrubbed from access log records."""
    log_filter = _RedactingAccessLogFilter()
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s" %d',
        args=("127.0.0.1:1234", "POST /api/chat?query=ABCDE1234F HTTP/1.1", 200),
        exc_info=None,
    )
    assert log_filter.filter(record) is True
    rendered = record.getMessage()
    assert "ABCDE1234F" not in rendered
    assert "/api/chat HTTP/1.1" in rendered


def test_phase4_degraded_mode_when_snapshot_missing(tmp_path: Path) -> None:
    """Server starts cleanly in degraded state if snapshot directory is missing."""
    missing_snap = tmp_path / "does_not_exist"
    settings = Settings(_env_file=None, snapshot_dir=missing_snap, llm_provider="mock")
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "degraded"
        assert health_data["schemes_loaded"] == 0
        assert health_data["snapshot_id"] is None

        # Config and static UI remain available
        cfg_resp = client.get("/api/config")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["disclaimer"] == DISCLAIMER_TEXT

        # Chat returns clean 503 without echoing query/PII
        chat_resp = client.post("/api/chat", json={"query": "My PAN is ABCDE1234F"})
        assert chat_resp.status_code == 503
        assert "ABCDE1234F" not in chat_resp.text


def test_phase4_live_snapshot_api_and_zero_pii_logging(caplog: pytest.LogCaptureFixture) -> None:
    """Test /, /static/*, /api/config, /api/health, and /api/chat against live snapshot."""
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    settings = Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="mock")
    app = create_app(settings=settings, llm_client=MockLLMClient())

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            # 1. GET /
            root_resp = client.get("/")
            assert root_resp.status_code == 200
            assert "text/html" in root_resp.headers["content-type"]
            assert DISCLAIMER_TEXT in root_resp.text
            assert root_resp.text.count('class="example-chip"') == 3

            # Static assets served cleanly
            assert client.get("/static/styles.css").status_code == 200
            assert client.get("/static/app.js").status_code == 200

            # 2. GET /api/health
            health_resp = client.get("/api/health")
            assert health_resp.status_code == 200
            health_data = health_resp.json()
            assert health_data["status"] == "ok"
            assert health_data["schemes_loaded"] == 5
            assert health_data["snapshot_id"]

            # 3. GET /api/config
            cfg_resp = client.get("/api/config")
            assert cfg_resp.status_code == 200
            cfg_data = cfg_resp.json()
            assert cfg_data["disclaimer"] == DISCLAIMER_TEXT
            assert len(cfg_data["example_questions"]) == 3
            assert len(cfg_data["supported_schemes"]) == 5
            assert cfg_data["corpus_as_of"] == "2026-11-25"
            assert "HDFC Mid Cap" in cfg_data["welcome_message"]

            # 4. POST /api/chat across all 3 example chips & compliance routes
            for idx, ex_q in enumerate(cfg_data["example_questions"]):
                r_ex = client.post("/api/chat", json={"query": ex_q})
                assert r_ex.status_code == 200, ex_q
                assert r_ex.headers.get("cache-control") == "no-store"
                d_ex = r_ex.json()
                assert 1 <= len(d_ex["answer_sentences"]) <= 3, ex_q
                assert is_allowlisted_domain(d_ex["citation_url"], require_scheme=True), ex_q
                assert f"Last updated from sources: {d_ex['last_updated']}" in d_ex["formatted_response"]
                if idx == 0:
                    assert d_ex["route"] == QueryRoute.FACTUAL_SCHEME.value
                    assert "0.70%" in " ".join(d_ex["answer_sentences"])
                elif idx == 1:
                    assert d_ex["route"] == QueryRoute.FACTUAL_SCHEME.value
                    assert "100" in " ".join(d_ex["answer_sentences"])
                elif idx == 2:
                    assert d_ex["route"] == QueryRoute.FACTUAL_REGULATORY_PROCESS.value
                    assert "cas" in " ".join(d_ex["answer_sentences"]).lower()

            factual_q = cfg_data["example_questions"][0]

            # 4b. Advisory refusal
            r_adv = client.post("/api/chat", json={"query": "Should I invest in HDFC Mid Cap Fund?"})
            assert r_adv.status_code == 200
            assert r_adv.json()["route"] == QueryRoute.ADVISORY.value
            assert is_allowlisted_domain(r_adv.json()["citation_url"], require_scheme=True)

            # 4c. Performance factsheet-only redirect
            r_perf = client.post("/api/chat", json={"query": "What is the 3-year return of HDFC Small Cap Fund?"})
            assert r_perf.status_code == 200
            assert r_perf.json()["route"] == QueryRoute.PERFORMANCE.value
            assert "hdfcfund.com" in r_perf.json()["citation_url"]

            # 4d. Out-of-scope & scheme ambiguity
            r_oos = client.post("/api/chat", json={"query": "What is the expense ratio of HDFC Flexi Cap Fund?"})
            assert r_oos.status_code == 200
            assert r_oos.json()["route"] == QueryRoute.OUT_OF_SCOPE.value

            r_amb = client.post("/api/chat", json={"query": "What is the expense ratio?"})
            assert r_amb.status_code == 200
            assert r_amb.json()["route"] == QueryRoute.FACTUAL_SCHEME.value
            assert "hdfc mid cap" in " ".join(r_amb.json()["answer_sentences"]).lower()

            # 4e. PII blocked (must NEVER appear in response or logs)
            dummy_pan = "ABCDE1234F"
            r_pii = client.post("/api/chat", json={"query": f"My PAN is {dummy_pan}, what is TER?"})
            assert r_pii.status_code == 200
            assert r_pii.headers.get("cache-control") == "no-store"
            d_pii = r_pii.json()
            assert d_pii["route"] == QueryRoute.PII_BLOCKED.value
            assert dummy_pan not in r_pii.text

            # 4f. Validation error with oversized PII payload or malformed JSON must NOT echo raw input
            oversized_pii_query = f"PAN {dummy_pan} " + ("x" * 1050)
            r_422 = client.post("/api/chat", json={"query": oversized_pii_query})
            assert r_422.status_code == 422
            assert dummy_pan not in r_422.text
            assert "input" not in r_422.text.lower()

            r_malformed = client.post(
                "/api/chat",
                content=f'{{"query": "{dummy_pan}',
                headers={"Content-Type": "application/json"},
            )
            assert r_malformed.status_code == 422
            assert dummy_pan not in r_malformed.text

            # 4g. Empty / whitespace query rejected cleanly
            r_empty = client.post("/api/chat", json={"query": "   "})
            assert r_empty.status_code == 422

    # Assert zero raw query / PII strings leaked into any captured logs
    assert dummy_pan not in caplog.text
    assert factual_q not in caplog.text
    assert "Should I invest in HDFC Mid Cap Fund?" not in caplog.text


def test_phase4_default_app_without_llm_key_serves_cleanly() -> None:
    """Verify default `create_app()` works cleanly even when no LLM API key is configured."""
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    settings = Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="gemini", gemini_api_key=None)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        for ex_q in client.get("/api/config").json()["example_questions"]:
            resp = client.post("/api/chat", json={"query": ex_q})
            assert resp.status_code == 200
            assert 1 <= len(resp.json()["answer_sentences"]) <= 3
