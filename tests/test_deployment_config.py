"""Tests for split Railway (backend) + Vercel (frontend) deployment configuration."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import STATIC_DIR, create_app
from app.rag.llm_client import MockLLMClient
from app.settings import PROJECT_ROOT, Settings


def test_cors_settings_parsing_and_middleware_enforcement(tmp_path: Path) -> None:
    missing_snap = tmp_path / "missing_snap"
    settings = Settings(
        _env_file=None,
        snapshot_dir=missing_snap,
        llm_provider="mock",
        cors_allow_origins=" https://mf-faq.vercel.app/ , http://localhost:3000 , https://mf-faq.vercel.app ",
        cors_allow_origin_regex=r"https://.*\.vercel\.app",
    )
    assert settings.parsed_cors_allow_origins == [
        "https://mf-faq.vercel.app",
        "http://localhost:3000",
    ]

    empty_regex = Settings(_env_file=None, cors_allow_origin_regex="   ")
    assert empty_regex.cors_allow_origin_regex is None

    default_settings = Settings(_env_file=None, snapshot_dir=missing_snap, llm_provider="mock")
    assert default_settings.cors_allow_origin_regex == r"https://.*\.vercel\.app"
    default_app = create_app(settings=default_settings, llm_client=MockLLMClient())
    with TestClient(default_app) as default_client:
        default_preflight = default_client.options(
            "/api/chat",
            headers={
                "Origin": "https://my-app.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert default_preflight.status_code == 200
        assert default_preflight.headers.get("access-control-allow-origin") == "https://my-app.vercel.app"

    app = create_app(settings=settings, llm_client=MockLLMClient())
    with TestClient(app) as client:
        preflight = client.options(
            "/api/chat",
            headers={
                "Origin": "https://mf-faq.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://mf-faq.vercel.app"
        assert preflight.headers.get("access-control-allow-credentials") != "true"

        preview_resp = client.get(
            "/api/config",
            headers={"Origin": "https://mf-faq-git-feature.vercel.app"},
        )
        assert preview_resp.status_code == 200
        assert (
            preview_resp.headers.get("access-control-allow-origin")
            == "https://mf-faq-git-feature.vercel.app"
        )

        disallowed = client.get(
            "/api/config",
            headers={"Origin": "https://evil-site.example.com"},
        )
        assert disallowed.status_code == 200
        assert "access-control-allow-origin" not in disallowed.headers


def test_vercel_railway_docker_and_frontend_runtime_config() -> None:
    vercel_cfg = json.loads((PROJECT_ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vercel_cfg["framework"] is None
    assert vercel_cfg["installCommand"] == ""
    assert vercel_cfg["outputDirectory"] == "app/static"
    assert any(
        r.get("source") == "/static/:path*" and r.get("destination") == "/:path*"
        for r in vercel_cfg.get("rewrites", [])
    )

    vercelignore = (PROJECT_ROOT / ".vercelignore").read_text(encoding="utf-8")
    assert "!app/static/**" in vercelignore
    assert "requirements.txt" not in vercelignore or "*" in vercelignore

    config_js = (STATIC_DIR / "config.js").read_text(encoding="utf-8")
    assert "__API_BASE_URL__" in config_js
    assert "localStorage" not in config_js
    assert "sessionStorage" not in config_js
    assert "document.cookie" not in config_js

    html_text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "/static/config.js" in html_text

    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'apiUrl("/api/config")' in app_js
    assert 'apiUrl("/api/chat")' in app_js

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in dockerfile
    assert "BAAI/bge-small-en-v1.5" in dockerfile
    assert "uvicorn app.main:app" in dockerfile

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "data/raw" in dockerignore
    assert ".env" in dockerignore

    railway_toml = (PROJECT_ROOT / "railway.toml").read_text(encoding="utf-8")
    assert 'healthcheckPath = "/api/health"' in railway_toml
