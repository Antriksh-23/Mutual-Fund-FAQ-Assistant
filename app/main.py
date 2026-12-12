"""Phase 4 — FastAPI Backend & Minimal Web UI Host (`app/main.py`).

Exposes the stateless 5-Gate Compliance & Grounded RAG pipeline over REST:
  - `GET /`            : Minimal single-page HTML interface
  - `GET /api/config`  : UI bootstrap metadata (welcome, disclaimer, 3 chips, schemes, date)
  - `POST /api/chat`   : Executes Gates 1–5 in memory with zero-PII logging/caching
  - `GET /api/health`  : Liveness and snapshot readiness (`ok` or `degraded`)
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.rag.llm_client import LLMClient
from app.rag.pipeline import MutualFundFAQPipeline
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ConfigResponse,
    CorpusManifest,
    HealthResponse,
    QueryRoute,
    ReloadResponse,
    SupportedSchemeSummary,
)
from app.settings import AppConfigs, Settings, get_settings, load_all_configs

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
EXPECTED_SCHEME_COUNT = 5
_FALLBACK_CORPUS_AS_OF = "2026-11-25"
_CHAT_QUERYSTRING_RE = re.compile(r"(/api/chat)\?[^\s\"']+")


class _RedactingAccessLogFilter(logging.Filter):
    """Strip any accidental query strings on `/api/chat` from Uvicorn access logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and record.args:
            sanitized_args = tuple(
                _CHAT_QUERYSTRING_RE.sub(r"\1", arg) if isinstance(arg, str) else arg
                for arg in record.args
            )
            record.args = sanitized_args
        if isinstance(record.msg, str):
            record.msg = _CHAT_QUERYSTRING_RE.sub(r"\1", record.msg)
        return True


def _install_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _RedactingAccessLogFilter) for f in access_logger.filters):
        access_logger.addFilter(_RedactingAccessLogFilter())


def _fallback_corpus_date(configs: AppConfigs) -> str:
    dates = [
        src.fallback_as_of_date
        for src in (*configs.sources.regulatory_sources, *configs.sources.service_guide_sources)
        if src.fallback_as_of_date
    ]
    return max(dates) if dates else _FALLBACK_CORPUS_AS_OF


def _read_current_snapshot_id(snapshot_dir: Path) -> str | None:
    """Read target snapshot ID from `CURRENT_SNAPSHOT` pointer or `corpus_manifest.json`."""
    pointer_path = snapshot_dir.parent / "CURRENT_SNAPSHOT"
    if pointer_path.is_file():
        pointer_val = pointer_path.read_text(encoding="utf-8").strip()
        if pointer_val:
            return pointer_val
    manifest_path = snapshot_dir / "corpus_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            return manifest.snapshot_id
        except Exception:
            return None
    return None


def _resolve_active_snapshot_dir(snapshot_dir: Path) -> Path:
    """Prefer immutable archived `<snapshot_id>/` referenced by `CURRENT_SNAPSHOT` when present."""
    pointer_path = snapshot_dir.parent / "CURRENT_SNAPSHOT"
    if pointer_path.is_file():
        pointer_val = pointer_path.read_text(encoding="utf-8").strip()
        if pointer_val:
            archived = snapshot_dir.parent / pointer_val
            if archived.is_dir() and (archived / "corpus_manifest.json").is_file():
                return archived
    return snapshot_dir


def _compute_freshness(
    snapshot_date_str: str,
    *,
    max_age_days: int,
    today: date | None = None,
) -> tuple[int, str]:
    ref_today = today or datetime.now(UTC).date()
    snap_date = date.fromisoformat(snapshot_date_str)
    age_days = max(0, (ref_today - snap_date).days)
    freshness = "stale" if age_days > max_age_days else "fresh"
    return age_days, freshness


def _evaluate_health(
    pipeline: MutualFundFAQPipeline | None,
    configs: AppConfigs | None,
    startup_error: str | None,
    *,
    max_age_days: int = 40,
    today: date | None = None,
) -> HealthResponse:
    if pipeline is None:
        return HealthResponse(
            status="degraded",
            snapshot_id=None,
            schemes_loaded=0,
            freshness_status="unknown",
            detail=startup_error or "Corpus snapshot is not loaded.",
        )

    try:
        facts_store = pipeline.retriever.facts_store
        manifest = pipeline.retriever.manifest
        schemes_loaded = len(facts_store.schemes)
        expected = len(configs.schemes.schemes) if configs is not None else EXPECTED_SCHEME_COUNT
        bm25_ready = len(pipeline.retriever.chunks) > 0 and pipeline.retriever.bm25 is not None
        chroma_count = pipeline.retriever._collection.count()
        age_days, freshness = _compute_freshness(
            manifest.snapshot_date,
            max_age_days=max_age_days,
            today=today,
        )
    except Exception as exc:
        return HealthResponse(
            status="degraded",
            snapshot_id=None,
            schemes_loaded=0,
            freshness_status="unknown",
            detail=f"Snapshot health check failed: {type(exc).__name__}",
        )

    if schemes_loaded < EXPECTED_SCHEME_COUNT or schemes_loaded != expected:
        return HealthResponse(
            status="degraded",
            snapshot_id=manifest.snapshot_id,
            schemes_loaded=schemes_loaded,
            snapshot_date=manifest.snapshot_date,
            snapshot_age_days=age_days,
            freshness_status=freshness,  # type: ignore[arg-type]
            detail=f"Expected {expected} schemes loaded, found {schemes_loaded}.",
        )
    if not bm25_ready or chroma_count <= 0:
        return HealthResponse(
            status="degraded",
            snapshot_id=manifest.snapshot_id,
            schemes_loaded=schemes_loaded,
            snapshot_date=manifest.snapshot_date,
            snapshot_age_days=age_days,
            freshness_status=freshness,  # type: ignore[arg-type]
            detail="Retrieval index is empty or incomplete.",
        )

    return HealthResponse(
        status="ok",
        snapshot_id=manifest.snapshot_id,
        schemes_loaded=schemes_loaded,
        snapshot_date=manifest.snapshot_date,
        snapshot_age_days=age_days,
        freshness_status=freshness,  # type: ignore[arg-type]
        detail=None,
    )


def reload_pipeline_on_app(app: FastAPI, *, force: bool = False) -> ReloadResponse:
    """Hot-reload `app.state.pipeline` when the active snapshot changes (or `force=True`)."""
    reload_lock: threading.Lock = app.state.reload_lock
    with reload_lock:
        if not getattr(app.state, "owns_pipeline", True):
            active: MutualFundFAQPipeline | None = getattr(app.state, "pipeline", None)
            return ReloadResponse(
                reloaded=False,
                snapshot_id=active.retriever.manifest.snapshot_id if active else None,
                snapshot_date=active.retriever.manifest.snapshot_date if active else None,
                detail="Snapshot hot-reload skipped for externally injected pipeline.",
            )

        settings: Settings = app.state.settings
        snapshot_dir = settings.resolved_snapshot_dir
        target_snapshot_id = _read_current_snapshot_id(snapshot_dir)
        current_pipeline: MutualFundFAQPipeline | None = getattr(app.state, "pipeline", None)
        current_snapshot_id = (
            current_pipeline.retriever.manifest.snapshot_id if current_pipeline is not None else None
        )

        if not force and current_pipeline is not None:
            if target_snapshot_id is None or target_snapshot_id == current_snapshot_id:
                return ReloadResponse(
                    reloaded=False,
                    snapshot_id=current_snapshot_id,
                    snapshot_date=current_pipeline.retriever.manifest.snapshot_date,
                    detail="Active snapshot is already up to date.",
                )

        resolved_load_dir = _resolve_active_snapshot_dir(snapshot_dir)
        if not resolved_load_dir.is_dir():
            return ReloadResponse(
                reloaded=False,
                snapshot_id=current_snapshot_id,
                snapshot_date=(
                    current_pipeline.retriever.manifest.snapshot_date if current_pipeline else None
                ),
                detail="Snapshot directory is not available.",
            )

        new_configs = load_all_configs(settings.resolved_config_dir)
        query_lock: threading.Lock = app.state.query_lock
        # Close the previous Chroma client before opening the new one because
        # `SharedSystemClient.clear_system_cache()` is process-global.
        with query_lock:
            old_pipeline = getattr(app.state, "pipeline", None)
            app.state.pipeline = None
            if old_pipeline is not None:
                try:
                    old_pipeline.close()
                except Exception:
                    pass
            try:
                new_pipeline = MutualFundFAQPipeline.from_snapshot(
                    snapshot_dir=resolved_load_dir,
                    config_dir=settings.resolved_config_dir,
                    settings=settings,
                    llm_client=getattr(app.state, "injected_llm_client", None),
                    embed_fn=getattr(app.state, "injected_embed_fn", None),
                    prefer_deterministic_tier_a=getattr(app.state, "prefer_deterministic_tier_a", None),
                )
            except Exception as exc:
                app.state.startup_error = f"Snapshot reload failed: {type(exc).__name__}"
                raise
            app.state.pipeline = new_pipeline
            app.state.configs = new_configs
            app.state.startup_error = None

        new_manifest = new_pipeline.retriever.manifest
        logger.info(
            json.dumps(
                {
                    "event": "snapshot_hot_reloaded",
                    "snapshot_id": new_manifest.snapshot_id,
                    "snapshot_date": new_manifest.snapshot_date,
                },
                sort_keys=True,
            )
        )
        return ReloadResponse(
            reloaded=True,
            snapshot_id=new_manifest.snapshot_id,
            snapshot_date=new_manifest.snapshot_date,
            detail="Snapshot reloaded cleanly.",
        )


def create_app(
    *,
    settings: Settings | None = None,
    pipeline: MutualFundFAQPipeline | None = None,
    llm_client: LLMClient | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    prefer_deterministic_tier_a: bool | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    owns_pipeline = pipeline is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _install_access_log_filter()
        app.state.settings = resolved_settings
        app.state.owns_pipeline = owns_pipeline
        app.state.injected_llm_client = llm_client
        app.state.injected_embed_fn = embed_fn
        app.state.prefer_deterministic_tier_a = prefer_deterministic_tier_a
        app.state.query_lock = threading.Lock()
        app.state.reload_lock = threading.Lock()
        app.state.startup_error = None
        app.state.configs = None
        app.state.pipeline = pipeline

        try:
            configs = load_all_configs(resolved_settings.resolved_config_dir)
            app.state.configs = configs
        except Exception as exc:
            app.state.startup_error = f"Config load error: {type(exc).__name__}"
            logger.error("Failed to load YAML configuration: %s", type(exc).__name__)

        if owns_pipeline:
            try:
                loaded_pipeline = MutualFundFAQPipeline.from_snapshot(
                    snapshot_dir=_resolve_active_snapshot_dir(resolved_settings.resolved_snapshot_dir),
                    config_dir=resolved_settings.resolved_config_dir,
                    settings=resolved_settings,
                    llm_client=llm_client,
                    embed_fn=embed_fn,
                    prefer_deterministic_tier_a=prefer_deterministic_tier_a,
                )
                app.state.pipeline = loaded_pipeline
                if app.state.configs is None:
                    app.state.configs = loaded_pipeline.configs
                logger.info(
                    json.dumps(
                        {
                            "event": "snapshot_loaded",
                            "snapshot_id": loaded_pipeline.retriever.manifest.snapshot_id,
                            "schemes_loaded": len(loaded_pipeline.retriever.facts_store.schemes),
                            "llm_configured": loaded_pipeline.llm_client is not None,
                        },
                        sort_keys=True,
                    )
                )
            except Exception as exc:
                app.state.pipeline = None
                app.state.startup_error = f"Snapshot unavailable: {type(exc).__name__}"
                logger.warning(
                    "Starting API in degraded mode (%s: %s).",
                    type(exc).__name__,
                    exc,
                )
        elif app.state.configs is None and pipeline is not None:
            app.state.configs = pipeline.configs

        stop_watcher = asyncio.Event()
        watcher_task: asyncio.Task[None] | None = None

        async def _watch_snapshot_pointer() -> None:
            while not stop_watcher.is_set():
                try:
                    await asyncio.wait_for(
                        stop_watcher.wait(),
                        timeout=resolved_settings.snapshot_poll_interval_seconds,
                    )
                    break
                except TimeoutError:
                    pass
                try:
                    await asyncio.to_thread(reload_pipeline_on_app, app, force=False)
                except Exception as exc:
                    logger.warning("Background snapshot watcher error (%s): %s", type(exc).__name__, exc)

        if owns_pipeline and resolved_settings.enable_snapshot_hot_reload:
            watcher_task = asyncio.create_task(_watch_snapshot_pointer())

        try:
            yield
        finally:
            stop_watcher.set()
            if watcher_task is not None:
                try:
                    await watcher_task
                except Exception:
                    pass
            if owns_pipeline and app.state.pipeline is not None:
                try:
                    app.state.pipeline.close()
                except Exception:
                    pass
                app.state.pipeline = None

    app = FastAPI(
        title=resolved_settings.app_name,
        description="Facts-only Mutual Fund FAQ Assistant backed by official HDFC AMC, AMFI, and SEBI sources.",
        version="1.0.0",
        lifespan=lifespan,
    )

    cors_origins = resolved_settings.parsed_cors_allow_origins
    cors_regex = resolved_settings.cors_allow_origin_regex
    if cors_origins or cors_regex:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_origin_regex=cors_regex,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept", "X-Admin-Token"],
        )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------
    # Zero-PII Exception Handlers (never echo raw query / request input)
    # ------------------------------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors: list[dict[str, Any]] = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "type": str(err.get("type", "validation_error")),
                "msg": str(err.get("msg", "Invalid request.")),
            }
            for err in exc.errors()
        ]
        logger.warning(
            "Validation error on %s %s (%d issue(s)); request body suppressed.",
            request.method,
            request.url.path,
            len(sanitized_errors),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": sanitized_errors},
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail if isinstance(exc.detail, str) else "Request failed."},
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error(
            "Unhandled %s on %s %s; query content suppressed.",
            type(exc).__name__,
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Unable to process request right now. Please try again."},
            headers={"Cache-Control": "no-store"},
        )

    # ------------------------------------------------------------------
    # REST Endpoints (architecture.md §7.1)
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Frontend UI asset not found.",
            )
        return FileResponse(
            path=index_path,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/config", response_model=ConfigResponse)
    def get_config(request: Request) -> ConfigResponse:
        configs: AppConfigs | None = getattr(request.app.state, "configs", None)
        if configs is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Application configuration is not available.",
            )

        active_pipeline: MutualFundFAQPipeline | None = getattr(request.app.state, "pipeline", None)
        corpus_as_of = (
            active_pipeline.retriever.manifest.snapshot_date
            if active_pipeline is not None
            else _fallback_corpus_date(configs)
        )
        supported = [
            SupportedSchemeSummary(
                scheme_id=s.scheme_id,
                canonical_name=s.canonical_name,
                category=s.category,
                is_elss=s.is_elss,
            )
            for s in configs.schemes.schemes
        ]
        return ConfigResponse(
            welcome_message=configs.templates.welcome_message,
            disclaimer=configs.templates.disclaimer,
            example_questions=list(configs.templates.example_questions),
            supported_schemes=supported,
            corpus_as_of=corpus_as_of,
        )

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request, response: Response) -> ChatResponse:
        response.headers["Cache-Control"] = "no-store"
        active_pipeline: MutualFundFAQPipeline | None = getattr(request.app.state, "pipeline", None)
        if active_pipeline is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="FAQ corpus snapshot is currently unavailable.",
            )

        lock: threading.Lock = request.app.state.query_lock
        # Run Gate 1 -> Gate 5 in memory; never log `payload.query`
        with lock:
            chat_response = active_pipeline.process_query(payload.query)

        if chat_response.route != QueryRoute.PII_BLOCKED:
            logger.info(
                json.dumps(
                    {
                        "event": "chat_processed",
                        "route": chat_response.route.value,
                    },
                    sort_keys=True,
                )
            )
        return chat_response

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        active_pipeline: MutualFundFAQPipeline | None = getattr(request.app.state, "pipeline", None)
        configs: AppConfigs | None = getattr(request.app.state, "configs", None)
        startup_error: str | None = getattr(request.app.state, "startup_error", None)
        settings_obj: Settings = getattr(request.app.state, "settings", resolved_settings)
        return _evaluate_health(
            active_pipeline,
            configs,
            startup_error,
            max_age_days=settings_obj.snapshot_max_age_days,
        )

    @app.post("/api/admin/reload", response_model=ReloadResponse)
    def admin_reload(
        request: Request,
        response: Response,
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    ) -> ReloadResponse:
        response.headers["Cache-Control"] = "no-store"
        settings_obj: Settings = getattr(request.app.state, "settings", resolved_settings)
        if settings_obj.admin_reload_token is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Admin reload endpoint is disabled (ADMIN_RELOAD_TOKEN not configured).",
            )
        expected = settings_obj.admin_reload_token.get_secret_value()
        if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid admin reload token.",
            )
        return reload_pipeline_on_app(request.app, force=True)

    return app


app = create_app()
