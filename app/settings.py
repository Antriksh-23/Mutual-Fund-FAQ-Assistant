"""Typed application settings and YAML configuration loaders."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas import (
    DEFAULT_ALLOWLIST_DOMAINS,
    DEFAULT_DENYLIST_DOMAINS,
    DISCLAIMER_TEXT,
    AllowlistedDomain,
    ChatRequest,
    ChatResponse,
    ChunkMetadata,
    ConfigResponse,
    CorpusManifest,
    CorpusPillar,
    DocumentChunk,
    DocumentManifestEntry,
    GrowwReferenceUrl,
    HealthResponse,
    ISODateStr,
    OfficialUrl,
    OrchestrationRunRecord,
    PIICategory,
    PlanScope,
    QueryRoute,
    ReloadResponse,
    SchemeAttribute,
    SchemeAttributeKey,
    SchemeAttributes,
    SchemeConfigEntry,
    SchemeFactsStore,
    SchemeOfficialUrls,
    SchemeRecord,
    SchemesConfig,
    SourceEntry,
    SourcesConfig,
    SourceType,
    SupportedSchemeSummary,
    TemplateEntry,
    TemplatesConfig,
    TopicTag,
    compute_chunk_id,
    extract_hostname,
    is_allowlisted_domain,
    is_groww_domain,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed environment settings loaded from `.env` and process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Runtime
    app_name: str = "HDFC Mutual Fund FAQ Assistant"
    app_env: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # LLM & Embeddings
    llm_provider: Literal["groq", "gemini", "openai", "ollama", "mock"] = "gemini"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    llm_max_tokens: int = Field(default=180, ge=32, le=512)

    # Token-efficiency controls for strict rate-limited LLM tiers
    prefer_deterministic_tier_a: bool = True
    llm_tier_b_max_chunks: int = Field(default=2, ge=1, le=5)
    llm_tier_b_chunk_char_limit: int = Field(default=420, ge=120, le=1200)
    llm_tier_b_total_char_budget: int = Field(default=950, ge=200, le=3000)

    embedding_provider: Literal["local", "api"] = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Provider Credentials & Models
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"
    groq_max_completion_tokens: int = Field(default=320, ge=64, le=2048)

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "text-embedding-004"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Paths & Retrieval Thresholds
    config_dir: Path = Path("config")
    raw_data_dir: Path = Path("data/raw")
    snapshot_dir: Path = Path("data/snapshot/current")
    retrieval_min_vector_sim: float = Field(default=0.70, ge=0.0, le=1.0)
    retrieval_bm25_guard_upper_sim: float = Field(default=0.76, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)

    # Phase 6 — Pipeline Orchestration, Freshness & Hot-Reload
    snapshot_max_age_days: int = Field(default=40, ge=1, le=365)
    enable_snapshot_hot_reload: bool = True
    snapshot_poll_interval_seconds: float = Field(default=30.0, ge=1.0, le=3600.0)
    admin_reload_token: SecretStr | None = None

    # Split Deployment (Vercel Frontend -> Railway Backend)
    cors_allow_origins: str = ""
    cors_allow_origin_regex: str | None = r"https://.*\.vercel\.app"

    @field_validator("cors_allow_origin_regex", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @property
    def parsed_cors_allow_origins(self) -> list[str]:
        origins: list[str] = []
        for raw in self.cors_allow_origins.split(","):
            cleaned = raw.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins

    @field_validator(
        "groq_api_key",
        "gemini_api_key",
        "openai_api_key",
        "admin_reload_token",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def _resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def resolved_config_dir(self) -> Path:
        return self._resolve_path(self.config_dir)

    @property
    def resolved_raw_data_dir(self) -> Path:
        return self._resolve_path(self.raw_data_dir)

    @property
    def resolved_snapshot_dir(self) -> Path:
        return self._resolve_path(self.snapshot_dir)


class AppConfigs(BaseModel):
    """Validated bundle of YAML configuration registries."""

    model_config = ConfigDict(extra="forbid")

    schemes: SchemesConfig
    sources: SourcesConfig
    templates: TemplatesConfig


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML mapping file safely."""
    if not path.is_file():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must parse to a YAML mapping: {path}")
    return data


def load_schemes_config(config_dir: Path | None = None) -> SchemesConfig:
    """Load and validate `config/schemes.yaml`."""
    base = config_dir if config_dir is not None else get_settings().resolved_config_dir
    return SchemesConfig.model_validate(load_yaml_file(base / "schemes.yaml"))


def load_sources_config(config_dir: Path | None = None) -> SourcesConfig:
    """Load and validate `config/sources.yaml`."""
    base = config_dir if config_dir is not None else get_settings().resolved_config_dir
    return SourcesConfig.model_validate(load_yaml_file(base / "sources.yaml"))


def load_templates_config(config_dir: Path | None = None) -> TemplatesConfig:
    """Load and validate `config/templates.yaml`."""
    base = config_dir if config_dir is not None else get_settings().resolved_config_dir
    return TemplatesConfig.model_validate(load_yaml_file(base / "templates.yaml"))


def load_all_configs(config_dir: Path | None = None) -> AppConfigs:
    """Load and validate all YAML registries from `config/`."""
    return AppConfigs(
        schemes=load_schemes_config(config_dir),
        sources=load_sources_config(config_dir),
        templates=load_templates_config(config_dir),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process-wide `Settings` instance."""
    return Settings()


__all__ = [
    "AppConfigs",
    "AllowlistedDomain",
    "ChatRequest",
    "ChatResponse",
    "ChunkMetadata",
    "ConfigResponse",
    "CorpusManifest",
    "CorpusPillar",
    "DEFAULT_ALLOWLIST_DOMAINS",
    "DEFAULT_DENYLIST_DOMAINS",
    "DISCLAIMER_TEXT",
    "DocumentChunk",
    "DocumentManifestEntry",
    "GrowwReferenceUrl",
    "HealthResponse",
    "ISODateStr",
    "OfficialUrl",
    "OrchestrationRunRecord",
    "PIICategory",
    "PROJECT_ROOT",
    "PlanScope",
    "QueryRoute",
    "ReloadResponse",
    "SchemeAttribute",
    "SchemeAttributeKey",
    "SchemeAttributes",
    "SchemeConfigEntry",
    "SchemeFactsStore",
    "SchemeOfficialUrls",
    "SchemeRecord",
    "SchemesConfig",
    "Settings",
    "SourceEntry",
    "SourceType",
    "SourcesConfig",
    "SupportedSchemeSummary",
    "TemplateEntry",
    "TemplatesConfig",
    "TopicTag",
    "compute_chunk_id",
    "extract_hostname",
    "get_settings",
    "is_allowlisted_domain",
    "is_groww_domain",
    "load_all_configs",
    "load_schemes_config",
    "load_sources_config",
    "load_templates_config",
    "load_yaml_file",
]
