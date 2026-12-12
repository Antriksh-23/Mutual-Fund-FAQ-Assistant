"""Canonical Pydantic v2 schemas and domain governance validators shared across
offline ingestion (`ingest/`) and online runtime (`app/`).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

# ---------------------------------------------------------------------------
# Compliance & Domain Governance Constants
# ---------------------------------------------------------------------------

DISCLAIMER_TEXT = "Facts-only. No investment advice."

DEFAULT_ALLOWLIST_DOMAINS: tuple[str, ...] = (
    "hdfcfund.com",
    "amfiindia.com",
    "sebi.gov.in",
)

DEFAULT_DENYLIST_DOMAINS: tuple[str, ...] = (
    "groww.in",
    "valueresearchonline.com",
    "moneycontrol.com",
    "etmoney.com",
    "kuvera.in",
    "coin.zerodha.com",
    "morningstar.*",
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BARE_DOMAIN_RE = re.compile(
    r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)
_INLINE_URL_RE = re.compile(r"(?:https?://|www\.|\]\(https?://)", re.IGNORECASE)
_ABBREV_PROTECTION_RE = re.compile(
    r"\b(e\.g|i\.e|etc|vs|rs|no|ltd|inc|dr|mr|ms|prof|w\.e\.f)\.",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Domain Governance Helpers
# ---------------------------------------------------------------------------


def _matches_domain_pattern(hostname: str, pattern: str) -> bool:
    """Return True if *hostname* matches a domain pattern (exact, *.sub, or brand.*)."""
    pat = pattern.strip().lower().rstrip(".")
    if not pat:
        return False

    # Handle wildcard TLD patterns like "morningstar.*" or "*.morningstar.*"
    if pat.endswith(".*"):
        brand = pat.removeprefix("*.").removesuffix(".*")
        if not brand:
            return False
        labels = hostname.split(".")
        return brand in labels[:-1] if len(labels) >= 2 else False

    if pat.startswith("*."):
        base = pat[2:]
        return hostname == base or hostname.endswith("." + base)

    return hostname == pat or hostname.endswith("." + pat)


def extract_hostname(url_or_domain: str, *, require_scheme: bool = False) -> str:
    """Safely extract normalized lowercase hostname from a URL or bare domain."""
    if not isinstance(url_or_domain, str):
        raise ValueError("URL or domain must be a string.")
    raw = url_or_domain.strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError("URL or domain must be non-empty and contain no whitespace.")

    if "://" in raw:
        parsed = urlsplit(raw)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URLs must not contain embedded userinfo credentials.")
        if not parsed.hostname:
            raise ValueError("URL must contain a valid hostname.")
        return parsed.hostname.lower().rstrip(".")

    if require_scheme:
        raise ValueError("URL must start with 'http://' or 'https://'.")

    domain = raw.lower().rstrip(".")
    if not _BARE_DOMAIN_RE.match(domain):
        raise ValueError(f"Invalid bare domain: {url_or_domain!r}")
    return domain


def is_allowlisted_domain(
    url_or_domain: str,
    allowlist: Sequence[str] = DEFAULT_ALLOWLIST_DOMAINS,
    denylist: Sequence[str] = DEFAULT_DENYLIST_DOMAINS,
    *,
    require_scheme: bool = False,
) -> bool:
    """Return True iff *url_or_domain* resolves to an allowlisted official domain
    and does not match any denylisted aggregator/blog domain.
    """
    try:
        hostname = extract_hostname(url_or_domain, require_scheme=require_scheme)
    except ValueError:
        return False

    if any(_matches_domain_pattern(hostname, denied) for denied in denylist):
        return False
    return any(_matches_domain_pattern(hostname, allowed) for allowed in allowlist)


def is_groww_domain(url: str) -> bool:
    """Return True iff *url* is a valid http(s) URL hosted on groww.in."""
    try:
        hostname = extract_hostname(url, require_scheme=True)
    except ValueError:
        return False
    return _matches_domain_pattern(hostname, "groww.in")


def compute_chunk_id(source_url: str, section_path: str, chunk_index: int) -> str:
    """Compute deterministic SHA-256 chunk ID from `(source_url, section_path, chunk_index)`."""
    payload = f"{source_url}\n{section_path}\n{chunk_index}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _count_sentences_finance_aware(text: str) -> int:
    """Count sentences while protecting decimal numbers and common Indian/financial abbreviations."""
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DEC>", text.strip())
    protected = _ABBREV_PROTECTION_RE.sub(lambda m: f"{m.group(1)}<ABBR>", protected)
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]
    return len(parts)


# ---------------------------------------------------------------------------
# Strict Field Validators & Annotated Types
# ---------------------------------------------------------------------------


def _strip_non_empty_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Value must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError("Value must not be empty or whitespace-only.")
    return stripped


def _validate_iso_date(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError("Date must be an ISO YYYY-MM-DD string, not a bool.")
    if type(value) is date:
        return value.isoformat()
    if not isinstance(value, str):
        raise ValueError("Date must be an ISO YYYY-MM-DD string.")
    stripped = value.strip()
    if not _ISO_DATE_RE.match(stripped):
        raise ValueError(f"Date must match strict ISO YYYY-MM-DD format, got {value!r}.")
    date.fromisoformat(stripped)
    return stripped


def _validate_official_url(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Official URL must be a string.")
    stripped = value.strip()
    if not is_allowlisted_domain(stripped, require_scheme=True):
        raise ValueError(
            f"URL {stripped!r} is not on the strict official domain allowlist "
            f"{DEFAULT_ALLOWLIST_DOMAINS} or matches a denylisted domain."
        )
    return stripped


def _validate_allowlisted_domain(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("source_domain must be a string.")
    stripped = value.strip().lower().rstrip(".")
    if "://" in stripped:
        raise ValueError("source_domain must be a bare domain (e.g. 'hdfcfund.com'), not a full URL.")
    if not is_allowlisted_domain(stripped, require_scheme=False):
        raise ValueError(
            f"Domain {stripped!r} is not on the strict official domain allowlist "
            f"{DEFAULT_ALLOWLIST_DOMAINS}."
        )
    return stripped


def _validate_groww_url(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("groww_reference_url must be a string.")
    stripped = value.strip()
    if not is_groww_domain(stripped):
        raise ValueError(f"groww_reference_url must be a valid groww.in URL, got {stripped!r}.")
    return stripped


def _validate_sha256_hex(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("SHA-256 digest must be a string.")
    stripped = value.strip().lower()
    if not _SHA256_HEX_RE.match(stripped):
        raise ValueError("Expected a valid 64-character hexadecimal SHA-256 digest.")
    return stripped


NonEmptyStr = Annotated[str, BeforeValidator(_strip_non_empty_str)]
ISODateStr = Annotated[str, BeforeValidator(_validate_iso_date)]
OfficialUrl = Annotated[str, BeforeValidator(_validate_official_url)]
AllowlistedDomain = Annotated[str, BeforeValidator(_validate_allowlisted_domain)]
GrowwReferenceUrl = Annotated[str, BeforeValidator(_validate_groww_url)]
SHA256HexStr = Annotated[str, BeforeValidator(_validate_sha256_hex)]


# ---------------------------------------------------------------------------
# Canonical Enums
# ---------------------------------------------------------------------------


class CorpusPillar(StrEnum):
    SCHEME_DOC = "scheme_doc"
    REGULATORY_AMFI_SEBI = "regulatory_amfi_sebi"
    SERVICE_GUIDE = "service_guide"


class PlanScope(StrEnum):
    DIRECT_GROWTH = "direct_growth"
    BOTH_PLANS = "both_plans"
    GENERAL = "general"


class TopicTag(StrEnum):
    EXPENSE_RATIO = "expense_ratio"
    EXIT_LOAD = "exit_load"
    MIN_SIP = "min_sip"
    ELSS_LOCK_IN = "elss_lock_in"
    RISKOMETER = "riskometer"
    BENCHMARK = "benchmark"
    STATEMENTS_CAPITAL_GAINS = "statements_capital_gains"
    INVESTOR_EDUCATION = "investor_education"


class SourceType(StrEnum):
    FACTSHEET = "factsheet"
    SID = "sid"
    KIM = "kim"
    SCHEME_PAGE = "scheme_page"
    SERVICE_FAQ = "service_faq"
    AMFI_GUIDE = "amfi_guide"
    SEBI_CIRCULAR = "sebi_circular"


class QueryRoute(StrEnum):
    FACTUAL_SCHEME = "FACTUAL_SCHEME"
    FACTUAL_REGULATORY_PROCESS = "FACTUAL_REGULATORY_PROCESS"
    ADVISORY = "ADVISORY"
    PERFORMANCE = "PERFORMANCE"
    PII_BLOCKED = "PII_BLOCKED"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class PIICategory(StrEnum):
    PAN = "pan"
    AADHAAR = "aadhaar"
    EMAIL = "email"
    PHONE = "phone"
    OTP = "otp"
    ACCOUNT_FOLIO = "account_folio"


class SchemeAttributeKey(StrEnum):
    EXPENSE_RATIO_DIRECT = "expense_ratio_direct"
    EXIT_LOAD = "exit_load"
    MIN_SIP_AMOUNT = "min_sip_amount"
    RISKOMETER = "riskometer"
    BENCHMARK_INDEX = "benchmark_index"


# ---------------------------------------------------------------------------
# Strict Base Model
# ---------------------------------------------------------------------------


class StrictSchemaModel(BaseModel):
    """Base schema with strict validation and no silent extra keys."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


# ---------------------------------------------------------------------------
# Tier A: Structured Scheme Fact Store Models
# ---------------------------------------------------------------------------


class SchemeOfficialUrls(StrictSchemaModel):
    scheme_page: OfficialUrl
    factsheet_pdf: OfficialUrl
    sid_pdf: OfficialUrl
    kim_pdf: OfficialUrl


class SchemeAttribute(StrictSchemaModel):
    value: NonEmptyStr
    note: str | None = None
    source_url: OfficialUrl
    source_doc_title: str | None = None
    source_as_of_date: ISODateStr


class SchemeAttributes(StrictSchemaModel):
    expense_ratio_direct: SchemeAttribute
    exit_load: SchemeAttribute
    min_sip_amount: SchemeAttribute
    riskometer: SchemeAttribute
    benchmark_index: SchemeAttribute

    def get(self, key: SchemeAttributeKey | str) -> SchemeAttribute:
        """Retrieve a SchemeAttribute by enum or attribute name."""
        attr_name = key.value if isinstance(key, SchemeAttributeKey) else key
        if attr_name not in self.__class__.model_fields:
            raise KeyError(f"Unknown scheme attribute: {attr_name!r}")
        return getattr(self, attr_name)


class SchemeConfigEntry(StrictSchemaModel):
    """Scheme metadata defined in `config/schemes.yaml` (Phase 1)."""

    scheme_id: NonEmptyStr
    canonical_name: NonEmptyStr
    aliases: list[NonEmptyStr] = Field(..., min_length=1)
    groww_reference_url: GrowwReferenceUrl
    category: NonEmptyStr
    is_elss: bool = False
    official_urls: SchemeOfficialUrls


class SchemeRecord(SchemeConfigEntry):
    """Tier A verified scheme record persisted in `scheme_facts.json` (Phase 2+)."""

    attributes: SchemeAttributes


class SchemeFactsStore(StrictSchemaModel):
    """Top-level container for `scheme_facts.json`."""

    snapshot_id: NonEmptyStr
    snapshot_date: ISODateStr
    schemes: dict[str, SchemeRecord] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_scheme_keys(self) -> SchemeFactsStore:
        for key, record in self.schemes.items():
            if key != record.scheme_id:
                raise ValueError(
                    f"Scheme map key {key!r} does not match record.scheme_id {record.scheme_id!r}."
                )
        return self


# ---------------------------------------------------------------------------
# Tier B: Document Chunk Metadata & Storage Models
# ---------------------------------------------------------------------------


class ChunkMetadata(StrictSchemaModel):
    corpus_pillar: CorpusPillar
    scheme_id: str | None = None
    plan_scope: PlanScope
    topic_tags: list[TopicTag] = Field(..., min_length=1)
    source_domain: AllowlistedDomain
    source_url: OfficialUrl
    source_type: SourceType
    source_as_of_date: ISODateStr
    section_path: str = ""
    chunk_index: int = Field(default=0, ge=0)
    contains_performance_numbers: bool = False

    @model_validator(mode="after")
    def _validate_domain_matches_url(self) -> ChunkMetadata:
        url_host = extract_hostname(self.source_url, require_scheme=True)
        if not (url_host == self.source_domain or url_host.endswith("." + self.source_domain)):
            raise ValueError(
                f"source_domain {self.source_domain!r} does not match source_url host {url_host!r}."
            )
        if self.scheme_id is not None and not self.scheme_id.strip():
            raise ValueError("scheme_id must be non-empty when provided, or None.")
        return self

    def to_chroma_metadata(self) -> dict[str, str | int | float | bool]:
        """Serialize metadata into ChromaDB-compatible primitive key/value pairs."""
        return {
            "corpus_pillar": self.corpus_pillar.value,
            "scheme_id": self.scheme_id or "",
            "plan_scope": self.plan_scope.value,
            "topic_tags": "|" + "|".join(tag.value for tag in self.topic_tags) + "|",
            "source_domain": self.source_domain,
            "source_url": self.source_url,
            "source_type": self.source_type.value,
            "source_as_of_date": self.source_as_of_date,
            "section_path": self.section_path,
            "chunk_index": self.chunk_index,
            "contains_performance_numbers": self.contains_performance_numbers,
        }


class DocumentChunk(StrictSchemaModel):
    """Tier B chunk stored in ChromaDB and BM25 index."""

    chunk_id: SHA256HexStr | None = None
    metadata: ChunkMetadata
    content_raw: NonEmptyStr
    content_prefixed: NonEmptyStr

    @model_validator(mode="after")
    def _populate_deterministic_chunk_id(self) -> DocumentChunk:
        if self.chunk_id is None:
            self.chunk_id = compute_chunk_id(
                self.metadata.source_url,
                self.metadata.section_path,
                self.metadata.chunk_index,
            )
        return self

    @property
    def is_indexable(self) -> bool:
        """Performance-quarantined chunks must never enter the Tier B RAG index."""
        return not self.metadata.contains_performance_numbers


# ---------------------------------------------------------------------------
# Corpus Snapshot Manifest Models
# ---------------------------------------------------------------------------


class DocumentManifestEntry(StrictSchemaModel):
    source_url: OfficialUrl
    source_as_of_date: ISODateStr
    sha256: SHA256HexStr
    source_type: SourceType
    corpus_pillar: CorpusPillar | None = None
    scheme_id: str | None = None
    title: str | None = None
    http_status: int = Field(default=200, ge=200, lt=300)
    fetched_at: str | None = None
    local_path: str | None = None


class CorpusManifest(StrictSchemaModel):
    snapshot_id: NonEmptyStr
    snapshot_date: ISODateStr
    documents: list[DocumentManifestEntry] = Field(default_factory=list)
    consolidated_factsheet_url: OfficialUrl
    schemes_directory_url: OfficialUrl
    educational_urls: dict[str, OfficialUrl] | list[OfficialUrl]

    @model_validator(mode="after")
    def _validate_educational_urls_non_empty(self) -> CorpusManifest:
        if not self.educational_urls:
            raise ValueError("educational_urls must contain at least one verified official URL.")
        return self

    def verified_urls(self) -> set[str]:
        """Return the set of all verified official URLs registered in this snapshot."""
        urls: set[str] = {
            self.consolidated_factsheet_url,
            self.schemes_directory_url,
        }
        urls.update(doc.source_url for doc in self.documents)
        if isinstance(self.educational_urls, dict):
            urls.update(self.educational_urls.values())
        else:
            urls.update(self.educational_urls)
        return urls

    def get_source_as_of_date(self, url: str) -> str | None:
        """Look up the `source_as_of_date` for a verified document URL, falling back to snapshot_date."""
        for doc in self.documents:
            if doc.source_url == url:
                return doc.source_as_of_date
        if url in self.verified_urls():
            return self.snapshot_date
        return None


# ---------------------------------------------------------------------------
# FastAPI REST DTOs (architecture.md §7.1)
# ---------------------------------------------------------------------------


class ChatRequest(StrictSchemaModel):
    query: NonEmptyStr = Field(..., max_length=1000)


class ChatResponse(StrictSchemaModel):
    answer_sentences: list[NonEmptyStr] = Field(..., min_length=1, max_length=3)
    citation_url: OfficialUrl
    citation_label: NonEmptyStr
    last_updated: ISODateStr
    formatted_response: NonEmptyStr
    route: QueryRoute


class SupportedSchemeSummary(StrictSchemaModel):
    scheme_id: NonEmptyStr
    canonical_name: NonEmptyStr
    category: NonEmptyStr
    is_elss: bool = False


class ConfigResponse(StrictSchemaModel):
    welcome_message: NonEmptyStr
    disclaimer: Literal["Facts-only. No investment advice."] = DISCLAIMER_TEXT
    example_questions: list[NonEmptyStr] = Field(..., min_length=3, max_length=3)
    supported_schemes: list[SupportedSchemeSummary] = Field(default_factory=list)
    corpus_as_of: ISODateStr


class HealthResponse(StrictSchemaModel):
    status: Literal["ok", "degraded"]
    snapshot_id: str | None = None
    schemes_loaded: int = Field(default=0, ge=0)
    snapshot_date: ISODateStr | None = None
    snapshot_age_days: int | None = Field(default=None, ge=0)
    freshness_status: Literal["fresh", "stale", "unknown"] = "unknown"
    detail: str | None = None


class ReloadResponse(StrictSchemaModel):
    reloaded: bool
    snapshot_id: str | None = None
    snapshot_date: ISODateStr | None = None
    detail: str | None = None


class OrchestrationRunRecord(StrictSchemaModel):
    run_id: NonEmptyStr
    started_at: NonEmptyStr
    finished_at: NonEmptyStr
    status: Literal[
        "promoted",
        "skipped_unchanged",
        "failed_eval_gate",
        "failed_ingestion",
    ]
    snapshot_id: str | None = None
    snapshot_date: ISODateStr | None = None
    changed_sources: int = Field(default=0, ge=0)
    unchanged_sources: int = Field(default=0, ge=0)
    discovered_updates: int = Field(default=0, ge=0)
    golden_factual_accuracy_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    golden_compliance_rate_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    detail: str | None = None


# ---------------------------------------------------------------------------
# Config YAML Schemas (`config/schemes.yaml`, `sources.yaml`, `templates.yaml`)
# ---------------------------------------------------------------------------


class SchemesConfig(StrictSchemaModel):
    amc: NonEmptyStr = "HDFC Mutual Fund"
    schemes: list[SchemeConfigEntry] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_scheme_ids(self) -> SchemesConfig:
        seen: set[str] = set()
        for scheme in self.schemes:
            if scheme.scheme_id in seen:
                raise ValueError(f"Duplicate scheme_id in schemes config: {scheme.scheme_id!r}")
            seen.add(scheme.scheme_id)
        return self


class SourceEntry(StrictSchemaModel):
    id: NonEmptyStr
    title: NonEmptyStr
    url: OfficialUrl
    corpus_pillar: CorpusPillar
    source_type: SourceType
    topic_tags: list[TopicTag] = Field(default_factory=list)
    fallback_as_of_date: ISODateStr | None = None


class SourcesConfig(StrictSchemaModel):
    allowlist_domains: list[NonEmptyStr] = Field(
        default_factory=lambda: list(DEFAULT_ALLOWLIST_DOMAINS)
    )
    denylist_domains: list[NonEmptyStr] = Field(
        default_factory=lambda: list(DEFAULT_DENYLIST_DOMAINS)
    )
    consolidated_factsheet_url: OfficialUrl
    hdfc_schemes_directory_url: OfficialUrl
    educational_urls: dict[str, OfficialUrl]
    regulatory_sources: list[SourceEntry] = Field(default_factory=list)
    service_guide_sources: list[SourceEntry] = Field(default_factory=list)


class TemplateEntry(StrictSchemaModel):
    body: NonEmptyStr
    citation_label: NonEmptyStr
    citation_url_key: NonEmptyStr | None = None
    citation_url: OfficialUrl | None = None

    @model_validator(mode="after")
    def _validate_template_compliance(self) -> TemplateEntry:
        if _INLINE_URL_RE.search(self.body):
            raise ValueError("Template body must not contain inline URLs; Gate 5 injects the URL.")
        sentence_count = _count_sentences_finance_aware(self.body)
        if sentence_count < 1 or sentence_count > 3:
            raise ValueError(
                f"Template body must contain 1 to 3 sentences, found {sentence_count}."
            )
        return self


class TemplatesConfig(StrictSchemaModel):
    disclaimer: Literal["Facts-only. No investment advice."] = DISCLAIMER_TEXT
    welcome_message: NonEmptyStr
    example_questions: list[NonEmptyStr] = Field(..., min_length=3, max_length=3)
    advisory_refusal: TemplateEntry
    performance_factsheet_only: TemplateEntry
    pii_blocked: TemplateEntry
    out_of_scope: TemplateEntry
    scheme_ambiguity: TemplateEntry
    low_confidence_abstain: TemplateEntry
