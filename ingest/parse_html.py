"""Stage 2 — Clean HTML parser for official HDFC AMC, AMFI, and SEBI pages (`ingest/parse_html.py`).

Uses `trafilatura` and `BeautifulSoup` to strip navigation menus, cookie banners,
promotional widgets, and scripts; extracts clean Markdown-formatted headings and
tables; and determines verified `source_as_of_date` with HTTP Last-Modified and
config fallback audit logging.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from urllib.parse import urlsplit

import trafilatura
from bs4 import BeautifulSoup, Tag

from app.schemas import (
    DEFAULT_ALLOWLIST_DOMAINS,
    DEFAULT_DENYLIST_DOMAINS,
    CorpusPillar,
    PlanScope,
    SourceType,
    TopicTag,
    is_allowlisted_domain,
)
from ingest.fetch import FetchedArtifact, resolve_artifact_path
from ingest.models import ParsedDocument, ParsedSection
from ingest.parse_pdf import (
    _infer_plan_scope,
    _infer_topic_tags,
    _parse_date_phrase,
    contains_performance_content,
    parse_http_last_modified,
    table_to_markdown,
)

logger = logging.getLogger(__name__)

_NOISE_TAGS = ("script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg")
_NOISE_ATTR_RE = re.compile(
    r"(?:cookie|banner|breadcrumb|sidebar|menu|navbar|nav-|social|promo|advertisement|footer|header|share)",
    re.IGNORECASE,
)
_RAW_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_VISIBLE_UPDATED_DATE_RE = re.compile(
    r"(?:last\s+updated|updated\s+(?:on|as\s+on|upto)|published\s+on)\s*[:\-]?\s*"
    r"([A-Za-z0-9,\-\s]{6,25}\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


def _sanitize_external_urls(text: str) -> str:
    """Redact non-allowlisted raw URLs inside prose while keeping portal names intact."""

    def _replace(match: re.Match[str]) -> str:
        raw_url = match.group(0).rstrip(".,;:")
        if is_allowlisted_domain(
            raw_url,
            allowlist=DEFAULT_ALLOWLIST_DOMAINS,
            denylist=DEFAULT_DENYLIST_DOMAINS,
            require_scheme=True,
        ):
            return raw_url
        host = urlsplit(raw_url).hostname or "official portal"
        return f"({host})"

    return _RAW_URL_RE.sub(_replace, text)


def _strip_boilerplate_dom(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup.find_all(list(_NOISE_TAGS)):
        tag.decompose()
    for el in list(soup.find_all(True)):
        if not isinstance(el, Tag) or el.attrs is None:
            continue
        classes = " ".join(el.get("class", [])) if isinstance(el.get("class"), list) else str(el.get("class", ""))
        el_id = str(el.get("id", ""))
        role = str(el.get("role", ""))
        if _NOISE_ATTR_RE.search(f"{classes} {el_id} {role}"):
            # Avoid stripping <body> or <main> wrappers if they contain broad layout classes
            if el.name not in {"html", "body", "main", "article"}:
                el.decompose()
    return soup


def extract_html_as_of_date(soup: BeautifulSoup, visible_text: str, artifact: FetchedArtifact) -> str:
    """Resolve `source_as_of_date` via page metadata -> HTTP Last-Modified -> config fallback."""
    # 1. Explicit HTML <meta> modified/published tags
    meta_selectors = (
        ("meta", {"property": "article:modified_time"}),
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "last-modified"}),
        ("meta", {"name": "Last-Modified"}),
        ("meta", {"name": "dcterms.modified"}),
    )
    for tag_name, attrs in meta_selectors:
        meta = soup.find(tag_name, attrs=attrs)
        if meta and meta.get("content"):
            raw = str(meta["content"]).strip()
            m_iso = re.match(r"(\d{4}-\d{2}-\d{2})", raw)
            if m_iso:
                datetime.strptime(m_iso.group(1), "%Y-%m-%d")
                return m_iso.group(1)

    # 2. Visible page "Last Updated: <date>" text (excluding scripts/Next.js state)
    match = _VISIBLE_UPDATED_DATE_RE.search(visible_text)
    if match:
        candidate = match.group(1).strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        parsed = _parse_date_phrase(candidate)
        if parsed:
            return parsed

    # 3. HTTP Last-Modified header
    http_date = parse_http_last_modified(artifact.last_modified)
    if http_date:
        logger.info(
            "HTML %s resolved source_as_of_date=%s from HTTP Last-Modified header.",
            artifact.source_url,
            http_date,
        )
        return http_date

    # 4. Configured fallback_as_of_date with audit log
    if artifact.fallback_as_of_date:
        logger.info(
            "HTML %s resolved source_as_of_date=%s from configured fallback_as_of_date.",
            artifact.source_url,
            artifact.fallback_as_of_date,
        )
        return artifact.fallback_as_of_date

    raise ValueError(f"Could not determine source_as_of_date for HTML {artifact.source_url!r}")


def _extract_tables_markdown(root: Tag) -> list[str]:
    md_tables: list[str] = []
    for tbl in root.find_all("table"):
        rows: list[list[str | None]] = []
        for tr in tbl.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(cells)
        md = table_to_markdown(rows)
        if md and len(md) >= 30:
            md_tables.append(md)
    return md_tables


def _bs4_extract_structured_lines(soup: BeautifulSoup) -> list[str]:
    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(txt) < 12:
            continue
        if el.name in {"h1", "h2", "h3", "h4"}:
            blocks.append(f"## {txt}")
        elif el.name == "li":
            blocks.append(f"- {txt}")
        else:
            blocks.append(txt)
    # Deduplicate adjacent identical lines while preserving order
    deduped: list[str] = []
    for line in blocks:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return deduped


def parse_html_artifact(artifact: FetchedArtifact) -> ParsedDocument:
    """Parse a fetched official HTML page into cleaned sections and Markdown tables."""
    html_path = resolve_artifact_path(artifact.local_path)
    if not html_path.is_file():
        raise FileNotFoundError(f"Fetched HTML not found at {html_path}")

    raw_html = html_path.read_text(encoding="utf-8", errors="replace")
    soup_orig = BeautifulSoup(raw_html, "html.parser")
    soup_clean = _strip_boilerplate_dom(BeautifulSoup(raw_html, "html.parser"))

    traf_text = (
        trafilatura.extract(
            raw_html,
            include_tables=True,
            include_comments=False,
            include_links=False,
            output_format="markdown",
        )
        or ""
    ).strip()

    bs4_lines = _bs4_extract_structured_lines(soup_clean)
    bs4_text = "\n".join(bs4_lines).strip()

    # Prefer trafilatura markdown when substantive, otherwise combine/fall back to cleaned BS4 text
    primary_text = traf_text if len(traf_text) >= max(200, int(len(bs4_text) * 0.45)) else bs4_text
    if not primary_text:
        primary_text = " ".join(soup_clean.get_text(" ").split())

    primary_text = _sanitize_external_urls(primary_text)
    as_of_date = extract_html_as_of_date(soup_orig, primary_text, artifact)

    default_tags = [TopicTag(t) for t in artifact.topic_tags] or [TopicTag.INVESTOR_EDUCATION]
    sections: list[ParsedSection] = []

    current_heading = artifact.title
    buf: list[str] = []

    def _flush_section() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        buf = []
        if len(body) < 30:
            return
        is_perf = contains_performance_content(body, current_heading)
        tags = _infer_topic_tags(current_heading, body, default_tags)
        sections.append(
            ParsedSection(
                section_path=current_heading,
                text=body,
                page_number=None,
                contains_performance_numbers=is_perf,
                is_table=False,
                scheme_id=None,
                plan_scope=_infer_plan_scope(body, PlanScope.GENERAL),
                topic_tags=tags,
            )
        )

    heading_line_re = re.compile(r"^#{1,4}\s+(.+)$")
    for raw_line in primary_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = heading_line_re.match(line)
        if m:
            _flush_section()
            current_heading = f"{artifact.title} - {m.group(1).strip()[:90]}"
            continue
        buf.append(line)
    _flush_section()

    # Extract any HTML tables not already captured cleanly in Markdown
    root = soup_clean.find("main") or soup_clean.find("article") or soup_clean.body or soup_clean
    if isinstance(root, Tag):
        for idx, md_tbl in enumerate(_extract_tables_markdown(root), start=1):
            md_tbl_clean = _sanitize_external_urls(md_tbl)
            if md_tbl_clean in primary_text:
                continue
            sec_title = f"{artifact.title} - Table {idx}"
            sections.append(
                ParsedSection(
                    section_path=sec_title,
                    text=md_tbl_clean,
                    page_number=None,
                    contains_performance_numbers=contains_performance_content(md_tbl_clean, sec_title),
                    is_table=True,
                    scheme_id=None,
                    plan_scope=_infer_plan_scope(md_tbl_clean, PlanScope.GENERAL),
                    topic_tags=_infer_topic_tags(sec_title, md_tbl_clean, default_tags),
                )
            )

    return ParsedDocument(
        source_id=artifact.source_id,
        title=artifact.title,
        source_url=artifact.source_url,
        corpus_pillar=CorpusPillar(artifact.corpus_pillar),
        source_type=SourceType(artifact.source_type),
        source_as_of_date=as_of_date,
        scheme_ids=list(artifact.scheme_ids),
        default_topic_tags=default_tags,
        sections=sections,
        is_consolidated_factsheet=False,
        raw_full_text=primary_text,
    )
