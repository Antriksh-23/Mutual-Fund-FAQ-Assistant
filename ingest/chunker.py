"""Stage 3 — Section- & scheme-tagged chunker (`ingest/chunker.py`).

Splits `ParsedDocument` sections at logical section boundaries (~350-500 tokens max,
50-token overlap inside narrative prose only), never splitting Markdown tables
mid-row and preserving table header rows on split tables. Generates deterministic
`chunk_id`s and contextualized `content_prefixed` text.
"""

from __future__ import annotations

import re
from collections import defaultdict

from app.schemas import (
    ChunkMetadata,
    CorpusPillar,
    DocumentChunk,
    PlanScope,
    SchemeConfigEntry,
    TopicTag,
    compute_chunk_id,
    extract_hostname,
)
from ingest.models import ParsedDocument, ParsedSection

# Approximate ~1.25 subword tokens per whitespace-delimited financial token
_TOKENS_PER_WORD = 1.25
DEFAULT_MAX_TOKENS = 420
DEFAULT_OVERLAP_TOKENS = 50


def estimate_tokens(text: str) -> int:
    """Estimate subword token count deterministically without external tokenizer downloads."""
    words = len(re.findall(r"\S+", text))
    return max(1, int(round(words * _TOKENS_PER_WORD))) if words else 0


def _split_markdown_table(
    table_text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[str]:
    """Split a Markdown table by whole rows only, keeping header rows on every chunk."""
    lines = [line.strip() for line in table_text.splitlines() if line.strip()]
    if len(lines) <= 3:
        return [table_text.strip()]

    # Identify header + separator lines
    if len(lines) >= 2 and re.match(r"^\|\s*-+", lines[1]):
        header_lines = lines[:2]
        data_rows = lines[2:]
    else:
        header_lines = [lines[0]]
        data_rows = lines[1:]

    header_block = "\n".join(header_lines)
    header_tokens = estimate_tokens(header_block)

    chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = header_tokens

    for row in data_rows:
        row_tokens = estimate_tokens(row)
        if current_rows and (current_tokens + row_tokens > max_tokens):
            chunks.append("\n".join([*header_lines, *current_rows]))
            current_rows = [row]
            current_tokens = header_tokens + row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        chunks.append("\n".join([*header_lines, *current_rows]))

    return chunks or [table_text.strip()]


def _split_prose_with_overlap(
    text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[str]:
    """Split narrative prose cleanly at sentence/newline boundaries with token overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if estimate_tokens(cleaned) <= max_tokens:
        return [cleaned]

    # Split into sentence-like units while protecting decimals (0.75%) and Rs.
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DEC>", cleaned)
    protected = re.sub(r"\b(Rs|No|e\.g|i\.e|vs|etc|Ltd|w\.e\.f)\.", r"\1<ABBR>", protected, flags=re.I)
    raw_units = [u.strip() for u in re.split(r"(?:\n+|(?<=[.!?])\s+)", protected) if u.strip()]
    units = [u.replace("<DEC>", ".").replace("<ABBR>", ".") for u in raw_units]

    if not units:
        units = [cleaned]

    max_words = max(40, int(max_tokens / _TOKENS_PER_WORD))
    overlap_words = max(0, int(overlap_tokens / _TOKENS_PER_WORD))

    chunks: list[str] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())

        # Handle unusually long single sentence/paragraph by hard word slicing
        if unit_words > max_words:
            if current_units:
                chunks.append(" ".join(current_units))
                current_units = []
                current_words = 0
            words = unit.split()
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                part = " ".join(words[start : start + max_words])
                chunks.append(part)
                if start + max_words >= len(words):
                    break
            continue

        if current_units and (current_words + unit_words > max_words):
            chunks.append(" ".join(current_units))
            # Build ~50-token tail overlap from end of previous chunk
            tail_words: list[str] = []
            for prev_unit in reversed(current_units):
                prev_split = prev_unit.split()
                if len(tail_words) + len(prev_split) <= overlap_words or not tail_words:
                    tail_words = prev_split + tail_words
                else:
                    break
            if len(tail_words) > overlap_words:
                tail_words = tail_words[-overlap_words:]
            overlap_str = " ".join(tail_words).strip()
            current_units = [overlap_str, unit] if overlap_str else [unit]
            current_words = sum(len(u.split()) for u in current_units)
        else:
            current_units.append(unit)
            current_words += unit_words

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def _build_content_prefix(
    section: ParsedSection,
    doc: ParsedDocument,
    scheme_names: dict[str, str],
) -> str:
    if section.scheme_id and section.scheme_id in scheme_names:
        scope_label = scheme_names[section.scheme_id]
    elif doc.corpus_pillar == CorpusPillar.REGULATORY_AMFI_SEBI:
        scope_label = "Regulatory (AMFI / SEBI)"
    elif doc.corpus_pillar == CorpusPillar.SERVICE_GUIDE:
        scope_label = "Investor Services Guide"
    else:
        scope_label = "HDFC Mutual Fund"

    clean_sec = re.sub(r"\s+", " ", section.section_path).strip()
    return f"[{scope_label} | {clean_sec} | Source Date: {doc.source_as_of_date}]"


def chunk_section(
    section: ParsedSection,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[str]:
    """Split a single `ParsedSection` cleanly respecting Markdown table boundaries."""
    if section.is_table or section.text.lstrip().startswith("|"):
        return _split_markdown_table(section.text, max_tokens=max_tokens)
    return _split_prose_with_overlap(
        section.text,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )


def chunk_document(
    doc: ParsedDocument,
    schemes: list[SchemeConfigEntry],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """Convert a `ParsedDocument` into schema-validated `DocumentChunk` records."""
    scheme_names = {s.scheme_id: s.canonical_name for s in schemes}
    source_domain = extract_hostname(doc.source_url, require_scheme=True)

    # Track per-(source_url, section_path) chunk_index to guarantee globally unique chunk_ids
    section_counters: dict[str, int] = defaultdict(int)
    chunks: list[DocumentChunk] = []

    for section in doc.sections:
        pieces = chunk_section(
            section,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        prefix = _build_content_prefix(section, doc, scheme_names)
        topic_tags = section.topic_tags or doc.default_topic_tags or [TopicTag.INVESTOR_EDUCATION]

        for piece in pieces:
            content_raw = piece.strip()
            if not content_raw:
                continue

            idx = section_counters[section.section_path]
            section_counters[section.section_path] += 1

            # Enforce explicit Direct vs Regular plan scope when Direct-only scheme context is clear
            plan_scope = section.plan_scope
            if (
                section.scheme_id
                and plan_scope == PlanScope.GENERAL
                and any(t in topic_tags for t in (TopicTag.EXPENSE_RATIO, TopicTag.MIN_SIP))
            ):
                plan_scope = PlanScope.DIRECT_GROWTH

            meta = ChunkMetadata(
                corpus_pillar=doc.corpus_pillar,
                scheme_id=section.scheme_id,
                plan_scope=plan_scope,
                topic_tags=list(dict.fromkeys(topic_tags)),
                source_domain=source_domain,
                source_url=doc.source_url,
                source_type=doc.source_type,
                source_as_of_date=doc.source_as_of_date,
                section_path=section.section_path,
                chunk_index=idx,
                contains_performance_numbers=section.contains_performance_numbers,
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=compute_chunk_id(doc.source_url, section.section_path, idx),
                    metadata=meta,
                    content_raw=content_raw,
                    content_prefixed=f"{prefix}\n{content_raw}",
                )
            )

    return chunks


def chunk_corpus(
    docs: list[ParsedDocument],
    schemes: list[SchemeConfigEntry],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> tuple[list[DocumentChunk], list[DocumentChunk]]:
    """Chunk all parsed documents, separating indexable chunks from performance-quarantined ones."""
    indexable: list[DocumentChunk] = []
    quarantined: list[DocumentChunk] = []

    for doc in docs:
        for chunk in chunk_document(
            doc,
            schemes,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        ):
            if chunk.is_indexable:
                indexable.append(chunk)
            else:
                quarantined.append(chunk)

    return indexable, quarantined
