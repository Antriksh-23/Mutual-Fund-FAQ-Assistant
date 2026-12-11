"""Shared intermediate dataclasses for offline Stage 2–4 ingestion stages."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas import CorpusPillar, PlanScope, SourceType, TopicTag


@dataclass(slots=True)
class ParsedSection:
    """Logical section or table extracted from an official PDF or HTML document."""

    section_path: str
    text: str
    page_number: int | None = None
    contains_performance_numbers: bool = False
    is_table: bool = False
    scheme_id: str | None = None
    plan_scope: PlanScope = PlanScope.GENERAL
    topic_tags: list[TopicTag] = field(default_factory=list)


@dataclass(slots=True)
class ParsedDocument:
    """Normalized representation of a fetched PDF or HTML document."""

    source_id: str
    title: str
    source_url: str
    corpus_pillar: CorpusPillar
    source_type: SourceType
    source_as_of_date: str
    scheme_ids: list[str]
    default_topic_tags: list[TopicTag]
    sections: list[ParsedSection] = field(default_factory=list)
    is_consolidated_factsheet: bool = False
    raw_full_text: str = ""
