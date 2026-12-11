"""Gate 3b — Two-Tier Grounded Hybrid Retriever & Calibrated Abstention (`app/rag/retriever.py`).

Loads the read-only verified snapshot (`scheme_facts.json`, `corpus_manifest.json`,
`bm25_index.pkl`, and ChromaDB `mutual_fund_faq_chunks`) and executes:
1. Tier A authoritative lookup for single- and multi-scheme core attributes,
   excluding stale/contradictory Tier B supporting chunks.
2. Two-stage Chroma scalar filtering (`scheme_id`, `corpus_pillar`) + Python
   pipe-delimited `topic_tags` filtering (ChromaDB 1.5.9 constraint).
3. Hybrid Dense + BM25 Reciprocal Rank Fusion (RRF, k=60) with light recency
   tie-breaking and per-source deduplication.
4. Calibrated abstention (`min_vector_sim >= 0.70`, plus non-zero BM25 domain-token
   overlap guard when `0.70 <= dense_sim < 0.76`).
"""

from __future__ import annotations

import logging
import pickle
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import chromadb

from app.schemas import (
    CorpusManifest,
    CorpusPillar,
    DocumentChunk,
    QueryRoute,
    SchemeAttribute,
    SchemeAttributeKey,
    SchemeFactsStore,
    SchemeRecord,
    TopicTag,
)
from app.settings import Settings, get_settings
from ingest.run_pipeline import (
    CHROMA_COLLECTION_NAME,
    _close_chroma_client,
    build_embed_fn,
    tokenize_financial_text,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from app.guardrails.router import RouterDecision

_ATTRIBUTE_TO_TOPIC: dict[SchemeAttributeKey, TopicTag] = {
    SchemeAttributeKey.EXPENSE_RATIO_DIRECT: TopicTag.EXPENSE_RATIO,
    SchemeAttributeKey.EXIT_LOAD: TopicTag.EXIT_LOAD,
    SchemeAttributeKey.MIN_SIP_AMOUNT: TopicTag.MIN_SIP,
    SchemeAttributeKey.RISKOMETER: TopicTag.RISKOMETER,
    SchemeAttributeKey.BENCHMARK_INDEX: TopicTag.BENCHMARK,
}

# Stopwords ignored when checking BM25 domain-token overlap in the 0.70–0.76 band
_OVERLAP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "fund",
        "funds",
        "get",
        "give",
        "hdfc",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "mutual",
        "my",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Single Tier B chunk with retrieval provenance scores."""

    chunk: DocumentChunk
    dense_sim: float | None = None
    bm25_score: float = 0.0
    rrf_score: float = 0.0


@dataclass(slots=True)
class RetrievalResult:
    """Grounded evidence bundle passed from Gate 3 to Gate 4 / Gate 5."""

    route: QueryRoute
    abstained: bool = False
    abstain_reason: str | None = None
    tier_a_facts: list[tuple[SchemeRecord, SchemeAttributeKey, SchemeAttribute]] = field(
        default_factory=list
    )
    supporting_chunks: list[RetrievedChunk] = field(default_factory=list)
    canonical_citation_url: str = ""
    canonical_citation_label: str = ""
    canonical_as_of_date: str = ""
    max_dense_sim: float = 0.0
    has_bm25_domain_overlap: bool = False
    is_scheme_ambiguity: bool = False
    is_live_nav_query: bool = False
    is_elss_scheme_trap: bool = False
    elss_trap_scheme_name: str | None = None
    plan_preference: Literal["direct_growth", "regular_vs_direct"] = "direct_growth"
    matched_schemes: list[SchemeRecord] = field(default_factory=list)


def _recency_tiebreaker(iso_date: str) -> float:
    """Return a tiny (<= 1e-4) monotonic tie-breaker favoring newer YYYY-MM-DD docs."""
    try:
        year, month, day = (int(part) for part in iso_date.split("-"))
        ordinal_approx = (year - 2000) * 372 + month * 31 + day
        return max(0.0, ordinal_approx) * 1e-6
    except Exception:
        return 0.0


def _exit_load_period_tokens(text: str) -> set[str]:
    return {
        re.sub(r"\s+", " ", m.group(0).lower().strip())
        for m in re.finditer(r"\b\d+\s+(?:days?|months?|years?)\b", text, re.IGNORECASE)
    }


def _chunk_contradicts_tier_a(
    attr_key: SchemeAttributeKey,
    attr: SchemeAttribute,
    chunk: DocumentChunk,
) -> bool:
    """Exclude stale or contradictory Tier B chunks relative to verified Tier A."""
    if chunk.metadata.source_as_of_date < attr.source_as_of_date:
        return True
    if attr_key == SchemeAttributeKey.EXIT_LOAD and chunk.metadata.source_url != attr.source_url:
        attr_periods = _exit_load_period_tokens(attr.value)
        chunk_periods = _exit_load_period_tokens(chunk.content_raw)
        if attr_periods and chunk_periods and attr_periods.isdisjoint(chunk_periods):
            return True
    return False


_SCHEME_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "cap",
        "direct",
        "etf",
        "fof",
        "growth",
        "large",
        "mid",
        "multi",
        "opportunities",
        "option",
        "plan",
        "scheme",
        "silver",
        "small",
        "top",
        "100",
    }
)


def _extract_domain_tokens(query: str, *, exclude_scheme_words: bool = False) -> list[str]:
    tokens = tokenize_financial_text(query)
    ignored = _OVERLAP_STOPWORDS | _SCHEME_NAME_STOPWORDS if exclude_scheme_words else _OVERLAP_STOPWORDS
    return [tok for tok in tokens if tok not in ignored and len(tok) >= 2]


class HybridRetriever:
    """Read-only Two-Tier Grounded Retriever backed by `data/snapshot/current/`."""

    def __init__(
        self,
        *,
        snapshot_dir: Path,
        facts_store: SchemeFactsStore,
        manifest: CorpusManifest,
        chunks: list[DocumentChunk],
        tokenized_corpus: list[list[str]],
        bm25: Any,
        chroma_client: Any,
        chroma_collection: Any,
        embed_fn: Callable[[list[str]], list[list[float]]],
        settings: Settings,
    ) -> None:
        self.snapshot_dir = snapshot_dir
        self.facts_store = facts_store
        self.manifest = manifest
        self.chunks = chunks
        self.chunks_by_id: dict[str, DocumentChunk] = {
            str(chunk.chunk_id): chunk for chunk in chunks if chunk.chunk_id
        }
        self.chunk_idx_by_id: dict[str, int] = {
            str(chunk.chunk_id): idx for idx, chunk in enumerate(chunks) if chunk.chunk_id
        }
        self.tokenized_corpus = tokenized_corpus
        self.bm25 = bm25
        self._chroma_client = chroma_client
        self._collection = chroma_collection
        self._embed_fn = embed_fn
        self.settings = settings

        self.doc_title_by_url: dict[str, str] = {
            doc.source_url: (doc.title or doc.source_type.value)
            for doc in manifest.documents
        }
        self.doc_title_by_url.setdefault(
            manifest.consolidated_factsheet_url,
            "HDFC Mutual Fund Monthly Factsheet",
        )
        self.doc_title_by_url.setdefault(
            manifest.schemes_directory_url,
            "HDFC Mutual Fund Directory",
        )

    @classmethod
    def from_snapshot(
        cls,
        snapshot_dir: Path | None = None,
        *,
        settings: Settings | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> HybridRetriever:
        """Load snapshot artifacts (`scheme_facts.json`, `corpus_manifest.json`, `bm25_index.pkl`, `chroma/`)."""
        resolved_settings = settings or get_settings()
        resolved_dir = snapshot_dir or resolved_settings.resolved_snapshot_dir
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Snapshot directory not found: {resolved_dir}")

        facts_store = SchemeFactsStore.model_validate_json(
            (resolved_dir / "scheme_facts.json").read_text(encoding="utf-8")
        )
        manifest = CorpusManifest.model_validate_json(
            (resolved_dir / "corpus_manifest.json").read_text(encoding="utf-8")
        )

        with (resolved_dir / "bm25_index.pkl").open("rb") as fh:
            bm25_payload = pickle.load(fh)

        chunks = [DocumentChunk.model_validate(item) for item in bm25_payload["chunks"]]
        if any(not c.is_indexable for c in chunks):
            raise RuntimeError("Snapshot integrity error: performance-quarantined chunk found in index.")

        tokenized_corpus: list[list[str]] = bm25_payload["tokenized_corpus"]
        bm25 = bm25_payload["bm25"]

        chroma_client = chromadb.PersistentClient(path=str(resolved_dir / "chroma"))
        collection = chroma_client.get_collection(name=CHROMA_COLLECTION_NAME)
        active_embed_fn = embed_fn if embed_fn is not None else build_embed_fn(resolved_settings)

        return cls(
            snapshot_dir=resolved_dir,
            facts_store=facts_store,
            manifest=manifest,
            chunks=chunks,
            tokenized_corpus=tokenized_corpus,
            bm25=bm25,
            chroma_client=chroma_client,
            chroma_collection=collection,
            embed_fn=active_embed_fn,
            settings=resolved_settings,
        )

    def close(self) -> None:
        """Release underlying ChromaDB file handles cleanly."""
        if self._chroma_client is not None:
            _close_chroma_client(self._chroma_client)
            self._chroma_client = None

    def _label_for_url(self, url: str, fallback: str = "Official Mutual Fund Source") -> str:
        return self.doc_title_by_url.get(url, fallback)

    def _date_for_url(self, url: str) -> str:
        return self.manifest.get_source_as_of_date(url) or self.manifest.snapshot_date

    def _dense_search(
        self,
        query_text: str,
        *,
        where: dict[str, Any] | None,
        allowed_topics: set[TopicTag] | None,
        pool_n: int = 35,
        top_n: int = 15,
    ) -> list[tuple[DocumentChunk, float]]:
        """Execute Stage 1 Chroma scalar query + Stage 2 Python pipe-delimited topic filtering."""
        total = self._collection.count()
        if total == 0:
            return []
        q_vec = self._embed_fn([query_text])[0]
        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=min(pool_n, total),
            where=where,
            include=["distances"],
        )
        ids = res["ids"][0] if res.get("ids") else []
        dists = res["distances"][0] if res.get("distances") else []

        results: list[tuple[DocumentChunk, float]] = []
        for cid, dist in zip(ids, dists):
            chunk = self.chunks_by_id.get(str(cid))
            if chunk is None or not chunk.is_indexable:
                continue
            if allowed_topics and not any(t in allowed_topics for t in chunk.metadata.topic_tags):
                continue
            sim = 1.0 - float(dist)
            results.append((chunk, sim))
            if len(results) >= top_n:
                break

        # Fallback inside scalar scope if strict topic filter returned 0 hits
        if not results and allowed_topics:
            for cid, dist in zip(ids, dists):
                chunk = self.chunks_by_id.get(str(cid))
                if chunk is None or not chunk.is_indexable:
                    continue
                results.append((chunk, 1.0 - float(dist)))
                if len(results) >= top_n:
                    break
        return results

    def _bm25_search(
        self,
        query_text: str,
        *,
        allowed_pillars: set[CorpusPillar] | None,
        allowed_scheme_ids: set[str] | None,
        allowed_topics: set[TopicTag] | None,
        top_n: int = 15,
    ) -> list[tuple[DocumentChunk, float]]:
        """Execute BM25 search over chunks matching metadata filters."""
        q_tokens = tokenize_financial_text(query_text)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)

        scored: list[tuple[DocumentChunk, float]] = []
        for idx, chunk in enumerate(self.chunks):
            if not chunk.is_indexable:
                continue
            if allowed_pillars and chunk.metadata.corpus_pillar not in allowed_pillars:
                continue
            if allowed_scheme_ids and chunk.metadata.scheme_id not in allowed_scheme_ids:
                continue
            if allowed_topics and not any(t in allowed_topics for t in chunk.metadata.topic_tags):
                continue
            score = float(scores[idx])
            if score > 0.0:
                scored.append((chunk, score))

        scored.sort(key=lambda item: (item[1], _recency_tiebreaker(item[0].metadata.source_as_of_date)), reverse=True)
        return scored[:top_n]

    def _fuse_and_dedup(
        self,
        dense_hits: Sequence[tuple[DocumentChunk, float]],
        bm25_hits: Sequence[tuple[DocumentChunk, float]],
        *,
        top_k: int = 3,
        max_per_source_url: int = 1,
    ) -> list[RetrievedChunk]:
        """Fuse Dense and BM25 rankings via RRF (k=60) with per-source deduplication."""
        rrf_k = self.settings.rrf_k
        dense_rank: dict[str, tuple[int, float]] = {}
        for rank, (chunk, sim) in enumerate(dense_hits, start=1):
            dense_rank[str(chunk.chunk_id)] = (rank, sim)

        bm25_rank: dict[str, tuple[int, float]] = {}
        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            bm25_rank[str(chunk.chunk_id)] = (rank, score)

        candidate_ids = set(dense_rank.keys()) | set(bm25_rank.keys())
        fused: list[RetrievedChunk] = []
        for cid in candidate_ids:
            chunk = self.chunks_by_id[cid]
            score = 0.0
            d_sim: float | None = None
            b_score = 0.0
            if cid in dense_rank:
                r_d, d_sim = dense_rank[cid]
                score += 1.0 / (rrf_k + r_d)
            if cid in bm25_rank:
                r_b, b_score = bm25_rank[cid]
                score += 1.0 / (rrf_k + r_b)
            score += _recency_tiebreaker(chunk.metadata.source_as_of_date)
            fused.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_sim=d_sim,
                    bm25_score=b_score,
                    rrf_score=score,
                )
            )

        fused.sort(key=lambda item: item.rrf_score, reverse=True)

        selected: list[RetrievedChunk] = []
        seen_sections: set[tuple[str, str]] = set()
        url_counts: dict[str, int] = {}

        # First pass: enforce per-source_url cap so complementary sources pair together
        for item in fused:
            url = item.chunk.metadata.source_url
            sec_key = (url, item.chunk.metadata.section_path)
            if sec_key in seen_sections:
                continue
            if url_counts.get(url, 0) >= max_per_source_url:
                continue
            seen_sections.add(sec_key)
            url_counts[url] = url_counts.get(url, 0) + 1
            selected.append(item)
            if len(selected) >= top_k:
                return selected

        # Second pass if fewer than top_k distinct URLs exist
        for item in fused:
            if len(selected) >= top_k:
                break
            url = item.chunk.metadata.source_url
            sec_key = (url, item.chunk.metadata.section_path)
            if sec_key in seen_sections:
                continue
            seen_sections.add(sec_key)
            selected.append(item)
        return selected

    def _check_domain_overlap(
        self,
        raw_query: str,
        candidates: Sequence[DocumentChunk],
        *,
        exclude_scheme_words: bool = False,
    ) -> bool:
        """Return True iff non-stopword query domain tokens appear in candidate chunks."""
        domain_tokens = _extract_domain_tokens(
            raw_query,
            exclude_scheme_words=exclude_scheme_words,
        )
        if not domain_tokens:
            return False
        token_set = set(domain_tokens)
        for chunk in candidates:
            idx = self.chunk_idx_by_id.get(str(chunk.chunk_id))
            chunk_tokens = (
                set(self.tokenized_corpus[idx])
                if idx is not None
                else set(tokenize_financial_text(chunk.content_prefixed))
            )
            if token_set & chunk_tokens:
                return True
        return False

    def _retrieve_single_scheme_tier_a(
        self,
        raw_query: str,
        decision: RouterDecision,
    ) -> RetrievalResult:
        entities = decision.entities
        scheme_id = entities.matched_scheme_ids[0]
        scheme = self.facts_store.schemes[scheme_id]

        tier_a_facts: list[tuple[SchemeRecord, SchemeAttributeKey, SchemeAttribute]] = []
        target_topics: set[TopicTag] = set()
        for attr_key in entities.target_attributes:
            attr = scheme.attributes.get(attr_key)
            tier_a_facts.append((scheme, attr_key, attr))
            target_topics.add(_ATTRIBUTE_TO_TOPIC[attr_key])

        # Retrieve top supporting Tier B chunks per requested attribute, excluding stale/contradictory chunks
        dense_hits = self._dense_search(
            entities.expanded_query or raw_query,
            where={"scheme_id": scheme_id},
            allowed_topics=target_topics or None,
            pool_n=30,
            top_n=20,
        )
        bm25_hits = self._bm25_search(
            entities.expanded_query or raw_query,
            allowed_pillars={CorpusPillar.SCHEME_DOC},
            allowed_scheme_ids={scheme_id},
            allowed_topics=target_topics or None,
            top_n=20,
        )

        # Keep chunks that do not contradict any matched Tier A attribute
        ranked_supporting: list[RetrievedChunk] = []
        fused = self._fuse_and_dedup(dense_hits, bm25_hits, top_k=15, max_per_source_url=3)
        for item in fused:
            contradictory = any(
                _ATTRIBUTE_TO_TOPIC[ak] in item.chunk.metadata.topic_tags
                and _chunk_contradicts_tier_a(ak, attr, item.chunk)
                for _, ak, attr in tier_a_facts
            )
            if contradictory:
                continue

            bonus = 0.0
            for _, ak, attr in tier_a_facts:
                if _ATTRIBUTE_TO_TOPIC[ak] not in item.chunk.metadata.topic_tags:
                    continue
                if item.chunk.metadata.source_url == attr.source_url:
                    bonus += 0.50
                val_head = attr.value.split(";")[0].split("(")[0].strip().lower()
                if val_head and val_head in item.chunk.content_raw.lower():
                    bonus += 0.25
                if ak == SchemeAttributeKey.EXPENSE_RATIO_DIRECT and entities.plan_preference == "direct_growth":
                    if "direct" in item.chunk.content_raw.lower():
                        bonus += 0.15

            ranked_supporting.append(
                RetrievedChunk(
                    chunk=item.chunk,
                    dense_sim=item.dense_sim,
                    bm25_score=item.bm25_score,
                    rrf_score=item.rrf_score + bonus,
                )
            )

        ranked_supporting.sort(key=lambda item: item.rrf_score, reverse=True)
        top_supporting = ranked_supporting[:2] if len(tier_a_facts) == 1 else ranked_supporting[:3]

        # Canonical citation from Tier A attribute (prefer newest source_as_of_date if multi-attribute)
        primary_attr = max(
            (attr for _, _, attr in tier_a_facts),
            key=lambda a: (a.source_as_of_date, a.source_url == scheme.official_urls.factsheet_pdf),
        )
        citation_url = primary_attr.source_url
        citation_label = primary_attr.source_doc_title or self._label_for_url(citation_url)
        as_of_date = self._date_for_url(citation_url)
        max_sim = max((sim for _, sim in dense_hits), default=1.0)

        return RetrievalResult(
            route=QueryRoute.FACTUAL_SCHEME,
            abstained=False,
            tier_a_facts=tier_a_facts,
            supporting_chunks=top_supporting,
            canonical_citation_url=citation_url,
            canonical_citation_label=citation_label,
            canonical_as_of_date=as_of_date,
            max_dense_sim=max_sim,
            has_bm25_domain_overlap=True,
            plan_preference=entities.plan_preference,
            matched_schemes=[scheme],
        )

    def _retrieve_multi_scheme_or_general_scheme(
        self,
        raw_query: str,
        decision: RouterDecision,
    ) -> RetrievalResult:
        entities = decision.entities
        matched_schemes = [
            self.facts_store.schemes[sid]
            for sid in entities.matched_scheme_ids
            if sid in self.facts_store.schemes
        ]
        matched_id_set = {s.scheme_id for s in matched_schemes}

        tier_a_facts: list[tuple[SchemeRecord, SchemeAttributeKey, SchemeAttribute]] = []
        target_topics: set[TopicTag] = set()
        for scheme in matched_schemes:
            for attr_key in entities.target_attributes:
                attr = scheme.attributes.get(attr_key)
                tier_a_facts.append((scheme, attr_key, attr))
                target_topics.add(_ATTRIBUTE_TO_TOPIC[attr_key])

        where: dict[str, Any] = (
            {"scheme_id": matched_schemes[0].scheme_id}
            if len(matched_schemes) == 1
            else {"scheme_id": {"$in": list(matched_id_set)}}
        )
        dense_hits = self._dense_search(
            raw_query,
            where=where,
            allowed_topics=target_topics or None,
            pool_n=35,
            top_n=15,
        )
        bm25_hits = self._bm25_search(
            entities.expanded_query or raw_query,
            allowed_pillars={CorpusPillar.SCHEME_DOC},
            allowed_scheme_ids=matched_id_set,
            allowed_topics=target_topics or None,
            top_n=15,
        )
        max_dense_sim = max((sim for _, sim in dense_hits), default=0.0)
        # Check domain overlap against top dense hits (excluding scheme name tokens when no Tier A attr)
        overlap_candidates = [c for c, _ in dense_hits[:5]]
        has_overlap = self._check_domain_overlap(
            raw_query,
            overlap_candidates,
            exclude_scheme_words=not bool(tier_a_facts),
        )

        # If no Tier A facts matched, enforce calibrated abstention gate + top-chunk domain overlap
        if not tier_a_facts:
            if max_dense_sim < self.settings.retrieval_min_vector_sim or not has_overlap:
                return RetrievalResult(
                    route=QueryRoute.FACTUAL_SCHEME,
                    abstained=True,
                    abstain_reason="low_confidence_scheme_retrieval",
                    max_dense_sim=max_dense_sim,
                    has_bm25_domain_overlap=has_overlap,
                    matched_schemes=matched_schemes,
                )

        # Balance supporting chunks across compared schemes and exclude stale contradictions
        selected = self._fuse_and_dedup(dense_hits, bm25_hits, top_k=6, max_per_source_url=2)
        if tier_a_facts:
            cleaned: list[RetrievedChunk] = []
            for item in selected:
                contradictory = any(
                    s.scheme_id == item.chunk.metadata.scheme_id
                    and _ATTRIBUTE_TO_TOPIC[ak] in item.chunk.metadata.topic_tags
                    and _chunk_contradicts_tier_a(ak, attr, item.chunk)
                    for s, ak, attr in tier_a_facts
                )
                if not contradictory:
                    cleaned.append(item)
            selected = cleaned[:3]
        else:
            selected = selected[:3]

        if len(matched_schemes) >= 2:
            citation_url = self.manifest.consolidated_factsheet_url
            citation_label = self._label_for_url(citation_url, "HDFC Mutual Fund Monthly Factsheet")
        elif selected:
            citation_url = selected[0].chunk.metadata.source_url
            citation_label = self._label_for_url(citation_url)
        else:
            citation_url = matched_schemes[0].official_urls.factsheet_pdf
            citation_label = self._label_for_url(citation_url, "HDFC Mutual Fund Monthly Factsheet")

        return RetrievalResult(
            route=QueryRoute.FACTUAL_SCHEME,
            abstained=False,
            tier_a_facts=tier_a_facts,
            supporting_chunks=selected,
            canonical_citation_url=citation_url,
            canonical_citation_label=citation_label,
            canonical_as_of_date=self._date_for_url(citation_url),
            max_dense_sim=max_dense_sim,
            has_bm25_domain_overlap=has_overlap,
            plan_preference=entities.plan_preference,
            matched_schemes=matched_schemes,
        )

    def _retrieve_regulatory_or_process(
        self,
        raw_query: str,
        decision: RouterDecision,
    ) -> RetrievalResult:
        entities = decision.entities
        target_topics = set(entities.target_topics)

        # Select authoritative pillar(s)
        reg_topics = {
            TopicTag.ELSS_LOCK_IN,
            TopicTag.RISKOMETER,
            TopicTag.EXPENSE_RATIO,
            TopicTag.EXIT_LOAD,
            TopicTag.BENCHMARK,
            TopicTag.INVESTOR_EDUCATION,
        }
        if TopicTag.STATEMENTS_CAPITAL_GAINS in target_topics and not (target_topics & reg_topics):
            allowed_pillars = {CorpusPillar.SERVICE_GUIDE}
            where: dict[str, Any] = {"corpus_pillar": CorpusPillar.SERVICE_GUIDE.value}
        elif target_topics & reg_topics:
            allowed_pillars = {CorpusPillar.REGULATORY_AMFI_SEBI}
            where = {"corpus_pillar": CorpusPillar.REGULATORY_AMFI_SEBI.value}
        else:
            allowed_pillars = {CorpusPillar.REGULATORY_AMFI_SEBI, CorpusPillar.SERVICE_GUIDE}
            where = {
                "corpus_pillar": {
                    "$in": [
                        CorpusPillar.REGULATORY_AMFI_SEBI.value,
                        CorpusPillar.SERVICE_GUIDE.value,
                    ]
                }
            }

        search_query = entities.expanded_query or raw_query
        dense_hits = self._dense_search(
            raw_query,
            where=where,
            allowed_topics=target_topics or None,
            pool_n=35,
            top_n=15,
        )
        bm25_hits = self._bm25_search(
            search_query,
            allowed_pillars=allowed_pillars,
            allowed_scheme_ids=None,
            allowed_topics=target_topics or None,
            top_n=15,
        )

        max_dense_sim = max((sim for _, sim in dense_hits), default=0.0)
        overlap_candidates = [c for c, _ in dense_hits[:5]]
        has_overlap = self._check_domain_overlap(raw_query, overlap_candidates)

        # Calibrated abstention gate (0.70 min floor; 0.70..0.76 requires BM25 domain overlap)
        if not dense_hits or max_dense_sim < self.settings.retrieval_min_vector_sim or (
            max_dense_sim < self.settings.retrieval_bm25_guard_upper_sim and not has_overlap
        ):
            return RetrievalResult(
                route=QueryRoute.FACTUAL_REGULATORY_PROCESS,
                abstained=True,
                abstain_reason=(
                    "below_min_vector_sim"
                    if max_dense_sim < self.settings.retrieval_min_vector_sim
                    else "missing_bm25_domain_overlap"
                ),
                max_dense_sim=max_dense_sim,
                has_bm25_domain_overlap=has_overlap,
            )

        selected = self._fuse_and_dedup(dense_hits, bm25_hits, top_k=3, max_per_source_url=1)
        citation_url = selected[0].chunk.metadata.source_url
        citation_label = self._label_for_url(citation_url)
        as_of_date = self._date_for_url(citation_url)

        trap_scheme_name: str | None = None
        matched_schemes: list[SchemeRecord] = []
        if entities.is_elss_scheme_trap and entities.matched_scheme_ids:
            sid = entities.matched_scheme_ids[0]
            if sid in self.facts_store.schemes:
                scheme_rec = self.facts_store.schemes[sid]
                trap_scheme_name = scheme_rec.canonical_name
                matched_schemes = [scheme_rec]

        return RetrievalResult(
            route=QueryRoute.FACTUAL_REGULATORY_PROCESS,
            abstained=False,
            supporting_chunks=selected,
            canonical_citation_url=citation_url,
            canonical_citation_label=citation_label,
            canonical_as_of_date=as_of_date,
            max_dense_sim=max_dense_sim,
            has_bm25_domain_overlap=has_overlap,
            is_elss_scheme_trap=entities.is_elss_scheme_trap,
            elss_trap_scheme_name=trap_scheme_name,
            plan_preference=entities.plan_preference,
            matched_schemes=matched_schemes,
        )

    def retrieve(self, raw_query: str, decision: RouterDecision) -> RetrievalResult:
        """Gate 3 entrypoint returning grounded Tier A / Tier B evidence or abstention."""
        entities = decision.entities

        # Handle missing-scheme ambiguity cleanly without guessing
        if entities.is_scheme_ambiguous and decision.route == QueryRoute.FACTUAL_SCHEME:
            return RetrievalResult(
                route=QueryRoute.FACTUAL_SCHEME,
                is_scheme_ambiguity=True,
                canonical_citation_url=self.manifest.schemes_directory_url,
                canonical_citation_label=self._label_for_url(
                    self.manifest.schemes_directory_url,
                    "HDFC Mutual Fund Directory",
                ),
                canonical_as_of_date=self._date_for_url(self.manifest.schemes_directory_url),
            )

        # Handle temporal / live-NAV queries honestly without presenting snapshot as live
        if entities.is_live_nav_query and entities.matched_scheme_ids:
            matched = [
                self.facts_store.schemes[sid]
                for sid in entities.matched_scheme_ids
                if sid in self.facts_store.schemes
            ]
            url = (
                matched[0].official_urls.factsheet_pdf
                if len(matched) == 1
                else self.manifest.consolidated_factsheet_url
            )
            return RetrievalResult(
                route=QueryRoute.FACTUAL_SCHEME,
                is_live_nav_query=True,
                matched_schemes=matched,
                canonical_citation_url=url,
                canonical_citation_label=self._label_for_url(url, "HDFC Mutual Fund Monthly Factsheet"),
                canonical_as_of_date=self._date_for_url(url),
            )

        if decision.route == QueryRoute.FACTUAL_SCHEME:
            if len(entities.matched_scheme_ids) == 1 and len(entities.target_attributes) >= 1:
                return self._retrieve_single_scheme_tier_a(raw_query, decision)
            return self._retrieve_multi_scheme_or_general_scheme(raw_query, decision)

        return self._retrieve_regulatory_or_process(raw_query, decision)
