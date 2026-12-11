"""End-to-End 5-Gate Compliance & Grounded RAG Pipeline (`app/rag/pipeline.py`).

Executes Gates 1–5 strictly in order:
  Gate 1: Pre-Execution PII Firewall (zero-retention, pre-log, pre-LLM)
  Gate 2: Deterministic Intent & Policy Router (`PII > ADVISORY > PERFORMANCE > OUT_OF_SCOPE > FACTUAL`)
  Gate 3: Entity Resolution & Two-Tier Hybrid Grounded Retriever (+ calibrated abstention)
  Gate 4: Provider-Agnostic Constrained Synthesis (`temperature=0.0`, `max_tokens=180`)
  Gate 5: Post-Generation Compliance Validator & Formatter (`<=3 sentences`, `1 URL`, footer)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.guardrails.pii_firewall import PIIBlockedResult, inspect_query_for_pii
from app.guardrails.router import RouterDecision, route_query
from app.guardrails.validator import validate_and_format_response
from app.rag.generator import format_tier_a_deterministic_answer, generate_grounded_draft
from app.rag.llm_client import LLMClient, build_llm_client
from app.rag.retriever import HybridRetriever, RetrievalResult
from app.schemas import ChatResponse, CorpusManifest, QueryRoute, SourcesConfig, TemplateEntry
from app.settings import AppConfigs, Settings, get_settings, load_all_configs


def _resolve_template_url(
    tpl: TemplateEntry,
    sources: SourcesConfig,
    manifest: CorpusManifest,
    default_url: str,
) -> str:
    if tpl.citation_url:
        return tpl.citation_url
    if tpl.citation_url_key:
        if isinstance(manifest.educational_urls, dict) and tpl.citation_url_key in manifest.educational_urls:
            return manifest.educational_urls[tpl.citation_url_key]
        if tpl.citation_url_key in sources.educational_urls:
            return sources.educational_urls[tpl.citation_url_key]
    return default_url


@dataclass(slots=True)
class PipelineExecutionTrace:
    """Detailed internal trace returned by `run_with_trace()` for offline tests/evals."""

    response: ChatResponse
    pii_result: PIIBlockedResult
    router_decision: RouterDecision | None = None
    retrieval_result: RetrievalResult | None = None
    used_llm: bool = False


class MutualFundFAQPipeline:
    """Stateless orchestrator wiring Gates 1–5 over a read-only verified snapshot."""

    def __init__(
        self,
        *,
        configs: AppConfigs,
        retriever: HybridRetriever,
        llm_client: LLMClient | None = None,
        settings: Settings | None = None,
        prefer_deterministic_tier_a: bool | None = None,
        enable_router_llm_fallback: bool = False,
    ) -> None:
        self.configs = configs
        self.retriever = retriever
        self.llm_client = llm_client
        self.settings = settings or get_settings()
        self.prefer_deterministic_tier_a = (
            self.settings.prefer_deterministic_tier_a
            if prefer_deterministic_tier_a is None
            else prefer_deterministic_tier_a
        )
        self.enable_router_llm_fallback = enable_router_llm_fallback

    @classmethod
    def from_snapshot(
        cls,
        *,
        snapshot_dir: Path | None = None,
        config_dir: Path | None = None,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        prefer_deterministic_tier_a: bool | None = None,
        enable_router_llm_fallback: bool = False,
    ) -> MutualFundFAQPipeline:
        """Build a pipeline instance from `config/*.yaml` and `data/snapshot/current/`."""
        resolved_settings = settings or get_settings()
        configs = load_all_configs(config_dir or resolved_settings.resolved_config_dir)
        retriever = HybridRetriever.from_snapshot(
            snapshot_dir or resolved_settings.resolved_snapshot_dir,
            settings=resolved_settings,
            embed_fn=embed_fn,
        )
        active_llm = llm_client
        if active_llm is None:
            try:
                active_llm = build_llm_client(resolved_settings)
            except Exception:
                # Allow graceful Tier A deterministic operation if provider key isn't set
                active_llm = None

        return cls(
            configs=configs,
            retriever=retriever,
            llm_client=active_llm,
            settings=resolved_settings,
            prefer_deterministic_tier_a=prefer_deterministic_tier_a,
            enable_router_llm_fallback=enable_router_llm_fallback,
        )

    def close(self) -> None:
        """Release underlying snapshot resources."""
        self.retriever.close()

    def _format_template_response(
        self,
        tpl: TemplateEntry,
        *,
        route: QueryRoute,
        default_url: str,
        override_url: str | None = None,
    ) -> ChatResponse:
        manifest = self.retriever.manifest
        url = override_url or _resolve_template_url(
            tpl,
            self.configs.sources,
            manifest,
            default_url,
        )
        return validate_and_format_response(
            draft_text=tpl.body,
            route=route,
            citation_url=url,
            citation_label=tpl.citation_label,
            manifest=manifest,
            templates=self.configs.templates,
            is_deterministic_template=True,
        )

    def run_with_trace(self, query: str) -> PipelineExecutionTrace:
        """Execute Gates 1–5 and return both the final `ChatResponse` and gate traces."""
        templates = self.configs.templates
        manifest = self.retriever.manifest

        # ------------------------------------------------------------------
        # Gate 1: Pre-execution PII Firewall (strictly in RAM before anything else)
        # ------------------------------------------------------------------
        pii_result = inspect_query_for_pii(query)
        if pii_result.blocked:
            resp = self._format_template_response(
                templates.pii_blocked,
                route=QueryRoute.PII_BLOCKED,
                default_url=manifest.schemes_directory_url,
            )
            return PipelineExecutionTrace(response=resp, pii_result=pii_result)

        # ------------------------------------------------------------------
        # Gate 2: Deterministic Intent & Policy Router
        # ------------------------------------------------------------------
        decision = route_query(
            query,
            self.configs.schemes.schemes,
            llm_client=self.llm_client,
            enable_llm_fallback=self.enable_router_llm_fallback,
        )

        if decision.route == QueryRoute.ADVISORY:
            resp = self._format_template_response(
                templates.advisory_refusal,
                route=QueryRoute.ADVISORY,
                default_url=manifest.schemes_directory_url,
            )
            return PipelineExecutionTrace(
                response=resp,
                pii_result=pii_result,
                router_decision=decision,
            )

        if decision.route == QueryRoute.PERFORMANCE:
            perf_url = manifest.consolidated_factsheet_url
            if len(decision.entities.matched_scheme_ids) == 1:
                sid = decision.entities.matched_scheme_ids[0]
                if sid in self.retriever.facts_store.schemes:
                    perf_url = self.retriever.facts_store.schemes[sid].official_urls.factsheet_pdf
            resp = self._format_template_response(
                templates.performance_factsheet_only,
                route=QueryRoute.PERFORMANCE,
                default_url=manifest.consolidated_factsheet_url,
                override_url=perf_url,
            )
            return PipelineExecutionTrace(
                response=resp,
                pii_result=pii_result,
                router_decision=decision,
            )

        if decision.route == QueryRoute.OUT_OF_SCOPE:
            resp = self._format_template_response(
                templates.out_of_scope,
                route=QueryRoute.OUT_OF_SCOPE,
                default_url=manifest.schemes_directory_url,
            )
            return PipelineExecutionTrace(
                response=resp,
                pii_result=pii_result,
                router_decision=decision,
            )

        # ------------------------------------------------------------------
        # Gate 3: Entity Resolution & Hybrid Grounded Retrieval
        # ------------------------------------------------------------------
        retrieval = self.retriever.retrieve(query, decision)

        if retrieval.is_scheme_ambiguity:
            resp = self._format_template_response(
                templates.scheme_ambiguity,
                route=QueryRoute.FACTUAL_SCHEME,
                default_url=manifest.schemes_directory_url,
            )
            return PipelineExecutionTrace(
                response=resp,
                pii_result=pii_result,
                router_decision=decision,
                retrieval_result=retrieval,
            )

        if retrieval.abstained:
            resp = self._format_template_response(
                templates.low_confidence_abstain,
                route=decision.route,
                default_url=manifest.schemes_directory_url,
            )
            return PipelineExecutionTrace(
                response=resp,
                pii_result=pii_result,
                router_decision=decision,
                retrieval_result=retrieval,
            )

        # ------------------------------------------------------------------
        # Gate 4: Constrained Grounded Synthesis
        # ------------------------------------------------------------------
        gen = generate_grounded_draft(
            query,
            retrieval,
            llm_client=self.llm_client,
            settings=self.settings,
            prefer_deterministic_tier_a=self.prefer_deterministic_tier_a,
        )
        fallback_prose = (
            format_tier_a_deterministic_answer(retrieval) if retrieval.tier_a_facts else None
        )

        # ------------------------------------------------------------------
        # Gate 5: Post-Generation Compliance Validator & Formatter
        # ------------------------------------------------------------------
        final_response = validate_and_format_response(
            draft_text=gen.draft_text,
            route=gen.route,
            citation_url=gen.citation_url,
            citation_label=gen.citation_label,
            manifest=manifest,
            templates=templates,
            is_deterministic_template=False,
            fallback_prose=fallback_prose,
        )
        return PipelineExecutionTrace(
            response=final_response,
            pii_result=pii_result,
            router_decision=decision,
            retrieval_result=retrieval,
            used_llm=gen.used_llm,
        )

    def process_query(self, query: str) -> ChatResponse:
        """Run Gates 1–5 and return the validated `ChatResponse`."""
        return self.run_with_trace(query).response
