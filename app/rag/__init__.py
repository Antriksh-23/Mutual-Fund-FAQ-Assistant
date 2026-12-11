"""Grounded retrieval and constrained synthesis package (`app.rag`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.rag.entities import EntityResolution, resolve_entities
    from app.rag.generator import (
        GROUNDED_SYSTEM_PROMPT,
        GenerationOutput,
        build_grounding_user_prompt,
        format_tier_a_deterministic_answer,
        generate_grounded_draft,
    )
    from app.rag.llm_client import (
        GeminiLLMClient,
        GroqLLMClient,
        LLMClient,
        LLMClientError,
        MockLLMClient,
        OllamaLLMClient,
        OpenAILLMClient,
        build_llm_client,
    )
    from app.rag.pipeline import MutualFundFAQPipeline, PipelineExecutionTrace
    from app.rag.retriever import HybridRetriever, RetrievalResult, RetrievedChunk

__all__ = [
    "EntityResolution",
    "GROUNDED_SYSTEM_PROMPT",
    "GeminiLLMClient",
    "GenerationOutput",
    "GroqLLMClient",
    "HybridRetriever",
    "LLMClient",
    "LLMClientError",
    "MockLLMClient",
    "MutualFundFAQPipeline",
    "OllamaLLMClient",
    "OpenAILLMClient",
    "PipelineExecutionTrace",
    "RetrievalResult",
    "RetrievedChunk",
    "build_grounding_user_prompt",
    "build_llm_client",
    "format_tier_a_deterministic_answer",
    "generate_grounded_draft",
    "resolve_entities",
]


def __getattr__(name: str) -> Any:
    if name in {"EntityResolution", "resolve_entities"}:
        from app.rag import entities

        return getattr(entities, name)
    if name in {
        "GROUNDED_SYSTEM_PROMPT",
        "GenerationOutput",
        "build_grounding_user_prompt",
        "format_tier_a_deterministic_answer",
        "generate_grounded_draft",
    }:
        from app.rag import generator

        return getattr(generator, name)
    if name in {
        "GeminiLLMClient",
        "GroqLLMClient",
        "LLMClient",
        "LLMClientError",
        "MockLLMClient",
        "OllamaLLMClient",
        "OpenAILLMClient",
        "build_llm_client",
    }:
        from app.rag import llm_client

        return getattr(llm_client, name)
    if name in {"MutualFundFAQPipeline", "PipelineExecutionTrace"}:
        from app.rag import pipeline

        return getattr(pipeline, name)
    if name in {"HybridRetriever", "RetrievalResult", "RetrievedChunk"}:
        from app.rag import retriever

        return getattr(retriever, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
