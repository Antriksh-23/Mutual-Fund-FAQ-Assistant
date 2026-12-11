"""Gate 4a — Provider-Agnostic Constrained LLM Client (`app/rag/llm_client.py`).

Defines the `LLMClient` interface and concrete adapters for Google Gemini,
OpenAI, local Ollama, and deterministic offline `MockLLMClient`.
All adapters enforce `temperature=0.0`, `top_p=1.0`, and `max_tokens=180` by default.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.settings import Settings, get_settings


class LLMClientError(RuntimeError):
    """Raised when an LLM provider call fails or is misconfigured."""


class LLMClient(ABC):
    """Abstract base interface for Gate 4 constrained synthesis clients."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 180,
    ) -> str:
        """Return plain-text model completion under strict decoding constraints."""


class GeminiLLMClient(LLMClient):
    """Google Gemini adapter via `google-genai` SDK."""

    def __init__(self, *, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 180,
    ) -> str:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "top_p": top_p,
            "max_output_tokens": max_tokens,
        }
        # Disable thinking budget on 2.5 models if supported so max_tokens is preserved for answer text
        if "2.5" in self._model and hasattr(types, "ThinkingConfig"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        try:
            resp = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            text = getattr(resp, "text", None)
            if not text or not str(text).strip():
                raise LLMClientError("Gemini returned an empty completion.")
            return str(text).strip()
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"Gemini generation failed: {type(exc).__name__}: {exc}") from exc


class OpenAILLMClient(LLMClient):
    """OpenAI adapter via official `openai` SDK."""

    def __init__(self, *, api_key: str, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 180,
    ) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content if resp.choices else None
            if not content or not content.strip():
                raise LLMClientError("OpenAI returned an empty completion.")
            return content.strip()
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"OpenAI generation failed: {type(exc).__name__}: {exc}") from exc


class GroqLLMClient(LLMClient):
    """Groq adapter via OpenAI-compatible SDK (`https://api.groq.com/openai/v1`).

    Tuned for `openai/gpt-oss-120b` under tight RPM/TPM/TPD quotas:
    - Uses `reasoning_effort="low"` and `include_reasoning=False` to minimize token burn.
    - Uses `max_completion_tokens` with compact headroom so reasoning + 1–3 sentences fit cleanly.
    - Keeps `max_retries=1` so rate limits fall back cleanly to deterministic synthesis.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        base_url: str = "https://api.groq.com/openai/v1",
        reasoning_effort: str = "low",
        max_completion_tokens: int = 320,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=1)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._max_completion_tokens = max_completion_tokens
        self.total_requests: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.last_usage: dict[str, int] | None = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 180,
    ) -> str:
        is_gpt_oss = "gpt-oss" in self._model.lower()
        completion_budget = (
            max(max_tokens, self._max_completion_tokens) if is_gpt_oss else max_tokens
        )
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_completion_tokens": completion_budget,
        }
        if is_gpt_oss:
            kwargs["reasoning_effort"] = self._reasoning_effort
            kwargs["extra_body"] = {"include_reasoning": False}

        try:
            resp = self._client.chat.completions.create(**kwargs)
            self.total_requests += 1
            usage = getattr(resp, "usage", None)
            if usage is not None:
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                self.total_prompt_tokens += p_tok
                self.total_completion_tokens += c_tok
                self.last_usage = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                }
            content = resp.choices[0].message.content if resp.choices else None
            if not content or not content.strip():
                raise LLMClientError("Groq returned an empty completion.")
            return content.strip()
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"Groq generation failed: {type(exc).__name__}: {exc}") from exc


class OllamaLLMClient(LLMClient):
    """Local Ollama adapter via `ollama` SDK (air-gapped privacy mode)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
    ) -> None:
        import ollama

        self._client = ollama.Client(host=base_url)
        self._model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 180,
    ) -> str:
        try:
            resp = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": max_tokens,
                },
            )
            msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if not content or not str(content).strip():
                raise LLMClientError("Ollama returned an empty completion.")
            return str(content).strip()
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(f"Ollama generation failed: {type(exc).__name__}: {exc}") from exc


@dataclass(slots=True)
class MockLLMCall:
    """Recorded invocation metadata for unit/spy tests (no PII ever passed)."""

    system_prompt: str
    user_prompt: str
    temperature: float
    top_p: float
    max_tokens: int


class MockLLMClient(LLMClient):
    """Deterministic offline LLM client for unit tests and local CI without API keys."""

    def __init__(
        self,
        *,
        canned_response: str | None = None,
        responder: Callable[[str, str], str] | None = None,
    ) -> None:
        self.canned_response = canned_response
        self.responder = responder
        self.calls: list[MockLLMCall] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 180,
    ) -> str:
        self.calls.append(
            MockLLMCall(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
        )
        if self.responder is not None:
            return self.responder(system_prompt, user_prompt).strip()
        if self.canned_response is not None:
            return self.canned_response.strip()

        # Default deterministic grounded synthesizer reading structured facts/chunks from prompt
        lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip()]
        fact_lines = [ln.removeprefix("- FACT:").strip() for ln in lines if ln.startswith("- FACT:")]
        if fact_lines:
            return " ".join(fact_lines[:3])

        elss_note = next(
            (ln.removeprefix("ELSS_TRAP_NOTE:").strip() for ln in lines if ln.startswith("ELSS_TRAP_NOTE:")),
            None,
        )
        chunk_snippets = [
            re.sub(r"^\[[^\]]+\]\s*", "", ln.removeprefix("- CHUNK:").strip())
            for ln in lines
            if ln.startswith("- CHUNK:")
        ]
        if elss_note:
            rule_part = (
                "Under SEBI rules, Equity Linked Savings Schemes (ELSS) have a statutory 3-year lock-in period from unit allotment."
            )
            scheme_part = elss_note.split(".")[0].strip() + "."
            return f"{rule_part} {scheme_part}"
        if chunk_snippets:
            from app.guardrails.validator import split_sentences_finance_aware

            question_line = next(
                (ln.removeprefix("QUESTION:").strip().lower() for ln in lines if ln.startswith("QUESTION:")),
                "",
            )
            q_terms = {
                tok
                for tok in re.findall(r"[a-z0-9]+", question_line)
                if len(tok) >= 3 and tok not in {"what", "does", "mean", "how", "can", "the", "for", "and"}
            }
            all_sents: list[str] = []
            for snip in chunk_snippets:
                for sent in split_sentences_finance_aware(snip):
                    if len(sent) >= 20 and sent not in all_sents:
                        all_sents.append(sent)
            if all_sents:
                if q_terms:
                    scored = sorted(
                        enumerate(all_sents),
                        key=lambda pair: (
                            sum(1 for t in q_terms if t in pair[1].lower()),
                            -pair[0],
                        ),
                        reverse=True,
                    )
                    top_indices = sorted(idx for idx, _ in scored[:2])
                    return " ".join(all_sents[idx] for idx in top_indices)
                return " ".join(all_sents[:2])
            return chunk_snippets[0]
        return "Verified details are available in the official mutual fund source document."


def build_llm_client(settings: Settings | None = None) -> LLMClient:
    """Construct the configured `LLMClient` adapter from `Settings`."""
    resolved = settings or get_settings()
    provider = resolved.llm_provider

    if provider == "mock":
        return MockLLMClient()

    if provider == "groq":
        if resolved.groq_api_key is None:
            raise LLMClientError(
                "LLM_PROVIDER=groq requires GROQ_API_KEY to be set in .env or environment."
            )
        return GroqLLMClient(
            api_key=resolved.groq_api_key.get_secret_value(),
            model=resolved.groq_model,
            base_url=resolved.groq_base_url,
            reasoning_effort=resolved.groq_reasoning_effort,
            max_completion_tokens=resolved.groq_max_completion_tokens,
        )

    if provider == "gemini":
        if resolved.gemini_api_key is None:
            raise LLMClientError(
                "LLM_PROVIDER=gemini requires GEMINI_API_KEY to be set in .env or environment."
            )
        return GeminiLLMClient(
            api_key=resolved.gemini_api_key.get_secret_value(),
            model=resolved.gemini_model,
        )

    if provider == "openai":
        if resolved.openai_api_key is None:
            raise LLMClientError(
                "LLM_PROVIDER=openai requires OPENAI_API_KEY to be set in .env or environment."
            )
        return OpenAILLMClient(
            api_key=resolved.openai_api_key.get_secret_value(),
            model=resolved.openai_model,
        )

    if provider == "ollama":
        return OllamaLLMClient(
            base_url=resolved.ollama_base_url,
            model=resolved.ollama_model,
        )

    raise LLMClientError(f"Unsupported llm_provider: {provider!r}")
