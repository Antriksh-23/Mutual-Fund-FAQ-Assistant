"""Phase 5 — API, UI Smoke & Groq Token-Efficiency Tests (`tests/test_api_ui.py`)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.rag.generator import build_grounding_user_prompt
from app.rag.llm_client import GroqLLMClient, LLMClientError, MockLLMClient, build_llm_client
from app.rag.pipeline import MutualFundFAQPipeline
from app.schemas import DISCLAIMER_TEXT, QueryRoute, is_allowlisted_domain
from app.settings import PROJECT_ROOT, Settings


def test_ui_smoke_and_rest_contracts() -> None:
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    settings = Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="mock")
    app = create_app(settings=settings, llm_client=MockLLMClient())

    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert DISCLAIMER_TEXT in html_resp.text
        assert html_resp.text.count('class="example-chip"') == 3

        cfg = client.get("/api/config").json()
        assert cfg["disclaimer"] == DISCLAIMER_TEXT
        assert len(cfg["example_questions"]) == 3
        assert len(cfg["supported_schemes"]) == 5

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["schemes_loaded"] == 5

        for q in cfg["example_questions"]:
            res = client.post("/api/chat", json={"query": q})
            assert res.status_code == 200
            data = res.json()
            assert 1 <= len(data["answer_sentences"]) <= 3
            assert is_allowlisted_domain(data["citation_url"], require_scheme=True)
            assert f"Last updated from sources: {data['last_updated']}" in data["formatted_response"]


def test_groq_client_configuration_low_reasoning_and_token_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GroqLLMClient configures openai/gpt-oss-120b with minimal reasoning/token settings."""
    captured_init: dict[str, object] = {}
    captured_create: dict[str, object] = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured_init.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: object) -> object:
            captured_create.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ELSS funds carry a 3-year lock-in period."))],
                usage=SimpleNamespace(prompt_tokens=210, completion_tokens=45),
            )

    import openai

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="gsk_test_dummy_key",
        groq_model="openai/gpt-oss-120b",
        groq_reasoning_effort="low",
        groq_max_completion_tokens=320,
    )
    client = build_llm_client(settings)
    assert isinstance(client, GroqLLMClient)
    assert captured_init["base_url"] == "https://api.groq.com/openai/v1"
    assert captured_init["max_retries"] == 1

    out = client.generate("System prompt", "User prompt", temperature=0.0, top_p=1.0, max_tokens=180)
    assert out == "ELSS funds carry a 3-year lock-in period."
    assert captured_create["model"] == "openai/gpt-oss-120b"
    assert captured_create["reasoning_effort"] == "low"
    assert captured_create["extra_body"] == {"include_reasoning": False}
    assert captured_create["max_completion_tokens"] == 320
    assert "max_tokens" not in captured_create
    assert client.total_requests == 1
    assert client.total_prompt_tokens == 210
    assert client.total_completion_tokens == 45

    with pytest.raises(LLMClientError):
        build_llm_client(Settings(_env_file=None, llm_provider="groq", groq_api_key=None))


def test_token_budget_skips_llm_for_tier_a_and_caps_tier_b_prompts() -> None:
    """Verify Tier A consumes 0 LLM calls and Tier B prompts remain compact under Groq 8K TPM."""
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    llm_spy = MockLLMClient()
    settings = Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="mock")
    pipe = MutualFundFAQPipeline.from_snapshot(
        snapshot_dir=current_dir,
        settings=settings,
        llm_client=llm_spy,
    )
    try:
        # Tier A single-scheme & 2-scheme comparisons must spend 0 LLM calls/tokens
        for tier_a_q in (
            "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
            "What is the exit load and minimum SIP for HDFC Small Cap Fund?",
            "Compare minimum SIP of HDFC Large Cap and Small Cap",
        ):
            tr = pipe.run_with_trace(tier_a_q)
            assert tr.used_llm is False
        assert len(llm_spy.calls) == 0

        # Tier B regulatory/service calls stay compact (<= 2 chunks, <= 950 chars excerpts)
        tr_cas = pipe.run_with_trace("How can I download my mutual fund capital gains statement?")
        assert tr_cas.used_llm is True
        assert len(llm_spy.calls) == 1
        assert len(llm_spy.calls[0].user_prompt) < 1600
        assert tr_cas.response.route == QueryRoute.FACTUAL_REGULATORY_PROCESS

        # Direct prompt inspection when Tier A facts exist: omits redundant Tier B raw excerpts
        tr_exit = pipe.run_with_trace("What is the exit load of HDFC Multi Cap Fund?")
        assert tr_exit.retrieval_result is not None
        prompt_with_tier_a = build_grounding_user_prompt(
            "What is the exit load of HDFC Multi Cap Fund?",
            tr_exit.retrieval_result,
            settings=settings,
        )
        assert "TIER_A_VERIFIED_FACTS:" in prompt_with_tier_a
        assert "TIER_B_OFFICIAL_EXCERPTS:" not in prompt_with_tier_a
    finally:
        pipe.close()
