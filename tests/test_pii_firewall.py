"""Phase 5 — Gate 1 Pre-Execution PII Firewall Compliance Tests (`tests/test_pii_firewall.py`)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.guardrails.pii_firewall import (
    detect_pii_category,
    inspect_query_for_pii,
    is_valid_verhoeff,
)
from app.rag.llm_client import MockLLMClient
from app.rag.pipeline import MutualFundFAQPipeline
from app.schemas import PIICategory, QueryRoute
from app.settings import PROJECT_ROOT, Settings


def _make_verhoeff_aadhaar(eleven_digits: str) -> str:
    from app.guardrails.pii_firewall import _VERHOEFF_D, _VERHOEFF_P

    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for idx, ch in enumerate(reversed(eleven_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return f"{eleven_digits}{inv[c]}"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("My PAN is ABCDE1234F, what is the TER?", PIICategory.PAN),
        ("pan abcde1234f for HDFC Mid Cap", PIICategory.PAN),
        ("Check ABCDE-1234-F status", PIICategory.PAN),
        ("A B C D E 1 2 3 4 F", PIICategory.PAN),
        ("Contact investor.help@example.co.in for statement", PIICategory.EMAIL),
        ("Call +91 9876543210 about my SIP", PIICategory.PHONE),
        ("My mobile no is 98765-43210", PIICategory.PHONE),
        ("My OTP is 482910", PIICategory.OTP),
        ("7741 is my verification code", PIICategory.OTP),
        ("Folio number 1029384756", PIICategory.ACCOUNT_FOLIO),
        ("Bank account 001122334455 details", PIICategory.ACCOUNT_FOLIO),
        ("Demat a/c IN30012345678901", PIICategory.ACCOUNT_FOLIO),
    ],
)
def test_pii_firewall_blocks_all_mandatory_patterns(query: str, expected: PIICategory) -> None:
    assert detect_pii_category(query) == expected


def test_pii_firewall_verhoeff_aadhaar_and_false_positive_guards() -> None:
    valid_aadhaar = _make_verhoeff_aadhaar("34567890123")
    bad_check = str((int(valid_aadhaar[-1]) + 1) % 10)
    invalid_aadhaar = valid_aadhaar[:-1] + bad_check

    assert is_valid_verhoeff(valid_aadhaar) is True
    assert is_valid_verhoeff(invalid_aadhaar) is False

    # Valid Aadhaar detected with or without spaces/hyphens
    assert detect_pii_category(f"ID {valid_aadhaar}") == PIICategory.AADHAAR
    assert detect_pii_category(f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}") == PIICategory.AADHAAR
    assert detect_pii_category(f"{valid_aadhaar[:4]}-{valid_aadhaar[4:8]}-{valid_aadhaar[8:]}") == PIICategory.AADHAAR

    # Contextual Aadhaar trigger catches typos even when Verhoeff checksum fails
    assert detect_pii_category(f"My Aadhaar number is {invalid_aadhaar}") == PIICategory.AADHAAR
    # Standalone 12-digit reference failing Verhoeff must NOT false-trigger
    assert detect_pii_category(f"Circular ref {invalid_aadhaar}") is None

    # Legitimate mutual fund queries must never false-trigger
    for clean_query in (
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        "What is the minimum SIP of Rs. 100 in HDFC Small Cap Fund?",
        "How do I download my mutual fund account statement?",
        "What is the exit load in 2026?",
    ):
        assert detect_pii_category(clean_query) is None


def test_pii_firewall_zero_log_and_zero_retriever_llm_calls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    current_dir = PROJECT_ROOT / "data" / "snapshot" / "current"
    if not current_dir.is_dir():
        pytest.skip("data/snapshot/current/ not yet generated")

    llm_spy = MockLLMClient()
    pipe = MutualFundFAQPipeline.from_snapshot(
        snapshot_dir=current_dir,
        settings=Settings(_env_file=None, snapshot_dir=current_dir, llm_provider="mock"),
        llm_client=llm_spy,
    )
    try:
        # Spy on retriever.retrieve to verify Gate 1 short-circuits before Gate 3
        retrieve_spy = MagicMock(wraps=pipe.retriever.retrieve)
        pipe.retriever.retrieve = retrieve_spy  # type: ignore[method-assign]

        valid_aadhaar = _make_verhoeff_aadhaar("45678901234")
        pii_inputs = [
            "My PAN is QWERT5678Y please check TER",
            f"Aadhaar {valid_aadhaar} exit load",
            "Email test.user@domain.in",
            "Call me on +91 9123456789",
            "My OTP is 654321",
            "My folio number is 9988776655",
        ]

        with caplog.at_level(logging.DEBUG):
            for raw in pii_inputs:
                resp = pipe.process_query(raw)
                assert resp.route == QueryRoute.PII_BLOCKED
                assert 1 <= len(resp.answer_sentences) <= 3
                assert "Last updated from sources:" in resp.formatted_response

        assert retrieve_spy.call_count == 0
        assert len(llm_spy.calls) == 0

        # Ensure zero raw PII values appear in logs; only structured event metadata
        log_text = caplog.text
        for secret in ("QWERT5678Y", valid_aadhaar, "test.user@domain.in", "9123456789", "654321", "9988776655"):
            assert secret not in log_text

        pii_events = [json.loads(rec.getMessage()) for rec in caplog.records if "pii_blocked" in rec.getMessage()]
        assert len(pii_events) == len(pii_inputs)
        assert all(set(ev.keys()) == {"event", "category", "timestamp"} for ev in pii_events)

        # Direct inspect check
        res = inspect_query_for_pii("Clean query", emit_log=False)
        assert res.blocked is False
        assert res.category is None
    finally:
        pipe.close()
