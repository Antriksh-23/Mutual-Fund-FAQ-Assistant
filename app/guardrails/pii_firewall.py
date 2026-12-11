"""Gate 1 — Pre-execution Zero-Retention PII Firewall (`app/guardrails/pii_firewall.py`).

Inspects the raw user query strictly in RAM *before* any logging, caching,
embedding, retrieval, or LLM call. Supports all 6 mandatory PII entities:
PAN, Aadhaar (Verhoeff-validated + contextual), Email, Phone, OTP, and Account/Folio.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from app.schemas import PIICategory

logger = logging.getLogger(__name__)

# Standard Verhoeff checksum tables for 12-digit Aadhaar validation
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

# 1. PAN patterns
_PAN_CONTIGUOUS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")
_PAN_HYPHEN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]{5}[-\s_.][0-9]{4}[-\s_.][A-Za-z](?![A-Za-z0-9])"
)
_PAN_CHAR_SPACED_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z][\s\-.]){5}(?:[0-9][\s\-.]){4}[A-Za-z](?![A-Za-z0-9])"
)
_PAN_CONTEXT_RE = re.compile(r"\b(?:pan|permanent\s+account)\b", re.IGNORECASE)

# 2. Aadhaar patterns
_AADHAAR_CANDIDATE_RE = re.compile(
    r"(?<!\d)([2-9][0-9]{3}(?:[\s-]?[0-9]{4}){2})(?!\d)"
)
_AADHAAR_CONTEXT_RE = re.compile(r"\b(?:aadhaar|aadhar|uidai)\b", re.IGNORECASE)
_AADHAAR_CONTEXT_DIGITS_RE = re.compile(
    r"(?<!\d)(?:[0-9][\s-]?){11}[0-9](?!\d)"
)

# 3. Email pattern
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
)

# 4. Indian mobile / phone patterns
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+?91[\s-]?)?[6-9][0-9]{4}[\s-]?[0-9]{5}(?![A-Za-z0-9])"
)
_PHONE_CONTEXT_RE = re.compile(
    r"\b(?:phone|mobile|contact\s*(?:no|num|number)|whatsapp|call\s+me)\b",
    re.IGNORECASE,
)
_PHONE_CONTEXT_DIGITS_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[0-9](?:[\s-]?[0-9]){6,11}(?!\d)")
_CURRENCY_PREFIX_RE = re.compile(r"(?:rs\.?|inr|₹)\s*$", re.IGNORECASE)

# 5. OTP / PIN patterns
_OTP_KW = r"(?:otp|one[\s-]?time[\s-]?password|verification[\s-]?code|auth[\s-]?code|\bpin\b)"
_OTP_FORWARD_RE = re.compile(
    rf"\b{_OTP_KW}\b(?:\s+(?:is|no|number|code|:|#|=|-|for|the|my)){{0,4}}\s*[:#=\-]?\s*([0-9]{{4,8}})\b",
    re.IGNORECASE,
)
_OTP_REVERSE_RE = re.compile(
    rf"\b([0-9]{{4,8}})\b(?:\s+(?:is|as|for|my|the)){{0,3}}\s+\b{_OTP_KW}\b",
    re.IGNORECASE,
)

# 6. Account / Folio / Demat patterns
_ACCOUNT_KW = r"(?:account|a/c|acct|folio|demat|bank\s+acc(?:ount)?|dp\s*id|bo\s*id|client\s*id|crn)"
_ACCOUNT_TOKEN = r"([A-Za-z0-9](?:[A-Za-z0-9/-]{6,18})[A-Za-z0-9])"
_ACCOUNT_FORWARD_RE = re.compile(
    rf"(?<!\w){_ACCOUNT_KW}(?:\s+(?:no\.?|number|num|id|is|:|#|=|-|of|my)){{0,4}}\s*[:#=\-]?\s*{_ACCOUNT_TOKEN}(?!\w)",
    re.IGNORECASE,
)
_ACCOUNT_REVERSE_RE = re.compile(
    rf"(?<!\w){_ACCOUNT_TOKEN}(?:\s+(?:is|as|for|my)){{0,3}}\s+{_ACCOUNT_KW}(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PIIBlockedResult:
    """Zero-retention Gate 1 detection outcome (contains no raw query or PII text)."""

    category: PIICategory | None = None
    blocked: bool = False
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.category is not None and not self.blocked:
            object.__setattr__(self, "blocked", True)
        if not self.timestamp:
            object.__setattr__(self, "timestamp", datetime.now(UTC).isoformat())


def is_valid_verhoeff(digits: str) -> bool:
    """Validate a digit string using the Verhoeff checksum (used for 12-digit Aadhaar)."""
    cleaned = re.sub(r"[\s-]+", "", digits)
    if not cleaned.isdigit() or len(cleaned) != 12:
        return False
    c = 0
    for idx, ch in enumerate(reversed(cleaned)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def _contains_pan(text: str) -> bool:
    if _PAN_CONTIGUOUS_RE.search(text):
        return True
    if _PAN_CHAR_SPACED_RE.search(text):
        return True
    has_pan_ctx = bool(_PAN_CONTEXT_RE.search(text))
    for match in _PAN_HYPHEN_RE.finditer(text):
        raw = match.group(0)
        # Explicit hyphen/dot/underscore separator or explicit PAN context or all-caps letters
        if "-" in raw or "." in raw or "_" in raw or has_pan_ctx:
            return True
        letters_only = "".join(ch for ch in raw if ch.isalpha())
        if letters_only.isupper():
            return True
    return False


def _contains_aadhaar(text: str) -> bool:
    for match in _AADHAAR_CANDIDATE_RE.finditer(text):
        if is_valid_verhoeff(match.group(1)):
            return True

    # Contextual trigger: `aadhaar` / `uidai` near a 12-digit token
    for ctx in _AADHAAR_CONTEXT_RE.finditer(text):
        start = max(0, ctx.start() - 45)
        end = min(len(text), ctx.end() + 45)
        window = text[start:end]
        for cand in _AADHAAR_CONTEXT_DIGITS_RE.finditer(window):
            digits = re.sub(r"[\s-]+", "", cand.group(0))
            if len(digits) == 12:
                return True
    return False


def _contains_otp(text: str) -> bool:
    return bool(_OTP_FORWARD_RE.search(text) or _OTP_REVERSE_RE.search(text))


def _is_valid_account_token(token: str) -> bool:
    compact = re.sub(r"[/-]+", "", token)
    if not (8 <= len(compact) <= 18):
        return False
    digit_count = sum(ch.isdigit() for ch in compact)
    # Require >= 6 digits so normal English words near "account" never false-trigger
    return digit_count >= 6


def _contains_account_or_folio(text: str) -> bool:
    for match in _ACCOUNT_FORWARD_RE.finditer(text):
        if _is_valid_account_token(match.group(1)):
            return True
    for match in _ACCOUNT_REVERSE_RE.finditer(text):
        if _is_valid_account_token(match.group(1)):
            return True
    return False


def _contains_phone(text: str) -> bool:
    for match in _PHONE_RE.finditer(text):
        prefix = text[max(0, match.start() - 10) : match.start()]
        if _CURRENCY_PREFIX_RE.search(prefix):
            continue
        return True

    for ctx in _PHONE_CONTEXT_RE.finditer(text):
        start = max(0, ctx.start() - 35)
        end = min(len(text), ctx.end() + 40)
        window = text[start:end]
        if _PHONE_CONTEXT_DIGITS_RE.search(window):
            return True
    return False


def detect_pii_category(query: str) -> PIICategory | None:
    """Inspect *query* in memory and return the matched `PIICategory`, or `None` if clean."""
    if not query or not isinstance(query, str):
        return None

    # Check structured / checksummed identifiers before general numeric tokens
    if _contains_pan(query):
        return PIICategory.PAN
    if _contains_aadhaar(query):
        return PIICategory.AADHAAR
    if _EMAIL_RE.search(query):
        return PIICategory.EMAIL
    if _contains_otp(query):
        return PIICategory.OTP
    if _contains_account_or_folio(query):
        return PIICategory.ACCOUNT_FOLIO
    if _contains_phone(query):
        return PIICategory.PHONE
    return None


def inspect_query_for_pii(query: str, *, emit_log: bool = True) -> PIIBlockedResult:
    """Gate 1 entrypoint: inspect raw query in RAM, log category-only event if blocked."""
    category = detect_pii_category(query)
    if category is None:
        return PIIBlockedResult(category=None, blocked=False)

    timestamp = datetime.now(UTC).isoformat()
    if emit_log:
        logger.warning(
            json.dumps(
                {
                    "event": "pii_blocked",
                    "category": category.value,
                    "timestamp": timestamp,
                },
                sort_keys=True,
            )
        )
    return PIIBlockedResult(category=category, blocked=True, timestamp=timestamp)
