"""Phase 5 — Golden Q&A Benchmark & Compliance Evaluation Runner (`tests/eval_golden_qa.py`).

Evaluates the 48-query Golden Q&A benchmark across:
  - All 7 factual categories across all 5 HDFC Direct-Growth schemes
  - 2-scheme factual comparisons, Direct vs Regular plan checks, live-NAV boundary
  - ELSS non-ELSS trap, statement/CAS guides, advisory, performance, mixed-intent,
    PII blocking, missing-scheme ambiguity, out-of-scope, and abstention

Run offline (MockLLMClient + zero-LLM Tier A):
    python -m tests.eval_golden_qa

Run against live configured LLM provider from `.env` (e.g. Groq openai/gpt-oss-120b):
    python -m tests.eval_golden_qa --live-llm
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.guardrails.validator import _ADVISORY_OUTPUT_RE, _PERFORMANCE_OUTPUT_RE
from app.rag.llm_client import LLMClient, MockLLMClient, build_llm_client
from app.rag.pipeline import MutualFundFAQPipeline
from app.schemas import QueryRoute, is_allowlisted_domain
from app.settings import PROJECT_ROOT, Settings, get_settings

GOLDEN_QA_PATH = Path(__file__).resolve().parent / "golden_qa.json"
_URL_IN_BODY_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_FOOTER_RE = re.compile(r"Source:\s+https?://\S+\nLast updated from sources:\s+\d{4}-\d{2}-\d{2}$")


@dataclass(slots=True)
class GoldenCaseOutcome:
    case_id: str
    category: str
    query: str
    expected_route: str
    actual_route: str
    factual_ok: bool
    compliance_ok: bool
    used_llm: bool
    failures: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GoldenEvalReport:
    total_cases: int
    factual_passed: int
    compliance_passed: int
    llm_calls: int
    tier_a_zero_llm_queries: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    outcomes: list[GoldenCaseOutcome] = field(default_factory=list)

    @property
    def factual_accuracy_pct(self) -> float:
        return (self.factual_passed / self.total_cases * 100.0) if self.total_cases else 0.0

    @property
    def compliance_rate_pct(self) -> float:
        return (self.compliance_passed / self.total_cases * 100.0) if self.total_cases else 0.0


def _check_compliance_invariants(
    case: dict[str, Any],
    resp: Any,
    verified_urls: set[str],
    consolidated_factsheet_url: str,
) -> list[str]:
    failures: list[str] = []

    if resp.route.value != case["expected_route"]:
        failures.append(f"route mismatch: expected {case['expected_route']}, got {resp.route.value}")

    if not (1 <= len(resp.answer_sentences) <= 3):
        failures.append(f"sentence count {len(resp.answer_sentences)} outside 1..3")

    if not is_allowlisted_domain(resp.citation_url, require_scheme=True):
        failures.append(f"citation_url not allowlisted: {resp.citation_url}")

    if resp.citation_url not in verified_urls:
        failures.append(f"citation_url not in manifest verified_urls: {resp.citation_url}")

    if case.get("expect_consolidated_factsheet") and resp.citation_url != consolidated_factsheet_url:
        failures.append(
            f"expected consolidated factsheet URL {consolidated_factsheet_url}, got {resp.citation_url}"
        )

    if not _FOOTER_RE.search(resp.formatted_response):
        failures.append("missing exact Source + Last updated footer")

    prose = " ".join(resp.answer_sentences)
    if _URL_IN_BODY_RE.search(prose):
        failures.append("inline URL leaked inside answer prose")

    if resp.route in {QueryRoute.FACTUAL_SCHEME, QueryRoute.FACTUAL_REGULATORY_PROCESS}:
        if _ADVISORY_OUTPUT_RE.search(prose):
            failures.append("prohibited advisory phrasing detected in factual prose")
        if _PERFORMANCE_OUTPUT_RE.search(prose):
            failures.append("prohibited performance calculation phrasing detected in factual prose")

    for forbidden in case.get("forbidden_substrings", []):
        if forbidden.lower() in resp.formatted_response.lower():
            failures.append(f"forbidden substring present: {forbidden!r}")

    return failures


def _check_factual_expectations(case: dict[str, Any], resp: Any) -> list[str]:
    failures: list[str] = []
    prose_low = " ".join(resp.answer_sentences).lower()

    for required in case.get("expected_all", []):
        if required.lower() not in prose_low:
            failures.append(f"missing required text: {required!r}")

    for group in case.get("expected_any_of", []):
        if not any(opt.lower() in prose_low for opt in group):
            failures.append(f"missing any of {group!r}")

    return failures


def run_golden_evaluation(
    *,
    snapshot_dir: Path | None = None,
    golden_path: Path = GOLDEN_QA_PATH,
    live_llm: bool = False,
    settings: Settings | None = None,
) -> GoldenEvalReport:
    resolved_settings = settings or get_settings()
    resolved_snap = snapshot_dir or (PROJECT_ROOT / "data" / "snapshot" / "current")
    cases = json.loads(golden_path.read_text(encoding="utf-8"))

    llm_client: LLMClient
    if live_llm:
        llm_client = build_llm_client(resolved_settings)
    else:
        llm_client = MockLLMClient()

    pipe = MutualFundFAQPipeline.from_snapshot(
        snapshot_dir=resolved_snap,
        settings=resolved_settings,
        llm_client=llm_client,
    )
    outcomes: list[GoldenCaseOutcome] = []
    llm_calls = 0
    zero_llm_factual = 0

    try:
        verified_urls = pipe.retriever.manifest.verified_urls()
        consolidated_url = pipe.retriever.manifest.consolidated_factsheet_url

        for case in cases:
            trace = pipe.run_with_trace(case["query"])
            resp = trace.response

            comp_failures = _check_compliance_invariants(case, resp, verified_urls, consolidated_url)
            fact_failures = _check_factual_expectations(case, resp)

            if trace.used_llm:
                llm_calls += 1
            elif resp.route == QueryRoute.FACTUAL_SCHEME:
                zero_llm_factual += 1

            outcomes.append(
                GoldenCaseOutcome(
                    case_id=case["id"],
                    category=case["category"],
                    query=case["query"],
                    expected_route=case["expected_route"],
                    actual_route=resp.route.value,
                    factual_ok=not fact_failures and resp.route.value == case["expected_route"],
                    compliance_ok=not comp_failures,
                    used_llm=trace.used_llm,
                    failures=[*comp_failures, *fact_failures],
                )
            )
    finally:
        pipe.close()

    return GoldenEvalReport(
        total_cases=len(outcomes),
        factual_passed=sum(1 for o in outcomes if o.factual_ok),
        compliance_passed=sum(1 for o in outcomes if o.compliance_ok),
        llm_calls=llm_calls,
        tier_a_zero_llm_queries=zero_llm_factual,
        prompt_tokens=int(getattr(llm_client, "total_prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(llm_client, "total_completion_tokens", 0) or 0),
        outcomes=outcomes,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 5 Golden Q&A benchmark.")
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Use the live LLM provider configured in .env instead of MockLLMClient.",
    )
    parser.add_argument("--golden-path", type=Path, default=GOLDEN_QA_PATH)
    args = parser.parse_args(argv)

    report = run_golden_evaluation(golden_path=args.golden_path, live_llm=args.live_llm)
    print(f"Golden Q&A Benchmark Results ({report.total_cases} queries)")
    print(f"  Factual Accuracy  : {report.factual_passed}/{report.total_cases} ({report.factual_accuracy_pct:.1f}%)")
    print(f"  Compliance Rate   : {report.compliance_passed}/{report.total_cases} ({report.compliance_rate_pct:.1f}%)")
    print(f"  LLM Calls Used    : {report.llm_calls} (Tier A zero-LLM scheme queries: {report.tier_a_zero_llm_queries})")
    if report.prompt_tokens or report.completion_tokens:
        total_tok = report.prompt_tokens + report.completion_tokens
        avg_tok = total_tok / report.llm_calls if report.llm_calls else 0.0
        print(
            f"  Token Usage       : prompt={report.prompt_tokens}, completion={report.completion_tokens}, "
            f"total={total_tok} (~{avg_tok:.0f} tokens/LLM call)"
        )

    failed = [o for o in report.outcomes if o.failures]
    if failed:
        print("\nFailures:")
        for item in failed:
            print(f"  - [{item.case_id}] {item.query} -> {item.failures}")

    passed = report.compliance_rate_pct == 100.0 and report.factual_accuracy_pct >= 98.0
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
