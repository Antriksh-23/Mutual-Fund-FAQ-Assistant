"""Phase 6 — End-to-End Ingestion & Quality-Gate Orchestrator (`ingest/orchestrate.py`).

Orchestrates the full offline refresh lifecycle:
  1. Optional allowlisted URL discovery (`ingest.discover`)
  2. Conditional upstream change detection (`ETag` / `Last-Modified` / `SHA-256`)
  3. Staged ingestion & schema verification (`build_staging_snapshot`)
  4. Staging Golden Q&A compliance & factual accuracy gate (`run_golden_evaluation`)
  5. Atomic snapshot promotion (`promote_snapshot_atomically`)
  6. Optional FastAPI hot-reload notification & zero-PII run telemetry

Run:
    python -m ingest.orchestrate --verify-live-urls
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from app.schemas import CorpusManifest, OrchestrationRunRecord
from app.settings import Settings, get_settings, load_all_configs
from ingest.discover import (
    ChangeDetectionResult,
    DiscoveredUrlCandidate,
    apply_discovered_updates,
    detect_upstream_changes,
    discover_hdfc_document_updates,
)
from ingest.run_pipeline import (
    _close_chroma_client,
    _remove_path,
    build_staging_snapshot,
    promote_snapshot_atomically,
)
from tests.eval_golden_qa import GOLDEN_QA_PATH, GoldenEvalReport, run_golden_evaluation

logger = logging.getLogger(__name__)

ORCHESTRATION_HISTORY_FILENAME = "orchestration_history.jsonl"


class EvalGateError(RuntimeError):
    """Raised when a staged snapshot fails the Golden Q&A compliance/accuracy gate."""

    def __init__(self, message: str, *, eval_report: GoldenEvalReport | None = None) -> None:
        self.eval_report = eval_report
        super().__init__(message)


@dataclass(slots=True)
class OrchestrationOutcome:
    """Result returned by `orchestrate_refresh()`."""

    record: OrchestrationRunRecord
    promoted_dir: Path | None = None
    discovered_candidates: list[DiscoveredUrlCandidate] | None = None
    change_detection: ChangeDetectionResult | None = None
    eval_report: GoldenEvalReport | None = None
    reload_triggered: bool = False


def _load_active_manifest(snapshot_dir: Path) -> CorpusManifest | None:
    manifest_path = snapshot_dir / "corpus_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        return CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _append_run_record(history_path: Path, record: OrchestrationRunRecord) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def _notify_api_reload(
    reload_url: str,
    *,
    admin_token: str | None = None,
    timeout_seconds: float = 15.0,
) -> bool:
    headers: dict[str, str] = {}
    if admin_token:
        headers["X-Admin-Token"] = admin_token
    resp = httpx.post(reload_url, headers=headers, timeout=timeout_seconds)
    resp.raise_for_status()
    return True


def orchestrate_refresh(
    *,
    config_dir: Path | None = None,
    raw_root_dir: Path | None = None,
    snapshot_root_dir: Path | None = None,
    raw_manifest_path: Path | None = None,
    snapshot_id: str | None = None,
    discover_updates: bool = False,
    apply_discovered: bool = False,
    force: bool = False,
    verify_live_urls: bool = False,
    run_eval_gate: bool = True,
    min_factual_accuracy: float = 98.0,
    min_compliance_rate: float = 100.0,
    golden_path: Path = GOLDEN_QA_PATH,
    live_llm_eval: bool = False,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    http_client: httpx.Client | None = None,
    eval_fn: Callable[..., GoldenEvalReport] | None = None,
    reload_url: str | None = None,
    admin_reload_token: str | None = None,
    history_path: Path | None = None,
    settings: Settings | None = None,
) -> OrchestrationOutcome:
    """Run conditional discovery, change detection, staged build, eval gate, and atomic swap."""
    resolved_settings = settings if settings is not None else get_settings()
    resolved_config_dir = config_dir or resolved_settings.resolved_config_dir
    resolved_snapshot_dir = resolved_settings.resolved_snapshot_dir
    resolved_snapshot_root = (
        snapshot_root_dir if snapshot_root_dir is not None else resolved_snapshot_dir.parent
    )
    current_dir_name = resolved_snapshot_dir.name
    active_snapshot_dir = resolved_snapshot_root / current_dir_name
    resolved_history_path = history_path or (resolved_snapshot_root / ORCHESTRATION_HISTORY_FILENAME)

    run_id = snapshot_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    started_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    t0 = time.monotonic()

    configs = load_all_configs(resolved_config_dir)
    active_manifest = _load_active_manifest(active_snapshot_dir)

    discovered_candidates: list[DiscoveredUrlCandidate] = []
    if discover_updates:
        discovered_candidates = discover_hdfc_document_updates(configs, client=http_client)
        if apply_discovered and discovered_candidates:
            applied = apply_discovered_updates(resolved_config_dir, discovered_candidates)
            if applied > 0:
                configs = load_all_configs(resolved_config_dir)

    change_result: ChangeDetectionResult | None = None
    if not force and raw_manifest_path is None:
        change_result = detect_upstream_changes(
            configs,
            active_manifest,
            client=http_client,
        )
        if not change_result.has_changes:
            finished_at = datetime.now(UTC).replace(microsecond=0).isoformat()
            record = OrchestrationRunRecord(
                run_id=run_id,
                started_at=started_at,
                finished_at=finished_at,
                status="skipped_unchanged",
                snapshot_id=active_manifest.snapshot_id if active_manifest else None,
                snapshot_date=active_manifest.snapshot_date if active_manifest else None,
                changed_sources=0,
                unchanged_sources=len(change_result.unchanged_urls),
                discovered_updates=len(discovered_candidates),
                duration_seconds=round(time.monotonic() - t0, 3),
                detail="All upstream official sources matched active snapshot; rebuild skipped.",
            )
            _append_run_record(resolved_history_path, record)
            return OrchestrationOutcome(
                record=record,
                promoted_dir=None,
                discovered_candidates=discovered_candidates,
                change_detection=change_result,
            )

    staging_dir: Path | None = None
    eval_report: GoldenEvalReport | None = None

    try:
        staging_dir, resolved_snapshot_id, snapshot_date, _ = build_staging_snapshot(
            config_dir=resolved_config_dir,
            raw_root_dir=raw_root_dir,
            snapshot_root_dir=resolved_snapshot_root,
            raw_manifest_path=raw_manifest_path,
            snapshot_id=run_id,
            verify_live_urls=verify_live_urls,
            embed_fn=embed_fn,
            settings=resolved_settings,
        )
    except Exception as exc:
        finished_at = datetime.now(UTC).replace(microsecond=0).isoformat()
        record = OrchestrationRunRecord(
            run_id=run_id,
            started_at=started_at,
            finished_at=finished_at,
            status="failed_ingestion",
            snapshot_id=None,
            snapshot_date=None,
            changed_sources=len(change_result.changed_urls) if change_result else 0,
            unchanged_sources=len(change_result.unchanged_urls) if change_result else 0,
            discovered_updates=len(discovered_candidates),
            duration_seconds=round(time.monotonic() - t0, 3),
            detail=f"Ingestion failed ({type(exc).__name__}): {exc}",
        )
        _append_run_record(resolved_history_path, record)
        raise

    try:
        if run_eval_gate:
            runner = eval_fn or run_golden_evaluation
            eval_kwargs: dict[str, Any] = {
                "snapshot_dir": staging_dir,
                "golden_path": golden_path,
                "live_llm": live_llm_eval,
                "settings": resolved_settings,
            }
            eval_report = runner(**eval_kwargs)
            _close_chroma_client(None)

            if (
                eval_report.compliance_rate_pct < min_compliance_rate
                or eval_report.factual_accuracy_pct < min_factual_accuracy
            ):
                _remove_path(staging_dir)
                finished_at = datetime.now(UTC).replace(microsecond=0).isoformat()
                msg = (
                    f"Staging snapshot {resolved_snapshot_id} failed Golden Eval Gate: "
                    f"compliance={eval_report.compliance_rate_pct:.1f}% (min {min_compliance_rate:.1f}%), "
                    f"factual_accuracy={eval_report.factual_accuracy_pct:.1f}% (min {min_factual_accuracy:.1f}%)."
                )
                record = OrchestrationRunRecord(
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=finished_at,
                    status="failed_eval_gate",
                    snapshot_id=resolved_snapshot_id,
                    snapshot_date=snapshot_date,
                    changed_sources=len(change_result.changed_urls) if change_result else 0,
                    unchanged_sources=len(change_result.unchanged_urls) if change_result else 0,
                    discovered_updates=len(discovered_candidates),
                    golden_factual_accuracy_pct=round(eval_report.factual_accuracy_pct, 2),
                    golden_compliance_rate_pct=round(eval_report.compliance_rate_pct, 2),
                    duration_seconds=round(time.monotonic() - t0, 3),
                    detail=msg,
                )
                _append_run_record(resolved_history_path, record)
                raise EvalGateError(msg, eval_report=eval_report)

        promoted_dir = promote_snapshot_atomically(
            staging_dir=staging_dir,
            snapshot_root=resolved_snapshot_root,
            snapshot_id=resolved_snapshot_id,
            current_dir_name=current_dir_name,
        )
    except EvalGateError:
        raise
    except Exception as exc:
        _close_chroma_client(None)
        if staging_dir is not None:
            _remove_path(staging_dir)
        finished_at = datetime.now(UTC).replace(microsecond=0).isoformat()
        record = OrchestrationRunRecord(
            run_id=run_id,
            started_at=started_at,
            finished_at=finished_at,
            status="failed_ingestion",
            snapshot_id=resolved_snapshot_id,
            snapshot_date=snapshot_date,
            changed_sources=len(change_result.changed_urls) if change_result else 0,
            unchanged_sources=len(change_result.unchanged_urls) if change_result else 0,
            discovered_updates=len(discovered_candidates),
            duration_seconds=round(time.monotonic() - t0, 3),
            detail=f"Promotion failed ({type(exc).__name__}): {exc}",
        )
        _append_run_record(resolved_history_path, record)
        raise

    reload_triggered = False
    if reload_url:
        token = admin_reload_token or (
            resolved_settings.admin_reload_token.get_secret_value()
            if resolved_settings.admin_reload_token is not None
            else None
        )
        try:
            reload_triggered = _notify_api_reload(reload_url, admin_token=token)
        except Exception as exc:
            logger.warning("API hot-reload notification failed (%s): %s", type(exc).__name__, exc)

    finished_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    record = OrchestrationRunRecord(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        status="promoted",
        snapshot_id=resolved_snapshot_id,
        snapshot_date=snapshot_date,
        changed_sources=len(change_result.changed_urls) if change_result else 0,
        unchanged_sources=len(change_result.unchanged_urls) if change_result else 0,
        discovered_updates=len(discovered_candidates),
        golden_factual_accuracy_pct=(
            round(eval_report.factual_accuracy_pct, 2) if eval_report is not None else None
        ),
        golden_compliance_rate_pct=(
            round(eval_report.compliance_rate_pct, 2) if eval_report is not None else None
        ),
        duration_seconds=round(time.monotonic() - t0, 3),
        detail="Staging verified, Golden Eval passed, and snapshot promoted atomically.",
    )
    _append_run_record(resolved_history_path, record)

    return OrchestrationOutcome(
        record=record,
        promoted_dir=promoted_dir,
        discovered_candidates=discovered_candidates,
        change_detection=change_result,
        eval_report=eval_report,
        reload_triggered=reload_triggered,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Phase 6 orchestrator: discovery -> change detection -> staged ingest -> Golden Eval gate -> atomic swap."
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--snapshot-root", type=Path, default=None)
    parser.add_argument("--raw-manifest", type=Path, default=None)
    parser.add_argument("--snapshot-id", type=str, default=None)
    parser.add_argument("--discover", action="store_true", help="Scan allowlisted HDFC AMC pages for newer PDF links.")
    parser.add_argument(
        "--apply-discovered",
        action="store_true",
        help="Write verified discovered PDF URLs to config/schemes.yaml and config/sources.yaml before ingestion.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild snapshot even if upstream digests/headers match.")
    parser.add_argument("--verify-live-urls", action="store_true")
    parser.add_argument("--skip-eval-gate", action="store_true")
    parser.add_argument("--min-accuracy", type=float, default=98.0)
    parser.add_argument("--live-llm-eval", action="store_true")
    parser.add_argument("--reload-url", type=str, default=None, help="Optional FastAPI /api/admin/reload URL.")
    parser.add_argument("--history-path", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        outcome = orchestrate_refresh(
            config_dir=args.config_dir,
            raw_root_dir=args.raw_dir,
            snapshot_root_dir=args.snapshot_root,
            raw_manifest_path=args.raw_manifest,
            snapshot_id=args.snapshot_id,
            discover_updates=args.discover,
            apply_discovered=args.apply_discovered,
            force=args.force,
            verify_live_urls=args.verify_live_urls,
            run_eval_gate=not args.skip_eval_gate,
            min_factual_accuracy=args.min_accuracy,
            live_llm_eval=args.live_llm_eval,
            reload_url=args.reload_url,
            history_path=args.history_path,
        )
    except EvalGateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    rec = outcome.record
    print(
        f"Orchestration status={rec.status} | snapshot_id={rec.snapshot_id} | "
        f"snapshot_date={rec.snapshot_date} | changed={rec.changed_sources} | "
        f"unchanged={rec.unchanged_sources} | discovered={rec.discovered_updates} | "
        f"duration={rec.duration_seconds:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
