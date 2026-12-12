"""Stage 5 — Hybrid index builder, atomic snapshot promotion, and CLI entrypoint (`ingest/run_pipeline.py`).

Orchestrates the full offline ingestion pipeline:
  Stage 1: Allowlisted acquisition (`ingest.fetch`)
  Stage 2: Layout-aware PDF & HTML parsing with performance-table quarantine
  Stage 3: Section- & scheme-tagged chunking (`ingest.chunker`)
  Stage 4: Tier A fact extraction (`ingest.extract_facts`) + blocking checks (`ingest.verify`)
  Stage 5: Dense (ChromaDB) + Lexical (`rank-bm25`) index build & atomic snapshot swap

Run:
    python -m ingest.run_pipeline
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import pickle
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from app.schemas import CorpusManifest, DocumentChunk, DocumentManifestEntry, SchemeFactsStore
from app.settings import AppConfigs, Settings, get_settings, load_all_configs
from ingest.chunker import chunk_corpus
from ingest.extract_facts import extract_scheme_facts
from ingest.fetch import FetchManifest, run_fetch
from ingest.models import ParsedDocument
from ingest.parse_html import parse_html_artifact
from ingest.parse_pdf import parse_pdf_artifact
from ingest.verify import VerificationReport, verify_ingestion_outputs, verify_snapshot_artifacts

logger = logging.getLogger(__name__)

CHROMA_COLLECTION_NAME = "mutual_fund_faq_chunks"
CURRENT_POINTER_FILENAME = "CURRENT_SNAPSHOT"


def tokenize_financial_text(text: str) -> list[str]:
    """Tokenize financial text for BM25 while preserving domain tokens.

    Preserves terms like `TER`, `1%`, `0.70%`, `TRI`, `ELSS`, `CAS`, `IDCW`, `FoF`,
    and splits hyphenated forms (e.g., `e-cas` -> `e-cas`, `e`, `cas`) so both
    exact and component lexical queries match reliably.
    """
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.%-][a-z0-9]+)*%?", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip(".-")
        if not cleaned:
            continue
        tokens.append(cleaned)

        # Normalize decimal percentages like "1.00%" -> also emit "1%" and "1.00"
        if cleaned.endswith("%"):
            num = cleaned[:-1]
            if num:
                tokens.append(num)
                if re.fullmatch(r"\d+\.0+", num):
                    tokens.append(f"{num.split('.')[0]}%")

        # Emit component parts for hyphenated financial tokens (e.g. mid-cap, e-cas)
        if "-" in cleaned:
            for part in cleaned.split("-"):
                if part and part != cleaned:
                    tokens.append(part)
    return tokens


def _close_chroma_client(client: Any) -> None:
    """Release ChromaDB SQLite file locks cleanly (especially important on Windows)."""
    try:
        system = getattr(client, "_system", None)
        if system is not None and hasattr(system, "stop"):
            system.stop()
    except Exception:
        pass
    try:
        shared_cls = getattr(chromadb.api.client, "SharedSystemClient", None)
        if shared_cls is not None and hasattr(shared_cls, "clear_system_cache"):
            shared_cls.clear_system_cache()
    except Exception:
        pass
    del client
    gc.collect()


def build_embed_fn(settings: Settings) -> Callable[[list[str]], list[list[float]]]:
    """Construct dense embedding callable based on `settings.embedding_provider`."""
    if settings.embedding_provider == "local":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(settings.embedding_model)

        def _embed_local(texts: list[str]) -> list[list[float]]:
            vectors = model.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vectors.tolist()

        return _embed_local

    # API embedding provider (Gemini or OpenAI)
    if settings.gemini_api_key is not None:
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())

        def _embed_gemini(texts: list[str]) -> list[list[float]]:
            out: list[list[float]] = []
            for start in range(0, len(texts), 50):
                batch = texts[start : start + 50]
                resp = client.models.embed_content(
                    model=settings.gemini_embedding_model,
                    contents=batch,
                )
                for emb in resp.embeddings:
                    out.append(list(emb.values))
            return out

        return _embed_gemini

    if settings.openai_api_key is not None:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key.get_secret_value())

        def _embed_openai(texts: list[str]) -> list[list[float]]:
            out: list[list[float]] = []
            for start in range(0, len(texts), 50):
                batch = texts[start : start + 50]
                resp = client.embeddings.create(
                    model=settings.openai_embedding_model,
                    input=batch,
                )
                for item in resp.data:
                    out.append(list(item.embedding))
            return out

        return _embed_openai

    raise RuntimeError(
        "EMBEDDING_PROVIDER=api requires GEMINI_API_KEY or OPENAI_API_KEY to be configured."
    )


def build_bm25_index(
    chunks: Sequence[DocumentChunk],
    *,
    snapshot_id: str,
    dest_path: Path,
) -> None:
    """Build and serialize `rank-bm25` lexical index alongside chunk records."""
    tokenized_corpus = [tokenize_financial_text(chunk.content_prefixed) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    payload = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "chunk_ids": [chunk.chunk_id for chunk in chunks],
        "tokenized_corpus": tokenized_corpus,
        "bm25": bm25,
        "chunks": [chunk.model_dump(mode="json") for chunk in chunks],
    }
    with dest_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)


def build_chroma_index(
    chunks: Sequence[DocumentChunk],
    *,
    chroma_dir: Path,
    embed_fn: Callable[[list[str]], list[list[float]]],
    collection_name: str = CHROMA_COLLECTION_NAME,
    batch_size: int = 64,
) -> None:
    """Build persistent local ChromaDB dense vector collection with cosine distance."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

        collection = client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [str(chunk.chunk_id) for chunk in batch]
            docs = [chunk.content_prefixed for chunk in batch]
            embeddings = embed_fn(docs)
            metadatas = [
                {**chunk.metadata.to_chroma_metadata(), "content_raw": chunk.content_raw}
                for chunk in batch
            ]
            collection.add(
                ids=ids,
                documents=docs,
                embeddings=embeddings,
                metadatas=metadatas,
            )
    finally:
        _close_chroma_client(client)


def _atomic_write_pointer(pointer_path: Path, snapshot_id: str) -> None:
    """Atomically write `CURRENT_SNAPSHOT` pointer file using `os.replace`."""
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pointer_path.with_name(f".{pointer_path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(f"{snapshot_id}\n", encoding="utf-8")
    os.replace(tmp_path, pointer_path)


def _remove_path(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def promote_snapshot_atomically(
    *,
    staging_dir: Path,
    snapshot_root: Path,
    snapshot_id: str,
    current_dir_name: str = "current",
) -> Path:
    """Promote a verified staging snapshot to `<snapshot_id>/` and `<current>/` atomically.

    Retains `<snapshot_root>/<snapshot_id>/` for instant rollback, atomically swaps
    `<snapshot_root>/CURRENT_SNAPSHOT` via `os.replace`, and refreshes
    `<snapshot_root>/current/` via staged directory swap (safe on Windows without
    Developer Mode symlink privileges).
    """
    snapshot_root.mkdir(parents=True, exist_ok=True)
    archived_dir = snapshot_root / snapshot_id
    if archived_dir.exists():
        shutil.rmtree(archived_dir)
    os.replace(staging_dir, archived_dir)

    current_dir = snapshot_root / current_dir_name
    staged_current = snapshot_root / f"_staging_{current_dir_name}_{snapshot_id}"
    backup_current = snapshot_root / f"_staging_prev_{current_dir_name}_{snapshot_id}"
    _remove_path(staged_current)
    _remove_path(backup_current)

    shutil.copytree(archived_dir, staged_current)

    had_previous = current_dir.exists() or current_dir.is_symlink()
    try:
        if had_previous:
            if current_dir.is_symlink():
                current_dir.unlink()
                had_previous = False
            else:
                os.replace(current_dir, backup_current)
        os.replace(staged_current, current_dir)
    except Exception:
        if had_previous and backup_current.exists() and not current_dir.exists():
            os.replace(backup_current, current_dir)
        _remove_path(staged_current)
        raise
    finally:
        if backup_current.exists():
            _remove_path(backup_current)

    _atomic_write_pointer(snapshot_root / CURRENT_POINTER_FILENAME, snapshot_id)
    return current_dir


def rollback_snapshot(
    snapshot_id: str,
    *,
    snapshot_root: Path | None = None,
    current_dir_name: str = "current",
) -> Path:
    """Atomically roll back `data/snapshot/current/` to an existing archived snapshot."""
    settings = get_settings()
    root = snapshot_root if snapshot_root is not None else settings.resolved_snapshot_dir.parent
    target_dir = root / snapshot_id
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Archived snapshot not found for rollback: {target_dir}")

    facts = SchemeFactsStore.model_validate_json(
        (target_dir / "scheme_facts.json").read_text(encoding="utf-8")
    )
    with (target_dir / "bm25_index.pkl").open("rb") as fh:
        bm25_payload = pickle.load(fh)
    verify_snapshot_artifacts(
        target_dir,
        chroma_collection_name=CHROMA_COLLECTION_NAME,
        expected_chunk_count=len(bm25_payload.get("chunks", [])),
    )

    current_dir = root / current_dir_name
    staged_current = root / f"_staging_rollback_{snapshot_id}"
    backup_current = root / f"_staging_prev_rollback_{snapshot_id}"
    _remove_path(staged_current)
    _remove_path(backup_current)

    shutil.copytree(target_dir, staged_current)
    had_previous = current_dir.exists() or current_dir.is_symlink()
    try:
        if had_previous:
            if current_dir.is_symlink():
                current_dir.unlink()
                had_previous = False
            else:
                os.replace(current_dir, backup_current)
        os.replace(staged_current, current_dir)
    except Exception:
        if had_previous and backup_current.exists() and not current_dir.exists():
            os.replace(backup_current, current_dir)
        _remove_path(staged_current)
        raise
    finally:
        if backup_current.exists():
            _remove_path(backup_current)

    _atomic_write_pointer(root / CURRENT_POINTER_FILENAME, facts.snapshot_id)
    return current_dir


def build_staging_snapshot(
    *,
    config_dir: Path | None = None,
    raw_root_dir: Path | None = None,
    snapshot_root_dir: Path | None = None,
    raw_manifest_path: Path | None = None,
    snapshot_id: str | None = None,
    verify_live_urls: bool = False,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    settings: Settings | None = None,
) -> tuple[Path, str, str, VerificationReport]:
    """Execute Stages 1–5 into a verified staging directory without promoting yet."""
    resolved_settings = settings if settings is not None else get_settings()
    configs: AppConfigs = load_all_configs(config_dir or resolved_settings.resolved_config_dir)

    resolved_snapshot_id = snapshot_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    resolved_snapshot_root = (
        snapshot_root_dir
        if snapshot_root_dir is not None
        else resolved_settings.resolved_snapshot_dir.parent
    )

    # Stage 1: Fetch official documents (or load provided raw fetch manifest)
    if raw_manifest_path is not None:
        fetch_manifest = FetchManifest.from_file(raw_manifest_path)
    else:
        fetch_manifest = run_fetch(
            config_dir=config_dir or resolved_settings.resolved_config_dir,
            raw_root_dir=raw_root_dir or resolved_settings.resolved_raw_data_dir,
            run_id=resolved_snapshot_id,
        )

    # Stage 2: Layout-aware parsing (PDF & HTML) + performance-table quarantine
    parsed_docs: list[ParsedDocument] = []
    manifest_docs: list[DocumentManifestEntry] = []
    for artifact in fetch_manifest.artifacts:
        parsed_doc = (
            parse_pdf_artifact(artifact, configs.schemes.schemes)
            if artifact.expected_kind == "pdf"
            else parse_html_artifact(artifact)
        )
        parsed_docs.append(parsed_doc)
        manifest_docs.append(
            DocumentManifestEntry(
                source_url=artifact.source_url,
                source_as_of_date=parsed_doc.source_as_of_date,
                sha256=artifact.sha256,
                source_type=parsed_doc.source_type,
                corpus_pillar=parsed_doc.corpus_pillar,
                scheme_id=artifact.scheme_ids[0] if len(artifact.scheme_ids) == 1 else None,
                title=artifact.title,
                http_status=artifact.http_status,
                fetched_at=artifact.fetched_at,
                local_path=artifact.local_path,
            )
        )

    # Stage 3: Section- & scheme-tagged chunking (separating quarantined chunks)
    indexable_chunks, quarantined_chunks = chunk_corpus(parsed_docs, configs.schemes.schemes)

    # Stage 4a: Tier A structured fact extraction & CorpusManifest assembly
    snapshot_date = max(doc.source_as_of_date for doc in parsed_docs)
    facts_store = extract_scheme_facts(
        snapshot_id=resolved_snapshot_id,
        snapshot_date=snapshot_date,
        schemes=configs.schemes.schemes,
        parsed_docs=parsed_docs,
    )
    corpus_manifest = CorpusManifest(
        snapshot_id=resolved_snapshot_id,
        snapshot_date=snapshot_date,
        documents=manifest_docs,
        consolidated_factsheet_url=configs.sources.consolidated_factsheet_url,
        schemes_directory_url=configs.sources.hdfc_schemes_directory_url,
        educational_urls=configs.sources.educational_urls,
    )

    # Stage 4b: Blocking ingestion verification gate (fails BEFORE building/promoting snapshot)
    report = verify_ingestion_outputs(
        configs=configs,
        facts_store=facts_store,
        manifest=corpus_manifest,
        indexable_chunks=indexable_chunks,
        quarantined_chunks=quarantined_chunks,
        fetch_manifest=fetch_manifest,
        verify_live_urls=verify_live_urls,
    )

    # Stage 5: Build hybrid index inside staging directory and verify files
    staging_dir = resolved_snapshot_root / f"_staging_{resolved_snapshot_id}"
    _remove_path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        (staging_dir / "scheme_facts.json").write_text(
            facts_store.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (staging_dir / "corpus_manifest.json").write_text(
            corpus_manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        build_bm25_index(
            indexable_chunks,
            snapshot_id=resolved_snapshot_id,
            dest_path=staging_dir / "bm25_index.pkl",
        )

        active_embed_fn = embed_fn if embed_fn is not None else build_embed_fn(resolved_settings)
        build_chroma_index(
            indexable_chunks,
            chroma_dir=staging_dir / "chroma",
            embed_fn=active_embed_fn,
            collection_name=CHROMA_COLLECTION_NAME,
        )

        verify_snapshot_artifacts(
            staging_dir,
            chroma_collection_name=CHROMA_COLLECTION_NAME,
            expected_chunk_count=len(indexable_chunks),
        )
        _close_chroma_client(None)
    except Exception:
        _close_chroma_client(None)
        _remove_path(staging_dir)
        raise

    return staging_dir, resolved_snapshot_id, snapshot_date, report


def run_pipeline(
    *,
    config_dir: Path | None = None,
    raw_root_dir: Path | None = None,
    snapshot_root_dir: Path | None = None,
    raw_manifest_path: Path | None = None,
    snapshot_id: str | None = None,
    verify_live_urls: bool = False,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    settings: Settings | None = None,
) -> tuple[Path, VerificationReport]:
    """Execute Stages 1–5 end-to-end and atomically promote `data/snapshot/current/`."""
    resolved_settings = settings if settings is not None else get_settings()
    resolved_snapshot_root = (
        snapshot_root_dir
        if snapshot_root_dir is not None
        else resolved_settings.resolved_snapshot_dir.parent
    )

    staging_dir, resolved_snapshot_id, _, report = build_staging_snapshot(
        config_dir=config_dir,
        raw_root_dir=raw_root_dir,
        snapshot_root_dir=resolved_snapshot_root,
        raw_manifest_path=raw_manifest_path,
        snapshot_id=snapshot_id,
        verify_live_urls=verify_live_urls,
        embed_fn=embed_fn,
        settings=resolved_settings,
    )

    try:
        current_dir = promote_snapshot_atomically(
            staging_dir=staging_dir,
            snapshot_root=resolved_snapshot_root,
            snapshot_id=resolved_snapshot_id,
            current_dir_name=resolved_settings.resolved_snapshot_dir.name,
        )
    except Exception:
        _close_chroma_client(None)
        _remove_path(staging_dir)
        raise

    return current_dir, report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run the offline ingestion pipeline and atomically promote data/snapshot/current/."
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--snapshot-root", type=Path, default=None)
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        default=None,
        help="Optional path to an existing Stage 1 fetch_manifest.json to skip re-downloading.",
    )
    parser.add_argument("--snapshot-id", type=str, default=None)
    parser.add_argument(
        "--verify-live-urls",
        action="store_true",
        help="Re-verify HTTP 200 status live for all cited URLs during Stage 4 checks.",
    )
    parser.add_argument(
        "--rollback",
        type=str,
        default=None,
        help="Roll back current snapshot to an existing timestamped snapshot ID.",
    )
    args = parser.parse_args(argv)

    if args.rollback:
        current = rollback_snapshot(args.rollback, snapshot_root=args.snapshot_root)
        print(f"Rolled back snapshot to {args.rollback} at {current}")
        return 0

    current_dir, report = run_pipeline(
        config_dir=args.config_dir,
        raw_root_dir=args.raw_dir,
        snapshot_root_dir=args.snapshot_root,
        raw_manifest_path=args.raw_manifest,
        snapshot_id=args.snapshot_id,
        verify_live_urls=args.verify_live_urls,
    )
    print(
        f"Snapshot promoted cleanly to {current_dir} | "
        f"schemes={report.schemes_verified} | "
        f"indexable_chunks={report.indexable_chunks} | "
        f"quarantined_chunks={report.quarantined_chunks} | "
        f"pillars={report.pillar_counts}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
