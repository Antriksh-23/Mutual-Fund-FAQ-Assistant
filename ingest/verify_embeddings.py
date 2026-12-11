"""Quick verification script to inspect stored ChromaDB embeddings and test semantic
question-to-chunk matching against `data/snapshot/current/`.

Usage:
    python -m ingest.verify_embeddings
    python -m ingest.verify_embeddings --query "What is the exit load of HDFC Multi Cap Fund?"
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from app.settings import get_settings
from ingest.run_pipeline import CHROMA_COLLECTION_NAME, _close_chroma_client, build_embed_fn


@dataclass(frozen=True, slots=True)
class ProbeQuestion:
    question: str
    where: dict[str, Any] | None
    expected_keywords: tuple[str, ...]
    expected_scheme_id: str | None = None
    expected_pillar: str | None = None


DEFAULT_PROBES: tuple[ProbeQuestion, ...] = (
    ProbeQuestion(
        question="What is the expense ratio of HDFC Mid Cap Fund Direct Plan?",
        where={"scheme_id": "hdfc_mid_cap_direct_growth"},
        expected_keywords=("0.70%", "direct"),
        expected_scheme_id="hdfc_mid_cap_direct_growth",
    ),
    ProbeQuestion(
        question="What is the exit load of HDFC Multi Cap Fund?",
        where={"scheme_id": "hdfc_multi_cap_direct_growth"},
        expected_keywords=("exit load", "30 days"),
        expected_scheme_id="hdfc_multi_cap_direct_growth",
    ),
    ProbeQuestion(
        question="What is the exit load of HDFC Silver ETF Fund of Fund?",
        where={"scheme_id": "hdfc_silver_etf_fof_direct_growth"},
        expected_keywords=("exit load", "15 days"),
        expected_scheme_id="hdfc_silver_etf_fof_direct_growth",
    ),
    ProbeQuestion(
        question="What is the benchmark index of HDFC Small Cap Fund?",
        where={"scheme_id": "hdfc_small_cap_direct_growth"},
        expected_keywords=("bse 250 smallcap", "tri"),
        expected_scheme_id="hdfc_small_cap_direct_growth",
    ),
    ProbeQuestion(
        question="What is the minimum SIP amount for HDFC Large Cap Fund?",
        where={"scheme_id": "hdfc_large_cap_direct_growth"},
        expected_keywords=("100", "sip"),
        expected_scheme_id="hdfc_large_cap_direct_growth",
    ),
    ProbeQuestion(
        question="What is the ELSS lock-in period?",
        where={"corpus_pillar": "regulatory_amfi_sebi"},
        expected_keywords=("elss", "three years"),
        expected_pillar="regulatory_amfi_sebi",
    ),
    ProbeQuestion(
        question="How can I download my consolidated account statement?",
        where={"corpus_pillar": "service_guide"},
        expected_keywords=("cas", "mfcentral"),
        expected_pillar="service_guide",
    ),
)


def _vector_norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _format_vec_preview(vec: list[float], count: int = 8) -> str:
    head = ", ".join(f"{x:+.4f}" for x in vec[:count])
    return f"[{head}, ...] (dim={len(vec)}, norm={_vector_norm(vec):.4f})"


def inspect_stored_embeddings(collection: Any, sample_count: int = 3) -> None:
    """Print stored collection count, embedding dimensions, norms, and sample chunks."""
    total = collection.count()
    print("=" * 78)
    print(f"1. STORED CHROMADB EMBEDDINGS INSPECTION ({CHROMA_COLLECTION_NAME})")
    print("=" * 78)
    print(f"Total indexed chunks: {total}")

    sample = collection.get(
        limit=sample_count,
        include=["documents", "metadatas", "embeddings"],
    )
    ids = sample["ids"]
    docs = sample["documents"]
    metas = sample["metadatas"]
    embeddings = sample["embeddings"]

    for idx in range(len(ids)):
        emb = list(embeddings[idx])
        meta = metas[idx]
        snippet = docs[idx].replace("\n", " ")[:160]
        print(f"\n[Sample {idx + 1}] id={ids[idx][:16]}...")
        print(
            f"  metadata : pillar={meta.get('corpus_pillar')} | "
            f"scheme={meta.get('scheme_id') or '-'} | "
            f"tags={meta.get('topic_tags')} | date={meta.get('source_as_of_date')}"
        )
        print(f"  text     : {snippet}...")
        print(f"  embedding: {_format_vec_preview(emb)}")
        if abs(_vector_norm(emb) - 1.0) > 1e-2 or any(math.isnan(x) for x in emb):
            raise RuntimeError(f"Invalid embedding vector detected for chunk {ids[idx]}")


def _run_probe(
    collection: Any,
    embed_fn: Any,
    probe: ProbeQuestion,
    *,
    top_k: int,
    min_sim: float,
) -> bool:
    q_vec = embed_fn([probe.question])[0]
    print("\n" + "-" * 78)
    print(f"QUESTION : {probe.question}")
    print(f"QUERY EMB: {_format_vec_preview(q_vec)}")

    # Show both unfiltered global dense search and metadata-filtered dense search
    modes: list[tuple[str, dict[str, Any] | None]] = [("Unfiltered", None)]
    if probe.where:
        modes.append((f"Filtered {probe.where}", probe.where))

    matched_expected = False
    for mode_label, where_filter in modes:
        res = collection.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        print(f"  [{mode_label} Top-{len(docs)}]")
        for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            sim = 1.0 - float(dist)
            preview = doc.replace("\n", " ")[:150]
            print(
                f"    #{rank} sim={sim:.4f} (ok={sim >= min_sim}) | "
                f"scheme={meta.get('scheme_id') or '-'} | "
                f"pillar={meta.get('corpus_pillar')} | {preview}..."
            )

        # Evaluate accuracy on the primary search mode (filtered if provided, else unfiltered)
        if mode_label.startswith("Filtered") or not probe.where:
            combined_hits = " ".join(docs).lower()
            kw_ok = all(kw.lower() in combined_hits for kw in probe.expected_keywords)
            scheme_ok = (
                probe.expected_scheme_id is None
                or any(m.get("scheme_id") == probe.expected_scheme_id for m in metas)
            )
            pillar_ok = (
                probe.expected_pillar is None
                or any(m.get("corpus_pillar") == probe.expected_pillar for m in metas)
            )
            top_sim_ok = bool(dists) and (1.0 - float(dists[0])) >= min_sim
            matched_expected = kw_ok and scheme_ok and pillar_ok and top_sim_ok

    status = "PASS" if matched_expected else "FAIL"
    print(
        f"  CHECK [{status}] expected keywords={probe.expected_keywords} "
        f"scheme={probe.expected_scheme_id} pillar={probe.expected_pillar}"
    )
    return matched_expected


def verify_embeddings(
    *,
    snapshot_dir: Path | None = None,
    custom_queries: list[str] | None = None,
    top_k: int = 5,
    sample_count: int = 3,
) -> int:
    settings = get_settings()
    resolved_snapshot = snapshot_dir or settings.resolved_snapshot_dir
    chroma_dir = resolved_snapshot / "chroma"
    if not chroma_dir.is_dir():
        raise FileNotFoundError(
            f"Chroma directory not found at {chroma_dir}. Run `python -m ingest.run_pipeline` first."
        )

    embed_fn = build_embed_fn(settings)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        collection = client.get_collection(name=CHROMA_COLLECTION_NAME)
        inspect_stored_embeddings(collection, sample_count=sample_count)

        print("\n" + "=" * 78)
        print("2. QUESTION-TO-EMBEDDING MATCHING VERIFICATION")
        print("=" * 78)

        if custom_queries:
            for query in custom_queries:
                q_vec = embed_fn([query])[0]
                res = collection.query(
                    query_embeddings=[q_vec],
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"],
                )
                print("\n" + "-" * 78)
                print(f"CUSTOM QUERY: {query}")
                print(f"QUERY EMB   : {_format_vec_preview(q_vec)}")
                for rank, (doc, meta, dist) in enumerate(
                    zip(res["documents"][0], res["metadatas"][0], res["distances"][0]),
                    start=1,
                ):
                    sim = 1.0 - float(dist)
                    print(
                        f"  #{rank} sim={sim:.4f} | scheme={meta.get('scheme_id') or '-'} | "
                        f"pillar={meta.get('corpus_pillar')} | {doc.replace(chr(10), ' ')[:170]}..."
                    )
            return 0

        passed = 0
        for probe in DEFAULT_PROBES:
            if _run_probe(
                collection,
                embed_fn,
                probe,
                top_k=top_k,
                min_sim=settings.retrieval_min_vector_sim,
            ):
                passed += 1

        print("\n" + "=" * 78)
        print(f"SUMMARY: {passed}/{len(DEFAULT_PROBES)} embedding match checks PASSED")
        print("=" * 78)
        return 0 if passed == len(DEFAULT_PROBES) else 1
    finally:
        _close_chroma_client(client)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect stored ChromaDB embeddings and check question-to-data matching."
    )
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        default=None,
        help="Optional custom question(s) to test instead of the built-in suite.",
    )
    args = parser.parse_args(argv)
    return verify_embeddings(
        snapshot_dir=args.snapshot_dir,
        custom_queries=args.queries,
        top_k=args.top_k,
        sample_count=args.samples,
    )


if __name__ == "__main__":
    sys.exit(main())
