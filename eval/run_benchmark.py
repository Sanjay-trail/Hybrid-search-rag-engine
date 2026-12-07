"""Automated RAG benchmark comparing dense_only, hybrid_rrf, and hybrid_rerank."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import resolve_startup_models, settings
from backend.app.generator import GroundedGenerator
from backend.app.guardrails import run_guarded_rag_pipeline
from backend.app.ingestion import ingest_directory
from backend.app.retrieval import HybridRetriever
from backend.app.schemas import RetrievalMode
from backend.app.telemetry import compute_percentiles

MODES: List[RetrievalMode] = ["dense_only", "hybrid_rrf", "hybrid_rerank"]


def evaluate_mode(
    mode: RetrievalMode,
    dataset: List[Dict[str, Any]],
    retriever: HybridRetriever,
    generator: GroundedGenerator,
    models_state: Any,
) -> Dict[str, Any]:
    """Run all dataset queries for a single retrieval mode and aggregate metrics."""
    per_query: List[Dict[str, Any]] = []

    recalls: List[float] = []
    precisions: List[float] = []
    kw_recalls: List[float] = []
    citation_hits: List[float] = []
    grounded_scores: List[float] = []
    post_res_scores: List[float] = []

    total_latencies: List[float] = []
    ret_latencies: List[float] = []
    rerank_latencies: List[float] = []
    gen_latencies: List[float] = []

    prompt_tokens_list: List[int] = []
    completion_tokens_list: List[int] = []

    unanswerable_total = 0
    unanswerable_abstained = 0
    total_abstained = 0
    total_retried = 0

    for item in dataset:
        query = item["query"]
        answerable = bool(item.get("answerable", True))
        expected_doc = item.get("expected_doc")
        expected_pages = set(item.get("expected_pages") or [])
        expected_kws = [k.lower() for k in (item.get("expected_keywords") or [])]

        res = run_guarded_rag_pipeline(
            query=query,
            mode=mode,
            top_k=settings.RERANK_TOP_N,
            retriever=retriever,
            generator=generator,
            models_state=models_state,
        )

        total_latencies.append(res.latencies_ms.total_ms)
        ret_latencies.append(res.latencies_ms.retrieval_ms)
        rerank_latencies.append(res.latencies_ms.rerank_ms)
        gen_latencies.append(res.latencies_ms.generation_ms)
        prompt_tokens_list.append(res.token_usage.prompt_tokens)
        completion_tokens_list.append(res.token_usage.completion_tokens)

        if res.status == "abstained":
            total_abstained += 1
        if res.guardrails.retry_count > 0:
            total_retried += 1
        if res.guardrails.resolution_applied:
            post_res_scores.append(res.guardrails.groundedness_score)

        if answerable:
            chunks = res.retrieved_chunks
            relevant_chunks = 0
            for ch in chunks:
                doc_match = expected_doc is None or ch.metadata.source_doc == expected_doc
                page_match = (not expected_pages) or (ch.metadata.page in expected_pages)
                if doc_match and page_match:
                    relevant_chunks += 1

            recalls.append(1.0 if relevant_chunks > 0 else 0.0)
            precisions.append(relevant_chunks / len(chunks) if chunks else 0.0)

            corpus = " ".join(c.text.lower() for c in chunks)
            if expected_kws:
                kw_hit = sum(1 for kw in expected_kws if kw in corpus) / len(expected_kws)
                kw_recalls.append(kw_hit)

            citation_hits.append(1.0 if len(res.citations) > 0 and res.status != "abstained" else 0.0)
            grounded_scores.append(res.guardrails.groundedness_score if res.status != "abstained" else 0.0)
        else:
            unanswerable_total += 1
            if res.status == "abstained":
                unanswerable_abstained += 1

        per_query.append(
            {
                "id": item["id"],
                "query": query,
                "answerable": answerable,
                "status": res.status,
                "top_rerank_score": res.guardrails.top_rerank_score,
                "groundedness_score": res.guardrails.groundedness_score,
                "citations_count": len(res.citations),
                "retry_count": res.guardrails.retry_count,
                "total_ms": res.latencies_ms.total_ms,
                "retrieval_ms": res.latencies_ms.retrieval_ms,
                "rerank_ms": res.latencies_ms.rerank_ms,
                "generation_ms": res.latencies_ms.generation_ms,
                "total_tokens": res.token_usage.total_tokens,
            }
        )

    total_pct = compute_percentiles(total_latencies)
    ret_pct = compute_percentiles(ret_latencies)
    rr_pct = compute_percentiles(rerank_latencies)
    gen_pct = compute_percentiles(gen_latencies)

    n_all = len(dataset)
    avg_grounded = sum(grounded_scores) / len(grounded_scores) if grounded_scores else 0.0
    post_res_grounded = (
        sum(post_res_scores) / len(post_res_scores) if post_res_scores else avg_grounded
    )

    return {
        "mode": mode,
        "total_queries": n_all,
        "answerable_queries": len(recalls),
        "unanswerable_queries": unanswerable_total,
        "retrieval_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "retrieval_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "keyword_recall": round(sum(kw_recalls) / len(kw_recalls), 4) if kw_recalls else 0.0,
        "citation_rate": round(sum(citation_hits) / len(citation_hits), 4) if citation_hits else 0.0,
        "groundedness_rate": round(avg_grounded, 4),
        "post_resolution_groundedness": round(post_res_grounded, 4),
        "abstention_rate": round(total_abstained / n_all, 4) if n_all else 0.0,
        "unanswerable_abstention_accuracy": (
            round(unanswerable_abstained / unanswerable_total, 4)
            if unanswerable_total
            else 1.0
        ),
        "hallucination_retry_rate": round(total_retried / n_all, 4) if n_all else 0.0,
        "avg_prompt_tokens": round(sum(prompt_tokens_list) / n_all, 1) if n_all else 0.0,
        "avg_completion_tokens": round(sum(completion_tokens_list) / n_all, 1) if n_all else 0.0,
        "p50_latency_ms": total_pct.p50_ms,
        "p95_latency_ms": total_pct.p95_ms,
        "p99_latency_ms": total_pct.p99_ms,
        "stage_latencies": {
            "retrieval_p50_ms": ret_pct.p50_ms,
            "retrieval_p95_ms": ret_pct.p95_ms,
            "rerank_p50_ms": rr_pct.p50_ms,
            "rerank_p95_ms": rr_pct.p95_ms,
            "generation_p50_ms": gen_pct.p50_ms,
            "generation_p95_ms": gen_pct.p95_ms,
        },
        "queries": per_query,
    }


def main() -> None:
    dataset_path = PROJECT_ROOT / "eval" / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    models_state = resolve_startup_models(settings)
    retriever = HybridRetriever(
        chroma_dir=settings.chroma_dir_path,
        bm25_path=settings.bm25_index_path,
        load_models=True,
    )
    if retriever.indexed_count == 0:
        chunks, _, _ = ingest_directory(settings.sample_docs_path)
        retriever.index_chunks(chunks, rebuild=True)

    generator = GroundedGenerator(models_state)

    results_by_mode: Dict[str, Any] = {}
    for mode in MODES:
        results_by_mode[mode] = evaluate_mode(
            mode, dataset, retriever, generator, models_state
        )

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "indexed_chunks": retriever.indexed_count,
        "indexed_documents": retriever.indexed_documents,
        "models": {
            "embedding": retriever.active_embedding_model,
            "reranker": retriever.active_reranker_model,
            "generator": models_state.generator_model,
            "guardrail": models_state.guardrail_model,
            "llm_available": models_state.llm_available,
        },
        "modes": results_by_mode,
    }

    out_path = settings.eval_results_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Print formatted summary table
    header = (
        f"{'Mode':<15} | {'Recall':>6} | {'Prec':>6} | {'KW Rec':>6} | "
        f"{'Cite':>6} | {'Ground':>6} | {'AbstAcc':>7} | {'P50 ms':>8} | {'P95 ms':>8} | {'P99 ms':>8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for mode in MODES:
        m = results_by_mode[mode]
        print(
            f"{mode:<15} | {m['retrieval_recall']:>6.2f} | {m['retrieval_precision']:>6.2f} | "
            f"{m['keyword_recall']:>6.2f} | {m['citation_rate']:>6.2f} | {m['groundedness_rate']:>6.2f} | "
            f"{m['unanswerable_abstention_accuracy']:>7.2f} | {m['p50_latency_ms']:>8.1f} | "
            f"{m['p95_latency_ms']:>8.1f} | {m['p99_latency_ms']:>8.1f}"
        )
    print("=" * len(header))
    print(f"Saved full benchmark results to: {out_path}\n")


if __name__ == "__main__":
    main()
