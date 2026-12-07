"""Unit tests for RRF fusion, BM25 tokenization, reranking shape, guardrails, and telemetry."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import ActiveModelsState
from backend.app.guardrails import (
    check_pre_generation,
    parse_citations,
    run_guarded_rag_pipeline,
    verify_post_generation,
)
from backend.app.retrieval import HybridRetriever, compute_rrf_scores, tokenize_for_bm25
from backend.app.schemas import ChunkMetadata, DocumentChunk, RetrievedChunk, StageLatenciesMs, TokenUsage
from backend.app.telemetry import TelemetryTracker, compute_percentiles


def test_rrf_fusion_boosts_shared_candidates() -> None:
    dense = ["c1", "c2", "c3"]
    bm25 = ["c3", "c4", "c1"]
    scores = compute_rrf_scores(dense, bm25, k=60)

    assert abs(scores["c1"] - (1 / 61 + 1 / 63)) < 1e-9
    assert abs(scores["c3"] - (1 / 63 + 1 / 61)) < 1e-9
    assert scores["c1"] > scores["c2"]
    assert scores["c3"] > scores["c4"]


def test_bm25_tokenizer_preserves_codes() -> None:
    tokens = tokenize_for_bm25("Error ERR-4012 on HTTP 429; see FIN-204.")
    assert "err-4012" in tokens
    assert "4012" in tokens
    assert "fin-204" in tokens
    assert "429" in tokens


def test_reranking_output_shape_and_ordering() -> None:
    class StubReranker:
        def predict(self, pairs: List[Tuple[str, str]]) -> List[float]:
            return [0.12 if "unrelated" in p[1] else 0.91 for p in pairs]

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever._reranker = StubReranker()  # type: ignore[assignment]
    retriever.requested_reranker_model = "stub-reranker"
    retriever.active_reranker_model = "stub-reranker"

    candidates = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            text="unrelated text" if i % 2 == 0 else "Enterprise SLA uptime is 99.95%.",
            metadata=ChunkMetadata(source_doc="doc.pdf", page=i + 1, section="SLA", chunk_type="text"),
            rrf_score=0.03 - i * 0.001,
            retrieval_rank=i + 1,
        )
        for i in range(6)
    ]

    reranked = retriever.rerank("What is the Enterprise SLA uptime?", candidates, top_n=4)
    assert len(reranked) == 4
    assert reranked[0].rerank_score == 0.91
    assert reranked[0].retrieval_rank == 1
    assert all(c.rerank_score is not None for c in reranked)


def test_pre_generation_abstention_on_low_score_and_missing_code() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            text="| ERR-4012 | 429 | RateLimiter | Backoff 15s |",
            metadata=ChunkMetadata(source_doc="spec.pdf", page=2, section="Errors", chunk_type="table"),
            rerank_score=0.01,
            retrieval_rank=1,
        )
    ]
    proceed, reason, top_score, overlap = check_pre_generation(
        "What is error code ERR-9999?", chunks
    )
    assert proceed is False
    assert reason == "low_retrieval_confidence"
    assert top_score == 0.01
    assert overlap == 0.0


def test_post_generation_citation_and_retry_resolution() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="spec__p1__c0",
            text="Enterprise SLA uptime is 99.95% with 450 ms P95 latency budget.",
            metadata=ChunkMetadata(source_doc="spec.pdf", page=1, section="SLA", chunk_type="text"),
            rerank_score=0.88,
            retrieval_rank=1,
        )
    ]

    # Invalid citation + fabricated number should fail verification
    bad_answer = "Enterprise SLA uptime is 99.999% with 10 ms latency [fake.pdf, Page 9]."
    score, unsupported, invalid_cites, verified_cites, _ = verify_post_generation(bad_answer, chunks)
    assert score < 0.75
    assert len(unsupported) > 0
    assert "[fake.pdf, Page 9]" in invalid_cites
    assert verified_cites == []

    # Valid citation + matching numbers should pass
    good_answer = "Enterprise SLA uptime is 99.95% with 450 ms P95 latency budget [spec.pdf, Page 1]."
    score2, unsupported2, invalid2, verified2, _ = verify_post_generation(good_answer, chunks)
    assert score2 == 1.0
    assert unsupported2 == []
    assert invalid2 == []
    assert len(verified2) == 1
    assert parse_citations(good_answer)[0][1:] == ("spec.pdf", 1)

    # Test 1-retry hallucination resolution pipeline end-to-end with stub retriever/generator
    class StubRetriever:
        active_embedding_model = "stub-emb"
        active_reranker_model = "stub-rerank"

        def retrieve(self, query: str, *, mode: str = "hybrid_rerank", top_k: int = 4, candidates_k=None):
            return chunks, 5.0, 12.0

    class RetryStubGenerator:
        def __init__(self) -> None:
            self.calls = 0
            self.models_state = ActiveModelsState(
                embedding_model="stub-emb",
                reranker_model="stub-rerank",
                llm_provider="ollama",
                generator_model="stub-gen",
                guardrail_model="stub-guard",
                llm_available=False,
            )

        def generate(self, query: str, chs, *, strict_mode: bool = False):
            self.calls += 1
            if not strict_mode:
                return bad_answer, TokenUsage(prompt_tokens=20, completion_tokens=15, total_tokens=35), 10.0
            return good_answer, TokenUsage(prompt_tokens=30, completion_tokens=18, total_tokens=48), 11.0

    gen = RetryStubGenerator()
    res = run_guarded_rag_pipeline(
        query="What is the Enterprise SLA uptime?",
        mode="hybrid_rerank",
        top_k=4,
        retriever=StubRetriever(),  # type: ignore[arg-type]
        generator=gen,  # type: ignore[arg-type]
        models_state=gen.models_state,
    )
    assert gen.calls == 2
    assert res.status == "resolved_via_retry"
    assert res.guardrails.resolution_applied is True
    assert res.guardrails.retry_count == 1
    assert res.guardrails.groundedness_score == 1.0


def test_telemetry_percentiles_and_persistence(tmp_path: Path) -> None:
    pct = compute_percentiles([10.0, 20.0, 30.0, 40.0, 100.0])
    assert pct.p50_ms == 30.0
    assert pct.p95_ms >= 88.0
    assert pct.count == 5

    log_file = tmp_path / "telemetry.jsonl"
    tracker = TelemetryTracker(log_file)
    tracker.record_query(
        query="q1",
        mode="hybrid_rerank",
        status="verified",
        latencies=StageLatenciesMs(retrieval_ms=5, rerank_ms=20, generation_ms=50, total_ms=75),
        groundedness_score=1.0,
        resolution_applied=False,
        retry_count=0,
    )
    tracker.record_query(
        query="q2",
        mode="hybrid_rerank",
        status="abstained",
        latencies=StageLatenciesMs(retrieval_ms=4, rerank_ms=15, generation_ms=0, total_ms=19),
        groundedness_score=1.0,
        resolution_applied=False,
        retry_count=0,
    )

    reloaded = TelemetryTracker(log_file)
    snap = reloaded.snapshot(indexed_chunks=10, indexed_documents=["a.pdf"])
    assert snap.total_queries == 2
    assert snap.abstention_rate == 0.5
    assert snap.total.p50_ms == 47.0
