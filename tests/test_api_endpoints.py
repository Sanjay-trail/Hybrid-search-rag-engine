"""Integration tests for FastAPI endpoints (/health, /ingest, /query, SSE, /metrics, /eval/latest)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import main as app_main
from backend.app.config import settings
from backend.app.generator import GroundedGenerator
from backend.app.retrieval import HybridRetriever
from backend.app.telemetry import TelemetryTracker
from scripts.prepare_sample_docs import create_enterprise_spec_pdf


@pytest.fixture(scope="module")
def _shared_models(tmp_path_factory):
    """Load embedding and reranker models once per test module to avoid duplicate RAM usage."""
    tmp = tmp_path_factory.mktemp("shared_models")
    base = HybridRetriever(
        chroma_dir=tmp / "chroma",
        bm25_path=tmp / "bm25.pkl",
        load_models=True,
    )
    return base._embedder, base._reranker, base.active_embedding_model, base.active_reranker_model


def _make_retriever(chroma_dir: Path, bm25_path: Path, shared) -> HybridRetriever:
    emb, rr, emb_name, rr_name = shared
    ret = HybridRetriever(
        chroma_dir=chroma_dir,
        bm25_path=bm25_path,
        load_models=False,
    )
    ret._embedder = emb
    ret._reranker = rr
    ret.active_embedding_model = emb_name
    ret.active_reranker_model = rr_name
    return ret


def test_fastapi_endpoints_end_to_end(tmp_path: Path, monkeypatch, _shared_models) -> None:
    docs_dir = tmp_path / "sample_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    create_enterprise_spec_pdf(docs_dir / "nexuscore_enterprise_sla_fy2025.pdf")

    chroma_dir = tmp_path / "chroma_db"
    bm25_path = tmp_path / "bm25_index.pkl"
    telemetry_path = tmp_path / "telemetry.jsonl"
    eval_path = tmp_path / "benchmark_results.json"
    eval_path.write_text(json.dumps({"modes": {"hybrid_rerank": {"retrieval_recall": 1.0}}}), encoding="utf-8")

    monkeypatch.setattr(settings, "SAMPLE_DOCS_DIR", str(docs_dir))
    monkeypatch.setattr(settings, "CHROMA_DIR", str(chroma_dir))
    monkeypatch.setattr(settings, "BM25_INDEX_PATH", str(bm25_path))
    monkeypatch.setattr(settings, "TELEMETRY_LOG_PATH", str(telemetry_path))
    monkeypatch.setattr(settings, "CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setattr(settings, "EVAL_RESULTS_PATH", str(eval_path))
    monkeypatch.setattr(settings, "ENABLE_LOCAL_HF_LLM", False)

    app_main.container.models_state = app_main.resolve_startup_models(settings)
    app_main.container.retriever = _make_retriever(chroma_dir, bm25_path, _shared_models)
    app_main.container.generator = GroundedGenerator(app_main.container.models_state)
    app_main.container.telemetry = TelemetryTracker(telemetry_path)

    client = TestClient(app_main.app)

    # 1. Health check before ingest
    h_resp = client.get("/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["status"] == "ok"

    # 2. Ingest
    ing_resp = client.post("/ingest", json={"directory": str(docs_dir), "rebuild": True})
    assert ing_resp.status_code == 200
    ing_data = ing_resp.json()
    assert ing_data["documents_processed"] == 1
    assert ing_data["table_chunks"] == 4
    assert ing_data["total_chunks"] >= 8

    # 3. Query (JSON) - exact error code from Markdown table
    q_resp = client.post(
        "/query",
        json={"query": "What is the HTTP status code and remediation for ERR-4012?", "mode": "hybrid_rerank", "top_k": 4},
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["status"] in ("verified", "resolved_via_retry")
    assert "429" in q_data["answer"]
    assert len(q_data["citations"]) >= 1
    assert q_data["citations"][0]["source_doc"] == "nexuscore_enterprise_sla_fy2025.pdf"

    # 4. Query (Abstention on unanswerable fake code)
    abs_resp = client.post(
        "/query",
        json={"query": "What is error code ERR-9999?", "mode": "hybrid_rerank", "top_k": 4},
    )
    assert abs_resp.status_code == 200
    assert abs_resp.json()["status"] == "abstained"

    # 5. Query (SSE streaming)
    with client.stream(
        "POST",
        "/query",
        json={"query": "What is the Enterprise SLA monthly uptime?", "mode": "hybrid_rerank", "stream": True},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())
        assert "event: retrieval" in body
        assert "event: token" in body
        assert "event: done" in body
        assert "99.95%" in body

    # 6. Metrics & Eval endpoints
    m_resp = client.get("/metrics")
    assert m_resp.status_code == 200
    m_data = m_resp.json()
    assert m_data["total_queries"] == 3
    assert m_data["total"]["p95_ms"] >= 0.0
    assert "embedding_model" in m_data["active_models"]

    e_resp = client.get("/eval/latest")
    assert e_resp.status_code == 200
    assert e_resp.json()["modes"]["hybrid_rerank"]["retrieval_recall"] == 1.0


def _make_pdf_bytes(title: str, body: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((48, 56), title, fontsize=14, fontname="helv")
    page.insert_textbox(pymupdf.Rect(48, 84, 560, 400), body, fontsize=11, fontname="helv")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_incremental_upload_update_and_delete_document(tmp_path: Path, monkeypatch, _shared_models) -> None:
    docs_dir = tmp_path / "sample_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    create_enterprise_spec_pdf(docs_dir / "nexuscore_enterprise_sla_fy2025.pdf")

    chroma_dir = tmp_path / "chroma_db"
    bm25_path = tmp_path / "bm25_index.pkl"
    telemetry_path = tmp_path / "telemetry.jsonl"

    monkeypatch.setattr(settings, "SAMPLE_DOCS_DIR", str(docs_dir))
    monkeypatch.setattr(settings, "CHROMA_DIR", str(chroma_dir))
    monkeypatch.setattr(settings, "BM25_INDEX_PATH", str(bm25_path))
    monkeypatch.setattr(settings, "TELEMETRY_LOG_PATH", str(telemetry_path))
    monkeypatch.setattr(settings, "CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setattr(settings, "ENABLE_LOCAL_HF_LLM", False)

    app_main.container.models_state = app_main.resolve_startup_models(settings)
    app_main.container.retriever = _make_retriever(chroma_dir, bm25_path, _shared_models)
    app_main.container.generator = GroundedGenerator(app_main.container.models_state)
    app_main.container.telemetry = TelemetryTracker(telemetry_path)

    client = TestClient(app_main.app)

    # 1. Initial ingest of base document
    ing_resp = client.post("/ingest", json={"directory": str(docs_dir), "rebuild": True})
    assert ing_resp.status_code == 200
    base_chunks = ing_resp.json()["total_chunks"]

    # 2. Upload a second PDF incrementally (old document knowledge must be retained)
    v1_bytes = _make_pdf_bytes(
        "1. QuantumCache Engine Release Notes",
        "QuantumCache-X9 achieves a p99 read latency target of 12 ms using NVMe tiering.",
    )
    up1 = client.post(
        "/documents/upload",
        files=[("files", ("quantumcache_notes.pdf", v1_bytes, "application/pdf"))],
    )
    assert up1.status_code == 200
    assert up1.json()["status"] == "upserted"
    assert up1.json()["total_chunks"] > base_chunks

    docs_list = client.get("/documents").json()
    names = [d["filename"] for d in docs_list["documents"]]
    assert names == ["nexuscore_enterprise_sla_fy2025.pdf", "quantumcache_notes.pdf"]

    # Dynamic suggestions must reflect the newly uploaded document
    sug_after_up = client.get("/suggestions").json()["suggestions"]
    assert len(sug_after_up) >= 2
    assert any("quantumcache" in s.lower() for s in sug_after_up)

    # Both old and new knowledge are answerable
    q_old = client.post("/query", json={"query": "What is error code ERR-4012?", "mode": "hybrid_rerank"})
    assert "429" in q_old.json()["answer"]

    q_new = client.post("/query", json={"query": "What is the QuantumCache-X9 p99 read latency target?", "mode": "hybrid_rerank"})
    assert "12 ms" in q_new.json()["answer"]

    # 3. Modify/re-upload quantumcache_notes.pdf with updated latency (7 ms replaces 12 ms)
    v2_bytes = _make_pdf_bytes(
        "1. QuantumCache Engine Release Notes",
        "QuantumCache-X9 achieves a p99 read latency target of 7 ms using NVMe tiering.",
    )
    up2 = client.post(
        "/documents/upload",
        files=[("files", ("quantumcache_notes.pdf", v2_bytes, "application/pdf"))],
    )
    assert up2.status_code == 200
    q_updated = client.post("/query", json={"query": "What is the QuantumCache-X9 p99 read latency target?", "mode": "hybrid_rerank"})
    assert "7 ms" in q_updated.json()["answer"]
    assert "12 ms" not in q_updated.json()["answer"]

    # 4. Delete only quantumcache_notes.pdf; nexuscore_enterprise_sla_fy2025.pdf must remain
    del_resp = client.delete("/documents/quantumcache_notes.pdf")
    assert del_resp.status_code == 200
    del_data = del_resp.json()
    assert del_data["deleted_filename"] == "quantumcache_notes.pdf"
    assert del_data["remaining_chunks"] == base_chunks
    assert del_data["remaining_documents"] == ["nexuscore_enterprise_sla_fy2025.pdf"]
    assert not (docs_dir / "quantumcache_notes.pdf").exists()

    # Old document still answers; deleted document now abstains
    q_old_after = client.post("/query", json={"query": "What is error code ERR-4012?", "mode": "hybrid_rerank"})
    assert "429" in q_old_after.json()["answer"]

    q_deleted = client.post("/query", json={"query": "What is the QuantumCache-X9 p99 read latency target?", "mode": "hybrid_rerank"})
    assert q_deleted.json()["status"] == "abstained"

    sug_after_del = client.get("/suggestions").json()["suggestions"]
    assert all("quantumcache" not in s.lower() for s in sug_after_del)


def test_langgraph_multiturn_conversation_memory(tmp_path: Path, monkeypatch, _shared_models) -> None:
    from backend.app.retrieval import LangChainHybridRetriever

    docs_dir = tmp_path / "sample_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    create_enterprise_spec_pdf(docs_dir / "nexuscore_enterprise_sla_fy2025.pdf")

    chroma_dir = tmp_path / "chroma_db"
    bm25_path = tmp_path / "bm25_index.pkl"
    telemetry_path = tmp_path / "telemetry.jsonl"
    checkpoint_db = tmp_path / "checkpoints.sqlite"

    monkeypatch.setattr(settings, "SAMPLE_DOCS_DIR", str(docs_dir))
    monkeypatch.setattr(settings, "CHROMA_DIR", str(chroma_dir))
    monkeypatch.setattr(settings, "BM25_INDEX_PATH", str(bm25_path))
    monkeypatch.setattr(settings, "TELEMETRY_LOG_PATH", str(telemetry_path))
    monkeypatch.setattr(settings, "CHECKPOINT_DB_PATH", str(checkpoint_db))
    monkeypatch.setattr(settings, "ENABLE_LOCAL_HF_LLM", False)

    app_main.container.models_state = app_main.resolve_startup_models(settings)
    app_main.container.retriever = _make_retriever(chroma_dir, bm25_path, _shared_models)
    app_main.container.generator = GroundedGenerator(app_main.container.models_state)
    app_main.container.telemetry = TelemetryTracker(telemetry_path)

    client = TestClient(app_main.app)
    assert client.post("/ingest", json={"directory": str(docs_dir), "rebuild": True}).status_code == 200

    # Verify LangChain BaseRetriever adapter
    lc_ret = LangChainHybridRetriever(
        hybrid_retriever=app_main.container.retriever, mode="hybrid_rerank", top_k=3
    )
    lc_docs = lc_ret.invoke("What is ERR-4012?")
    assert len(lc_docs) >= 1
    assert lc_docs[0].metadata["source_doc"] == "nexuscore_enterprise_sla_fy2025.pdf"

    # Verify LangGraph Mermaid graph endpoint
    g_resp = client.get("/graph")
    assert g_resp.status_code == 200
    assert "contextualize_query" in g_resp.json()["mermaid"]

    thread = "resume-demo-thread"

    # Turn 1: initial question about ERR-4012
    t1 = client.post(
        "/query",
        json={"query": "What is error code ERR-4012?", "mode": "hybrid_rerank", "thread_id": thread},
    )
    assert t1.status_code == 200
    t1_data = t1.json()
    assert "429" in t1_data["answer"]
    assert t1_data["thread_id"] == thread
    assert any(step["node"] == "contextualize_query" for step in t1_data["node_trace"])

    # Turn 2: pronoun follow-up ("What is its remediation?") must resolve ERR-4012 from memory
    t2 = client.post(
        "/query",
        json={"query": "What is its remediation?", "mode": "hybrid_rerank", "thread_id": thread},
    )
    assert t2.status_code == 200
    t2_data = t2.json()
    assert "err-4012" in (t2_data["rewritten_query"] or "").lower()
    assert "backoff 15s" in t2_data["answer"].lower()

    # Turn 3: unrelated short standalone question must NOT be hijacked as a follow-up
    t3 = client.post(
        "/query",
        json={"query": "What is Enterprise SLA?", "mode": "hybrid_rerank", "thread_id": thread},
    )
    assert t3.status_code == 200
    t3_data = t3.json()
    assert t3_data["rewritten_query"] == "What is Enterprise SLA?"
    assert "99.95%" in t3_data["answer"]

    # Check remembered conversation window via GET /conversations/{thread_id}
    hist = client.get(f"/conversations/{thread}")
    assert hist.status_code == 200
    assert hist.json()["turns"] == 3
    assert len(hist.json()["messages"]) == 6

    # Clear memory via DELETE /conversations/{thread_id}
    clr = client.delete(f"/conversations/{thread}")
    assert clr.status_code == 200
    hist_after = client.get(f"/conversations/{thread}")
    assert hist_after.json()["turns"] == 0
