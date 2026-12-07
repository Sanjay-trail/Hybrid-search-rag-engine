"""FastAPI application for Enterprise Hybrid-Search & Table-Aware RAG Engine."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .config import ActiveModelsState, resolve_startup_models, settings
from .generator import GroundedGenerator
from .ingestion import extract_pdf_chunks, ingest_directory
from .orchestrator import LangGraphRAGOrchestrator
from .retrieval import HybridRetriever
from .suggestions import generate_suggestions
from .schemas import (
    ConversationHistoryResponse,
    DeleteDocumentResponse,
    DocumentListResponse,
    HealthResponse,
    IngestedDocumentInfo,
    IngestRequest,
    IngestResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
)
from .telemetry import TelemetryTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class AppContainer:
    """Holds initialized pipeline singletons."""

    models_state: ActiveModelsState
    retriever: HybridRetriever
    generator: GroundedGenerator
    telemetry: TelemetryTracker
    orchestrator: LangGraphRAGOrchestrator


container = AppContainer()


def initialize_services(load_models: bool = True) -> None:
    """Initialize models, retriever, generator, orchestrator, and telemetry tracker."""
    container.models_state = resolve_startup_models(settings)
    container.retriever = HybridRetriever(
        chroma_dir=settings.chroma_dir_path,
        bm25_path=settings.bm25_index_path,
        embedding_model_name=settings.EMBEDDING_MODEL,
        reranker_model_name=settings.RERANKER_MODEL,
        load_models=load_models,
    )
    container.models_state.embedding_model = container.retriever.active_embedding_model
    container.models_state.reranker_model = container.retriever.active_reranker_model
    container.generator = GroundedGenerator(container.models_state)
    container.telemetry = TelemetryTracker(settings.telemetry_log_path)
    container.orchestrator = LangGraphRAGOrchestrator(
        retriever=container.retriever,
        generator=container.generator,
        models_state=container.models_state,
        checkpoint_db_path=settings.checkpoint_db_path,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_services(load_models=True)
    needs_rebuild = False
    if container.retriever.indexed_count > 0:
        try:
            # Verify stored embedding dimension matches the active embedding model
            container.retriever._dense_search("health probe", 1)
        except Exception as exc:
            logger.warning("Existing vector index incompatible with active embedder (%s); rebuilding.", exc)
            needs_rebuild = True

    if (container.retriever.indexed_count == 0 or needs_rebuild) and settings.sample_docs_path.exists():
        pdfs = list(settings.sample_docs_path.glob("*.pdf"))
        if pdfs:
            logger.info("Indexing %d PDFs from %s ...", len(pdfs), settings.sample_docs_path)
            chunks, _, backend = ingest_directory(settings.sample_docs_path)
            container.retriever.index_chunks(chunks, rebuild=True)
            container.models_state.ingestion_backend = backend
    try:
        container.generator.warmup()
    except Exception as exc:
        logger.warning("Generator warmup skipped (%s)", exc)
    yield


app = FastAPI(
    title="Enterprise Hybrid-Search & Table-Aware RAG Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_initialized() -> None:
    if not hasattr(container, "retriever"):
        initialize_services(load_models=True)


def _get_orchestrator() -> LangGraphRAGOrchestrator:
    _ensure_initialized()
    orch = getattr(container, "orchestrator", None)
    if (
        orch is None
        or orch.retriever is not container.retriever
        or orch.generator is not container.generator
    ):
        if orch is not None:
            orch.close()
        orch = LangGraphRAGOrchestrator(
            retriever=container.retriever,
            generator=container.generator,
            models_state=container.models_state,
            checkpoint_db_path=settings.checkpoint_db_path,
        )
        container.orchestrator = orch
    return orch


def _active_models_dict() -> Dict[str, Any]:
    state = asdict(container.models_state)
    state["embedding_model"] = container.retriever.active_embedding_model
    state["reranker_model"] = container.retriever.active_reranker_model
    state["orchestrator"] = "langgraph"
    state["conversation_window_turns"] = settings.CONVERSATION_WINDOW_TURNS
    return state


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    _ensure_initialized()
    return HealthResponse(
        status="ok",
        indexed_chunks=container.retriever.indexed_count,
        indexed_documents=container.retriever.indexed_documents,
        active_models=_active_models_dict(),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(req: Optional[IngestRequest] = None) -> IngestResponse:
    _ensure_initialized()
    t0 = time.perf_counter()
    target_dir = (
        Path(req.directory).resolve()
        if req and req.directory
        else settings.sample_docs_path
    )
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {target_dir}")

    rebuild = req.rebuild if req else False
    chunks, doc_infos, backend = ingest_directory(target_dir)
    if not doc_infos:
        raise HTTPException(status_code=400, detail=f"No PDF files found in {target_dir}")

    total_indexed = container.retriever.index_chunks(chunks, rebuild=rebuild)
    container.models_state.ingestion_backend = backend
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return IngestResponse(
        status="ingested",
        ingestion_backend=backend,
        documents_processed=len(doc_infos),
        total_chunks=total_indexed,
        table_chunks=sum(d.table_chunks for d in doc_infos),
        documents=doc_infos,
        duration_ms=duration_ms,
    )


@app.get("/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    _ensure_initialized()
    docs = container.retriever.get_document_summaries()
    return DocumentListResponse(
        total_chunks=container.retriever.indexed_count,
        documents=docs,
    )


@app.get("/suggestions")
def get_suggestions(limit: int = Query(default=4, ge=1, le=10)) -> Dict[str, Any]:
    """Generate suggested questions directly from currently indexed documents."""
    _ensure_initialized()
    chunks = list(container.retriever._chunks_by_id.values())
    return {
        "suggestions": generate_suggestions(chunks, max_suggestions=limit),
        "documents": container.retriever.indexed_documents,
    }


@app.post("/documents/upload", response_model=IngestResponse)
async def upload_documents(files: List[UploadFile] = File(...)) -> IngestResponse:
    """Upload and incrementally inject/update PDFs while retaining all other documents."""
    _ensure_initialized()
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    t0 = time.perf_counter()
    docs_dir = settings.sample_docs_path
    docs_dir.mkdir(parents=True, exist_ok=True)

    processed_infos: List[IngestedDocumentInfo] = []
    backend_used = "pymupdf"

    for upload in files:
        raw_name = upload.filename or ""
        safe_name = Path(raw_name).name.strip()
        if not safe_name or not safe_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{raw_name}'. Only .pdf files can be ingested.",
            )
        payload = await upload.read()
        if not payload:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{safe_name}' is empty.")

        dest_path = docs_dir / safe_name
        dest_path.write_bytes(payload)

        chunks, info, backend_used = extract_pdf_chunks(dest_path)
        container.retriever.upsert_document_chunks(safe_name, chunks)
        processed_infos.append(info)

    container.models_state.ingestion_backend = backend_used
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return IngestResponse(
        status="upserted",
        ingestion_backend=backend_used,
        documents_processed=len(processed_infos),
        total_chunks=container.retriever.indexed_count,
        table_chunks=sum(d.table_chunks for d in processed_infos),
        documents=processed_infos,
        duration_ms=duration_ms,
    )


@app.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(
    filename: str,
    delete_source_file: bool = Query(default=True),
) -> DeleteDocumentResponse:
    """Remove a single document from ChromaDB and BM25 while keeping all others intact."""
    _ensure_initialized()
    safe_name = Path(filename).name.strip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    removed = container.retriever.delete_document(safe_name)
    file_path = settings.sample_docs_path / safe_name
    file_existed = file_path.exists()
    if delete_source_file and file_existed:
        file_path.unlink()

    if removed == 0 and not file_existed:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    return DeleteDocumentResponse(
        status="deleted",
        deleted_filename=safe_name,
        removed_chunks=removed,
        remaining_chunks=container.retriever.indexed_count,
        remaining_documents=container.retriever.indexed_documents,
    )


def _sse_event(event_name: str, payload: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


def _stream_query_events(req: QueryRequest) -> Iterator[str]:
    orch = _get_orchestrator()
    final_payload: Optional[Dict[str, Any]] = None
    for event_name, payload in orch.stream_events(
        query=req.query,
        mode=req.mode,
        top_k=req.top_k,
        thread_id=req.thread_id,
    ):
        if event_name == "done":
            final_payload = payload
        yield _sse_event(event_name, payload)

    if final_payload:
        result = QueryResponse.model_validate(final_payload)
        container.telemetry.record_query(
            query=req.query,
            mode=req.mode,
            status=result.status,
            latencies=result.latencies_ms,
            groundedness_score=result.guardrails.groundedness_score,
            resolution_applied=result.guardrails.resolution_applied,
            retry_count=result.guardrails.retry_count,
            prompt_tokens=result.token_usage.prompt_tokens,
            completion_tokens=result.token_usage.completion_tokens,
        )


@app.post("/query")
def query_rag(req: QueryRequest):
    _ensure_initialized()
    if container.retriever.indexed_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Call POST /ingest first.",
        )

    if req.stream:
        return StreamingResponse(
            _stream_query_events(req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    orch = _get_orchestrator()
    result = orch.invoke(
        query=req.query,
        mode=req.mode,
        top_k=req.top_k,
        thread_id=req.thread_id,
    )
    container.telemetry.record_query(
        query=req.query,
        mode=req.mode,
        status=result.status,
        latencies=result.latencies_ms,
        groundedness_score=result.guardrails.groundedness_score,
        resolution_applied=result.guardrails.resolution_applied,
        retry_count=result.guardrails.retry_count,
        prompt_tokens=result.token_usage.prompt_tokens,
        completion_tokens=result.token_usage.completion_tokens,
    )
    return result


@app.get("/conversations/{thread_id}", response_model=ConversationHistoryResponse)
def get_conversation(thread_id: str) -> ConversationHistoryResponse:
    """Return the remembered sliding context window for a conversation thread."""
    orch = _get_orchestrator()
    msgs = orch.get_thread_history(thread_id)
    return ConversationHistoryResponse(
        thread_id=thread_id,
        turns=len(msgs) // 2,
        window_limit_turns=settings.CONVERSATION_WINDOW_TURNS,
        messages=msgs,
    )


@app.delete("/conversations/{thread_id}")
def clear_conversation(thread_id: str) -> Dict[str, Any]:
    """Clear the remembered conversation memory for a thread."""
    orch = _get_orchestrator()
    orch.clear_thread_history(thread_id)
    return {"status": "cleared", "thread_id": thread_id}


@app.get("/graph")
def get_orchestrator_graph() -> Dict[str, Any]:
    """Return the compiled LangGraph topology as Mermaid syntax."""
    orch = _get_orchestrator()
    return {
        "orchestrator": "langgraph",
        "window_turns": settings.CONVERSATION_WINDOW_TURNS,
        "mermaid": orch.get_graph_mermaid(),
    }


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics() -> MetricsResponse:
    _ensure_initialized()
    return container.telemetry.snapshot(
        active_models=_active_models_dict(),
        indexed_chunks=container.retriever.indexed_count,
        indexed_documents=container.retriever.indexed_documents,
    )


@app.get("/eval/latest")
def get_latest_eval() -> Dict[str, Any]:
    _ensure_initialized()
    eval_path = settings.eval_results_path
    if not eval_path.exists():
        return {
            "status": "not_run",
            "message": "Benchmark has not been run yet. Execute eval/run_benchmark.py.",
            "modes": {},
        }
    try:
        return json.loads(eval_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed reading eval results: {exc}")
