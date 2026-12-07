"""Pydantic v2 schemas for API requests, responses, citations, guardrails, and telemetry."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid_rerank", "hybrid_rrf", "dense_only"]
QueryStatus = Literal["verified", "resolved_via_retry", "partially_grounded", "abstained"]


class ChunkMetadata(BaseModel):
    """Metadata attached to every ingested document chunk."""

    source_doc: str
    page: int = Field(ge=1)
    section: str = "General"
    chunk_type: Literal["text", "table", "heading_section"] = "text"
    chunk_index: int = Field(default=0, ge=0)


class DocumentChunk(BaseModel):
    """A single indexed chunk with text and structured metadata."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """A retrieved chunk with retrieval & rerank scoring diagnostics."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    retrieval_rank: int = Field(ge=1)


class Citation(BaseModel):
    """Verified inline citation linking generated text back to a retrieved chunk."""

    label: str  # e.g. "[doc.pdf, Page 3]"
    source_doc: str
    page: int
    section: str
    chunk_type: str
    chunk_id: str
    excerpt: str
    rerank_score: Optional[float] = None
    verified_in_context: bool = True


class GuardrailReport(BaseModel):
    """Diagnostics produced by pre-generation and post-generation guardrails."""

    status: QueryStatus
    reason: Optional[str] = None
    top_rerank_score: Optional[float] = None
    exact_code_overlap: float = 0.0
    groundedness_score: float = Field(default=1.0, ge=0.0, le=1.0)
    unsupported_claims: List[str] = Field(default_factory=list)
    invalid_citations: List[str] = Field(default_factory=list)
    resolution_applied: bool = False
    retry_count: int = 0


class StageLatenciesMs(BaseModel):
    """Per-stage execution timing in milliseconds."""

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    guardrail_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    """Estimated or API-reported token consumption."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class NodeTraceStep(BaseModel):
    """Execution timing and decision record for one LangGraph node."""

    node: str
    duration_ms: float = 0.0
    detail: Optional[str] = None


class QueryRequest(BaseModel):
    """Request payload for /query."""

    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=4, ge=1, le=15)
    stream: bool = False
    thread_id: Optional[str] = Field(default=None, max_length=128)


class QueryResponse(BaseModel):
    """Structured response payload for /query."""

    query: str
    answer: str
    mode: RetrievalMode
    status: QueryStatus
    thread_id: Optional[str] = None
    rewritten_query: Optional[str] = None
    query_route: Optional[str] = None
    node_trace: List[NodeTraceStep] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    guardrails: GuardrailReport
    latencies_ms: StageLatenciesMs
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    active_models: Dict[str, str] = Field(default_factory=dict)


class ConversationHistoryResponse(BaseModel):
    """Conversation context window stored in LangGraph SqliteSaver for a thread."""

    thread_id: str
    turns: int
    window_limit_turns: int
    messages: List[Dict[str, str]] = Field(default_factory=list)


class IngestRequest(BaseModel):
    """Request payload for /ingest."""

    directory: Optional[str] = None
    rebuild: bool = False


class IngestedDocumentInfo(BaseModel):
    """Summary of an ingested PDF document."""

    filename: str
    pages: int
    total_chunks: int
    table_chunks: int
    text_chunks: int


class IngestResponse(BaseModel):
    """Response payload for /ingest and /documents/upload."""

    status: str
    ingestion_backend: str
    documents_processed: int
    total_chunks: int
    table_chunks: int
    documents: List[IngestedDocumentInfo] = Field(default_factory=list)
    duration_ms: float


class DocumentListResponse(BaseModel):
    """Response payload for GET /documents."""

    total_chunks: int
    documents: List[IngestedDocumentInfo] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Response payload for DELETE /documents/{filename}."""

    status: str
    deleted_filename: str
    removed_chunks: int
    remaining_chunks: int
    remaining_documents: List[str] = Field(default_factory=list)


class PercentileStats(BaseModel):
    """Latency percentiles for a pipeline stage."""

    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    mean_ms: float = 0.0
    count: int = 0


class MetricsResponse(BaseModel):
    """Response payload for /metrics."""

    total_queries: int = 0
    abstention_rate: float = 0.0
    hallucination_retry_rate: float = 0.0
    avg_groundedness: float = 0.0
    post_resolution_groundedness: float = 0.0
    retrieval: PercentileStats = Field(default_factory=PercentileStats)
    rerank: PercentileStats = Field(default_factory=PercentileStats)
    generation: PercentileStats = Field(default_factory=PercentileStats)
    guardrail: PercentileStats = Field(default_factory=PercentileStats)
    total: PercentileStats = Field(default_factory=PercentileStats)
    active_models: Dict[str, Any] = Field(default_factory=dict)
    indexed_chunks: int = 0
    indexed_documents: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response payload for /health."""

    status: str
    indexed_chunks: int
    indexed_documents: List[str]
    active_models: Dict[str, Any]
