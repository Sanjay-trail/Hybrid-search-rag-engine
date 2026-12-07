"""LangGraph Corrective-RAG (CRAG) orchestrator with SqliteSaver multi-turn conversation memory."""

from __future__ import annotations

import logging
import operator
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, Iterator, List, Optional, Tuple, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .config import ActiveModelsState, settings
from .generator import GroundedGenerator, _ensure_citations_attached, estimate_tokens
from .guardrails import check_pre_generation, verify_post_generation
from .retrieval import HybridRetriever
from .schemas import (
    Citation,
    GuardrailReport,
    NodeTraceStep,
    QueryResponse,
    QueryStatus,
    RetrievalMode,
    RetrievedChunk,
    StageLatenciesMs,
    TokenUsage,
)

logger = logging.getLogger(__name__)

_TABLE_QUERY_RE = re.compile(
    r"\b(err-\d+|fin-\d+|sec-\d+|http\s*\d{3}|table|sla|uptime|ebitda|margin|revenue|q[1-4]\s*fy\d{4}|rate\s*limit)\b",
    re.IGNORECASE,
)
_META_QUERY_RE = re.compile(
    r"\b(who\s+(?:made|created|wrote|built|developed|submitted|guided|supervised)|"
    r"author|authors|creator|creators|submitted\s+by|college|university|department|"
    r"title\s+of|what\s+is\s+this\s+(?:project|report|document|paper)\s+about|summarize|overview)\b",
    re.IGNORECASE,
)


def _windowed_messages(
    existing: Optional[List[Dict[str, str]]],
    updates: Optional[List[Dict[str, str]]],
) -> List[Dict[str, str]]:
    """Sliding context-window reducer retaining the most recent N conversation turns."""
    base = list(existing or [])
    if not updates:
        return base
    for item in updates:
        if item.get("role") == "__clear__":
            return []
        base.append({"role": str(item.get("role", "")), "content": str(item.get("content", ""))})
    max_msgs = max(2, settings.CONVERSATION_WINDOW_TURNS * 2)
    return base[-max_msgs:]


def _append_trace(
    existing: Optional[List[Dict[str, Any]]],
    updates: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    if not updates:
        return list(existing or [])
    for item in updates:
        if item.get("node") == "__reset__":
            return []
    return list(existing or []) + list(updates)


class RAGGraphState(TypedDict, total=False):
    """Serializable LangGraph state persisted per thread_id."""

    messages: Annotated[List[Dict[str, str]], _windowed_messages]
    node_trace: Annotated[List[Dict[str, Any]], _append_trace]
    query: str
    rewritten_query: str
    query_route: str
    mode: str
    top_k: int
    stream_tokens: bool
    chunks: List[Dict[str, Any]]
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    guardrail_ms: float
    top_rerank_score: Optional[float]
    exact_code_overlap: float
    should_proceed: bool
    abstain_reason: Optional[str]
    answer: str
    groundedness_score: float
    unsupported_claims: List[str]
    invalid_citations: List[str]
    verified_citations: List[Dict[str, Any]]
    supported_claims: List[str]
    retry_count: int
    resolution_applied: bool
    status: str
    prompt_tokens: int
    completion_tokens: int


def _safe_stream_writer():
    try:
        return get_stream_writer()
    except Exception:
        return lambda _payload: None


class LangGraphRAGOrchestrator:
    """Stateful cyclic LangGraph CRAG orchestrator with persistent SQLite thread memory."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        generator: GroundedGenerator,
        models_state: ActiveModelsState,
        checkpoint_db_path: Optional[Path] = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.models_state = models_state

        db_path = checkpoint_db_path or settings.checkpoint_db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.checkpointer.setup()

        self.graph = self._build_graph().compile(checkpointer=self.checkpointer)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def get_graph_mermaid(self) -> str:
        """Return the compiled LangGraph topology as a Mermaid diagram string."""
        try:
            return self.graph.get_graph().draw_mermaid()
        except Exception:
            return ""

    def get_thread_history(self, thread_id: str) -> List[Dict[str, str]]:
        """Retrieve remembered conversation turns for a given thread_id."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            return []
        return list(snapshot.values.get("messages") or [])

    def clear_thread_history(self, thread_id: str) -> None:
        """Clear the remembered conversation window for a thread_id."""
        config = {"configurable": {"thread_id": thread_id}}
        self.graph.update_state(
            config,
            {"messages": [{"role": "__clear__", "content": ""}]},
        )

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(RAGGraphState)

        builder.add_node("contextualize_query", self._node_contextualize_query)
        builder.add_node("route_query", self._node_route_query)
        builder.add_node("retrieve_and_rerank", self._node_retrieve_and_rerank)
        builder.add_node("pre_gen_gate", self._node_pre_gen_gate)
        builder.add_node("abstain_node", self._node_abstain)
        builder.add_node("generate_answer", self._node_generate_answer)
        builder.add_node("verify_groundedness", self._node_verify_groundedness)
        builder.add_node("prepare_retry", self._node_prepare_retry)
        builder.add_node("strip_unsupported", self._node_strip_unsupported)
        builder.add_node("record_memory", self._node_record_memory)

        builder.add_edge(START, "contextualize_query")
        builder.add_edge("contextualize_query", "route_query")
        builder.add_edge("route_query", "retrieve_and_rerank")
        builder.add_edge("retrieve_and_rerank", "pre_gen_gate")

        builder.add_conditional_edges(
            "pre_gen_gate",
            self._route_after_pre_gate,
            {
                "abstain": "abstain_node",
                "generate": "generate_answer",
            },
        )
        builder.add_edge("abstain_node", "record_memory")
        builder.add_edge("generate_answer", "verify_groundedness")

        builder.add_conditional_edges(
            "verify_groundedness",
            self._route_after_verify,
            {
                "verified": "record_memory",
                "retry": "prepare_retry",
                "strip": "strip_unsupported",
            },
        )
        builder.add_edge("prepare_retry", "retrieve_and_rerank")
        builder.add_edge("strip_unsupported", "record_memory")
        builder.add_edge("record_memory", END)

        return builder

    def _node_contextualize_query(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        raw_query = state["query"]
        history = state.get("messages") or []
        rewritten = self.generator.contextualize_followup(raw_query, history)
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        detail = f"rewrote follow-up ({len(history)//2} prior turns)" if rewritten != raw_query else f"standalone ({len(history)//2} prior turns)"
        return {
            "rewritten_query": rewritten,
            "node_trace": [{"node": "contextualize_query", "duration_ms": dt, "detail": detail}],
        }

    def _node_route_query(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = state.get("rewritten_query") or state["query"]
        if _META_QUERY_RE.search(q):
            route = "authorship_meta"
        elif _TABLE_QUERY_RE.search(q):
            route = "table_lookup"
        else:
            route = "general_rag"
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query_route": route,
            "node_trace": [{"node": "route_query", "duration_ms": dt, "detail": route}],
        }

    def _node_retrieve_and_rerank(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = state.get("rewritten_query") or state["query"]
        mode = state.get("mode", "hybrid_rerank")
        retry_count = int(state.get("retry_count", 0))
        base_top_k = int(state.get("top_k", settings.RERANK_TOP_N))
        effective_top_k = max(base_top_k, settings.RETRY_RERANK_TOP_N) if retry_count > 0 else base_top_k

        chunks, ret_ms, rr_ms = self.retriever.retrieve(q, mode=mode, top_k=effective_top_k)
        total_ret_ms = round(float(state.get("retrieval_ms", 0.0)) + ret_ms, 2)
        total_rr_ms = round(float(state.get("rerank_ms", 0.0)) + rr_ms, 2)
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "chunks": [c.model_dump() for c in chunks],
            "retrieval_ms": total_ret_ms,
            "rerank_ms": total_rr_ms,
            "node_trace": [
                {
                    "node": "retrieve_and_rerank",
                    "duration_ms": dt,
                    "detail": f"{mode}, top_k={effective_top_k}, hits={len(chunks)}",
                }
            ],
        }

    def _node_pre_gen_gate(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = state.get("rewritten_query") or state["query"]
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("chunks") or []]
        should_proceed, abstain_reason, top_rerank, code_overlap = check_pre_generation(q, chunks)
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "should_proceed": should_proceed,
            "abstain_reason": abstain_reason,
            "top_rerank_score": top_rerank,
            "exact_code_overlap": code_overlap,
            "guardrail_ms": round(float(state.get("guardrail_ms", 0.0)) + dt, 2),
            "node_trace": [
                {
                    "node": "pre_gen_gate",
                    "duration_ms": dt,
                    "detail": "pass" if should_proceed else (abstain_reason or "abstain"),
                }
            ],
        }

    @staticmethod
    def _route_after_pre_gate(state: RAGGraphState) -> str:
        return "generate" if state.get("should_proceed", False) else "abstain"

    def _node_abstain(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        abstain_msg = (
            "Abstained: The indexed documents do not contain sufficiently confident "
            "evidence to answer this query without speculation."
        )
        writer = _safe_stream_writer()
        if state.get("stream_tokens"):
            writer({"type": "token", "delta": abstain_msg})
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer": abstain_msg,
            "status": "abstained",
            "groundedness_score": 1.0,
            "unsupported_claims": [],
            "invalid_citations": [],
            "verified_citations": [],
            "node_trace": [{"node": "abstain_node", "duration_ms": dt, "detail": "low_confidence"}],
        }

    def _node_generate_answer(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("chunks") or []]
        retry_count = int(state.get("retry_count", 0))
        strict_mode = retry_count > 0
        history = state.get("messages") or []
        q_for_gen = state.get("rewritten_query") or state["query"]

        writer = _safe_stream_writer()
        stream_enabled = bool(state.get("stream_tokens", False))

        if (
            stream_enabled
            and not strict_mode
            and self.models_state.llm_available
            and self.models_state.llm_provider in ("ollama", "local_hf")
        ):
            parts: List[str] = []
            for delta in self.generator.stream_tokens(
                q_for_gen, chunks, strict_mode=strict_mode, chat_history=history
            ):
                parts.append(delta)
                writer({"type": "token", "delta": delta})
            answer = _ensure_citations_attached("".join(parts).strip(), chunks)
            p_tok = estimate_tokens(q_for_gen)
            c_tok = estimate_tokens(answer)
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            answer, usage, gen_ms = self.generator.generate(
                q_for_gen, chunks, strict_mode=strict_mode, chat_history=history
            )
            p_tok = usage.prompt_tokens
            c_tok = usage.completion_tokens
            if stream_enabled:
                if strict_mode:
                    writer({"type": "replace", "answer": answer})
                else:
                    words = answer.split(" ")
                    for idx, word in enumerate(words):
                        suffix = " " if idx < len(words) - 1 else ""
                        writer({"type": "token", "delta": word + suffix})

        return {
            "answer": answer,
            "generation_ms": round(float(state.get("generation_ms", 0.0)) + gen_ms, 2),
            "prompt_tokens": int(state.get("prompt_tokens", 0)) + p_tok,
            "completion_tokens": int(state.get("completion_tokens", 0)) + c_tok,
            "node_trace": [
                {
                    "node": "generate_answer",
                    "duration_ms": gen_ms,
                    "detail": "strict_retry" if strict_mode else "standard",
                }
            ],
        }

    def _node_verify_groundedness(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("chunks") or []]
        answer = state.get("answer", "")
        (
            g_score,
            unsupported,
            invalid_cites,
            verified_cites,
            supported_claims,
        ) = verify_post_generation(answer, chunks, generator=self.generator)
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        retry_count = int(state.get("retry_count", 0))
        passed = (
            g_score >= settings.GROUNDEDNESS_THRESHOLD
            and not unsupported
            and not invalid_cites
        )
        status: QueryStatus = (
            ("resolved_via_retry" if retry_count > 0 else "verified")
            if passed
            else state.get("status", "verified")  # updated in downstream node if failed
        )
        return {
            "groundedness_score": g_score,
            "unsupported_claims": unsupported,
            "invalid_citations": invalid_cites,
            "verified_citations": [c.model_dump() for c in verified_cites],
            "supported_claims": supported_claims,
            "status": status,
            "guardrail_ms": round(float(state.get("guardrail_ms", 0.0)) + dt, 2),
            "node_trace": [
                {
                    "node": "verify_groundedness",
                    "duration_ms": dt,
                    "detail": f"score={g_score:.2f}, unsup={len(unsupported)}, inv_cites={len(invalid_cites)}",
                }
            ],
        }

    @staticmethod
    def _route_after_verify(state: RAGGraphState) -> str:
        g_score = float(state.get("groundedness_score", 0.0))
        unsupported = state.get("unsupported_claims") or []
        invalid_cites = state.get("invalid_citations") or []
        passed = (
            g_score >= settings.GROUNDEDNESS_THRESHOLD
            and not unsupported
            and not invalid_cites
        )
        if passed:
            return "verified"
        retry_count = int(state.get("retry_count", 0))
        if retry_count < settings.MAX_HALLUCINATION_RETRIES:
            return "retry"
        return "strip"

    def _node_prepare_retry(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        writer = _safe_stream_writer()
        if state.get("stream_tokens"):
            writer(
                {
                    "type": "guardrail_retry",
                    "reason": "Low groundedness or invalid citation detected; retrying with wider top-6 strict verification.",
                }
            )
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "retry_count": int(state.get("retry_count", 0)) + 1,
            "resolution_applied": True,
            "node_trace": [{"node": "prepare_retry", "duration_ms": dt, "detail": "expand_top_6"}],
        }

    def _node_strip_unsupported(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        supported = state.get("supported_claims") or []
        cites = state.get("verified_citations") or []
        invalid_cites = state.get("invalid_citations") or []
        if supported:
            answer = (
                "Verified excerpts after hallucination filtering:\n"
                + "\n".join(f"- {c}" for c in supported)
            )
            status: QueryStatus = "partially_grounded"
        elif cites and not invalid_cites and state.get("answer"):
            answer = state["answer"]
            status = "partially_grounded"
        else:
            answer = (
                "Abstained after verification retry: generated claims could not be "
                "sufficiently grounded in the retrieved document chunks."
            )
            status = "abstained"
            cites = []
        writer = _safe_stream_writer()
        if state.get("stream_tokens"):
            writer({"type": "replace", "answer": answer})
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer": answer,
            "status": status,
            "verified_citations": cites,
            "resolution_applied": True,
            "node_trace": [{"node": "strip_unsupported", "duration_ms": dt, "detail": status}],
        }

    def _node_record_memory(self, state: RAGGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        user_q = state["query"]
        final_ans = state.get("answer", "")
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "messages": [
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": final_ans},
            ],
            "node_trace": [{"node": "record_memory", "duration_ms": dt, "detail": "saved_to_window"}],
        }

    def _build_initial_state(
        self,
        *,
        query: str,
        mode: RetrievalMode,
        top_k: int,
        stream_tokens: bool,
    ) -> RAGGraphState:
        return {
            "query": query,
            "rewritten_query": query,
            "query_route": "general_rag",
            "mode": mode,
            "top_k": top_k,
            "stream_tokens": stream_tokens,
            "chunks": [],
            "retrieval_ms": 0.0,
            "rerank_ms": 0.0,
            "generation_ms": 0.0,
            "guardrail_ms": 0.0,
            "top_rerank_score": None,
            "exact_code_overlap": 1.0,
            "should_proceed": True,
            "abstain_reason": None,
            "answer": "",
            "groundedness_score": 1.0,
            "unsupported_claims": [],
            "invalid_citations": [],
            "verified_citations": [],
            "supported_claims": [],
            "retry_count": 0,
            "resolution_applied": False,
            "status": "verified",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "node_trace": [{"node": "__reset__"}],
        }

    def _state_to_response(
        self,
        state: Dict[str, Any],
        *,
        thread_id: Optional[str],
        total_ms: float,
    ) -> QueryResponse:
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("chunks") or []]
        cites = [Citation.model_validate(c) for c in state.get("verified_citations") or []]
        trace = [
            NodeTraceStep.model_validate(t)
            for t in state.get("node_trace") or []
            if t.get("node") != "__reset__"
        ]
        status: QueryStatus = state.get("status", "verified")  # type: ignore[assignment]
        reason = state.get("abstain_reason")
        if not reason and state.get("resolution_applied"):
            reason = "hallucination_resolution_applied"

        p_tok = int(state.get("prompt_tokens", 0))
        c_tok = int(state.get("completion_tokens", 0))

        return QueryResponse(
            query=state["query"],
            answer=state.get("answer", ""),
            mode=state.get("mode", "hybrid_rerank"),  # type: ignore[arg-type]
            status=status,
            thread_id=thread_id,
            rewritten_query=state.get("rewritten_query"),
            query_route=state.get("query_route"),
            node_trace=trace,
            citations=cites,
            retrieved_chunks=chunks,
            guardrails=GuardrailReport(
                status=status,
                reason=reason,
                top_rerank_score=state.get("top_rerank_score"),
                exact_code_overlap=float(state.get("exact_code_overlap", 1.0)),
                groundedness_score=float(state.get("groundedness_score", 1.0)),
                unsupported_claims=list(state.get("unsupported_claims") or []),
                invalid_citations=list(state.get("invalid_citations") or []),
                resolution_applied=bool(state.get("resolution_applied", False)),
                retry_count=int(state.get("retry_count", 0)),
            ),
            latencies_ms=StageLatenciesMs(
                retrieval_ms=float(state.get("retrieval_ms", 0.0)),
                rerank_ms=float(state.get("rerank_ms", 0.0)),
                generation_ms=float(state.get("generation_ms", 0.0)),
                guardrail_ms=float(state.get("guardrail_ms", 0.0)),
                total_ms=round(total_ms, 2),
            ),
            token_usage=TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
            ),
            active_models={
                "embedding": self.retriever.active_embedding_model,
                "reranker": self.retriever.active_reranker_model,
                "generator": self.models_state.generator_model,
                "guardrail": self.models_state.guardrail_model,
                "orchestrator": "langgraph",
            },
        )

    def invoke(
        self,
        *,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 4,
        thread_id: Optional[str] = None,
    ) -> QueryResponse:
        """Execute the full cyclic LangGraph RAG pipeline and persist thread state."""
        t0 = time.perf_counter()
        effective_thread = thread_id or f"ephemeral-{uuid.uuid4().hex}"
        config = {"configurable": {"thread_id": effective_thread}}
        initial = self._build_initial_state(
            query=query, mode=mode, top_k=top_k, stream_tokens=False
        )
        final_state = self.graph.invoke(initial, config=config)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return self._state_to_response(
            final_state,
            thread_id=thread_id,
            total_ms=total_ms,
        )

    def stream_events(
        self,
        *,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 4,
        thread_id: Optional[str] = None,
    ) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Yield SSE (event_name, payload) tuples from LangGraph updates and custom token streams."""
        t0 = time.perf_counter()
        effective_thread = thread_id or f"ephemeral-{uuid.uuid4().hex}"
        config = {"configurable": {"thread_id": effective_thread}}
        initial = self._build_initial_state(
            query=query, mode=mode, top_k=top_k, stream_tokens=True
        )

        for stream_mode, chunk in self.graph.stream(
            initial, config=config, stream_mode=["updates", "custom"]
        ):
            if stream_mode == "custom" and isinstance(chunk, dict):
                ev_type = chunk.get("type")
                if ev_type == "token":
                    yield "token", {"delta": chunk.get("delta", "")}
                elif ev_type == "replace":
                    yield "replace", {"answer": chunk.get("answer", "")}
                elif ev_type == "guardrail_retry":
                    yield "guardrail_retry", {"reason": chunk.get("reason", "")}
            elif stream_mode == "updates" and isinstance(chunk, dict):
                for node_name, node_out in chunk.items():
                    if not isinstance(node_out, dict):
                        continue
                    steps = node_out.get("node_trace") or []
                    last_step = steps[-1] if steps else {"node": node_name, "duration_ms": 0.0}
                    yield "node_step", last_step
                    if node_name == "retrieve_and_rerank":
                        yield "retrieval", {
                            "retrieved_count": len(node_out.get("chunks") or []),
                            "retrieval_ms": node_out.get("retrieval_ms", 0.0),
                            "rerank_ms": node_out.get("rerank_ms", 0.0),
                        }

        snapshot = self.graph.get_state(config)
        total_ms = (time.perf_counter() - t0) * 1000.0
        response = self._state_to_response(
            snapshot.values,
            thread_id=thread_id,
            total_ms=total_ms,
        )
        yield "done", response.model_dump()
