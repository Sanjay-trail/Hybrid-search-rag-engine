"""Pre-generation relevance guardrails, post-generation citation/claim verification, and 1-retry hallucination resolution."""

from __future__ import annotations

import logging
import re
import time
from typing import Dict, List, Optional, Tuple

from .config import ActiveModelsState, settings
from .generator import GroundedGenerator
from .retrieval import HybridRetriever
from .schemas import (
    Citation,
    GuardrailReport,
    QueryResponse,
    QueryStatus,
    RetrievalMode,
    RetrievedChunk,
    StageLatenciesMs,
    TokenUsage,
)

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[([^,\[\]]+?),\s*Page\s*(\d+)\]")
_CODE_OR_NUM_RE = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d+(?:\.\d+)?%?|[A-Z]+\d+)\b")
_DOC_META_QUERY_RE = re.compile(
    r"\b(who\s+(?:made|created|wrote|built|developed|submitted|guided|supervised)|"
    r"author|authors|creator|creators|submitted\s+by|what\s+is\s+this\s+(?:project|report|document|paper)\s+about|summarize|overview)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with", "does", "do", "can",
    "could", "would", "should", "their", "there", "these", "this", "those", "into",
    "based", "retrieved", "documentation", "document", "page", "section",
    "else", "know", "apart", "just", "said", "told", "tell", "explain", "describe",
    "mention", "mentioned", "please", "give", "more", "details", "info", "information",
    "also", "any", "anything", "something", "everything", "you", "your", "about",
}


def compute_exact_code_overlap(query: str, chunks: List[RetrievedChunk]) -> Tuple[float, bool]:
    """Compute fraction of query codes/numbers present in retrieved chunks.

    Returns (overlap_ratio, has_codes_in_query).
    """
    codes = {m.lower() for m in _CODE_OR_NUM_RE.findall(query)}
    if not codes:
        return 1.0, False
    corpus = " ".join(c.text.lower() for c in chunks)
    hits = sum(1 for c in codes if c in corpus)
    return round(hits / len(codes), 4), True


def compute_lexical_overlap(query: str, chunks: List[RetrievedChunk]) -> float:
    """Compute content-word overlap between query and retrieved chunks."""
    q_words = {
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9_-]{3,}", query)
        if w.lower() not in _STOPWORDS
    }
    if not q_words or not chunks:
        return 0.0
    corpus = " ".join(c.text.lower() for c in chunks)
    hits = sum(1 for w in q_words if w in corpus)
    return round(hits / len(q_words), 4)


def parse_citations(answer: str) -> List[Tuple[str, str, int]]:
    """Extract (raw_label, source_doc, page) tuples from [Doc, Page X] citations."""
    results: List[Tuple[str, str, int]] = []
    for match in _CITATION_RE.finditer(answer):
        doc_name = match.group(1).strip()
        page_num = int(match.group(2))
        results.append((match.group(0), doc_name, page_num))
    return results


def _split_claims(answer: str) -> List[str]:
    """Split generated answer into verifiable claim sentences/lines."""
    claims: List[str] = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("based on the retrieved documentation"):
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        # Split long paragraphs into sentences while keeping citations attached
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", line)
        for p in parts:
            p = p.strip()
            p_without_cites = _CITATION_RE.sub("", p).strip()
            if len(p_without_cites) >= 12:
                claims.append(p)
    return claims


def _is_abstention_text(answer: str) -> bool:
    low = answer.lower()
    abstention_phrases = [
        "do not contain sufficient information",
        "cannot answer this question",
        "not mentioned in the provided",
        "no relevant context was retrieved",
        "insufficient information",
    ]
    return any(p in low for p in abstention_phrases)


def check_pre_generation(
    query: str, chunks: List[RetrievedChunk]
) -> Tuple[bool, Optional[str], Optional[float], float]:
    """Evaluate retrieval confidence before invoking generation.

    Returns (should_proceed, abstention_reason, top_rerank_score, exact_code_overlap).
    """
    if not chunks:
        return False, "low_retrieval_confidence", 0.0, 0.0

    top_chunk = chunks[0]
    top_rerank = top_chunk.rerank_score
    code_overlap, has_codes = compute_exact_code_overlap(query, chunks)
    lex_overlap = compute_lexical_overlap(query, chunks)

    # Reject queries referencing specific error codes / numbers missing from top chunks
    if has_codes and code_overlap == 0.0:
        if top_rerank is None or top_rerank < 0.5:
            return False, "low_retrieval_confidence", top_rerank, code_overlap

    if top_rerank is not None:
        is_meta_query = bool(_DOC_META_QUERY_RE.search(query))
        entity_or_meta_pass = (
            is_meta_query
            or (top_rerank >= 0.001 and lex_overlap >= 0.50)
            or (top_rerank >= 0.005 and lex_overlap >= 0.35)
        )
        if top_rerank < settings.MIN_RERANK_SCORE and not entity_or_meta_pass:
            return False, "low_retrieval_confidence", top_rerank, code_overlap
        if settings.MIN_EXACT_CODE_OVERLAP > 0 and has_codes and code_overlap < settings.MIN_EXACT_CODE_OVERLAP:
            return False, "low_retrieval_confidence", top_rerank, code_overlap
    else:
        # Fallback check for dense_only / hybrid_rrf modes without cross-encoder scores
        top_dense = top_chunk.dense_score or 0.0
        if top_dense < 0.35 and lex_overlap < 0.25:
            return False, "low_retrieval_confidence", None, code_overlap

    return True, None, top_rerank, code_overlap


def verify_post_generation(
    answer: str,
    chunks: List[RetrievedChunk],
    generator: Optional[GroundedGenerator] = None,
) -> Tuple[float, List[str], List[str], List[Citation], List[str]]:
    """Verify inline citations and claim-level groundedness against retrieved chunks.

    Returns (groundedness_score, unsupported_claims, invalid_citations, verified_citations, supported_claims).
    """
    if _is_abstention_text(answer):
        return 1.0, [], [], [], []

    # Build lookup by (normalized_doc, page)
    chunk_lookup: Dict[Tuple[str, int], RetrievedChunk] = {}
    for ch in chunks:
        key = (ch.metadata.source_doc.lower(), ch.metadata.page)
        chunk_lookup.setdefault(key, ch)

    parsed = parse_citations(answer)
    invalid_citations: List[str] = []
    verified_citations: List[Citation] = []
    seen_cite_keys: set[Tuple[str, int]] = set()

    for raw_label, doc_name, page_num in parsed:
        key = (doc_name.lower(), page_num)
        matched_chunk = chunk_lookup.get(key)
        if matched_chunk is None:
            # Also allow basename match if path prefix was included
            base_key = (doc_name.split("/")[-1].split("\\")[-1].lower(), page_num)
            matched_chunk = chunk_lookup.get(base_key)

        if matched_chunk is None:
            if raw_label not in invalid_citations:
                invalid_citations.append(raw_label)
        elif key not in seen_cite_keys:
            seen_cite_keys.add(key)
            verified_citations.append(
                Citation(
                    label=f"[{matched_chunk.metadata.source_doc}, Page {matched_chunk.metadata.page}]",
                    source_doc=matched_chunk.metadata.source_doc,
                    page=matched_chunk.metadata.page,
                    section=matched_chunk.metadata.section,
                    chunk_type=matched_chunk.metadata.chunk_type,
                    chunk_id=matched_chunk.chunk_id,
                    excerpt=matched_chunk.text[:380],
                    rerank_score=matched_chunk.rerank_score,
                    verified_in_context=True,
                )
            )

    # Claim-level groundedness verification
    claims = _split_claims(answer)
    if not claims:
        score = 0.0 if invalid_citations else 1.0
        return score, [], invalid_citations, verified_citations, []

    all_chunk_corpus = " ".join(c.text.lower() for c in chunks)
    supported_claims: List[str] = []
    unsupported_claims: List[str] = []

    for claim in claims:
        claim_clean = _CITATION_RE.sub("", claim).strip()
        claim_cites = parse_citations(claim)
        # Check whether citations in this claim are valid
        claim_has_invalid_cite = any(
            (d.lower(), p) not in chunk_lookup for _, d, p in claim_cites
        )
        if claim_has_invalid_cite:
            unsupported_claims.append(claim)
            continue

        # Scope verification to cited chunks if present, else all retrieved chunks
        if claim_cites:
            scoped_texts = [
                chunk_lookup[(d.lower(), p)].text.lower()
                for _, d, p in claim_cites
                if (d.lower(), p) in chunk_lookup
            ]
            target_corpus = " ".join(scoped_texts) if scoped_texts else all_chunk_corpus
        else:
            target_corpus = all_chunk_corpus

        # 1. Exact numeric/code preservation check against retrieved context
        claim_codes = {m.lower() for m in _CODE_OR_NUM_RE.findall(claim_clean)}
        missing_codes = [c for c in claim_codes if c not in target_corpus and c not in all_chunk_corpus]
        if missing_codes:
            unsupported_claims.append(claim)
            continue

        # 2. Content-word lexical/NLI overlap check (supports natural LLM paraphrasing)
        words = [
            w.lower()
            for w in re.findall(r"[a-zA-Z0-9_-]{3,}", claim_clean)
            if w.lower() not in _STOPWORDS
        ]
        if words:
            overlap_target = sum(1 for w in words if w in target_corpus) / len(words)
            overlap_all = sum(1 for w in words if w in all_chunk_corpus) / len(words)
            overlap = max(overlap_target, overlap_all)
        else:
            overlap = 1.0

        # Require citation and sufficient lexical grounding
        if overlap >= 0.25 and (len(claim_cites) > 0 or len(verified_citations) > 0):
            supported_claims.append(claim)
        else:
            unsupported_claims.append(claim)

    det_score = len(supported_claims) / len(claims)
    if invalid_citations:
        det_score = max(0.0, det_score - 0.15 * len(invalid_citations))

    # Optional LLM-as-a-judge verification when an LLM daemon is active
    if generator is not None and generator.models_state.llm_available:
        ctx_preview = "\n\n".join(
            f"[{c.metadata.source_doc}, Page {c.metadata.page}] {c.text[:500]}"
            for c in chunks
        )
        judge_prompt = (
            f"Context:\n{ctx_preview}\n\n"
            f"Answer:\n{answer}\n\n"
            'Return JSON: {"groundedness_score": <float 0..1>, "unsupported_claims": [<string>]}.'
        )
        judge_res = generator.judge_json(judge_prompt)
        if judge_res and isinstance(judge_res.get("groundedness_score"), (int, float)):
            llm_score = max(0.0, min(1.0, float(judge_res["groundedness_score"])))
            llm_unsupported = [
                str(x) for x in judge_res.get("unsupported_claims", []) if str(x).strip()
            ]
            # Combine deterministic citation/number audit with LLM semantic judge
            det_score = round(min(det_score, llm_score), 4)
            for uc in llm_unsupported:
                if uc not in unsupported_claims:
                    unsupported_claims.append(uc)

    return (
        round(det_score, 4),
        unsupported_claims,
        invalid_citations,
        verified_citations,
        supported_claims,
    )


def run_guarded_rag_pipeline(
    *,
    query: str,
    mode: RetrievalMode,
    top_k: int,
    retriever: HybridRetriever,
    generator: GroundedGenerator,
    models_state: ActiveModelsState,
) -> QueryResponse:
    """Execute end-to-end retrieval, pre-gen guardrail, generation, verification, and 1-retry resolution."""
    t_total_start = time.perf_counter()

    # 1. Retrieval + optional Cross-Encoder Reranking
    chunks, retrieval_ms, rerank_ms = retriever.retrieve(
        query, mode=mode, top_k=top_k
    )

    # 2. Pre-Generation Relevance Guardrail
    t_guard_start = time.perf_counter()
    should_proceed, abstain_reason, top_rerank, code_overlap = check_pre_generation(
        query, chunks
    )
    if not should_proceed:
        guard_ms = round((time.perf_counter() - t_guard_start) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        abstain_msg = (
            "Abstained: The indexed documents do not contain sufficiently confident "
            "evidence to answer this query without speculation."
        )
        return QueryResponse(
            query=query,
            answer=abstain_msg,
            mode=mode,
            status="abstained",
            citations=[],
            retrieved_chunks=chunks,
            guardrails=GuardrailReport(
                status="abstained",
                reason=abstain_reason or "low_retrieval_confidence",
                top_rerank_score=top_rerank,
                exact_code_overlap=code_overlap,
                groundedness_score=1.0,
                unsupported_claims=[],
                invalid_citations=[],
                resolution_applied=False,
                retry_count=0,
            ),
            latencies_ms=StageLatenciesMs(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=0.0,
                guardrail_ms=guard_ms,
                total_ms=total_ms,
            ),
            token_usage=TokenUsage(),
            active_models={
                "embedding": retriever.active_embedding_model,
                "reranker": retriever.active_reranker_model,
                "generator": models_state.generator_model,
                "guardrail": models_state.guardrail_model,
            },
        )

    # 3. Initial Grounded Generation
    answer, usage, generation_ms = generator.generate(query, chunks, strict_mode=False)

    # 4. Post-Generation Groundedness & Citation Verification
    (
        grounded_score,
        unsupported_claims,
        invalid_citations,
        verified_citations,
        supported_claims,
    ) = verify_post_generation(answer, chunks, generator=generator)

    status: QueryStatus = "verified"
    resolution_applied = False
    retry_count = 0

    # 5. Hallucination Resolution Loop (Max 1 Retry)
    needs_retry = (
        grounded_score < settings.GROUNDEDNESS_THRESHOLD
        or len(unsupported_claims) > 0
        or len(invalid_citations) > 0
    )

    if needs_retry and settings.MAX_HALLUCINATION_RETRIES > 0:
        retry_count = 1
        resolution_applied = True
        wider_top_k = max(top_k, settings.RETRY_RERANK_TOP_N)
        retry_chunks, ret2_ms, rr2_ms = retriever.retrieve(
            query, mode=mode, top_k=wider_top_k
        )
        retrieval_ms = round(retrieval_ms + ret2_ms, 2)
        rerank_ms = round(rerank_ms + rr2_ms, 2)

        retry_answer, retry_usage, gen2_ms = generator.generate(
            query, retry_chunks, strict_mode=True
        )
        generation_ms = round(generation_ms + gen2_ms, 2)
        usage = TokenUsage(
            prompt_tokens=usage.prompt_tokens + retry_usage.prompt_tokens,
            completion_tokens=usage.completion_tokens + retry_usage.completion_tokens,
            total_tokens=usage.total_tokens + retry_usage.total_tokens,
        )

        (
            grounded_score,
            unsupported_claims,
            invalid_citations,
            verified_citations,
            supported_claims,
        ) = verify_post_generation(retry_answer, retry_chunks, generator=generator)
        chunks = retry_chunks
        answer = retry_answer

        if (
            grounded_score >= settings.GROUNDEDNESS_THRESHOLD
            and not unsupported_claims
            and not invalid_citations
        ):
            status = "resolved_via_retry"
        else:
            # Strip / isolate unsupported claims
            if supported_claims:
                answer = (
                    "Verified excerpts after hallucination filtering:\n"
                    + "\n".join(f"- {c}" for c in supported_claims)
                )
                status = "partially_grounded"
            else:
                answer = (
                    "Abstained after verification retry: generated claims could not be "
                    "sufficiently grounded in the retrieved document chunks."
                )
                status = "abstained"
                verified_citations = []

    guard_ms = round((time.perf_counter() - t_guard_start) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    return QueryResponse(
        query=query,
        answer=answer,
        mode=mode,
        status=status,
        citations=verified_citations,
        retrieved_chunks=chunks,
        guardrails=GuardrailReport(
            status=status,
            reason="hallucination_resolution_applied" if resolution_applied else None,
            top_rerank_score=chunks[0].rerank_score if chunks else top_rerank,
            exact_code_overlap=code_overlap,
            groundedness_score=grounded_score,
            unsupported_claims=unsupported_claims,
            invalid_citations=invalid_citations,
            resolution_applied=resolution_applied,
            retry_count=retry_count,
        ),
        latencies_ms=StageLatenciesMs(
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            guardrail_ms=guard_ms,
            total_ms=total_ms,
        ),
        token_usage=usage,
        active_models={
            "embedding": retriever.active_embedding_model,
            "reranker": retriever.active_reranker_model,
            "generator": models_state.generator_model,
            "guardrail": models_state.guardrail_model,
        },
    )
