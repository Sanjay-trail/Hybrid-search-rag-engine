"""Hybrid retrieval engine: ChromaDB dense vectors + BM25 + RRF + CrossEncoder reranking."""

from __future__ import annotations

import logging
import pickle
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import settings
from .schemas import (
    ChunkMetadata,
    DocumentChunk,
    IngestedDocumentInfo,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_./][a-zA-Z0-9]+)*")
_DOC_META_QUERY_RE = re.compile(
    r"\b(who\s+(?:made|created|wrote|built|developed|submitted|guided|supervised)|"
    r"author|authors|creator|creators|submitted\s+by|college|university|department|"
    r"title\s+of|what\s+is\s+this\s+(?:project|report|document|paper)\s+about|summarize|overview)\b",
    re.IGNORECASE,
)


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text while preserving technical codes, hyphens, and numeric identifiers."""
    tokens: List[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if any(sep in tok for sep in ("-", "_", ".", "/")):
            parts = [p for p in re.split(r"[-_./]", tok) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def compute_rrf_scores(
    dense_ids: List[str],
    bm25_ids: List[str],
    k: int = 60,
) -> Dict[str, float]:
    """Compute Reciprocal Rank Fusion scores: sum(1 / (k + rank)) across rankings."""
    scores: Dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    """Persistent ChromaDB + BM25 + RRF + Cross-Encoder Reranking retrieval engine."""

    COLLECTION_NAME = "enterprise_rag_chunks"

    def __init__(
        self,
        chroma_dir: Optional[Path] = None,
        bm25_path: Optional[Path] = None,
        embedding_model_name: Optional[str] = None,
        reranker_model_name: Optional[str] = None,
        load_models: bool = True,
    ) -> None:
        self.chroma_dir = chroma_dir or settings.chroma_dir_path
        self.bm25_path = bm25_path or settings.bm25_index_path
        self.requested_embedding_model = embedding_model_name or settings.EMBEDDING_MODEL
        self.requested_reranker_model = reranker_model_name or settings.RERANKER_MODEL

        self.active_embedding_model = self.requested_embedding_model
        self.active_reranker_model = self.requested_reranker_model

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self._embedder: Optional[SentenceTransformer] = None
        self._reranker: Optional[CrossEncoder] = None

        self._chunks_by_id: Dict[str, DocumentChunk] = {}
        self._bm25_ids: List[str] = []
        self._bm25: Optional[BM25Okapi] = None

        if load_models:
            self._ensure_embedder()
            self._ensure_reranker()

        self._load_bm25_index()

    def _ensure_embedder(self) -> SentenceTransformer:
        if self._embedder is not None:
            return self._embedder
        try:
            self._embedder = SentenceTransformer(self.requested_embedding_model)
            self.active_embedding_model = self.requested_embedding_model
        except Exception as exc:
            logger.warning(
                "Failed loading primary embedding model %s (%s); falling back to %s",
                self.requested_embedding_model,
                exc,
                settings.EMBEDDING_FALLBACK_MODEL,
            )
            self._embedder = SentenceTransformer(settings.EMBEDDING_FALLBACK_MODEL)
            self.active_embedding_model = settings.EMBEDDING_FALLBACK_MODEL
        return self._embedder

    def _ensure_reranker(self) -> Optional[CrossEncoder]:
        if self._reranker is not None:
            return self._reranker
        try:
            self._reranker = CrossEncoder(self.requested_reranker_model)
            self.active_reranker_model = self.requested_reranker_model
        except Exception as exc:
            logger.warning(
                "Failed loading reranker %s (%s); reranking will fall back to RRF ordering.",
                self.requested_reranker_model,
                exc,
            )
            self._reranker = None
            self.active_reranker_model = "none (fallback)"
        return self._reranker

    def _load_bm25_index(self) -> None:
        if not self.bm25_path.exists():
            return
        try:
            with self.bm25_path.open("rb") as f:
                payload = pickle.load(f)
            self._bm25 = payload["bm25"]
            self._bm25_ids = payload["ids"]
            raw_chunks = payload["chunks"]
            self._chunks_by_id = {
                cid: DocumentChunk.model_validate(data) for cid, data in raw_chunks.items()
            }
        except Exception as exc:
            logger.warning("Failed loading BM25 index from %s: %s", self.bm25_path, exc)

    def _save_bm25_index(self) -> None:
        payload = {
            "bm25": self._bm25,
            "ids": self._bm25_ids,
            "chunks": {cid: c.model_dump() for cid, c in self._chunks_by_id.items()},
        }
        with self.bm25_path.open("wb") as f:
            pickle.dump(payload, f)

    @property
    def indexed_count(self) -> int:
        if self._chunks_by_id:
            return len(self._chunks_by_id)
        try:
            return int(self.collection.count())
        except Exception:
            return 0

    @property
    def indexed_documents(self) -> List[str]:
        if self._chunks_by_id:
            return sorted({c.metadata.source_doc for c in self._chunks_by_id.values()})
        try:
            res = self.collection.get(include=["metadatas"])
            metas = res.get("metadatas") or []
            return sorted({str(m.get("source_doc")) for m in metas if m and m.get("source_doc")})
        except Exception:
            return []

    def _encode_texts(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        embedder = self._ensure_embedder()
        if is_query and "bge-" in self.active_embedding_model.lower():
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def _rebuild_bm25_from_cache(self) -> None:
        """Rebuild and persist BM25 index from the current in-memory chunk store."""
        all_chunks = list(self._chunks_by_id.values())
        if not all_chunks:
            self._bm25 = None
            self._bm25_ids = []
            self._save_bm25_index()
            return
        ids = [c.chunk_id for c in all_chunks]
        docs = [c.text for c in all_chunks]
        tokenized_corpus = [tokenize_for_bm25(d) for d in docs]
        self._bm25_ids = ids
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._save_bm25_index()

    def _remove_doc_chunks(self, source_doc: str) -> int:
        """Remove all chunks belonging to a single source_doc from ChromaDB and cache."""
        stale_ids = [
            cid
            for cid, ch in self._chunks_by_id.items()
            if ch.metadata.source_doc == source_doc
        ]
        try:
            res = self.collection.get(where={"source_doc": source_doc}, include=[])
            chroma_ids = res.get("ids") or []
        except Exception:
            chroma_ids = []

        all_remove_ids = sorted(set(stale_ids) | set(chroma_ids))
        if all_remove_ids:
            try:
                self.collection.delete(ids=all_remove_ids)
            except Exception as exc:
                logger.warning("Failed deleting chunks for %s from ChromaDB: %s", source_doc, exc)
            for cid in all_remove_ids:
                self._chunks_by_id.pop(cid, None)
        return len(all_remove_ids)

    def get_document_summaries(self) -> List[IngestedDocumentInfo]:
        """Return per-document page and chunk counts across the active knowledge base."""
        stats: Dict[str, Dict[str, int]] = {}
        chunks_iter = list(self._chunks_by_id.values())
        if not chunks_iter and self.indexed_count > 0:
            try:
                res = self.collection.get(include=["metadatas"])
                for meta in res.get("metadatas") or []:
                    if not meta:
                        continue
                    fname = str(meta.get("source_doc", "unknown.pdf"))
                    entry = stats.setdefault(
                        fname, {"pages": 0, "total_chunks": 0, "table_chunks": 0, "text_chunks": 0}
                    )
                    entry["pages"] = max(entry["pages"], int(meta.get("page", 1)))
                    entry["total_chunks"] += 1
                    if str(meta.get("chunk_type", "text")) == "table":
                        entry["table_chunks"] += 1
                    else:
                        entry["text_chunks"] += 1
            except Exception:
                pass
        else:
            for ch in chunks_iter:
                fname = ch.metadata.source_doc
                entry = stats.setdefault(
                    fname, {"pages": 0, "total_chunks": 0, "table_chunks": 0, "text_chunks": 0}
                )
                entry["pages"] = max(entry["pages"], ch.metadata.page)
                entry["total_chunks"] += 1
                if ch.metadata.chunk_type == "table":
                    entry["table_chunks"] += 1
                else:
                    entry["text_chunks"] += 1

        return [
            IngestedDocumentInfo(
                filename=fname,
                pages=vals["pages"],
                total_chunks=vals["total_chunks"],
                table_chunks=vals["table_chunks"],
                text_chunks=vals["text_chunks"],
            )
            for fname, vals in sorted(stats.items())
        ]

    def upsert_document_chunks(self, source_doc: str, chunks: List[DocumentChunk]) -> int:
        """Replace chunks for one document while retaining all other indexed documents."""
        self._remove_doc_chunks(source_doc)
        if chunks:
            for c in chunks:
                self._chunks_by_id[c.chunk_id] = c
            batch_size = 32
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                b_ids = [c.chunk_id for c in batch]
                b_docs = [c.text for c in batch]
                b_metas = [c.metadata.model_dump() for c in batch]
                b_embs = self._encode_texts(b_docs, is_query=False)
                self.collection.upsert(
                    ids=b_ids,
                    embeddings=b_embs,
                    documents=b_docs,
                    metadatas=b_metas,
                )
        self._rebuild_bm25_from_cache()
        return len(self._chunks_by_id)

    def delete_document(self, source_doc: str) -> int:
        """Delete a single document's chunks from ChromaDB and BM25 without touching others."""
        removed = self._remove_doc_chunks(source_doc)
        if removed > 0:
            self._rebuild_bm25_from_cache()
        return removed

    def index_chunks(self, chunks: List[DocumentChunk], rebuild: bool = False) -> int:
        """Index DocumentChunks into both ChromaDB and BM25.

        When rebuild=False, existing documents not in `chunks` are retained and any
        re-ingested document replaces only its own previous chunks.
        """
        if rebuild:
            try:
                self.client.delete_collection(self.COLLECTION_NAME)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            self._chunks_by_id = {}

        if not chunks:
            if rebuild:
                self._rebuild_bm25_from_cache()
            return len(self._chunks_by_id)

        if not rebuild:
            for doc_name in {c.metadata.source_doc for c in chunks}:
                self._remove_doc_chunks(doc_name)

        for c in chunks:
            self._chunks_by_id[c.chunk_id] = c

        # Embed and upsert new/updated chunks in batches
        batch_size = 32
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            b_ids = [c.chunk_id for c in batch]
            b_docs = [c.text for c in batch]
            b_metas = [c.metadata.model_dump() for c in batch]
            b_embs = self._encode_texts(b_docs, is_query=False)
            self.collection.upsert(
                ids=b_ids,
                embeddings=b_embs,
                documents=b_docs,
                metadatas=b_metas,
            )

        self._rebuild_bm25_from_cache()
        return len(self._chunks_by_id)

    def _get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        if chunk_id in self._chunks_by_id:
            return self._chunks_by_id[chunk_id]
        try:
            res = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
            if res and res.get("ids"):
                meta = (res["metadatas"] or [{}])[0] or {}
                txt = (res["documents"] or [""])[0] or ""
                chunk = DocumentChunk(
                    chunk_id=chunk_id,
                    text=txt,
                    metadata=ChunkMetadata(
                        source_doc=str(meta.get("source_doc", "unknown.pdf")),
                        page=int(meta.get("page", 1)),
                        section=str(meta.get("section", "General")),
                        chunk_type=str(meta.get("chunk_type", "text")),  # type: ignore[arg-type]
                        chunk_index=int(meta.get("chunk_index", 0)),
                    ),
                )
                self._chunks_by_id[chunk_id] = chunk
                return chunk
        except Exception:
            pass
        return None

    def _dense_search(self, query: str, n_results: int) -> List[Tuple[str, float]]:
        total = self.indexed_count
        if total == 0:
            return []
        k = min(n_results, total)
        q_emb = self._encode_texts([query], is_query=True)
        res = self.collection.query(
            query_embeddings=q_emb,
            n_results=k,
            include=["distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        results: List[Tuple[str, float]] = []
        for cid, dist in zip(ids, dists):
            sim = max(0.0, 1.0 - float(dist))
            results.append((cid, sim))
        return results

    def _bm25_search(self, query: str, n_results: int) -> List[Tuple[str, float]]:
        if self._bm25 is None or not self._bm25_ids:
            return []
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda idx: scores[idx], reverse=True
        )[:n_results]
        results = [
            (self._bm25_ids[idx], float(scores[idx]))
            for idx in ranked_indices
            if scores[idx] > 0.0
        ]
        # Compound-term fallback (e.g., "myopathy" matching "cardiomyopathy")
        long_tokens = [t for t in tokens if len(t) >= 5]
        if long_tokens and len(results) < n_results:
            existing = {cid for cid, _ in results}
            for cid, ch in self._chunks_by_id.items():
                if cid in existing:
                    continue
                low = ch.text.lower()
                hits = sum(1 for t in long_tokens if t in low)
                if hits > 0:
                    results.append((cid, 0.5 * hits))
                    if len(results) >= n_results:
                        break
        return results

    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_n: int
    ) -> List[RetrievedChunk]:
        """Rerank candidate chunks using the cross-encoder model."""
        if not candidates:
            return []
        reranker = self._ensure_reranker()
        if reranker is None:
            return candidates[:top_n]

        pairs = [(query, c.text) for c in candidates]
        raw_scores = reranker.predict(pairs)
        scored: List[RetrievedChunk] = []
        for chunk, score in zip(candidates, raw_scores):
            scored.append(
                chunk.model_copy(update={"rerank_score": round(float(score), 6)})
            )
        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        reranked = []
        for rank, item in enumerate(scored[:top_n], start=1):
            reranked.append(item.model_copy(update={"retrieval_rank": rank}))
        return reranked

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid_rerank",
        top_k: int = 4,
        candidates_k: Optional[int] = None,
    ) -> Tuple[List[RetrievedChunk], float, float]:
        """Retrieve chunks using dense_only, hybrid_rrf, or hybrid_rerank.

        Returns (retrieved_chunks, retrieval_ms, rerank_ms).
        """
        t_ret_start = time.perf_counter()
        cand_k = candidates_k or settings.RETRIEVAL_CANDIDATES

        if self.indexed_count == 0:
            return [], 0.0, 0.0

        if mode == "dense_only":
            dense_hits = self._dense_search(query, top_k)
            retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0
            results: List[RetrievedChunk] = []
            for rank, (cid, sim) in enumerate(dense_hits, start=1):
                chunk = self._get_chunk(cid)
                if chunk is None:
                    continue
                results.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        metadata=chunk.metadata,
                        dense_score=round(sim, 6),
                        retrieval_rank=rank,
                    )
                )
            return results, round(retrieval_ms, 2), 0.0

        # Hybrid RRF (used by both hybrid_rrf and hybrid_rerank)
        dense_hits = self._dense_search(query, cand_k)
        bm25_hits = self._bm25_search(query, cand_k)

        dense_map = {cid: score for cid, score in dense_hits}
        bm25_map = {cid: score for cid, score in bm25_hits}
        rrf_map = compute_rrf_scores(
            [cid for cid, _ in dense_hits],
            [cid for cid, _ in bm25_hits],
            k=settings.RRF_K,
        )

        sorted_ids = sorted(rrf_map.keys(), key=lambda cid: rrf_map[cid], reverse=True)
        if _DOC_META_QUERY_RE.search(query) and self._chunks_by_id:
            # Ensure front-matter / cover pages (pages 1-2) are in the candidate pool for authorship/overview queries
            front_ids = [
                cid
                for cid, ch in self._chunks_by_id.items()
                if ch.metadata.page <= 2
            ][:4]
            for fid in front_ids:
                if fid not in sorted_ids[:cand_k]:
                    sorted_ids.insert(0, fid)
                    rrf_map.setdefault(fid, 0.01)

        pool_limit = top_k if mode == "hybrid_rrf" else cand_k

        candidates: List[RetrievedChunk] = []
        for rank, cid in enumerate(sorted_ids[:pool_limit], start=1):
            chunk = self._get_chunk(cid)
            if chunk is None:
                continue
            candidates.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    dense_score=round(dense_map[cid], 6) if cid in dense_map else None,
                    bm25_score=round(bm25_map[cid], 6) if cid in bm25_map else None,
                    rrf_score=round(rrf_map[cid], 6),
                    retrieval_rank=rank,
                )
            )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        if mode == "hybrid_rrf":
            return candidates[:top_k], round(retrieval_ms, 2), 0.0

        # hybrid_rerank
        t_rerank_start = time.perf_counter()
        reranked = self.rerank(query, candidates, top_n=top_k)
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
        return reranked, round(retrieval_ms, 2), round(rerank_ms, 2)


try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    class LangChainHybridRetriever(BaseRetriever):
        """LangChain BaseRetriever adapter around HybridRetriever (Dense + BM25 + RRF + Rerank)."""

        hybrid_retriever: object
        mode: str = "hybrid_rerank"
        top_k: int = 4

        def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: Optional[CallbackManagerForRetrieverRun] = None,
        ) -> List[Document]:
            chunks, _, _ = self.hybrid_retriever.retrieve(  # type: ignore[attr-defined]
                query, mode=self.mode, top_k=self.top_k
            )
            docs: List[Document] = []
            for ch in chunks:
                meta = ch.metadata.model_dump()
                meta.update(
                    {
                        "chunk_id": ch.chunk_id,
                        "dense_score": ch.dense_score,
                        "bm25_score": ch.bm25_score,
                        "rrf_score": ch.rrf_score,
                        "rerank_score": ch.rerank_score,
                        "retrieval_rank": ch.retrieval_rank,
                    }
                )
                docs.append(Document(page_content=ch.text, metadata=meta))
            return docs

except ImportError:  # pragma: no cover
    LangChainHybridRetriever = None  # type: ignore[assignment,misc]
