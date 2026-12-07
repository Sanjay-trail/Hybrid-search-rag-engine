"""CLI script to ingest sample PDFs into ChromaDB and BM25 index."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import settings
from backend.app.ingestion import ingest_directory
from backend.app.retrieval import HybridRetriever


def main() -> None:
    t0 = time.perf_counter()
    docs_dir = settings.sample_docs_path
    if not docs_dir.exists() or not list(docs_dir.glob("*.pdf")):
        from scripts.prepare_sample_docs import prepare_sample_docs
        prepare_sample_docs(docs_dir)

    chunks, infos, backend = ingest_directory(docs_dir)
    retriever = HybridRetriever(
        chroma_dir=settings.chroma_dir_path,
        bm25_path=settings.bm25_index_path,
        load_models=True,
    )
    total = retriever.index_chunks(chunks, rebuild=True)
    elapsed = time.perf_counter() - t0

    print(f"Ingestion backend: {backend}")
    print(f"Embedding model:   {retriever.active_embedding_model}")
    print(f"Reranker model:    {retriever.active_reranker_model}")
    print(f"Total indexed:     {total} chunks in {elapsed:.2f}s")
    for info in infos:
        print(
            f"  - {info.filename}: {info.pages} pages, "
            f"{info.total_chunks} chunks ({info.table_chunks} tables, {info.text_chunks} prose)"
        )


if __name__ == "__main__":
    main()
