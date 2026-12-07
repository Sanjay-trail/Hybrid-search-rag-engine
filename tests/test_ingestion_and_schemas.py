"""Unit tests for table-aware PDF ingestion metadata and Pydantic v2 schemas."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ingestion import extract_pdf_chunks
from backend.app.schemas import (
    ChunkMetadata,
    DocumentChunk,
    GuardrailReport,
    QueryRequest,
    StageLatenciesMs,
)


def test_ingestion_extracts_tables_and_metadata(tmp_path: Path) -> None:
    from scripts.prepare_sample_docs import create_enterprise_spec_pdf

    pdf_path = tmp_path / "sample_spec.pdf"
    create_enterprise_spec_pdf(pdf_path)

    chunks, info, backend = extract_pdf_chunks(pdf_path, use_docling=False)
    assert backend == "pymupdf"
    assert info.filename == "sample_spec.pdf"
    assert info.pages == 4
    assert info.table_chunks == 4
    assert info.total_chunks >= 8

    table_chunks = [c for c in chunks if c.metadata.chunk_type == "table"]
    assert len(table_chunks) == 4
    for tc in table_chunks:
        assert tc.metadata.source_doc == "sample_spec.pdf"
        assert 1 <= tc.metadata.page <= 4
        assert tc.metadata.section != ""
        assert "| --- |" in tc.text

    all_table_text = "\n".join(tc.text for tc in table_chunks)
    assert "ERR-4012" in all_table_text
    assert "Backoff 15s" in all_table_text
    assert "99.95%" in all_table_text
    assert "$15.4M" in all_table_text


def test_pydantic_schemas_validation() -> None:
    meta = ChunkMetadata(
        source_doc="spec.pdf",
        page=2,
        section="2. Error Codes",
        chunk_type="table",
        chunk_index=3,
    )
    chunk = DocumentChunk(chunk_id="spec__p2__c3", text="| Code | HTTP |", metadata=meta)
    assert chunk.metadata.page == 2

    req = QueryRequest(query="What is ERR-4012?", mode="hybrid_rerank", top_k=4, stream=True)
    assert req.mode == "hybrid_rerank"

    with pytest.raises(ValidationError):
        ChunkMetadata(source_doc="spec.pdf", page=0)

    with pytest.raises(ValidationError):
        QueryRequest(query="", mode="hybrid_rerank")

    with pytest.raises(ValidationError):
        GuardrailReport(status="verified", groundedness_score=1.5)

    lat = StageLatenciesMs(retrieval_ms=10.2, rerank_ms=42.1, generation_ms=120.0, total_ms=172.3)
    assert lat.total_ms == 172.3


def test_ingestion_preserves_bold_cover_page_authors(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "cover_only.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "A PROJECT REPORT", fontsize=16, fontname="hebo")
    page.insert_text((72, 140), "Submitted by", fontsize=13, fontname="hebo")
    page.insert_text((72, 175), "SANJAY.R [REGISTER NO:211421104222]", fontsize=13, fontname="hebo")
    doc.save(str(pdf_path))
    doc.close()

    chunks, info, _ = extract_pdf_chunks(pdf_path, use_docling=False)
    assert info.total_chunks >= 1
    combined = "\n".join(c.text for c in chunks)
    assert "SANJAY.R" in combined
    assert "211421104222" in combined
