"""Table-aware PDF ingestion using docling with PyMuPDF (fitz) fallback."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf  # PyMuPDF

from .config import settings
from .schemas import ChunkMetadata, DocumentChunk, IngestedDocumentInfo

logger = logging.getLogger(__name__)

_HEADING_PATTERN = re.compile(
    r"^(?:(?:\d+\.)+\d*\s+[A-Z]|Section\s+\d+|SECTION\s+\d+|Chapter\s+\d+|APPENDIX\s+[A-Z]|\d+\.\s+[A-Z])"
)


def _clean_cell(val: Optional[str]) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip().replace("|", "\\|")


def _rows_to_markdown_table(rows: List[List[Optional[str]]]) -> str:
    """Convert extracted table rows into a valid GitHub-flavored Markdown table."""
    cleaned_rows: List[List[str]] = []
    for row in rows:
        cleaned = [_clean_cell(c) for c in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    if not cleaned_rows:
        return ""

    num_cols = max(len(r) for r in cleaned_rows)
    normalized = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]

    header = normalized[0]
    separator = ["---"] * num_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _split_large_markdown_table(
    md_table: str, max_chars: int, section: str
) -> List[str]:
    """Split oversized Markdown tables by row groups while preserving headers."""
    lines = [ln for ln in md_table.splitlines() if ln.strip()]
    if len(lines) <= 3 or len(md_table) <= max_chars:
        return [f"Section: {section}\n{md_table}"] if md_table else []

    header = lines[:2]
    body_rows = lines[2:]
    chunks: List[str] = []
    current_rows: List[str] = []
    current_len = len("\n".join(header)) + len(section) + 16

    for row in body_rows:
        if current_rows and current_len + len(row) + 1 > max_chars:
            body = "\n".join(header + current_rows)
            chunks.append(f"Section: {section}\n{body}")
            current_rows = [row]
            current_len = len("\n".join(header)) + len(row) + len(section) + 16
        else:
            current_rows.append(row)
            current_len += len(row) + 1

    if current_rows:
        body = "\n".join(header + current_rows)
        chunks.append(f"Section: {section}\n{body}")
    return chunks


def _chunk_text_blocks(
    text: str, chunk_size: int, chunk_overlap: int
) -> List[str]:
    """Split prose text along paragraph/sentence boundaries with overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if buf and len(buf) + len(sent) + 1 > chunk_size:
                    chunks.append(buf.strip())
                    tail = buf[-chunk_overlap:] if chunk_overlap > 0 else ""
                    buf = (tail + " " + sent).strip()
                else:
                    buf = (buf + " " + sent).strip() if buf else sent
            if buf:
                chunks.append(buf.strip())
        elif current and len(current) + len(para) + 2 > chunk_size:
            chunks.append(current.strip())
            tail = current[-chunk_overlap:] if chunk_overlap > 0 else ""
            current = (tail + "\n\n" + para).strip() if tail else para
        else:
            current = (current + "\n\n" + para).strip() if current else para

    if current:
        chunks.append(current.strip())
    return chunks


def _rects_overlap(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> bool:
    """Return True if two bounding boxes overlap significantly."""
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2])
    y1 = min(b1[3], b2[3])
    if x1 <= x0 or y1 <= y0:
        return False
    inter_area = (x1 - x0) * (y1 - y0)
    b1_area = max((b1[2] - b1[0]) * (b1[3] - b1[1]), 1.0)
    return (inter_area / b1_area) > 0.35


def _detect_heading_from_block(block: dict, body_font_size: float) -> Optional[str]:
    """Heuristically identify section headings from font size or numbering."""
    lines_text: List[str] = []
    max_size = 0.0
    is_bold = False
    for line in block.get("lines", []):
        spans = line.get("spans", [])
        line_str = "".join(s.get("text", "") for s in spans).strip()
        if line_str:
            lines_text.append(line_str)
        for s in spans:
            max_size = max(max_size, float(s.get("size", 0.0)))
            flags = int(s.get("flags", 0))
            if flags & 16 or "Bold" in str(s.get("font", "")):
                is_bold = True
    full_text = " ".join(lines_text).strip()
    if not full_text or len(full_text) > 100 or "\ufffd" in full_text:
        return None
    if full_text[0].islower():
        return None
    if max_size >= body_font_size + 1.5 and len(full_text.split()) <= 12:
        return full_text
    if (
        (is_bold or _HEADING_PATTERN.match(full_text))
        and len(full_text.split()) <= 10
        and not full_text.endswith((".", ",", ";"))
    ):
        return full_text
    return None


def _extract_with_pymupdf(
    pdf_path: Path, chunk_size: int, chunk_overlap: int
) -> Tuple[List[DocumentChunk], int]:
    """Extract Markdown tables and section-tagged prose chunks using PyMuPDF."""
    doc = pymupdf.open(str(pdf_path))
    chunks: List[DocumentChunk] = []
    current_section = "Overview"
    chunk_counter = 0

    try:
        total_pages = len(doc)
        for page_idx in range(total_pages):
            page_num = page_idx + 1
            page = doc[page_idx]

            # 1. Detect structured tables on this page
            table_bboxes: List[Tuple[float, float, float, float]] = []
            page_tables_md: List[Tuple[float, str]] = []
            try:
                finder = page.find_tables()
                for tbl in finder.tables:
                    bbox = tuple(tbl.bbox)  # type: ignore[arg-type]
                    rows = tbl.extract()
                    md_table = _rows_to_markdown_table(rows)
                    if md_table:
                        table_bboxes.append(bbox)
                        page_tables_md.append((bbox[1], md_table))
            except Exception as exc:
                logger.debug("Table detection skipped on %s p.%d: %s", pdf_path.name, page_num, exc)

            # 2. Estimate median body font size on page for heading detection
            page_dict = page.get_text("dict")
            font_sizes: List[float] = []
            for blk in page_dict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if txt:
                            font_sizes.append(float(span.get("size", 10.0)))
            body_font_size = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else 10.0

            # 3. Extract prose blocks outside table bounding boxes, preserving reading order
            prose_segments: List[Tuple[str, str]] = []  # (section, text)
            current_prose_lines: List[str] = []
            section_markers: List[Tuple[float, str]] = [(0.0, current_section)]

            text_blocks = [
                b for b in page_dict.get("blocks", []) if b.get("type") == 0
            ]
            text_blocks.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

            for blk in text_blocks:
                blk_bbox = tuple(blk["bbox"])
                if any(_rects_overlap(blk_bbox, tb) for tb in table_bboxes):
                    continue

                heading = _detect_heading_from_block(blk, body_font_size)
                blk_text_parts = []
                for line in blk.get("lines", []):
                    line_txt = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                    if line_txt:
                        blk_text_parts.append(line_txt)
                blk_text = " ".join(blk_text_parts).strip()
                if not blk_text:
                    continue

                if heading:
                    current_prose_len = sum(len(x) for x in current_prose_lines)
                    # Only start a new segment when the accumulated section already has substantive body text
                    if current_prose_lines and current_prose_len >= 180:
                        prose_segments.append((current_section, "\n\n".join(current_prose_lines)))
                        current_prose_lines = []
                    if current_prose_len < 180 and current_section not in ("Overview", "General"):
                        # Keep the first meaningful page heading rather than overwriting with sub-lines
                        pass
                    else:
                        current_section = heading
                    section_markers.append((float(blk_bbox[1]), heading))
                    current_prose_lines.append(blk_text)
                else:
                    current_prose_lines.append(blk_text)

            if current_prose_lines:
                prose_segments.append((current_section, "\n\n".join(current_prose_lines)))

            # Fallback: if a non-empty page produced neither prose nor tables, index raw page text
            if not prose_segments and not page_tables_md:
                raw_page = page.get_text("text").strip()
                if raw_page:
                    prose_segments.append((current_section, raw_page))

            # Emit prose chunks
            for sec, prose_text in prose_segments:
                for piece in _chunk_text_blocks(prose_text, chunk_size, chunk_overlap):
                    formatted = f"Section: {sec}\n{piece}"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{pdf_path.stem}__p{page_num}__c{chunk_counter}",
                            text=formatted,
                            metadata=ChunkMetadata(
                                source_doc=pdf_path.name,
                                page=page_num,
                                section=sec,
                                chunk_type="text",
                                chunk_index=chunk_counter,
                            ),
                        )
                    )
                    chunk_counter += 1

            # Emit Markdown table chunks tagged with the closest preceding heading
            for table_y, md_table in sorted(page_tables_md, key=lambda x: x[0]):
                table_section = section_markers[0][1]
                for marker_y, marker_sec in section_markers:
                    if marker_y <= table_y + 4.0:
                        table_section = marker_sec
                for tbl_piece in _split_large_markdown_table(
                    md_table, max_chars=max(chunk_size * 2, 1200), section=table_section
                ):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{pdf_path.stem}__p{page_num}__c{chunk_counter}",
                            text=tbl_piece,
                            metadata=ChunkMetadata(
                                source_doc=pdf_path.name,
                                page=page_num,
                                section=table_section,
                                chunk_type="table",
                                chunk_index=chunk_counter,
                            ),
                        )
                    )
                    chunk_counter += 1
    finally:
        doc.close()

    return chunks, total_pages


def _extract_with_docling(
    pdf_path: Path, chunk_size: int, chunk_overlap: int
) -> Tuple[List[DocumentChunk], int]:
    """Extract structured Markdown and tables using IBM docling."""
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    dl_doc = result.document
    total_pages = len(getattr(dl_doc, "pages", {}) or {}) or 1

    chunks: List[DocumentChunk] = []
    chunk_counter = 0
    current_section = "Overview"

    # Iterate through document items with page provenance when available
    for item, _level in dl_doc.iterate_items():
        prov = getattr(item, "prov", None) or []
        page_num = int(prov[0].page_no) if prov else 1
        label = str(getattr(item, "label", "")).lower()

        if "heading" in label or "title" in label:
            heading_txt = getattr(item, "text", "").strip()
            if heading_txt:
                current_section = heading_txt
            continue

        if "table" in label and hasattr(item, "export_to_markdown"):
            md_table = item.export_to_markdown(doc=dl_doc)
            for tbl_piece in _split_large_markdown_table(
                md_table, max_chars=max(chunk_size * 2, 1200), section=current_section
            ):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{pdf_path.stem}__p{page_num}__c{chunk_counter}",
                        text=tbl_piece,
                        metadata=ChunkMetadata(
                            source_doc=pdf_path.name,
                            page=page_num,
                            section=current_section,
                            chunk_type="table",
                            chunk_index=chunk_counter,
                        ),
                    )
                )
                chunk_counter += 1
        else:
            txt = getattr(item, "text", "").strip()
            if txt:
                for piece in _chunk_text_blocks(txt, chunk_size, chunk_overlap):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{pdf_path.stem}__p{page_num}__c{chunk_counter}",
                            text=f"Section: {current_section}\n{piece}",
                            metadata=ChunkMetadata(
                                source_doc=pdf_path.name,
                                page=page_num,
                                section=current_section,
                                chunk_type="text",
                                chunk_index=chunk_counter,
                            ),
                        )
                    )
                    chunk_counter += 1

    if not chunks:
        raise ValueError(f"Docling produced 0 chunks for {pdf_path.name}")
    return chunks, total_pages


def extract_pdf_chunks(
    pdf_path: Path,
    *,
    use_docling: Optional[bool] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Tuple[List[DocumentChunk], IngestedDocumentInfo, str]:
    """Extract chunks from a single PDF using docling (with PyMuPDF fallback)."""
    use_dl = settings.USE_DOCLING if use_docling is None else use_docling
    c_size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
    c_overlap = settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap

    backend_used = "pymupdf"
    chunks: List[DocumentChunk] = []
    pages = 1

    if use_dl:
        try:
            chunks, pages = _extract_with_docling(pdf_path, c_size, c_overlap)
            backend_used = "docling"
        except Exception as exc:
            logger.info("Docling unavailable or fallback triggered for %s: %s", pdf_path.name, exc)
            chunks, pages = _extract_with_pymupdf(pdf_path, c_size, c_overlap)
            backend_used = "pymupdf"
    else:
        chunks, pages = _extract_with_pymupdf(pdf_path, c_size, c_overlap)

    table_count = sum(1 for c in chunks if c.metadata.chunk_type == "table")
    text_count = len(chunks) - table_count
    info = IngestedDocumentInfo(
        filename=pdf_path.name,
        pages=pages,
        total_chunks=len(chunks),
        table_chunks=table_count,
        text_chunks=text_count,
    )
    return chunks, info, backend_used


def ingest_directory(
    directory: Path,
    *,
    use_docling: Optional[bool] = None,
) -> Tuple[List[DocumentChunk], List[IngestedDocumentInfo], str]:
    """Ingest all PDF files in a directory sorted by filename."""
    pdf_files = sorted(directory.glob("*.pdf"))
    all_chunks: List[DocumentChunk] = []
    doc_infos: List[IngestedDocumentInfo] = []
    backends: Dict[str, int] = {}

    for pdf_path in pdf_files:
        chunks, info, backend = extract_pdf_chunks(pdf_path, use_docling=use_docling)
        all_chunks.extend(chunks)
        doc_infos.append(info)
        backends[backend] = backends.get(backend, 0) + 1

    primary_backend = "docling" if backends.get("docling", 0) > 0 else "pymupdf"
    return all_chunks, doc_infos, primary_backend
