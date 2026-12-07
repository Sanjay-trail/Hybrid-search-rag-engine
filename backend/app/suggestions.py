"""Dynamic suggested-question generator derived from currently indexed document chunks."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List

from .schemas import DocumentChunk

_BOILERPLATE_MARKERS = (
    "table of contents",
    "page no.",
    "chapter no.",
    "acknowledgement",
    "acknowledgment",
    "bonafide",
    "certificate",
    "submitted to",
    "project guide",
    "we thank",
    "kind words",
    "providing us with",
    "necessary facilities",
)

_HONORIFIC_RE = re.compile(
    r"\b(?:dr\.|ph\.d|m\.a\.|m\.b\.a|b\.e\.|m\.e\.|prof\.)\b", re.IGNORECASE
)

_GENERIC_SECTIONS = {
    "overview",
    "general",
    "introduction",
    "references",
    "bibliography",
    "table of contents",
    "acknowledgments",
    "acknowledgements",
    "acknowledgement",
    "appendix",
}

_STOP_PHRASES = {
    "table of contents",
    "abstract",
    "chapter",
    "page no",
    "figure",
    "section",
    "nexuscore",
}

_PHRASE_RE = re.compile(r"\b([A-Z][a-zA-Z0-9-]{2,}(?:\s+[A-Z][a-zA-Z0-9-]{2,}){1,3})\b")


def _clean_text(raw: str) -> str:
    txt = raw.replace("\ufffd", " ")
    txt = re.sub(r"[^\x20-\x7E\n]+", " ", txt)
    return re.sub(r"[ \t]+", " ", txt).strip()


def _is_boilerplate_chunk(chunk: DocumentChunk) -> bool:
    sec_low = chunk.metadata.section.lower()
    txt_low = chunk.text[:400].lower()
    if any(m in sec_low for m in _BOILERPLATE_MARKERS):
        return True
    if any(m in txt_low for m in _BOILERPLATE_MARKERS):
        return True
    if "\ufffd" in chunk.metadata.section:
        return True
    return False


def _clean_section(raw: str) -> str:
    cleaned = _clean_text(raw)
    cleaned = re.sub(r"^(?:\d+\.)+\d*\s*", "", cleaned).strip()
    cleaned = re.sub(r"^Section\s+\d+[:.\s]*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _is_valid_heading(section: str) -> bool:
    if not section or len(section) < 4 or len(section) > 65:
        return False
    if section[0].islower() or section.endswith((".", ",", ";")) or "," in section:
        return False
    if _HONORIFIC_RE.search(section):
        return False
    words = section.split()
    if len(words) > 7:
        return False
    if section.lower() in _GENERIC_SECTIONS:
        return False
    if any(m in section.lower() for m in _BOILERPLATE_MARKERS):
        return False
    return True


def _question_from_table(chunk: DocumentChunk) -> str | None:
    if _is_boilerplate_chunk(chunk):
        return None
    lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return None
    headers = [_clean_text(c) for c in lines[0].strip("|").split("|") if c.strip()]
    first_row = [_clean_text(c) for c in lines[2].strip("|").split("|") if c.strip()]
    if any("page no" in h.lower() or "title" == h.lower() for h in headers):
        return None

    section = _clean_section(chunk.metadata.section)
    if first_row and headers:
        row_key = first_row[0]
        cols_preview = ", ".join(headers[1:3]) if len(headers) > 1 else headers[0]
        if row_key and len(row_key) <= 28:
            if cols_preview:
                return f"What are the {cols_preview} values for {row_key}?"
            return f"What is specified for {row_key}?"
    if _is_valid_heading(section):
        return f"What is covered in the {section} table?"
    return None


def _question_from_section(chunk: DocumentChunk) -> str | None:
    if _is_boilerplate_chunk(chunk):
        return None
    section = _clean_section(chunk.metadata.section)
    if not _is_valid_heading(section):
        return None

    body = re.sub(r"^Section:.*\n", "", _clean_text(chunk.text)).strip()
    if section.lower() == "abstract":
        # Extract the core topic phrase from the abstract's opening sentence cleanly on a word boundary
        m = re.search(
            r"(?:objective|aim|purpose|focus)\s+(?:of\s+this\s+\w+\s+)?is\s+to\s+([^.]{12,120})",
            body,
            re.IGNORECASE,
        )
        if m:
            topic = m.group(1).strip().rstrip(".,;:")
            if len(topic) > 70:
                topic = topic[:70].rsplit(" ", 1)[0].rstrip(".,;:")
            # Drop dangling prepositions/articles from truncation
            while topic.split() and topic.split()[-1].lower() in {"for", "of", "to", "in", "on", "the", "a", "an", "and", "with"}:
                topic = " ".join(topic.split()[:-1])
            return f"How does the project {topic}?"
        return None

    if len(section.split()) <= 3:
        # Pair short heading (e.g. "Algorithms") with a concrete phrase from the chunk body
        phrases = [p for p in _PHRASE_RE.findall(body) if p.lower() not in _STOP_PHRASES]
        if phrases:
            return f"Which {section.lower()} are used for {phrases[0]}?"
    return f"What is explained about {section}?"


def _extract_topic_questions(chunks: List[DocumentChunk]) -> List[str]:
    """Extract frequent multi-word technical terms/topics from non-boilerplate prose."""
    phrase_counts: Counter[str] = Counter()
    for ch in chunks:
        if _is_boilerplate_chunk(ch) or ch.metadata.chunk_type == "table":
            continue
        body = re.sub(r"^Section:.*\n", "", _clean_text(ch.text))
        if len(body) < 80:
            continue
        for m in _PHRASE_RE.findall(body):
            ml = m.lower()
            if ml in _STOP_PHRASES or len(m) < 6 or len(m) > 45:
                continue
            phrase_counts[m] += 1

    questions: List[str] = []
    for phrase, _count in phrase_counts.most_common(12):
        questions.append(f"How is {phrase} used or described?")
        if len(questions) >= 4:
            break
    return questions


def generate_suggestions(
    chunks: List[DocumentChunk], max_suggestions: int = 4
) -> List[str]:
    """Generate diverse, content-grounded suggested questions from active chunks."""
    if not chunks:
        return []

    by_doc: Dict[str, List[DocumentChunk]] = defaultdict(list)
    for ch in chunks:
        by_doc[ch.metadata.source_doc].append(ch)

    candidates_per_doc: Dict[str, List[str]] = {}
    for doc_name, doc_chunks in sorted(by_doc.items()):
        doc_qs: List[str] = []
        seen_local: set[str] = set()

        def _add(q: str | None) -> None:
            if not q:
                return
            key = q.lower()
            if key not in seen_local:
                seen_local.add(key)
                doc_qs.append(q)

        # 1. Data tables (excluding TOC tables)
        for ch in doc_chunks:
            if ch.metadata.chunk_type == "table":
                _add(_question_from_table(ch))
                if len(doc_qs) >= 2:
                    break

        # 2. Meaningful section headings paired with content
        for ch in doc_chunks:
            _add(_question_from_section(ch))
            if len(doc_qs) >= 4:
                break

        # 3. Salient topics extracted from body text
        for tq in _extract_topic_questions(doc_chunks):
            _add(tq)
            if len(doc_qs) >= 4:
                break

        if not doc_qs:
            _add(f"What are the main findings in {doc_name}?")

        candidates_per_doc[doc_name] = doc_qs

    # Round-robin across all synced documents
    result: List[str] = []
    seen_global: set[str] = set()
    doc_names = list(candidates_per_doc.keys())
    idx = 0
    while len(result) < max_suggestions and doc_names:
        progressed = False
        for d in doc_names:
            qs = candidates_per_doc[d]
            if idx < len(qs):
                q = qs[idx]
                if q.lower() not in seen_global:
                    seen_global.add(q.lower())
                    result.append(q)
                    progressed = True
                    if len(result) >= max_suggestions:
                        break
        if not progressed:
            break
        idx += 1

    return result
