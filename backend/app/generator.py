"""Grounded answer generator supporting Ollama, OpenAI-compatible APIs, and deterministic fallback."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

from .config import ActiveModelsState, settings
from .schemas import RetrievedChunk, TokenUsage

logger = logging.getLogger(__name__)

STANDARD_SYSTEM_PROMPT = """You are a helpful assistant answering questions directly and clearly using ONLY the provided context.
Rules:
1. Give a concise, easy-to-read answer in plain English (2-3 sentences). Do not repeat raw metadata headers.
2. Cite the exact filename and page number from the Context header (for example, [filename.pdf, Page 5]). Never write placeholder names.
3. Preserve exact numbers, error codes, percentages, and table values from the context.
4. If the context does not contain the answer, say clearly that the documents do not provide enough information."""

STRICT_ANTI_HALLUCINATION_PROMPT = """You are operating in STRICT ANTI-HALLUCINATION VERIFICATION MODE.
Answer concisely using ONLY facts, numbers, and table values explicitly stated in the provided context.
Rules:
1. Cite the exact filename and page number from the Context header (for example, [filename.pdf, Page 5]).
2. Do NOT extrapolate or invent numbers, dates, or claims.
3. Omit anything not directly verified in the context."""

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with", "does", "do", "can",
    "their", "there", "these", "this", "those", "into", "about", "between", "under",
}


def estimate_tokens(text: str) -> int:
    """Approximate token count (~4 chars / ~0.75 words per token)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.33))


def format_context_for_prompt(chunks: List[RetrievedChunk], max_chars_per_chunk: int = 900) -> str:
    """Format retrieved chunks with explicit source_doc and page headers."""
    parts: List[str] = []
    for idx, ch in enumerate(chunks, start=1):
        m = ch.metadata
        body = ch.text[:max_chars_per_chunk]
        parts.append(
            f"[Chunk {idx} | {m.source_doc}, Page {m.page} | Section: {m.section}]\n"
            f"{body}"
        )
    return "\n\n---\n\n".join(parts)


_CITE_CHECK_RE = re.compile(r"\[[^,\[\]]+?,\s*Page\s*\d+\]")


def _ensure_citations_attached(answer: str, chunks: List[RetrievedChunk]) -> str:
    """Normalize placeholder citations or attach [filename, Page X] from best-matching chunk."""
    if not answer or not chunks:
        return answer
    low = answer.lower()
    if any(p in low for p in ("do not contain", "cannot answer", "not enough information", "do not provide")):
        return answer

    valid_docs = {c.metadata.source_doc.lower(): c.metadata.source_doc for c in chunks}
    pages_to_doc = {c.metadata.page: c.metadata.source_doc for c in chunks}

    def _replace_placeholder(match: re.Match[str]) -> str:
        raw_doc = match.group(1).strip()
        page_num = int(match.group(2))
        if raw_doc.lower() in valid_docs:
            return f"[{valid_docs[raw_doc.lower()]}, Page {page_num}]"
        if raw_doc.lower() in ("source_doc", "doc", "document", "filename", "filename.pdf"):
            target_doc = pages_to_doc.get(page_num, chunks[0].metadata.source_doc)
            return f"[{target_doc}, Page {page_num}]"
        return match.group(0)

    normalized = re.sub(r"\[([^,\[\]]+?),\s*Page\s*(\d+)\]", _replace_placeholder, answer)
    if _CITE_CHECK_RE.search(normalized):
        return normalized

    best_chunk = chunks[0]
    best_overlap = -1
    ans_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9_-]{3,}", normalized) if w.lower() not in _STOPWORDS}
    for ch in chunks:
        ch_low = ch.text.lower()
        hits = sum(1 for w in ans_words if w in ch_low)
        if hits > best_overlap:
            best_overlap = hits
            best_chunk = ch
    return f"{normalized.rstrip()} [{best_chunk.metadata.source_doc}, Page {best_chunk.metadata.page}]"


class _LocalHFRunner:
    """Thread-safe lazy loader & runner for local HuggingFace instruction models."""

    _lock = threading.Lock()
    _instances: Dict[str, "_LocalHFRunner"] = {}

    @classmethod
    def get(cls, model_id: str) -> "_LocalHFRunner":
        with cls._lock:
            inst = cls._instances.get(model_id)
            if inst is None:
                inst = cls(model_id)
                cls._instances[model_id] = inst
            return inst

    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self._gen_lock = threading.Lock()
        logger.info("Loading local HuggingFace LLM '%s' ...", model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32
        )
        self.model.eval()
        logger.info("Local HuggingFace LLM '%s' ready.", model_id)

    def _prepare_inputs(self, messages: List[Dict[str, str]]):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer([text], return_tensors="pt")

    def generate(self, messages: List[Dict[str, str]], max_new_tokens: int = 160) -> Tuple[str, TokenUsage]:
        import torch

        with self._gen_lock:
            inputs = self._prepare_inputs(messages)
            prompt_len = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen_ids = out[0][prompt_len:]
            answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            comp_len = int(len(gen_ids))
            return answer, TokenUsage(
                prompt_tokens=prompt_len,
                completion_tokens=comp_len,
                total_tokens=prompt_len + comp_len,
            )

    def stream_tokens(self, messages: List[Dict[str, str]], max_new_tokens: int = 120) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer

        with self._gen_lock:
            inputs = self._prepare_inputs(messages)
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = {
                **inputs,
                "streamer": streamer,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "pad_token_id": self.tokenizer.eos_token_id,
            }

            def _run() -> None:
                with torch.no_grad():
                    self.model.generate(**gen_kwargs)

            worker = threading.Thread(target=_run, daemon=True)
            worker.start()
            for chunk in streamer:
                if chunk:
                    yield chunk
            worker.join()


def _extract_query_keywords(query: str) -> Tuple[set[str], set[str]]:
    """Return (general_keywords, exact_codes_and_numbers) from a query."""
    tokens = re.findall(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*", query)
    general: set[str] = set()
    codes: set[str] = set()
    for t in tokens:
        tl = t.lower()
        if tl not in _STOPWORDS and len(tl) > 1:
            general.add(tl)
        if any(c.isdigit() for c in t) or ("-" in t) or (t.isupper() and len(t) >= 2):
            codes.add(tl)
    return general, codes


def _extractive_grounded_fallback(
    query: str, chunks: List[RetrievedChunk], strict_mode: bool = False
) -> str:
    """Deterministic grounded answer synthesis when no external LLM daemon is available."""
    if not chunks:
        return "I cannot answer this question because no relevant context was retrieved from the indexed documents."

    keywords, codes = _extract_query_keywords(query)
    scored_items: List[Tuple[float, str, RetrievedChunk]] = []

    for ch_idx, chunk in enumerate(chunks):
        rank_bonus = max(0.2, 1.0 - 0.12 * ch_idx)
        lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
        # Extract table rows and prose sentences
        for ln in lines:
            if ln.startswith("Section:"):
                continue
            if ln.startswith("|") and set(ln.replace("|", "").replace("-", "").strip()) == set():
                continue

            if ln.startswith("|"):
                # Markdown table row
                row_lower = ln.lower()
                kw_hits = sum(1 for kw in keywords if kw in row_lower)
                code_hits = sum(2.5 for cd in codes if cd in row_lower)
                score = (kw_hits + code_hits) * rank_bonus
                if score > 0:
                    cells = [c.strip() for c in ln.strip("|").split("|") if c.strip()]
                    summary = " | ".join(cells)
                    scored_items.append((score + 0.5, summary, chunk))
            else:
                # Prose: split into sentences
                sents = re.split(r"(?<=[.!?])\s+", ln)
                for sent in sents:
                    sent = sent.strip()
                    if len(sent) < 15:
                        continue
                    sl = sent.lower()
                    kw_hits = sum(1 for kw in keywords if kw in sl)
                    code_hits = sum(2.5 for cd in codes if cd in sl)
                    score = (kw_hits + code_hits) * rank_bonus
                    if score > 0:
                        scored_items.append((score, sent, chunk))

    if not scored_items:
        top = chunks[0]
        snippet = " ".join(top.text.splitlines()[:4]).strip()
        return (
            f"Based on the indexed documentation, {snippet} "
            f"[{top.metadata.source_doc}, Page {top.metadata.page}]"
        )

    scored_items.sort(key=lambda x: x[0], reverse=True)
    limit = 3 if strict_mode else 4
    seen_texts: set[str] = set()
    selected_lines: List[str] = []

    for _, text, chunk in scored_items:
        norm = re.sub(r"\s+", " ", text.lower())
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        cite = f"[{chunk.metadata.source_doc}, Page {chunk.metadata.page}]"
        cleaned = text.rstrip(".")
        selected_lines.append(f"- {cleaned}. {cite}")
        if len(selected_lines) >= limit:
            break

    return "Based on the retrieved documentation:\n" + "\n".join(selected_lines)


class GroundedGenerator:
    """Answer generator supporting Ollama, OpenAI-compatible APIs, and deterministic fallback."""

    def __init__(self, models_state: ActiveModelsState) -> None:
        self.models_state = models_state

    def warmup(self) -> None:
        """Pre-load local HuggingFace model into memory if configured."""
        if self.models_state.llm_available and self.models_state.llm_provider == "local_hf":
            _LocalHFRunner.get(self.models_state.generator_model)

    def _build_messages(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        strict_mode: bool = False,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        sys_prompt = (
            STRICT_ANTI_HALLUCINATION_PROMPT if strict_mode else STANDARD_SYSTEM_PROMPT
        )
        is_local = self.models_state.llm_provider == "local_hf"
        prompt_chunks = chunks[:3] if is_local and not strict_mode else chunks[:4] if is_local else chunks
        max_chars = 450 if is_local else 1100
        context = format_context_for_prompt(prompt_chunks, max_chars_per_chunk=max_chars)
        example_cite = (
            f"[{prompt_chunks[0].metadata.source_doc}, Page {prompt_chunks[0].metadata.page}]"
            if prompt_chunks
            else "[document.pdf, Page 1]"
        )
        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer clearly in plain English and cite sources like {example_cite}."
        )
        msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if chat_history:
            window_msgs = chat_history[-(settings.CONVERSATION_WINDOW_TURNS * 2) :]
            for h in window_msgs:
                role = h.get("role")
                content = (h.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    # Keep prior turns compact so context window stays within budget
                    msgs.append({"role": role, "content": content[:320]})
        msgs.append({"role": "user", "content": user_prompt})
        return msgs

    def contextualize_followup(
        self, query: str, chat_history: Optional[List[Dict[str, str]]]
    ) -> str:
        """Rewrite a follow-up query into a standalone search query using remembered history."""
        if not chat_history:
            return query

        q_low = query.lower().strip()
        pronouns = (
            "he", "his", "him", "she", "her", "hers", "they", "their", "them",
            "it", "its", "above", "same",
        )
        elliptical_starts = (
            "and ", "what about", "how about", "tell me more", "explain more",
            "more about", "more details", "elaborate", "why did", "what else",
        )
        has_pronoun = bool(re.search(r"\b(?:" + "|".join(pronouns) + r")\b", q_low))
        has_dangling_demonstrative = bool(
            re.search(
                r"\b(?:this|that|those|these)\b(?!\s+(?:project|report|document|paper|study|system|model|file|pdf))",
                q_low,
            )
        )
        is_continuation = q_low.startswith(elliptical_starts) or "apart from" in q_low
        is_standalone_question = bool(
            re.match(
                r"^(?:what|who|where|when|how|which|define|explain|describe|list|summarize)\b",
                q_low,
            )
        )
        is_bare_fragment = len(q_low.split()) <= 2 and not is_standalone_question

        if not (has_pronoun or has_dangling_demonstrative or is_continuation or is_bare_fragment):
            return query

        recent = chat_history[-4:]
        # Fast LLM rewrite when external API (Ollama/OpenAI) is active
        if self.models_state.llm_available and self.models_state.llm_provider in ("ollama", "openai_compatible"):
            hist_text = "\n".join(f"{m['role']}: {m['content'][:240]}" for m in recent)
            msgs = [
                {
                    "role": "system",
                    "content": "Rewrite the follow-up question into a standalone search query using the conversation history. Output ONLY the rewritten question.",
                },
                {
                    "role": "user",
                    "content": f"History:\n{hist_text}\n\nFollow-up: {query}\n\nStandalone question:",
                },
            ]
            try:
                if self.models_state.llm_provider == "openai_compatible":
                    rewritten, _ = self._call_openai_compatible(msgs, self.models_state.generator_model)
                else:
                    rewritten, _ = self._call_ollama(msgs, self.models_state.generator_model)
                if rewritten and len(rewritten) >= 4:
                    return rewritten.strip().strip('"')
            except Exception:
                pass

        # Fast (<1ms) deterministic entity & topic resolution for local CPU / offline mode
        last_user = next((m["content"] for m in reversed(recent) if m.get("role") == "user"), "")
        last_assistant = next((m["content"] for m in reversed(recent) if m.get("role") == "assistant"), "")
        combined_prev = f"{last_user} {last_assistant}"
        # If the query already explicitly names a key subject from the prior turn and has no pronouns, keep it clean
        query_topics = [
            w for w in re.findall(r"[a-zA-Z0-9_-]{4,}", q_low) if w not in _STOPWORDS
        ]
        if not has_pronoun and any(t in last_user.lower() or t in last_assistant.lower() for t in query_topics):
            return query

        # Extract key named entities / codes (e.g., Sanjay, ERR-4012, Random Forest, Panimalar)
        entity_matches = re.findall(
            r"\b(?:[A-Z]{2,}-\d+|[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,2})\b",
            combined_prev,
        )
        ignore = {"The", "This", "That", "Based", "Page", "Abstained", "Verified", "According", "What", "Who", "How", "Which"}
        entities: List[str] = []
        for ent in entity_matches:
            if ent not in ignore and ent.lower() not in q_low and ent not in entities:
                entities.append(ent)
            if len(entities) >= 3:
                break

        if not entities:
            # Fall back to salient keywords from previous user question
            prev_kws = [
                w for w in re.findall(r"[a-zA-Z0-9_-]{3,}", last_user)
                if w.lower() not in _STOPWORDS and w.lower() not in q_low
            ]
            entities = prev_kws[:3]

        if not entities:
            return query

        primary_entity = entities[0]
        rewritten = re.sub(
            r"\b(?:he|him|she|it)\b",
            primary_entity,
            query,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(
            r"\b(?:his|her|its|their)\b",
            f"{primary_entity}'s",
            rewritten,
            flags=re.IGNORECASE,
        )
        if rewritten.lower() == query.lower():
            rewritten = f"{query.rstrip('?')} ({', '.join(entities)})?"
        return rewritten

    def _call_ollama(
        self, messages: List[Dict[str, str]], model: str
    ) -> Tuple[str, TokenUsage]:
        url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=settings.LLM_TIMEOUT_SECONDS) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        p_tok = int(data.get("prompt_eval_count") or estimate_tokens(messages[0]["content"] + messages[1]["content"]))
        c_tok = int(data.get("eval_count") or estimate_tokens(content))
        return content, TokenUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
        )

    def _stream_ollama(
        self, messages: List[Dict[str, str]], model: str
    ) -> Iterator[str]:
        url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=settings.LLM_TIMEOUT_SECONDS) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    delta = data.get("message", {}).get("content", "")
                    if delta:
                        yield delta
                    if data.get("done"):
                        break

    def _call_openai_compatible(
        self, messages: List[Dict[str, str]], model: str
    ) -> Tuple[str, TokenUsage]:
        url = f"{settings.LLM_BASE_URL.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if settings.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {settings.LLM_API_KEY}"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
        }
        with httpx.Client(timeout=settings.LLM_TIMEOUT_SECONDS) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens") or estimate_tokens(messages[0]["content"] + messages[1]["content"]))
        c_tok = int(usage.get("completion_tokens") or estimate_tokens(content))
        return content, TokenUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
        )

    def generate(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        *,
        strict_mode: bool = False,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, TokenUsage, float]:
        """Generate a grounded answer and return (answer, token_usage, generation_ms)."""
        t0 = time.perf_counter()
        messages = self._build_messages(
            query, chunks, strict_mode=strict_mode, chat_history=chat_history
        )
        prompt_text = "\n".join(m["content"] for m in messages)

        if self.models_state.llm_available:
            try:
                if self.models_state.llm_provider == "openai_compatible":
                    answer, usage = self._call_openai_compatible(
                        messages, self.models_state.generator_model
                    )
                elif self.models_state.llm_provider == "local_hf":
                    runner = _LocalHFRunner.get(self.models_state.generator_model)
                    answer, usage = runner.generate(messages, max_new_tokens=120)
                    answer = _ensure_citations_attached(answer, chunks)
                else:
                    answer, usage = self._call_ollama(
                        messages, self.models_state.generator_model
                    )
                gen_ms = (time.perf_counter() - t0) * 1000.0
                return answer, usage, round(gen_ms, 2)
            except Exception as exc:
                logger.warning(
                    "LLM generation failed (%s); falling back to grounded extractive synthesis.",
                    exc,
                )

        answer = _extractive_grounded_fallback(query, chunks, strict_mode=strict_mode)
        p_tok = estimate_tokens(prompt_text)
        c_tok = estimate_tokens(answer)
        usage = TokenUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
        )
        gen_ms = (time.perf_counter() - t0) * 1000.0
        return answer, usage, round(gen_ms, 2)

    def stream_tokens(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        *,
        strict_mode: bool = False,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        """Yield answer tokens from Ollama or local HF LLM when available, otherwise chunk fallback."""
        messages = self._build_messages(
            query, chunks, strict_mode=strict_mode, chat_history=chat_history
        )
        if self.models_state.llm_available and self.models_state.llm_provider == "ollama":
            try:
                yield from self._stream_ollama(messages, self.models_state.generator_model)
                return
            except Exception as exc:
                logger.warning("Ollama streaming failed (%s); streaming fallback.", exc)
        elif self.models_state.llm_available and self.models_state.llm_provider == "local_hf":
            try:
                runner = _LocalHFRunner.get(self.models_state.generator_model)
                yield from runner.stream_tokens(messages, max_new_tokens=120)
                return
            except Exception as exc:
                logger.warning("Local HF streaming failed (%s); streaming fallback.", exc)

        answer, _, _ = self.generate(query, chunks, strict_mode=strict_mode)
        for word in answer.split(" "):
            yield word + " "

    def judge_json(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Invoke GUARDRAIL_LLM_MODEL to return structured JSON verification when available."""
        if not self.models_state.llm_available or self.models_state.llm_provider == "local_hf":
            return None
        messages = [
            {
                "role": "system",
                "content": "You are a strict factual verification judge. Respond ONLY with valid JSON.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            if self.models_state.llm_provider == "openai_compatible":
                raw, _ = self._call_openai_compatible(messages, self.models_state.guardrail_model)
            else:
                raw, _ = self._call_ollama(messages, self.models_state.guardrail_model)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception as exc:
            logger.debug("Guardrail LLM judge fallback triggered: %s", exc)
        return None
