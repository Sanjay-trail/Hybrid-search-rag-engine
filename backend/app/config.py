"""Configuration management and startup model resolution for Enterprise RAG Engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage paths
    DATA_DIR: str = "./data"
    SAMPLE_DOCS_DIR: str = "./data/sample_docs"
    CHROMA_DIR: str = "./data/chroma_db"
    BM25_INDEX_PATH: str = "./data/bm25_index.pkl"
    TELEMETRY_LOG_PATH: str = "./data/telemetry_events.jsonl"
    CHECKPOINT_DB_PATH: str = "./data/checkpoints.sqlite"
    CONVERSATION_WINDOW_TURNS: int = 6
    EVAL_RESULTS_PATH: str = "./eval/benchmark_results.json"

    # Retrieval models
    EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
    EMBEDDING_FALLBACK_MODEL: str = "BAAI/bge-base-en-v1.5"
    RERANKER_MODEL: str = "BAAI/bge-reranker-large"
    RRF_K: int = 60
    RETRIEVAL_CANDIDATES: int = 15
    RERANK_TOP_N: int = 4
    RETRY_RERANK_TOP_N: int = 6

    # LLM configuration
    LLM_PROVIDER: str = "ollama"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    GENERATOR_MODEL: str = "qwen2.5:7b"
    GENERATOR_FALLBACK_MODELS: str = "qwen2.5:3b,llama3.1:8b,llama3.2:3b"
    GUARDRAIL_LLM_MODEL: str = "qwen2.5:3b"
    LLM_BASE_URL: str = "https://api.openai.com/v1"
    LLM_API_KEY: str = ""
    LLM_TIMEOUT_SECONDS: float = 45.0
    ENABLE_LOCAL_HF_LLM: bool = True
    LOCAL_HF_MODEL: str = "Qwen/Qwen2.5-1.5B-Instruct"

    # Guardrails & hallucination resolution
    MIN_RERANK_SCORE: float = 0.05
    MIN_EXACT_CODE_OVERLAP: float = 0.0
    GROUNDEDNESS_THRESHOLD: float = 0.75
    MAX_HALLUCINATION_RETRIES: int = 1

    # Ingestion
    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 100
    USE_DOCLING: bool = True

    # API
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        return p

    @property
    def data_dir_path(self) -> Path:
        return self.resolve_path(self.DATA_DIR)

    @property
    def sample_docs_path(self) -> Path:
        return self.resolve_path(self.SAMPLE_DOCS_DIR)

    @property
    def chroma_dir_path(self) -> Path:
        return self.resolve_path(self.CHROMA_DIR)

    @property
    def bm25_index_path(self) -> Path:
        return self.resolve_path(self.BM25_INDEX_PATH)

    @property
    def telemetry_log_path(self) -> Path:
        return self.resolve_path(self.TELEMETRY_LOG_PATH)

    @property
    def checkpoint_db_path(self) -> Path:
        return self.resolve_path(self.CHECKPOINT_DB_PATH)

    @property
    def eval_results_path(self) -> Path:
        return self.resolve_path(self.EVAL_RESULTS_PATH)

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def generator_fallbacks_list(self) -> List[str]:
        return [m.strip() for m in self.GENERATOR_FALLBACK_MODELS.split(",") if m.strip()]


@dataclass
class ActiveModelsState:
    """Runtime-resolved model inventory reported via /health and /metrics."""

    embedding_model: str
    reranker_model: str
    llm_provider: str
    generator_model: str
    guardrail_model: str
    llm_available: bool = False
    ollama_models_available: List[str] = field(default_factory=list)
    ingestion_backend: str = "pymupdf"
    startup_warnings: List[str] = field(default_factory=list)


def check_ollama_models(settings: Settings) -> tuple[bool, List[str]]:
    """Query Ollama /api/tags to discover available pulled models."""
    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return True, models
    except Exception as exc:
        logger.debug("Ollama health probe failed at %s: %s", url, exc)
    return False, []


def _match_ollama_model(requested: str, available: List[str]) -> Optional[str]:
    """Match an exact or base-tag Ollama model name against available models."""
    if not available:
        return None
    if requested in available:
        return requested
    req_base = requested.split(":")[0]
    for candidate in available:
        if candidate == requested or candidate.split(":")[0] == req_base:
            return candidate
    return None


def resolve_startup_models(settings: Settings) -> ActiveModelsState:
    """Inspect configured models, verify Ollama/OpenAI availability, and select fallbacks."""
    warnings: List[str] = []
    provider = settings.LLM_PROVIDER.lower().strip()
    gen_model = settings.GENERATOR_MODEL
    guard_model = settings.GUARDRAIL_LLM_MODEL
    llm_available = False
    ollama_models: List[str] = []

    if provider == "openai_compatible":
        if settings.LLM_API_KEY or settings.LLM_BASE_URL != "https://api.openai.com/v1":
            llm_available = True
        else:
            warnings.append(
                "LLM_PROVIDER=openai_compatible without LLM_API_KEY; falling back to grounded extractive synthesis."
            )
    else:
        reachable, ollama_models = check_ollama_models(settings)
        if reachable and ollama_models:
            llm_available = True
            matched_gen = _match_ollama_model(settings.GENERATOR_MODEL, ollama_models)
            if not matched_gen:
                for fb in settings.generator_fallbacks_list:
                    matched_gen = _match_ollama_model(fb, ollama_models)
                    if matched_gen:
                        warnings.append(
                            f"Primary generator '{settings.GENERATOR_MODEL}' not pulled in Ollama; using fallback '{matched_gen}'."
                        )
                        break
            if not matched_gen:
                matched_gen = ollama_models[0]
                warnings.append(
                    f"Configured Ollama models not found; using available model '{matched_gen}'."
                )
            gen_model = matched_gen

            matched_guard = _match_ollama_model(settings.GUARDRAIL_LLM_MODEL, ollama_models)
            if matched_guard:
                guard_model = matched_guard
            else:
                guard_model = gen_model
                warnings.append(
                    f"Guardrail model '{settings.GUARDRAIL_LLM_MODEL}' not pulled; reusing '{guard_model}'."
                )
        elif settings.ENABLE_LOCAL_HF_LLM:
            provider = "local_hf"
            gen_model = settings.LOCAL_HF_MODEL
            guard_model = "deterministic-nli"
            llm_available = True
            warnings.append(
                f"Ollama unreachable at {settings.OLLAMA_BASE_URL}; using local HuggingFace LLM '{gen_model}'."
            )
        else:
            warnings.append(
                f"Ollama unreachable or no models pulled at {settings.OLLAMA_BASE_URL}; "
                "using deterministic grounded extractive generator and lexical/NLI guardrail."
            )

    ingestion_backend = "pymupdf"
    if settings.USE_DOCLING:
        try:
            import docling.document_converter  # noqa: F401
            ingestion_backend = "docling"
        except Exception:
            ingestion_backend = "pymupdf"

    state = ActiveModelsState(
        embedding_model=settings.EMBEDDING_MODEL,
        reranker_model=settings.RERANKER_MODEL,
        llm_provider=provider,
        generator_model=gen_model,
        guardrail_model=guard_model,
        llm_available=llm_available,
        ollama_models_available=ollama_models,
        ingestion_backend=ingestion_backend,
        startup_warnings=warnings,
    )
    for w in warnings:
        logger.warning(w)
    logger.info(
        "Active models: embedding=%s, reranker=%s, provider=%s, generator=%s, guardrail=%s, llm_available=%s, ingestion=%s",
        state.embedding_model,
        state.reranker_model,
        state.llm_provider,
        state.generator_model,
        state.guardrail_model,
        state.llm_available,
        state.ingestion_backend,
    )
    return state


settings = Settings()
