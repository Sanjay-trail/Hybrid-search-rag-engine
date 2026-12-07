# Enterprise Hybrid-Search & Table-Aware RAG Engine

A production-oriented Retrieval-Augmented Generation (RAG) engine featuring table-aware PDF ingestion, hybrid Dense + BM25 retrieval with Reciprocal Rank Fusion (RRF), cross-encoder reranking, pre/post-generation hallucination guardrails with a 1-retry resolution loop, SSE streaming, P50/P95/P99 latency telemetry, and an interactive React + Vite UI.

---

## Architecture Diagram

![Enterprise Hybrid-Search & Table-Aware RAG Engine Architecture](docs/architecture.svg)

```mermaid
flowchart LR
    PDF["PDF Documents<br/>(Technical, Financial, Standards)"] --> ING["Table-Aware Ingestion<br/>docling / PyMuPDF -> Markdown Tables"]
    ING --> VEC[("ChromaDB<br/>BAAI/bge-base-en-v1.5")]
    ING --> BM25[("BM25Okapi Index<br/>bm25_index.pkl")]

    Q["User Query"] --> RET["Hybrid Retrieval<br/>Top-15 Dense + Top-15 BM25"]
    VEC --> RET
    BM25 --> RET
    RET --> RRF["Reciprocal Rank Fusion<br/>k = 60"]
    RRF --> RR["Cross-Encoder Reranker<br/>BAAI/bge-reranker-base (15 -> 4)"]

    RR --> PRE{"Pre-Gen Guardrail<br/>Score >= MIN_RERANK_SCORE<br/>& Exact Code Overlap"}
    PRE -- "Low Confidence" --> ABS["Clean Abstention<br/>(No Hallucination)"]
    PRE -- "Pass" --> GEN["Grounded Generator<br/>Ollama / OpenAI / Extractive"]
    GEN --> POST{"Post-Gen Audit<br/>Citation + Claim Groundedness >= 0.75"}
    POST -- "Pass" --> OUT["Verified Response + [Doc, Page X] + SSE"]
    POST -- "Flagged (Retry 0)" --> RETRY["1-Retry Resolution Loop<br/>Top-6 Context + Strict Anti-Hallucination Prompt"]
    RETRY --> POST2{"Re-Score Groundedness"}
    POST2 -- "Pass" --> OUT_R["Resolved via Retry"]
    POST2 -- "Still Low" --> STRIP["Strip Unsupported Claims -> Partially Grounded / Abstained"]
```

```text
+-------------------------------------------------------------------------------+
|                      React + Vite UI (SSE + Citation Drawer)                  |
|  - Ingestion Trigger   - Mode Toggle (hybrid_rerank / hybrid_rrf / dense)     |
|  - Status Badges (Verified / Resolved via Retry / Abstained)                  |
|  - Live P50/P95/P99 Latency & /eval/latest Comparison Table                   |
+---------------------------------------+---------------------------------------+
                                        | HTTP / SSE
                                        v
+-------------------------------------------------------------------------------+
|                          FastAPI Backend (/ingest, /query, /metrics)          |
|  1. Ingestion: docling (PyMuPDF fallback) -> Markdown tables + section tags   |
|  2. Retrieval: ChromaDB (bge-base-en-v1.5) + rank-bm25 -> RRF (k=60) -> top 15|
|  3. Rerank:    CrossEncoder (bge-reranker-base) -> top 4 (top 6 on retry)     |
|  4. Guardrail: Pre-gen confidence gate + Post-gen citation/claim verification |
|  5. Telemetry: In-memory + JSONL percentiles (P50/P95/P99) & retry/abstain    |
+-------------------------------------------------------------------------------+
```

---

## Project Layout

```text
enterprise-rag-engine/
├── backend/
│   ├── app/
│   │   ├── config.py        # Env-driven model selection & startup Ollama/HF probe
│   │   ├── generator.py     # Grounded generator + follow-up query contextualization
│   │   ├── guardrails.py    # Pre-gen abstention, citation & claim groundedness checks
│   │   ├── ingestion.py     # Table-aware PDF -> Markdown extractor (docling + PyMuPDF)
│   │   ├── main.py          # FastAPI app (/query, /conversations, /graph, /documents, /metrics)
│   │   ├── orchestrator.py  # LangGraph cyclic StateGraph + SqliteSaver sliding context window
│   │   ├── retrieval.py     # ChromaDB + BM25Okapi + RRF + CrossEncoder + LangChain BaseRetriever
│   │   ├── schemas.py       # Pydantic v2 models
│   │   ├── suggestions.py   # Dynamic content-based question generator
│   │   └── telemetry.py     # P50/P95/P99 & guardrail rate tracker (memory + JSONL)
│   └── requirements.txt
├── data/
│   ├── sample_docs/         # Public technical/standards PDFs + uploaded PDFs
│   ├── chroma_db/           # Persistent ChromaDB vector store
│   └── bm25_index.pkl       # Persistent BM25 lexical index
├── eval/
│   ├── dataset.json         # 14 evaluation queries (11 answerable + 3 unanswerable/tricky)
│   ├── run_benchmark.py     # Dense vs. Hybrid RRF vs. Hybrid + Rerank evaluator
│   └── benchmark_results.json
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── scripts/
│   ├── prepare_sample_docs.py
│   └── run_ingest.py
├── tests/
│   ├── test_api_endpoints.py
│   ├── test_ingestion_and_schemas.py
│   └── test_retrieval_and_guardrails.py
├── .github/
│   └── workflows/
│       └── ci.yml           # GitHub Actions CI (pytest + Vite build)
├── docs/
│   └── architecture.svg     # Vector architecture diagram
├── .env.example
├── .gitignore
└── LICENSE
```

---

## Setup & Execution

### 1. Local Python Backend
```bash
cd enterprise-rag-engine
cp .env.example .env
pip install -r backend/requirements.txt

# Optional: pull local Ollama models for LLM generation & judge verification
ollama pull qwen2.5:7b
ollama pull qwen2.5:3b

# Prepare sample PDFs & ingest into ./data/chroma_db and ./data/bm25_index.pkl
python scripts/prepare_sample_docs.py
python scripts/run_ingest.py

# Run unit & integration tests
pytest tests -v

# Run automated retrieval + guardrail benchmark
python eval/run_benchmark.py

# Start FastAPI backend
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Local React + Vite Frontend
```bash
cd frontend
npm install
npm run dev
# Opens on http://localhost:5173
```

---

## Benchmark Summary (`eval/benchmark_results.json`)

Evaluated across **423 indexed chunks** (including **30 Markdown tables**) from `nexuscore_enterprise_sla_fy2025.pdf`, `rag_lewis_2020.pdf`, and `nist_ai_rmf_100_1.pdf` on **14 queries** (11 answerable + 3 unanswerable/tricky queries, CPU execution with `BAAI/bge-base-en-v1.5` and `BAAI/bge-reranker-base`):

| Mode | Retrieval Recall | Precision | Keyword Recall | Citation Rate | Groundedness | Unanswerable Abstention Acc | P50 Latency (ms) | P95 Latency (ms) | P99 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 1.00 | 0.66 | 0.97 | 0.91 | 0.91 | 0.67 | 76.7 | 538.8 | 1135.7 |
| `hybrid_rrf` | 1.00 | 0.66 | 0.95 | 0.91 | 0.91 | 0.33 | 74.1 | 85.3 | 85.8 |
| `hybrid_rerank` | **1.00** | 0.61 | 0.94 | **1.00** | **1.00** | **1.00** | 7728.8 | 11855.8 | 14043.7 |

> **Key takeaway:** Adding `BAAI/bge-reranker-base` cross-encoder reranking lifts citation rate and groundedness from `0.91` to `1.00` and eliminates false positives on unanswerable/fake-code queries (`1.00` abstention accuracy vs. `0.33` for uncalibrated RRF).

---

## Interview Architecture Rationale

1. **Why Table-Aware Markdown Extraction instead of Naive Fixed-Size Splitting?**
   - Naive character splitting shreds multi-column SLA, error-code, and financial tables, separating column headers from row values. Extracting tables into GitHub-flavored Markdown (and repeating table headers if an oversized table must split) preserves row-to-column alignment for both embeddings and LLM reasoning.
2. **Why Hybrid BM25 + Dense + RRF (`k=60`)?**
   - Dense embeddings (`bge-base-en-v1.5`) capture semantic paraphrases (*"failover time"* -> *"RTO"*), while `BM25Okapi` with code-preserving tokenization guarantees exact lexical hits on opaque identifiers (`ERR-4012`, `FIN-204`, `SEC-01`). RRF (`1 / (60 + rank)`) fuses incompatible score distributions without brittle min-max normalization.
3. **Why Two-Stage Retrieval (Top-15 RRF -> Top-4 Cross-Encoder Rerank)?**
   - Bi-encoders compress passages into single vectors and lose fine-grained query-document token interactions. A cross-encoder (`bge-reranker-base`) attends jointly over `(query, chunk)` pairs on only the top 15 candidates—bounding compute while giving calibrated confidence scores (`[0, 1]` after sigmoid) that make pre-generation abstention reliable (`0.83–0.99` on answerable vs. `< 0.03` on unanswerable queries).
4. **Why Pre-Generation + Post-Generation Guardrails with a Max-1 Retry Loop?**
   - **Pre-generation gating** saves LLM generation cost and prevents confident hallucinations on out-of-domain or fake-identifier queries (`ERR-9999`).
   - **Post-generation verification + 1-retry loop** catches subtle numeric/citation drift by expanding context (`top_k = 6`), applying a stricter anti-hallucination prompt, and stripping any remaining unsupported claims rather than silently returning unverified text.
5. **Latency Budget Tradeoff (CPU vs. Production GPU/ONNX):**
   - On CPU, scoring 15 cross-encoder pairs adds ~7.6s P50 (`hybrid_rerank`) compared to ~74ms for `hybrid_rrf`. In production, deploying the cross-encoder on GPU or ONNX Runtime FP16—or reducing `RETRIEVAL_CANDIDATES` from 15 to 8—brings `hybrid_rerank` under typical interactive latency budgets while preserving precision.
