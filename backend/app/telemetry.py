"""In-memory and JSONL-persistent telemetry tracker for latency percentiles and guardrail rates."""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import MetricsResponse, PercentileStats, QueryStatus, StageLatenciesMs


def compute_percentiles(values: List[float]) -> PercentileStats:
    """Compute P50, P95, P99, and mean for a list of millisecond measurements."""
    if not values:
        return PercentileStats()
    sorted_vals = sorted(values)
    n = len(sorted_vals)

    def _pct(p: float) -> float:
        if n == 1:
            return round(sorted_vals[0], 2)
        idx = (p / 100.0) * (n - 1)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return round(sorted_vals[lo], 2)
        frac = idx - lo
        return round(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac, 2)

    return PercentileStats(
        p50_ms=_pct(50),
        p95_ms=_pct(95),
        p99_ms=_pct(99),
        mean_ms=round(sum(sorted_vals) / n, 2),
        count=n,
    )


class TelemetryTracker:
    """Tracks per-stage latencies and guardrail outcomes in memory and JSONL."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._lock = threading.Lock()
        self._events: List[Dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.log_path.exists():
            return
        try:
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._events.append(json.loads(line))
        except Exception:
            # Corrupt trailing line should not prevent startup
            pass

    def record_query(
        self,
        *,
        query: str,
        mode: str,
        status: QueryStatus,
        latencies: StageLatenciesMs,
        groundedness_score: float,
        resolution_applied: bool,
        retry_count: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query[:200],
            "mode": mode,
            "status": status,
            "retrieval_ms": round(latencies.retrieval_ms, 2),
            "rerank_ms": round(latencies.rerank_ms, 2),
            "generation_ms": round(latencies.generation_ms, 2),
            "guardrail_ms": round(latencies.guardrail_ms, 2),
            "total_ms": round(latencies.total_ms, 2),
            "groundedness_score": round(groundedness_score, 4),
            "resolution_applied": resolution_applied,
            "retry_count": retry_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        with self._lock:
            self._events.append(event)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            if self.log_path.exists():
                self.log_path.unlink()

    def snapshot(
        self,
        *,
        active_models: Optional[Dict[str, Any]] = None,
        indexed_chunks: int = 0,
        indexed_documents: Optional[List[str]] = None,
    ) -> MetricsResponse:
        with self._lock:
            events = list(self._events)

        total_queries = len(events)
        if total_queries == 0:
            return MetricsResponse(
                active_models=active_models or {},
                indexed_chunks=indexed_chunks,
                indexed_documents=indexed_documents or [],
            )

        abstained = sum(1 for e in events if e.get("status") == "abstained")
        retried = sum(1 for e in events if e.get("retry_count", 0) > 0)
        non_abstained = [e for e in events if e.get("status") != "abstained"]
        resolved_events = [e for e in events if e.get("resolution_applied")]

        avg_grounded = (
            sum(e.get("groundedness_score", 0.0) for e in non_abstained) / len(non_abstained)
            if non_abstained
            else 0.0
        )
        post_res_grounded = (
            sum(e.get("groundedness_score", 0.0) for e in resolved_events) / len(resolved_events)
            if resolved_events
            else avg_grounded
        )

        return MetricsResponse(
            total_queries=total_queries,
            abstention_rate=round(abstained / total_queries, 4),
            hallucination_retry_rate=round(retried / total_queries, 4),
            avg_groundedness=round(avg_grounded, 4),
            post_resolution_groundedness=round(post_res_grounded, 4),
            retrieval=compute_percentiles([e.get("retrieval_ms", 0.0) for e in events]),
            rerank=compute_percentiles([e.get("rerank_ms", 0.0) for e in events]),
            generation=compute_percentiles([e.get("generation_ms", 0.0) for e in events]),
            guardrail=compute_percentiles([e.get("guardrail_ms", 0.0) for e in events]),
            total=compute_percentiles([e.get("total_ms", 0.0) for e in events]),
            active_models=active_models or {},
            indexed_chunks=indexed_chunks,
            indexed_documents=indexed_documents or [],
        )
