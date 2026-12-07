"""Download real public technical PDFs and generate a structured enterprise SLA/financial PDF."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

import httpx
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PUBLIC_PDFS: List[Tuple[str, str]] = [
    ("rag_lewis_2020.pdf", "https://arxiv.org/pdf/2005.11401"),
    ("nist_ai_rmf_100_1.pdf", "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"),
]


def _draw_table(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    col_widths: List[float],
    row_height: float,
    rows: List[List[str]],
) -> float:
    """Draw a bordered table onto a PyMuPDF page so table detectors extract it cleanly."""
    num_rows = len(rows)
    total_w = sum(col_widths)

    for r_idx, row in enumerate(rows):
        ry0 = y0 + r_idx * row_height
        ry1 = ry0 + row_height
        cx = x0
        for c_idx, cell in enumerate(row):
            cw = col_widths[c_idx]
            rect = pymupdf.Rect(cx, ry0, cx + cw, ry1)
            fill = (0.90, 0.93, 0.97) if r_idx == 0 else None
            page.draw_rect(rect, color=(0.25, 0.28, 0.35), fill=fill, width=0.8)
            fontname = "helv"
            fontsize = 8.5 if r_idx > 0 else 9.0
            text_rect = pymupdf.Rect(cx + 4, ry0 + 4, cx + cw - 4, ry1 - 2)
            page.insert_textbox(
                text_rect,
                cell,
                fontsize=fontsize,
                fontname=fontname,
                color=(0.08, 0.1, 0.14),
            )
            cx += cw

    return y0 + num_rows * row_height + 14


def create_enterprise_spec_pdf(out_path: Path) -> None:
    """Create a realistic 4-page Enterprise API SLA, Error Codes & Financial Report PDF."""
    doc = pymupdf.open()

    # Page 1: Executive Overview & SLA Tiers Table
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((48, 56), "NexusCore Enterprise Cloud Platform Specification & FY2025 Report", fontsize=15, fontname="helv")
    p1.insert_text((48, 82), "1. Service Level Agreement (SLA) & Availability Tiers", fontsize=12, fontname="helv")
    p1.insert_textbox(
        pymupdf.Rect(48, 96, 564, 175),
        (
            "NexusCore operates multi-region active-active inference and retrieval clusters across US-East, "
            "EU-Central, and AP-South. Production tenants subscribe to one of three SLA tiers governing "
            "monthly uptime guarantees, P95 query latency budgets, maximum burst throughput, and service credit "
            "compensation if monthly availability falls below target thresholds."
        ),
        fontsize=10,
        fontname="helv",
    )
    sla_rows = [
        ["SLA Tier", "Monthly Uptime", "P95 Latency Budget", "Rate Limit (RPM)", "Service Credit"],
        ["Standard", "99.90%", "850 ms", "600 RPM", "10% monthly fee"],
        ["Enterprise", "99.95%", "450 ms", "3,000 RPM", "25% monthly fee"],
        ["Mission-Critical", "99.99%", "220 ms", "12,000 RPM", "50% monthly fee"],
    ]
    y = _draw_table(p1, 48, 185, [110, 95, 115, 100, 96], 24, sla_rows)
    p1.insert_text((48, y + 10), "1.1 Failover & RTO/RPO Guarantees", fontsize=11, fontname="helv")
    p1.insert_textbox(
        pymupdf.Rect(48, y + 22, 564, y + 110),
        (
            "For Enterprise and Mission-Critical clusters, automated DNS and Envoy regional failover "
            "completes within a Recovery Time Objective (RTO) of 45 seconds and Recovery Point Objective (RPO) "
            "of 5 seconds for vector index snapshots. Scheduled maintenance windows occur Sundays 02:00-04:00 UTC "
            "and are excluded from downtime calculations when 72-hour advance notice is issued."
        ),
        fontsize=10,
        fontname="helv",
    )

    # Page 2: Error Codes & Remediation Matrix
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((48, 56), "2. Gateway & Retrieval Engine Error Code Reference", fontsize=12, fontname="helv")
    p2.insert_textbox(
        pymupdf.Rect(48, 72, 564, 140),
        (
            "All API responses emit deterministic machine-readable error codes in the X-Nexus-Error header and "
            "JSON body. Clients should apply exponential backoff with jitter for 5xx transient codes and verify "
            "payload schemas or token quotas for 4xx client errors."
        ),
        fontsize=10,
        fontname="helv",
    )
    err_rows = [
        ["Error Code", "HTTP", "Subsystem", "Root Cause", "Required Remediation"],
        ["ERR-4012", "429", "RateLimiter", "Tenant RPM burst quota exceeded", "Backoff 15s; upgrade RPM tier"],
        ["ERR-4088", "422", "Guardrail", "Reranker confidence below 0.15", "Abstain or refine query"],
        ["ERR-5031", "503", "ChromaShard", "Vector shard election active", "Retry idempotently after 3s"],
        ["ERR-5094", "504", "RerankWorker", "Cross-encoder timeout > 4500ms", "Reduce candidates to 15"],
        ["FIN-204", "402", "BillingMeter", "Prepaid credit depleted", "Top up credit or auto-pay"],
    ]
    y2 = _draw_table(p2, 48, 150, [72, 40, 82, 162, 160], 34, err_rows)
    p2.insert_text((48, y2 + 12), "2.1 Circuit Breaker Policy", fontsize=11, fontname="helv")
    p2.insert_textbox(
        pymupdf.Rect(48, y2 + 24, 564, y2 + 115),
        (
            "If ERR-5031 or ERR-5094 exceeds 5% of requests over a rolling 60-second window, the ingestion and "
            "query gateway opens its circuit breaker for 30 seconds and serves cached BM25 lexical fallback "
            "results labeled with header X-Degraded-Mode: bm25-only."
        ),
        fontsize=10,
        fontname="helv",
    )

    # Page 3: FY2025 Quarterly Financial & Infrastructure Performance
    p3 = doc.new_page(width=612, height=792)
    p3.insert_text((48, 56), "3. FY2025 Financial Summary & Unit Economics", fontsize=12, fontname="helv")
    p3.insert_textbox(
        pymupdf.Rect(48, 72, 564, 145),
        (
            "During FY2025, NexusCore grew annual recurring revenue (ARR) from $42.0M in Q1 to $61.4M in Q4 "
            "while expanding gross margin from 71.2% to 78.5% through quantized cross-encoder batching and "
            "hybrid caching that cut GPU inference cost per million tokens by 34%."
        ),
        fontsize=10,
        fontname="helv",
    )
    fin_rows = [
        ["Quarter", "Revenue ($M)", "Gross Margin", "Cloud GPU Spend ($M)", "EBITDA ($M)", "Net Retention"],
        ["Q1 FY2025", "$10.5M", "71.2%", "$2.1M", "$1.1M", "118%"],
        ["Q2 FY2025", "$12.2M", "73.8%", "$2.2M", "$1.8M", "121%"],
        ["Q3 FY2025", "$13.9M", "76.1%", "$2.0M", "$2.6M", "124%"],
        ["Q4 FY2025", "$15.4M", "78.5%", "$1.9M", "$3.4M", "127%"],
    ]
    y3 = _draw_table(p3, 48, 155, [80, 82, 82, 110, 80, 82], 24, fin_rows)
    p3.insert_text((48, y3 + 12), "3.1 FY2026 Capital Allocation Guidance", fontsize=11, fontname="helv")
    p3.insert_textbox(
        pymupdf.Rect(48, y3 + 24, 564, y3 + 120),
        (
            "Management projects FY2026 R&D investment of $14.8M focused on table-aware multimodal document "
            "parsing, automated hallucination resolution guardrails, and sovereign on-premise deployments. "
            "Target Q4 FY2026 gross margin is 80.0% with cloud GPU spend capped below 11.5% of quarterly revenue."
        ),
        fontsize=10,
        fontname="helv",
    )

    # Page 4: Security & Compliance Controls
    p4 = doc.new_page(width=612, height=792)
    p4.insert_text((48, 56), "4. Security, Encryption & Data Retention Controls", fontsize=12, fontname="helv")
    p4.insert_textbox(
        pymupdf.Rect(48, 74, 564, 175),
        (
            "All ingested PDF payloads and vector embeddings are encrypted at rest using AES-256-GCM with "
            "customer-managed KMS keys (CMK) rotated every 90 days. In-transit communication enforces TLS 1.3 "
            "with mutual TLS (mTLS) between the API gateway, ChromaDB shards, and cross-encoder workers. "
            "Telemetry logs redact raw document contents and retain latency metrics for 365 days."
        ),
        fontsize=10,
        fontname="helv",
    )
    sec_rows = [
        ["Control ID", "Standard", "Requirement", "Verification Cadence"],
        ["SEC-01", "SOC 2 Type II", "AES-256-GCM at rest + 90-day KMS rotation", "Continuous + Annual Audit"],
        ["SEC-02", "ISO 27001", "TLS 1.3 + mTLS service mesh authentication", "Quarterly Pen-Test"],
        ["SEC-03", "GDPR Art. 17", "Hard deletion of tenant vectors within 24 hours", "Automated SLA Monitor"],
    ]
    _draw_table(p4, 48, 185, [76, 95, 225, 120], 25, sec_rows)

    doc.save(str(out_path))
    doc.close()
    logger.info("Created structured enterprise PDF: %s", out_path.name)


def prepare_sample_docs(target_dir: Path = SAMPLE_DOCS_DIR) -> List[Path]:
    """Download public technical PDFs (with fallback) and generate the enterprise spec PDF."""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Structured Enterprise SLA & Financial PDF (always created for rich table verification)
    ent_path = target_dir / "nexuscore_enterprise_sla_fy2025.pdf"
    create_enterprise_spec_pdf(ent_path)
    saved.append(ent_path)

    # 2. Download public technical PDFs
    for filename, url in PUBLIC_PDFS:
        dest = target_dir / filename
        if dest.exists() and dest.stat().st_size > 10_000:
            logger.info("Using existing public PDF: %s (%d bytes)", filename, dest.stat().st_size)
            saved.append(dest)
            continue
        try:
            logger.info("Downloading %s from %s ...", filename, url)
            with httpx.Client(follow_redirects=True, timeout=30.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
                if not resp.content.startswith(b"%PDF"):
                    raise ValueError("Response is not a valid PDF")
                dest.write_bytes(resp.content)
            logger.info("Downloaded %s (%d bytes)", filename, len(resp.content))
            saved.append(dest)
        except Exception as exc:
            logger.warning("Download failed for %s (%s); skipping/fallback.", filename, exc)

    return saved


if __name__ == "__main__":
    docs = prepare_sample_docs()
    print(f"Prepared {len(docs)} PDFs in {SAMPLE_DOCS_DIR}: {[d.name for d in docs]}")
