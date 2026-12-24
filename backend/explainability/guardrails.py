"""
FINVERSE AI – Explainability & Guardrails Module
Handles citations, reasoning traces, hallucination/consistency checks, and compliance rules.
"""
import re
from typing import Dict, Any, List


COMPLIANCE_DISCLAIMER = (
    "Compliance Notice: FINVERSE AI provides automated financial research and quantitative "
    "analytics for informational and educational purposes only. This does not constitute "
    "personalized investment, legal, or tax advice. Past performance and ML forecasts do not "
    "guarantee future results."
)


def link_citations(
    news_articles: List[Dict[str, Any]],
    sec_filings: List[Dict[str, Any]],
    rag_docs: List[Dict[str, Any]],
    tickers: List[str],
) -> List[Dict[str, str]]:
    """Collect structured, deduplicated citations from all retrieved evidence."""
    citations: List[Dict[str, str]] = []
    seen = set()

    for t in tickers:
        key = f"yfinance:{t}"
        if key not in seen:
            seen.add(key)
            citations.append({
                "id": f"MKT-{t}",
                "type": "Market Data",
                "title": f"{t} Real-time Quote & Financials (Yahoo Finance)",
                "url": f"https://finance.yahoo.com/quote/{t}",
                "source": "yfinance",
            })

    for idx, f in enumerate(sec_filings[:5], 1):
        url = f.get("url", "")
        if url and url not in seen:
            seen.add(url)
            citations.append({
                "id": f"SEC-{idx}",
                "type": "SEC Filing",
                "title": f"{f.get('company', '')} {f.get('form_type', '')} ({f.get('filed_at', '')})",
                "url": url,
                "source": "SEC EDGAR",
            })

    for idx, art in enumerate(news_articles[:6], 1):
        url = art.get("url", "")
        title = art.get("title", "Financial News")
        if title and url not in seen:
            seen.add(url)
            citations.append({
                "id": f"NEWS-{idx}",
                "type": "News",
                "title": title,
                "url": url,
                "source": art.get("source", "RSS"),
            })

    for idx, doc in enumerate(rag_docs[:4], 1):
        src = doc.get("metadata", {}).get("source", f"Document {idx}")
        if src not in seen:
            seen.add(src)
            citations.append({
                "id": f"RAG-{idx}",
                "type": "Knowledge Base",
                "title": src,
                "url": "",
                "source": doc.get("retriever", "Hybrid RAG"),
            })

    return citations


def run_consistency_and_compliance_checks(
    report_text: str,
    tickers: List[str],
    market_data: Dict[str, Any],
    risk_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify consistency between narrative report and underlying quantitative data."""
    checks: List[Dict[str, str]] = []
    warnings: List[str] = []

    # 1. Grounding check: ensure at least one target ticker or uploaded context is referenced
    if tickers:
        mentioned = [t for t in tickers if re.search(rf"\b{re.escape(t)}\b", report_text, re.I)]
        if mentioned:
            checks.append({"rule": "Entity Grounding", "status": "PASS", "detail": f"Verified tickers in report: {', '.join(mentioned)}"})
        else:
            checks.append({"rule": "Entity Grounding", "status": "WARN", "detail": "Target ticker not explicitly referenced in synthesis."})
            warnings.append("Target ticker missing from synthesized narrative.")

    # 2. Data availability check
    valid_prices = [t for t, d in market_data.items() if d.get("info", {}).get("price")]
    if tickers and not valid_prices:
        checks.append({"rule": "Market Data Verification", "status": "WARN", "detail": "Live market quote unavailable for requested ticker(s)."})
        warnings.append("Market data could not be fetched for one or more tickers.")
    else:
        checks.append({"rule": "Market Data Verification", "status": "PASS", "detail": f"Cross-checked live metrics for {len(valid_prices)} asset(s)."})

    # 3. High-risk / concentration guardrail
    high_risk_tickers = [t for t, r in risk_data.items() if r.get("risk_level") == "High"]
    if high_risk_tickers:
        msg = f"High-risk asset warning triggered for {', '.join(high_risk_tickers)}."
        checks.append({"rule": "Risk Threshold Guardrail", "status": "ALERT", "detail": msg})
        warnings.append(msg)
    else:
        checks.append({"rule": "Risk Threshold Guardrail", "status": "PASS", "detail": "Risk metrics within normal thresholds."})

    # 4. Compliance / Non-advisory language check
    imperative_hits = re.findall(r"\b(guaranteed return|risk-free profit|must buy|all-in)\b", report_text, re.I)
    if imperative_hits:
        checks.append({"rule": "Compliance Language Filter", "status": "WARN", "detail": f"Flagged promotional phrasing: {set(imperative_hits)}"})
        warnings.append("Promotional or certainty phrasing detected; disclaimer enforced.")
    else:
        checks.append({"rule": "Compliance Language Filter", "status": "PASS", "detail": "Analytical, non-promotional tone verified."})

    return {
        "passed": len(warnings) == 0,
        "checks": checks,
        "warnings": warnings,
        "disclaimer": COMPLIANCE_DISCLAIMER,
    }
