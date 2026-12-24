"""
FINVERSE AI – Query Understanding Node
Detects user intent and extracts tickers/entities via fast rules + optional Groq refinement.
"""
import re
from typing import Dict, Any, List, Optional
from agents.base_agent import invoke_groq


COMPANY_TO_TICKER = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "nvidia": "NVDA",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "tesla": "TSLA",
    "meta": "META",
    "facebook": "META",
    "netflix": "NFLX",
    "amd": "AMD",
    "intel": "INTC",
    "jpmorgan": "JPM",
    "goldman": "GS",
    "berkshire": "BRK-B",
    "tsmc": "TSM",
    "reliance": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY",
    "hdfc": "HDFCBANK.NS",
    "spy": "SPY",
    "s&p": "SPY",
}

STOP_TICKERS = {
    "AI", "ML", "RAG", "SEC", "PDF", "CSV", "USD", "INR", "CEO", "CFO",
    "IPO", "ETF", "GDP", "CPI", "FED", "VAR", "ROE", "EPS", "PE", "USA",
    "AND", "THE", "FOR", "WITH", "WHAT", "HOW", "WHY", "RISK", "BUY", "SELL",
}


def understand_query(
    query: str,
    explicit_tickers: Optional[List[str]] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Detect intent and extract financial entities/tickers."""
    q_lower = query.lower()

    # 1. Extract tickers from explicit input, company names, and uppercase symbols
    found_tickers: List[str] = []
    if explicit_tickers:
        found_tickers.extend([t.strip().upper() for t in explicit_tickers if t.strip()])

    for name, ticker in COMPANY_TO_TICKER.items():
        if re.search(rf"\b{re.escape(name)}\b", q_lower):
            found_tickers.append(ticker)

    # Uppercase ticker tokens like AAPL, MSFT, BRK-B, RELIANCE.NS
    for tok in re.findall(r"\b[A-Z]{2,5}(?:\.[A-Z]{1,3}|-[A-Z])?\b", query):
        if tok not in STOP_TICKERS:
            found_tickers.append(tok)

    # Deduplicate preserving order
    tickers = list(dict.fromkeys(found_tickers))

    # 2. Detect intent
    if any(w in q_lower for w in ["portfolio", "allocat", "rebalanc", "diversif", "weight"]):
        intent = "portfolio_analysis"
    elif any(w in q_lower for w in ["predict", "forecast", "price target", "future", "scenario", "revenue"]):
        intent = "predictive_forecasting"
    elif any(w in q_lower for w in ["risk", "volatility", "var", "drawdown", "downside", "default"]):
        intent = "risk_analysis"
    elif any(w in q_lower for w in ["news", "filing", "10-k", "10-q", "sentiment", "document", "uploaded"]):
        intent = "research_and_rag"
    else:
        intent = "comprehensive_analysis"

    # Optional lightweight Groq entity check if no tickers detected
    if not tickers and api_key:
        res = invoke_groq(
            system_prompt="Extract stock ticker symbols mentioned or implied in the query. Reply ONLY with comma-separated uppercase tickers or NONE.",
            user_prompt=query,
            api_key=api_key,
            model_name=model_name,
            temperature=0.0,
        )
        if res and "NONE" not in res.upper():
            for part in res.split(","):
                clean = re.sub(r"[^A-Z0-9.\-]", "", part.strip().upper())
                if 1 <= len(clean) <= 12 and clean not in STOP_TICKERS:
                    tickers.append(clean)
            tickers = list(dict.fromkeys(tickers))

    entities = list(dict.fromkeys(tickers + [w.capitalize() for w in COMPANY_TO_TICKER if w in q_lower]))
    return {
        "intent": intent,
        "tickers": tickers[:5],
        "entities": entities,
    }
