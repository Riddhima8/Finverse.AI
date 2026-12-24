"""
Unit & smoke tests for FINVERSE AI core modules (offline-safe).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from orchestration.query_understanding import understand_query
from orchestration.planner import plan_agents
from ml.analytics_engine import analytics_engine
from explainability.shap_explainer import explain_prediction
from explainability.guardrails import run_consistency_and_compliance_checks
from rag.bm25_retriever import BM25Retriever
from rag.knowledge_graph import FinancialKnowledgeGraph


def test_query_understanding_and_planner():
    qu = understand_query("Analyze Apple and NVDA risk profile and price forecast")
    assert "AAPL" in qu["tickers"]
    assert "NVDA" in qu["tickers"]
    agents = plan_agents(qu["intent"], "Analyze Apple risk and forecast", qu["tickers"])
    assert "risk" in agents
    assert "prediction" in agents
    assert "report" in agents


def test_ml_forecast_and_shap():
    dates = pd.date_range("2025-01-01", periods=150, freq="B")
    rng = np.random.default_rng(42)
    prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.015, size=len(dates)))
    hist = pd.DataFrame({
        "Open": prices * 0.995,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": rng.integers(1_000_000, 5_000_000, size=len(dates)),
    }, index=dates)

    fc = analytics_engine.forecast_returns_and_price(hist, horizon_days=15)
    assert "predicted_target_price" in fc
    assert len(fc["forecast_series"]) == 15

    shap_res = explain_prediction(fc)
    assert shap_res["available"] is True
    assert len(shap_res["features"]) > 0

    vol_res = analytics_engine.forecast_volatility(hist)
    assert vol_res["ewma_forecast_vol_pct"] > 0

    scenarios = analytics_engine.run_scenario_analysis(
        current_price=fc["current_price"],
        annual_vol_pct=vol_res["ewma_forecast_vol_pct"],
        base_return_pct=fc["predicted_horizon_return_pct"],
    )
    assert len(scenarios) == 4


def test_bm25_and_knowledge_graph(tmp_path):
    bm25 = BM25Retriever()
    bm25.add_text("Apple revenue grew strongly driven by iPhone and Services.", {"source": "test"})
    bm25.add_text("NVIDIA leads datacenter GPU market.", {"source": "test2"})
    hits = bm25.search("Apple iPhone revenue")
    assert len(hits) >= 1
    assert "Apple" in hits[0]["content"]

    kg = FinancialKnowledgeGraph(db_path=str(tmp_path / "kg.json"))
    sub = kg.get_subgraph(["AAPL"])
    assert len(sub["nodes"]) > 0
    assert len(sub["edges"]) > 0


def test_guardrails():
    res = run_consistency_and_compliance_checks(
        report_text="AAPL shows solid margins and moderate volatility.",
        tickers=["AAPL"],
        market_data={"AAPL": {"info": {"price": 220.0}}},
        risk_data={"AAPL": {"risk_level": "Moderate"}},
    )
    assert res["passed"] is True


def test_langgraph_orchestration_smoke(monkeypatch):
    """Verify full LangGraph StateGraph runs end-to-end with mocked external data."""
    import orchestration.graph as gmod
    import agents.research_agent as ra
    import agents.portfolio_agent as pa

    dates = pd.date_range("2025-01-01", periods=120, freq="B")
    rng = np.random.default_rng(7)
    prices = 180 * np.cumprod(1 + rng.normal(0.0004, 0.012, size=len(dates)))
    hist = pd.DataFrame({
        "Open": prices * 0.995,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": rng.integers(1_000_000, 4_000_000, size=len(dates)),
    }, index=dates)
    hist["Returns"] = hist["Close"].pct_change()

    monkeypatch.setattr(gmod.market_service, "get_stock_info", lambda t: {
        "ticker": t, "name": f"{t} Corp", "sector": "Technology", "industry": "Software",
        "price": float(prices[-1]), "market_cap": 2e12, "pe_ratio": 28.0, "beta": 1.1,
        "profit_margin": 0.25, "debt_to_equity": 40.0, "description": f"{t} builds cloud software.",
    })
    monkeypatch.setattr(gmod.market_service, "get_historical_prices", lambda t, period="1y": hist)
    monkeypatch.setattr(pa.market_service, "get_historical_prices", lambda t, period="1y": hist)
    monkeypatch.setattr(gmod.market_service, "calculate_financial_ratios", lambda t: {
        "annual_return": 14.5, "sharpe_ratio": 1.1, "max_drawdown": -12.3, "volatility_annual": 19.0
    })
    monkeypatch.setattr(gmod.market_service, "get_financials", lambda t: {})
    monkeypatch.setattr(gmod.alternative_service, "get_macro_indicators", lambda: {})
    monkeypatch.setattr(ra.news_service, "get_stock_news", lambda t, limit=5: [
        {"title": f"{t} beats quarterly earnings", "summary": "Strong growth", "url": "https://example.com", "source": "Test", "ticker": t}
    ])
    monkeypatch.setattr(ra.sec_service, "get_recent_filings", lambda t, limit=3: [])

    out = gmod.run_finverse_pipeline("Analyze AAPL outlook, risk, and price forecast", horizon_days=10)
    assert out["tickers"] == ["AAPL"]
    assert "report_markdown" in out and "AAPL" in out["report_markdown"]
    assert len(out["citations"]) >= 1
    assert len(out["reasoning_trace"]) >= 5

