"""
FINVERSE AI – Portfolio Analysis Agent
Computes allocation weights (Equal-Weight vs Inverse-Volatility Risk Parity),
correlation metrics, and rebalancing insights.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from agents.base_agent import BaseFinancialAgent
from data.market_data import market_service


class PortfolioAnalysisAgent(BaseFinancialAgent):
    name = "Portfolio Analysis Agent"
    role = "Portfolio allocation, diversification, and rebalancing analysis"

    DEFAULT_PEERS = ["AAPL", "MSFT", "NVDA", "SPY"]

    def run(
        self,
        query: str,
        tickers: List[str],
        market_data: Dict[str, Any],
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        # If user queried 0 or 1 ticker, benchmark against a core diversified basket
        basket = list(dict.fromkeys(tickers))
        if len(basket) < 2:
            for peer in self.DEFAULT_PEERS:
                if peer not in basket:
                    basket.append(peer)
                if len(basket) >= 4:
                    break

        returns_map = {}
        for t in basket:
            hist = market_data.get(t, {}).get("history")
            if hist is None or hist.empty:
                hist = market_service.get_historical_prices(t, period="1y")
            if not hist.empty and "Close" in hist.columns:
                returns_map[t] = hist["Close"].pct_change().dropna()

        if len(returns_map) < 2:
            return {
                "agent": self.name,
                "summary": "Insufficient multi-asset history to compute portfolio diversification metrics.",
                "used_llm": False,
                "allocations": [],
                "correlation": {},
            }

        ret_df = pd.DataFrame(returns_map).dropna()
        vols = ret_df.std() * np.sqrt(252)
        ann_rets = ret_df.mean() * 252

        inv_vol = 1.0 / vols.replace(0, np.nan)
        rp_weights = (inv_vol / inv_vol.sum()).fillna(1.0 / len(ret_df.columns))

        port_ret = float((ret_df.mean() * rp_weights).sum() * 252 * 100)
        cov = ret_df.cov() * 252
        w_vec = rp_weights.values
        port_vol = float(np.sqrt(w_vec @ cov.values @ w_vec) * 100)
        port_sharpe = round((port_ret / 100 - 0.045) / (port_vol / 100), 2) if port_vol > 0 else 0.0

        corr_matrix = ret_df.corr().round(2).to_dict()
        allocations = []
        for t in ret_df.columns:
            allocations.append({
                "ticker": t,
                "risk_parity_weight_pct": round(float(rp_weights[t] * 100), 1),
                "equal_weight_pct": round(100.0 / len(ret_df.columns), 1),
                "annual_return_pct": round(float(ann_rets[t] * 100), 2),
                "annual_vol_pct": round(float(vols[t] * 100), 2),
            })

        alloc_lines = "\n".join(
            f"- {a['ticker']}: Recommended Risk-Parity Weight **{a['risk_parity_weight_pct']}%** "
            f"(Equal: {a['equal_weight_pct']}%, 1Y Ret: {a['annual_return_pct']}%, Vol: {a['annual_vol_pct']}%)"
            for a in allocations
        )
        fallback = (
            f"**Portfolio Basket ({', '.join(ret_df.columns)}):**\n"
            f"- Expected Annualized Return (Historical Blend): **{port_ret:.2f}%**\n"
            f"- Portfolio Annualized Volatility: **{port_vol:.2f}%** | Portfolio Sharpe: **{port_sharpe}**\n\n"
            f"**Suggested Risk-Parity Rebalancing:**\n{alloc_lines}"
        )

        llm_res = self.llm_summarize(
            system_prompt=(
                "You are the Portfolio Analysis Agent in FINVERSE AI. Provide actionable diversification, "
                "correlation, and rebalancing insights based on the risk-parity allocation metrics."
            ),
            user_prompt=f"Query: {query}\n\n{fallback}",
            fallback_text=fallback,
            api_key=api_key,
            model_name=model_name,
        )

        return {
            "agent": self.name,
            "summary": llm_res["summary"],
            "used_llm": llm_res["used_llm"],
            "allocations": allocations,
            "portfolio_stats": {
                "expected_return_pct": round(port_ret, 2),
                "portfolio_vol_pct": round(port_vol, 2),
                "sharpe_ratio": port_sharpe,
            },
            "correlation": corr_matrix,
        }


portfolio_agent = PortfolioAnalysisAgent()
