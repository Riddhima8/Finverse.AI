"""
FINVERSE AI – Financial Analysis Agent
Evaluates company fundamentals, valuation ratios, profitability, and balance sheet health.
"""
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseFinancialAgent


def _fmt_num(val: Any, suffix: str = "", pct: bool = False) -> str:
    if val is None or val == "":
        return "N/A"
    try:
        num = float(val)
        if pct:
            return f"{num * 100:.2f}%"
        if abs(num) >= 1e12:
            return f"${num / 1e12:.2f}T"
        if abs(num) >= 1e9:
            return f"${num / 1e9:.2f}B"
        if abs(num) >= 1e6:
            return f"${num / 1e6:.2f}M"
        return f"{num:.2f}{suffix}"
    except Exception:
        return str(val)


class FinancialAnalysisAgent(BaseFinancialAgent):
    name = "Financial Analysis Agent"
    role = "Company/industry fundamentals, valuation ratios, and financial metrics"

    def run(
        self,
        query: str,
        tickers: List[str],
        market_data: Dict[str, Any],
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        company_metrics: Dict[str, Any] = {}
        blocks = []

        for t in tickers:
            data = market_data.get(t, {})
            info = data.get("info", {})
            ratios = data.get("ratios", {})
            if not info or info.get("error"):
                continue

            metrics = {
                "name": info.get("name", t),
                "sector": info.get("sector", "Unknown"),
                "price": info.get("price"),
                "market_cap": info.get("market_cap"),
                "pe_ratio": info.get("pe_ratio"),
                "forward_pe": info.get("forward_pe"),
                "eps": info.get("eps"),
                "revenue": info.get("revenue"),
                "profit_margin": info.get("profit_margin"),
                "roe": info.get("return_on_equity"),
                "debt_to_equity": info.get("debt_to_equity"),
                "free_cash_flow": info.get("free_cash_flow"),
                "annual_return_pct": ratios.get("annual_return"),
                "sharpe_ratio": ratios.get("sharpe_ratio"),
            }
            company_metrics[t] = metrics

            blocks.append(
                f"### {metrics['name']} ({t}) — {metrics['sector']}\n"
                f"- Price: ${_fmt_num(metrics['price'])} | Market Cap: {_fmt_num(metrics['market_cap'])}\n"
                f"- Trailing P/E: {_fmt_num(metrics['pe_ratio'])} | Forward P/E: {_fmt_num(metrics['forward_pe'])} | EPS: {_fmt_num(metrics['eps'])}\n"
                f"- Revenue: {_fmt_num(metrics['revenue'])} | Profit Margin: {_fmt_num(metrics['profit_margin'], pct=True)} | ROE: {_fmt_num(metrics['roe'], pct=True)}\n"
                f"- Debt/Equity: {_fmt_num(metrics['debt_to_equity'])} | Free Cash Flow: {_fmt_num(metrics['free_cash_flow'])}\n"
                f"- 1Y Annualized Return: {metrics['annual_return_pct']}% | Sharpe Ratio: {metrics['sharpe_ratio']}"
            )

        fallback = "\n\n".join(blocks) if blocks else "No fundamental market data available for the specified query."

        llm_res = self.llm_summarize(
            system_prompt=(
                "You are the Financial Analysis Agent in FINVERSE AI. Analyze valuation, profitability, "
                "cash flow, and growth quality using the exact metrics provided. Highlight strengths and red flags."
            ),
            user_prompt=f"Query: {query}\n\nFundamental Metrics:\n{fallback}",
            fallback_text=fallback,
            api_key=api_key,
            model_name=model_name,
        )

        return {
            "agent": self.name,
            "summary": llm_res["summary"],
            "used_llm": llm_res["used_llm"],
            "metrics": company_metrics,
        }


financial_analysis_agent = FinancialAnalysisAgent()
