"""
FINVERSE AI – Risk Analysis Agent
Evaluates volatility, Value-at-Risk (VaR), max drawdown, beta, and risk/default scores.
"""
from typing import Dict, Any, List, Optional
import numpy as np
from agents.base_agent import BaseFinancialAgent
from ml.analytics_engine import analytics_engine


class RiskAnalysisAgent(BaseFinancialAgent):
    name = "Risk Analysis Agent"
    role = "Risk assessment, volatility, Value-at-Risk, and downside analysis"

    def run(
        self,
        query: str,
        tickers: List[str],
        market_data: Dict[str, Any],
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        risk_profiles: Dict[str, Any] = {}
        blocks = []

        for t in tickers:
            data = market_data.get(t, {})
            info = data.get("info", {})
            ratios = data.get("ratios", {})
            hist = data.get("history")

            vol_data = analytics_engine.forecast_volatility(hist) if hist is not None and not hist.empty else {}
            risk_score = analytics_engine.predict_risk_score(info, ratios, vol_data)

            var_95 = None
            cvar_95 = None
            if hist is not None and not hist.empty and "Returns" in hist.columns:
                rets = hist["Returns"].dropna()
                if len(rets) > 10:
                    var_95 = round(float(np.percentile(rets, 5) * 100), 2)
                    tail = rets[rets <= np.percentile(rets, 5)]
                    cvar_95 = round(float(tail.mean() * 100), 2) if len(tail) else var_95

            profile = {
                **risk_score,
                **vol_data,
                "beta": info.get("beta"),
                "max_drawdown_pct": ratios.get("max_drawdown"),
                "daily_var_95_pct": var_95,
                "daily_cvar_95_pct": cvar_95,
            }
            risk_profiles[t] = profile

            drivers = "; ".join(profile.get("key_risk_drivers", []))
            blocks.append(
                f"### {t} Risk Profile — **{profile['risk_level']} Risk ({profile['risk_score']}/100)**\n"
                f"- EWMA Volatility Forecast: {profile.get('ewma_forecast_vol_pct', 'N/A')}% ({profile.get('regime', 'Unknown')})\n"
                f"- 1Y Max Drawdown: {profile.get('max_drawdown_pct', 'N/A')}% | Beta: {profile.get('beta', 'N/A')}\n"
                f"- Daily 95% VaR: {var_95}% | Conditional VaR (ES): {cvar_95}%\n"
                f"- Credit/Default Proxy: {profile.get('default_risk_proxy')} | Key Drivers: {drivers}"
            )

        fallback = "\n\n".join(blocks) if blocks else "No risk profile could be computed without market history."

        llm_res = self.llm_summarize(
            system_prompt=(
                "You are the Risk Analysis Agent in FINVERSE AI. Interpret volatility, VaR, drawdown, "
                "leverage, and downside risk clearly using the provided quantitative risk metrics."
            ),
            user_prompt=f"Query: {query}\n\nQuantitative Risk Data:\n{fallback}",
            fallback_text=fallback,
            api_key=api_key,
            model_name=model_name,
        )

        return {
            "agent": self.name,
            "summary": llm_res["summary"],
            "used_llm": llm_res["used_llm"],
            "risk_profiles": risk_profiles,
        }


risk_analysis_agent = RiskAnalysisAgent()
