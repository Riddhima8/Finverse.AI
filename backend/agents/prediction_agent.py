"""
FINVERSE AI – Prediction Agent
Runs XGBoost return/price forecasting, EWMA volatility, revenue projection,
Bull/Base/Bear scenario modeling, and SHAP explainability.
"""
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseFinancialAgent
from ml.analytics_engine import analytics_engine
from explainability.shap_explainer import explain_prediction


class PredictionAgent(BaseFinancialAgent):
    name = "Prediction Agent"
    role = "ML return, price, revenue & volatility forecasting with SHAP explanations"

    def run(
        self,
        query: str,
        tickers: List[str],
        market_data: Dict[str, Any],
        horizon_days: int = 20,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        predictions: Dict[str, Any] = {}
        blocks = []

        for t in tickers[:2]:
            data = market_data.get(t, {})
            hist = data.get("history")
            financials = data.get("financials", {})
            if hist is None or hist.empty:
                continue

            price_fc = analytics_engine.forecast_returns_and_price(hist, horizon_days=horizon_days)
            vol_fc = analytics_engine.forecast_volatility(hist)
            rev_fc = analytics_engine.forecast_revenue_trend(financials)

            if price_fc.get("error"):
                blocks.append(f"### {t} Forecast\n- {price_fc['error']}")
                continue

            shap_info = explain_prediction(price_fc)
            scenarios = analytics_engine.run_scenario_analysis(
                current_price=price_fc["current_price"],
                annual_vol_pct=vol_fc.get("ewma_forecast_vol_pct") or 25.0,
                base_return_pct=price_fc["predicted_horizon_return_pct"],
                horizon_days=horizon_days,
            )

            # Strip non-serializable model/dataframe objects before storing in state
            clean_fc = {
                k: v for k, v in price_fc.items() if k not in {"model", "X_train", "X_latest"}
            }
            predictions[t] = {
                "price_forecast": clean_fc,
                "volatility_forecast": vol_fc,
                "revenue_forecast": rev_fc,
                "scenarios": scenarios,
                "shap": shap_info,
            }

            top_drivers = ", ".join(
                f"{f['feature']} ({f['impact']:+.4f})" for f in shap_info.get("features", [])[:3]
            )
            rev_note = ""
            if rev_fc.get("available"):
                rev_note = f"\n- Revenue Trend Projection: ${rev_fc['next_period_predicted_revenue']/1e9:.2f}B ({rev_fc['projected_growth_pct']:+.1f}%)"

            blocks.append(
                f"### {t} ({horizon_days}-Day ML Forecast)\n"
                f"- Current Price: ${clean_fc['current_price']} -> Target: **${clean_fc['predicted_target_price']}** "
                f"({clean_fc['predicted_horizon_return_pct']:+.2f}%)\n"
                f"- Validation Directional Accuracy: {clean_fc['directional_accuracy_pct']}% | MAE: {clean_fc['validation_mae_pct']}%\n"
                f"- EWMA Volatility Forecast: {vol_fc.get('ewma_forecast_vol_pct')}% ({vol_fc.get('regime')})"
                f"{rev_note}\n"
                f"- Top SHAP Drivers: {top_drivers or 'N/A'}"
            )

        fallback = "\n\n".join(blocks) if blocks else "No ML forecasts generated (insufficient ticker price history)."

        llm_res = self.llm_summarize(
            system_prompt=(
                "You are the Prediction Agent in FINVERSE AI. Summarize the XGBoost price/return forecast, "
                "scenario analysis, volatility regime, and SHAP feature drivers objectively, noting model uncertainty."
            ),
            user_prompt=f"Query: {query}\n\nML Forecasts:\n{fallback}",
            fallback_text=fallback,
            api_key=api_key,
            model_name=model_name,
        )

        return {
            "agent": self.name,
            "summary": llm_res["summary"],
            "used_llm": llm_res["used_llm"],
            "predictions": predictions,
        }


prediction_agent = PredictionAgent()
