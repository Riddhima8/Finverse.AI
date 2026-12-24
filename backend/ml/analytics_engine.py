"""
FINVERSE AI – ML & Analytics Layer
Implements Return Forecasting (XGBoost), Volatility Forecasting, Risk/Default Scoring,
Revenue Projection, and Bull/Base/Bear Scenario Analysis.
"""
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from loguru import logger


class FinancialAnalyticsEngine:
    """Fast, real-data ML models for predictive financial analytics."""

    FEATURE_COLS = [
        "ret_1d", "ret_5d", "ret_20d", "vol_20d",
        "ma_ratio_20", "ma_ratio_50", "rsi_14", "vol_chg",
    ]

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        close = data["Close"]
        data["ret_1d"] = close.pct_change(1)
        data["ret_5d"] = close.pct_change(5)
        data["ret_20d"] = close.pct_change(20)
        data["vol_20d"] = data["ret_1d"].rolling(20).std() * np.sqrt(252)
        ma20 = close.rolling(20).mean()
        ma50 = close.rolling(50).mean()
        data["ma_ratio_20"] = (close / ma20) - 1.0
        data["ma_ratio_50"] = (close / ma50) - 1.0

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        data["rsi_14"] = 100 - (100 / (1 + rs))
        data["vol_chg"] = data["Volume"].pct_change(5).clip(-1, 5)

        # Target: next 5-day forward return
        data["target_5d_ret"] = close.shift(-5) / close - 1.0
        return data.replace([np.inf, -np.inf], np.nan)

    def forecast_returns_and_price(
        self, hist: pd.DataFrame, horizon_days: int = 20
    ) -> Dict[str, Any]:
        """Train an XGBoost regressor on technical/momentum features to forecast returns & price."""
        if hist.empty or len(hist) < 70:
            return {"error": "Insufficient historical data (need >= 70 trading days)."}

        featured = self._engineer_features(hist)
        train_df = featured.dropna(subset=self.FEATURE_COLS + ["target_5d_ret"])
        latest_row = featured.dropna(subset=self.FEATURE_COLS).iloc[[-1]]

        if len(train_df) < 30 or latest_row.empty:
            return {"error": "Insufficient clean feature rows for ML training."}

        X = train_df[self.FEATURE_COLS]
        y = train_df["target_5d_ret"]

        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        model = XGBRegressor(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train)

        # Validation directional accuracy
        preds_test = model.predict(X_test)
        dir_acc = float(np.mean(np.sign(preds_test) == np.sign(y_test)) * 100) if len(y_test) else 50.0
        mae = float(np.mean(np.abs(preds_test - y_test)) * 100) if len(y_test) else 0.0

        # Forecast
        pred_5d_ret = float(model.predict(latest_row[self.FEATURE_COLS])[0])
        pred_5d_ret = float(np.clip(pred_5d_ret, -0.25, 0.25))
        current_price = float(hist["Close"].iloc[-1])

        # Scale smoothly to horizon_days
        steps = max(1, horizon_days // 5)
        daily_drift = (1 + pred_5d_ret) ** (1 / 5) - 1
        forecast_series = []
        last_date = hist.index[-1]
        for day in range(1, horizon_days + 1):
            proj_price = current_price * ((1 + daily_drift) ** day)
            forecast_series.append({
                "day": day,
                "date": str((last_date + pd.Timedelta(days=int(day * 1.4))).date()),
                "predicted_price": round(float(proj_price), 2),
            })

        expected_horizon_ret = ((1 + daily_drift) ** horizon_days - 1) * 100
        return {
            "model": model,
            "X_train": X_train,
            "X_latest": latest_row[self.FEATURE_COLS],
            "current_price": round(current_price, 2),
            "predicted_5d_return_pct": round(pred_5d_ret * 100, 2),
            "predicted_horizon_return_pct": round(float(expected_horizon_ret), 2),
            "predicted_target_price": forecast_series[-1]["predicted_price"],
            "horizon_days": horizon_days,
            "directional_accuracy_pct": round(dir_acc, 1),
            "validation_mae_pct": round(mae, 2),
            "forecast_series": forecast_series,
            "feature_values": latest_row[self.FEATURE_COLS].iloc[0].to_dict(),
        }

    def forecast_volatility(self, hist: pd.DataFrame) -> Dict[str, Any]:
        """Forecast annualized volatility using EWMA (RiskMetrics lambda=0.94)."""
        if hist.empty or len(hist) < 30:
            return {"current_vol_pct": None, "ewma_forecast_vol_pct": None, "regime": "Unknown"}

        returns = hist["Close"].pct_change().dropna()
        realized_20d = float(returns.tail(20).std() * np.sqrt(252) * 100)
        ewma_var = float(returns.ewm(alpha=0.06, adjust=False).var().iloc[-1])
        ewma_vol = float(np.sqrt(ewma_var * 252) * 100)

        if ewma_vol < 18:
            regime = "Low Volatility"
        elif ewma_vol < 32:
            regime = "Moderate Volatility"
        else:
            regime = "High Volatility"

        return {
            "current_vol_pct": round(realized_20d, 2),
            "ewma_forecast_vol_pct": round(ewma_vol, 2),
            "regime": regime,
        }

    def predict_risk_score(
        self, info: Dict[str, Any], ratios: Dict[str, Any], vol_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compute quantitative financial & default risk score (0-100, higher = riskier)."""
        score = 35.0
        factors = []

        vol = vol_data.get("ewma_forecast_vol_pct") or ratios.get("volatility_annual") or 25.0
        if vol > 40:
            score += 22
            factors.append(f"High annualized volatility ({vol:.1f}%)")
        elif vol > 25:
            score += 10
            factors.append(f"Moderate volatility ({vol:.1f}%)")
        else:
            score -= 5

        beta = info.get("beta")
        if isinstance(beta, (int, float)):
            if beta > 1.4:
                score += 12
                factors.append(f"Elevated market beta ({beta:.2f})")
            elif beta < 0.8:
                score -= 5

        dte = info.get("debt_to_equity")
        if isinstance(dte, (int, float)):
            if dte > 150:
                score += 15
                factors.append(f"High leverage (Debt/Equity: {dte:.1f})")
            elif dte < 50:
                score -= 6

        margin = info.get("profit_margin")
        if isinstance(margin, (int, float)):
            if margin < 0:
                score += 18
                factors.append(f"Negative profit margin ({margin*100:.1f}%)")
            elif margin > 0.15:
                score -= 8

        mdd = ratios.get("max_drawdown")
        if isinstance(mdd, (int, float)) and mdd < -30:
            score += 10
            factors.append(f"Deep 1Y max drawdown ({mdd:.1f}%)")

        score = float(np.clip(score, 5, 95))
        level = "Low" if score < 35 else "Moderate" if score < 65 else "High"
        return {
            "risk_score": round(score, 1),
            "risk_level": level,
            "default_risk_proxy": "Low" if score < 55 else "Elevated",
            "key_risk_drivers": factors or ["Balanced leverage and volatility metrics"],
        }

    def forecast_revenue_trend(self, financials: Dict[str, Any]) -> Dict[str, Any]:
        """Project next-period revenue using Ridge regression on historical annual revenues."""
        inc = financials.get("income_statement", {})
        if not inc:
            return {"available": False, "note": "Income statement unavailable."}

        # income_statement keys are dates -> row labels
        rev_points: List[Tuple[str, float]] = []
        for period_col, row_dict in inc.items():
            if not isinstance(row_dict, dict):
                continue
            for label in ("Total Revenue", "Operating Revenue", "Revenue"):
                val = row_dict.get(label)
                if isinstance(val, (int, float)) and not np.isnan(val) and val > 0:
                    rev_points.append((str(period_col)[:10], float(val)))
                    break

        rev_points.sort(key=lambda x: x[0])
        if len(rev_points) < 2:
            return {"available": False, "note": "Insufficient historical revenue periods."}

        y = np.array([p[1] for p in rev_points])
        X = np.arange(len(y)).reshape(-1, 1)
        reg = Ridge(alpha=0.5).fit(X, y)
        next_rev = float(reg.predict([[len(y)]])[0])
        last_rev = float(y[-1])
        growth_pct = ((next_rev - last_rev) / last_rev * 100) if last_rev else 0.0

        return {
            "available": True,
            "historical": [{"period": p, "revenue": v} for p, v in rev_points],
            "next_period_predicted_revenue": round(next_rev, 2),
            "projected_growth_pct": round(growth_pct, 2),
        }

    def run_scenario_analysis(
        self,
        current_price: float,
        annual_vol_pct: float,
        base_return_pct: float,
        horizon_days: int = 30,
    ) -> List[Dict[str, Any]]:
        """Generate Bull, Base, and Bear price scenarios over horizon_days."""
        if not current_price:
            return []
        vol = (annual_vol_pct or 25.0) / 100.0
        t_years = horizon_days / 252.0
        sigma_t = vol * np.sqrt(t_years)
        base_r = (base_return_pct or 0.0) / 100.0

        scenarios = [
            ("Bull Case (+1σ)", base_r + sigma_t),
            ("Base Case (ML Drift)", base_r),
            ("Bear Case (-1σ)", base_r - sigma_t),
            ("Stress Case (-2σ)", base_r - 2 * sigma_t),
        ]
        results = []
        for name, ret in scenarios:
            target = current_price * (1 + ret)
            results.append({
                "scenario": name,
                "horizon_days": horizon_days,
                "projected_return_pct": round(ret * 100, 2),
                "projected_price": round(float(target), 2),
            })
        return results


analytics_engine = FinancialAnalyticsEngine()
