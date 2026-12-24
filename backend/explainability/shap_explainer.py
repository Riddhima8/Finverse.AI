"""
FINVERSE AI – SHAP Explainability Module
Explains XGBoost return forecasts using SHAP values (with feature-importance fallback).
"""
from typing import Dict, Any, List
import numpy as np
from loguru import logger


def explain_prediction(forecast_result: Dict[str, Any]) -> Dict[str, Any]:
    """Compute feature attribution for the latest ML prediction."""
    model = forecast_result.get("model")
    X_latest = forecast_result.get("X_latest")
    if model is None or X_latest is None:
        return {"available": False, "features": []}

    feature_names = list(X_latest.columns)
    feature_vals = X_latest.iloc[0].to_dict()

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_latest)
        vals = np.array(shap_vals).flatten()
        method = "SHAP TreeExplainer"
    except Exception as e:
        logger.warning(f"SHAP TreeExplainer fallback ({e}); using model importances.")
        vals = np.array(getattr(model, "feature_importances_", np.zeros(len(feature_names))))
        method = "XGBoost Feature Importance"

    contributions: List[Dict[str, Any]] = []
    for name, val in zip(feature_names, vals):
        contributions.append({
            "feature": name,
            "value": round(float(feature_vals.get(name, 0.0)), 4),
            "impact": round(float(val), 5),
        })

    contributions.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return {
        "available": True,
        "method": method,
        "features": contributions,
    }
