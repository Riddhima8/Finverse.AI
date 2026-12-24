"""
FINVERSE AI – Planner / Router Node
Selects which specialized agents to activate for the given intent and query.
"""
from typing import List


INTENT_TO_AGENTS = {
    "comprehensive_analysis": [
        "research", "financial", "risk", "prediction", "portfolio", "report"
    ],
    "risk_analysis": ["research", "financial", "risk", "report"],
    "predictive_forecasting": ["financial", "risk", "prediction", "report"],
    "portfolio_analysis": ["financial", "risk", "portfolio", "report"],
    "research_and_rag": ["research", "financial", "report"],
}


def plan_agents(intent: str, query: str, tickers: List[str]) -> List[str]:
    """Select ordered list of agents to execute."""
    agents = list(INTENT_TO_AGENTS.get(intent, INTENT_TO_AGENTS["comprehensive_analysis"]))
    q_lower = query.lower()

    if any(k in q_lower for k in ["predict", "forecast", "target"]) and "prediction" not in agents:
        agents.insert(-1, "prediction")
    if any(k in q_lower for k in ["portfolio", "rebalanc", "allocat"]) and "portfolio" not in agents:
        agents.insert(-1, "portfolio")
    if not tickers:
        # Without tickers, focus on research/RAG + report
        return ["research", "report"]

    return agents
