"""
FINVERSE AI – Report & Reasoning Agent
Synthesizes outputs from all specialized agents into an Explainable Financial Report.
"""
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseFinancialAgent


class ReportReasoningAgent(BaseFinancialAgent):
    name = "Report & Reasoning Agent"
    role = "Synthesizes executive report, investment analysis, assumptions, and citations"

    def run(
        self,
        query: str,
        tickers: List[str],
        agent_outputs: Dict[str, Any],
        citations: List[Dict[str, str]],
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        sections = []
        for agent_key, label in [
            ("research", "Research & News Sentiment"),
            ("financial", "Fundamental & Financial Analysis"),
            ("risk", "Risk Assessment"),
            ("prediction", "ML Predictive Analytics"),
            ("portfolio", "Portfolio & Allocation Insights"),
        ]:
            out = agent_outputs.get(agent_key)
            if out and out.get("summary"):
                sections.append(f"## {label}\n{out['summary']}")

        combined = "\n\n".join(sections)
        cite_refs = "\n".join(f"- [{c['id']}] {c['title']} ({c['source']})" for c in citations[:8])

        fallback_report = (
            f"# FINVERSE AI – Explainable Financial Report\n"
            f"**Query:** {query}\n"
            f"**Assets Analyzed:** {', '.join(tickers) if tickers else 'General / Uploaded Documents'}\n\n"
            f"{combined}\n\n"
            f"## Key Assumptions & Methodology\n"
            f"- Market prices and financial statements are sourced from Yahoo Finance (`yfinance`) and SEC EDGAR.\n"
            f"- Return forecasts use an XGBoost regressor trained on rolling 1-year technical & momentum features.\n"
            f"- Volatility uses RiskMetrics EWMA (alpha=0.06); portfolio weights use inverse-volatility risk parity.\n\n"
            f"## Sources & Citations\n{cite_refs or 'No external sources attached.'}"
        )

        llm_res = self.llm_summarize(
            system_prompt=(
                "You are the Report & Reasoning Agent in FINVERSE AI. Produce a crisp, well-structured "
                "Explainable Financial Report in Markdown with sections: "
                "1) Key Findings, 2) Investment & Fundamental Analysis, 3) Risk Assessment, "
                "4) ML Predictions & Scenarios, 5) Portfolio Insights, 6) Key Assumptions. "
                "Cite source IDs like [MKT-AAPL], [NEWS-1], [SEC-1], [RAG-1] where relevant. "
                "Never invent figures not present in the agent outputs."
            ),
            user_prompt=(
                f"User Query: {query}\nTarget Tickers: {tickers}\n\n"
                f"Agent Outputs:\n{combined[:5000]}\n\n"
                f"Available Citations:\n{cite_refs}"
            ),
            fallback_text=fallback_report,
            api_key=api_key,
            model_name=model_name,
        )

        return {
            "agent": self.name,
            "report_markdown": llm_res["summary"],
            "used_llm": llm_res["used_llm"],
        }


report_agent = ReportReasoningAgent()
