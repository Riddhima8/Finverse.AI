"""
FINVERSE AI – LangGraph Orchestration Workflow
Connects Query Understanding -> Planner -> Hybrid RAG & Data -> Specialized Agents -> Synthesizer & Guardrails.
"""
from typing import Dict, Any, Callable, Optional
from langgraph.graph import StateGraph, END
from loguru import logger

from orchestration.state_manager import FinverseState
from orchestration.query_understanding import understand_query
from orchestration.planner import plan_agents
from data.market_data import market_service
from data.alternative_data import alternative_service
from rag.context_builder import get_context_builder
from rag.knowledge_graph import get_knowledge_graph
from agents.research_agent import research_agent
from agents.financial_analysis_agent import financial_analysis_agent
from agents.risk_analysis_agent import risk_analysis_agent
from agents.portfolio_agent import portfolio_agent
from agents.prediction_agent import prediction_agent
from agents.report_agent import report_agent
from explainability.guardrails import link_citations, run_consistency_and_compliance_checks


def build_finverse_graph(progress_cb: Optional[Callable[[str, str], None]] = None):
    """Build and compile the LangGraph StateGraph for FINVERSE AI."""

    def _emit(step: str, detail: str):
        if progress_cb:
            try:
                progress_cb(step, detail)
            except Exception:
                pass

    def node_query_understanding(state: FinverseState) -> Dict[str, Any]:
        _emit("Query Understanding", "Detecting intent & extracting financial entities...")
        qu = understand_query(
            query=state["query"],
            explicit_tickers=state.get("explicit_tickers"),
            api_key=state.get("api_key"),
            model_name=state.get("model_name"),
        )
        trace = list(state.get("reasoning_trace", []))
        trace.append({
            "step": "Query Understanding",
            "detail": f"Intent='{qu['intent']}', Tickers={qu['tickers'] or 'None'}",
        })
        return {
            "intent": qu["intent"],
            "tickers": qu["tickers"],
            "entities": qu["entities"],
            "reasoning_trace": trace,
        }

    def node_planner(state: FinverseState) -> Dict[str, Any]:
        _emit("Planner / Router", "Selecting specialized financial agents...")
        selected = plan_agents(state["intent"], state["query"], state.get("tickers", []))
        trace = list(state.get("reasoning_trace", []))
        trace.append({
            "step": "Planner / Router",
            "detail": f"Activated agents: {', '.join(selected)}",
        })
        return {"selected_agents": selected, "reasoning_trace": trace}

    def node_hybrid_rag_and_data(state: FinverseState) -> Dict[str, Any]:
        tickers = state.get("tickers", [])
        _emit("Data & Hybrid RAG", f"Fetching live data & building RAG/KG context for {tickers or 'query'}...")

        market_data: Dict[str, Any] = {}
        kg = get_knowledge_graph()
        cb = get_context_builder()

        for t in tickers:
            info = market_service.get_stock_info(t)
            hist = market_service.get_historical_prices(t, period="1y")
            ratios = market_service.calculate_financial_ratios(t)
            financials = market_service.get_financials(t)
            market_data[t] = {
                "info": info,
                "history": hist,
                "ratios": ratios,
                "financials": financials,
            }
            if info and not info.get("error"):
                kg.ingest_company_info(t, info)
                if info.get("description"):
                    cb.add_text(
                        f"{info.get('name', t)} ({t}) Business Summary: {info['description'][:1200]}",
                        metadata={"source": f"Company Profile ({t})", "ticker": t},
                    )

        macro_data = alternative_service.get_macro_indicators()
        rag_result = cb.build_context(state["query"], entities=state.get("entities", []))

        trace = list(state.get("reasoning_trace", []))
        stats = rag_result.get("stats", {})
        trace.append({
            "step": "Hybrid RAG & Knowledge Graph",
            "detail": (
                f"Vector hits={stats.get('vector_hits', 0)}, BM25 hits={stats.get('bm25_hits', 0)}, "
                f"Reranked={stats.get('reranked_count', 0)}, KG nodes={stats.get('kg_nodes', 0)}"
            ),
        })
        return {
            "market_data": market_data,
            "macro_data": macro_data,
            "rag_result": rag_result,
            "reasoning_trace": trace,
        }

    def node_execute_agents(state: FinverseState) -> Dict[str, Any]:
        selected = state.get("selected_agents", [])
        tickers = state.get("tickers", [])
        query = state["query"]
        api_key = state.get("api_key")
        model_name = state.get("model_name")
        market_data = state.get("market_data", {})
        rag_ctx = state.get("rag_result", {}).get("context", "")
        horizon_days = state.get("horizon_days", 20)

        outputs: Dict[str, Any] = {}
        trace = list(state.get("reasoning_trace", []))

        if "research" in selected:
            _emit("Research Agent", "Searching news, SEC EDGAR filings & sentiment...")
            outputs["research"] = research_agent.run(
                query, tickers, rag_context=rag_ctx, api_key=api_key, model_name=model_name
            )
            trace.append({
                "step": "Research Agent",
                "detail": f"Fetched {len(outputs['research'].get('news', []))} news articles, {len(outputs['research'].get('sec_filings', []))} SEC filings.",
            })

        if "financial" in selected:
            _emit("Financial Analysis Agent", "Analyzing fundamentals & financial ratios...")
            outputs["financial"] = financial_analysis_agent.run(
                query, tickers, market_data, api_key=api_key, model_name=model_name
            )
            trace.append({
                "step": "Financial Analysis Agent",
                "detail": f"Evaluated fundamentals for {list(outputs['financial'].get('metrics', {}).keys())}.",
            })

        if "risk" in selected:
            _emit("Risk Analysis Agent", "Computing volatility, VaR, drawdown & risk score...")
            outputs["risk"] = risk_analysis_agent.run(
                query, tickers, market_data, api_key=api_key, model_name=model_name
            )
            trace.append({
                "step": "Risk Analysis Agent",
                "detail": f"Scored risk profiles for {list(outputs['risk'].get('risk_profiles', {}).keys())}.",
            })

        if "prediction" in selected:
            _emit("Prediction Agent", "Training XGBoost return model & running SHAP + scenarios...")
            outputs["prediction"] = prediction_agent.run(
                query, tickers, market_data, horizon_days=horizon_days, api_key=api_key, model_name=model_name
            )
            trace.append({
                "step": "Prediction Agent",
                "detail": f"Generated {horizon_days}-day ML forecasts & SHAP attributions.",
            })

        if "portfolio" in selected:
            _emit("Portfolio Analysis Agent", "Calculating risk-parity weights & correlations...")
            outputs["portfolio"] = portfolio_agent.run(
                query, tickers, market_data, api_key=api_key, model_name=model_name
            )
            trace.append({
                "step": "Portfolio Analysis Agent",
                "detail": f"Computed allocation across {len(outputs['portfolio'].get('allocations', []))} assets.",
            })

        return {"agent_outputs": outputs, "reasoning_trace": trace}

    def node_synthesizer_and_guardrails(state: FinverseState) -> Dict[str, Any]:
        _emit("Synthesizer & Guardrails", "Synthesizing explainable report & verifying compliance...")
        tickers = state.get("tickers", [])
        outputs = state.get("agent_outputs", {})
        rag_docs = state.get("rag_result", {}).get("documents", [])
        news = outputs.get("research", {}).get("news", [])
        filings = outputs.get("research", {}).get("sec_filings", [])

        citations = link_citations(news, filings, rag_docs, tickers)
        report_res = report_agent.run(
            query=state["query"],
            tickers=tickers,
            agent_outputs=outputs,
            citations=citations,
            api_key=state.get("api_key"),
            model_name=state.get("model_name"),
        )

        risk_data = outputs.get("risk", {}).get("risk_profiles", {})
        guardrails = run_consistency_and_compliance_checks(
            report_text=report_res["report_markdown"],
            tickers=tickers,
            market_data=state.get("market_data", {}),
            risk_data=risk_data,
        )

        any_llm = report_res["used_llm"] or any(
            v.get("used_llm") for v in outputs.values() if isinstance(v, dict)
        )

        trace = list(state.get("reasoning_trace", []))
        trace.append({
            "step": "Report Synthesizer & Guardrails",
            "detail": f"Citations={len(citations)}, Guardrails Passed={guardrails['passed']}, Groq LLM={any_llm}",
        })

        return {
            "citations": citations,
            "report_markdown": report_res["report_markdown"],
            "used_llm": any_llm,
            "guardrails": guardrails,
            "reasoning_trace": trace,
        }

    workflow = StateGraph(FinverseState)
    workflow.add_node("query_understanding", node_query_understanding)
    workflow.add_node("planner", node_planner)
    workflow.add_node("hybrid_rag_and_data", node_hybrid_rag_and_data)
    workflow.add_node("execute_agents", node_execute_agents)
    workflow.add_node("synthesizer_and_guardrails", node_synthesizer_and_guardrails)

    workflow.set_entry_point("query_understanding")
    workflow.add_edge("query_understanding", "planner")
    workflow.add_edge("planner", "hybrid_rag_and_data")
    workflow.add_edge("hybrid_rag_and_data", "execute_agents")
    workflow.add_edge("execute_agents", "synthesizer_and_guardrails")
    workflow.add_edge("synthesizer_and_guardrails", END)

    return workflow.compile()


def run_finverse_pipeline(
    query: str,
    explicit_tickers: Optional[list] = None,
    horizon_days: int = 20,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """Execute the full FINVERSE AI LangGraph pipeline."""
    graph = build_finverse_graph(progress_cb=progress_cb)
    initial_state: FinverseState = {
        "query": query,
        "explicit_tickers": explicit_tickers or [],
        "horizon_days": horizon_days,
        "api_key": api_key,
        "model_name": model_name,
        "reasoning_trace": [],
    }
    try:
        return graph.invoke(initial_state)
    except Exception as e:
        logger.error(f"Pipeline execution error: {e}")
        raise
