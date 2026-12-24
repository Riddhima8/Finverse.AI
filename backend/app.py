"""
FINVERSE AI – Streamlit Application
Multi-Agent Financial Intelligence with Hybrid RAG, Knowledge Graph & Predictive Analytics.
"""
import sys
from pathlib import Path

# Ensure backend directory is on sys.path regardless of launch CWD
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx

from config import settings
from data.market_data import market_service
from data.document_loader import document_loader
from data.web_scraper import web_scraper
from rag.context_builder import get_context_builder
from orchestration.graph import run_finverse_pipeline
from orchestration.state_manager import ConversationStateManager

st.set_page_config(
    page_title="FINVERSE AI — Financial Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, clean dark-accent styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .agent-pill {
        display: inline-block; padding: 0.2rem 0.65rem; margin: 0.15rem;
        border-radius: 999px; font-size: 0.8rem; font-weight: 600;
        background: rgba(56, 189, 248, 0.14); color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session state initialization
if "history_mgr" not in st.session_state:
    st.session_state.history_mgr = ConversationStateManager()
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []


def render_sidebar():
    with st.sidebar:
        st.title("⚙️ FINVERSE AI")
        st.caption("Multi-Agent Financial Intelligence")

        st.subheader("1. Groq LLM Settings")
        has_env_key = bool(
            settings.groq_api_key and settings.groq_api_key != "your_groq_api_key_here"
        )
        if has_env_key:
            st.success("Groq API Key loaded securely from .env")
        groq_key = st.text_input(
            "Override Groq API Key (optional)" if has_env_key else "Groq API Key",
            value="",
            type="password",
            placeholder="gsk_... (leave blank to use .env)" if has_env_key else "gsk_...",
            help="Never pre-fills your .env key in the UI. Leave blank to use .env (or Data-Only mode if unset).",
        )
        groq_model = st.selectbox(
            "Groq Model",
            ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
            index=0,
        )

        st.subheader("2. Analysis Parameters")
        explicit_tickers_raw = st.text_input(
            "Tickers (optional override)",
            placeholder="e.g. AAPL, MSFT, NVDA",
            help="Leave empty to auto-detect from your natural language query.",
        )
        horizon_days = st.slider("ML Forecast Horizon (trading days)", 5, 60, 20, step=5)

        st.divider()
        st.subheader("3. Knowledge Base (RAG)")
        uploaded_files = st.file_uploader(
            "Upload Financial Docs (PDF, TXT, CSV, DOCX)",
            type=["pdf", "txt", "md", "csv", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            cb = get_context_builder()
            upload_dir = Path(settings.upload_dir)
            upload_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                if uf.name in st.session_state.ingested_docs:
                    continue
                dest = upload_dir / uf.name
                dest.write_bytes(uf.getvalue())
                parsed = document_loader.load_document(str(dest))
                if parsed.get("content"):
                    chunks = document_loader.chunk_text(parsed["content"], parsed.get("metadata"))
                    cb.add_documents(chunks)
                    st.session_state.ingested_docs.append(uf.name)
                    st.success(f"Indexed {uf.name} ({len(chunks)} chunks)")
                else:
                    st.error(f"Failed to parse {uf.name}: {parsed.get('error')}")

        scrape_url = st.text_input("Or Scrape Financial URL", placeholder="https://...")
        if st.button("Scrape & Index URL", use_container_width=True) and scrape_url:
            scraped = web_scraper.scrape_url(scrape_url)
            if scraped.get("content"):
                chunks = document_loader.chunk_text(
                    scraped["content"],
                    {"source": f"Web: {scraped.get('title', scrape_url)[:50]}"},
                )
                get_context_builder().add_documents(chunks)
                st.session_state.ingested_docs.append(scrape_url)
                st.success(f"Indexed {len(chunks)} chunks from URL")
            else:
                st.warning(f"Could not extract text: {scraped.get('error', 'Empty page')}")

        if st.session_state.ingested_docs:
            st.caption(f"Indexed sources ({len(st.session_state.ingested_docs)}): {', '.join(st.session_state.ingested_docs[-4:])}")

        return groq_key, groq_model, explicit_tickers_raw, horizon_days


def plot_price_and_forecast(ticker: str, hist: pd.DataFrame, pred_data: dict):
    fig = go.Figure()
    recent = hist.tail(120)
    fig.add_trace(
        go.Scatter(x=recent.index, y=recent["Close"], name="Close Price", line=dict(color="#38bdf8", width=2))
    )
    if "MA_20" in recent.columns:
        fig.add_trace(
            go.Scatter(x=recent.index, y=recent["MA_20"], name="20D MA", line=dict(color="#f59e0b", dash="dot"))
        )
    if "MA_50" in recent.columns:
        fig.add_trace(
            go.Scatter(x=recent.index, y=recent["MA_50"], name="50D MA", line=dict(color="#a855f7", dash="dash"))
        )

    fc = pred_data.get("price_forecast", {}).get("forecast_series", [])
    if fc:
        fc_dates = [recent.index[-1]] + [pd.to_datetime(pt["date"]) for pt in fc]
        fc_prices = [float(recent["Close"].iloc[-1])] + [pt["predicted_price"] for pt in fc]
        fig.add_trace(
            go.Scatter(
                x=fc_dates,
                y=fc_prices,
                name="XGBoost Forecast",
                line=dict(color="#22c55e", width=2.5, dash="dashdot"),
            )
        )

    fig.update_layout(
        title=f"{ticker} Price History & ML Forecast",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        template="plotly_dark",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_knowledge_graph(subgraph: dict):
    nodes = subgraph.get("nodes", [])
    edges = subgraph.get("edges", [])
    if not nodes:
        return None

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], **n)
    for e in edges:
        G.add_edge(e["source"], e["target"], relation=e.get("relation", ""))

    pos = nx.spring_layout(G, seed=42, k=0.9)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, line=dict(width=1.5, color="#64748b"), hoverinfo="none", mode="lines"
    )

    color_map = {
        "company": "#38bdf8",
        "industry": "#22c55e",
        "person": "#f59e0b",
        "event": "#a855f7",
        "metric": "#ef4444",
    }
    node_x, node_y, node_text, node_color = [], [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        ntype = G.nodes[n].get("type", "entity")
        label = G.nodes[n].get("name", n)
        node_text.append(f"{n} ({ntype})<br>{label}")
        node_color.append(color_map.get(ntype, "#94a3b8"))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[str(n) for n in G.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=18, color=node_color, line=dict(width=1.5, color="#0f172a")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="Financial Knowledge Graph Subgraph",
        showlegend=False,
        template="plotly_dark",
        height=420,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def main():
    groq_key, groq_model, explicit_tickers_raw, horizon_days = render_sidebar()

    st.title("FINVERSE AI — Multi-Agent Financial Intelligence")
    st.caption("LangGraph Orchestration · 6 Specialized Agents · Hybrid RAG & Knowledge Graph · XGBoost + SHAP Explainability")

    # Quick market snapshot banner
    with st.expander("Live Market Snapshot", expanded=False):
        summary = market_service.get_market_summary()
        if summary:
            cols = st.columns(len(summary))
            for idx, (name, vals) in enumerate(summary.items()):
                cols[idx].metric(name, f"{vals['price']:,.2f}", f"{vals['change_pct']:+.2f}%")
        else:
            st.info("Market indices unavailable offline.")

    # Quick example queries
    ex_cols = st.columns(4)
    examples = [
        "Analyze AAPL investment outlook, risk profile, and 20-day price forecast",
        "Compare MSFT and NVDA fundamentals, valuation, and portfolio allocation",
        "Assess TSLA volatility, downside VaR, and bull/bear scenarios",
        "Summarize uploaded documents and recent market news",
    ]
    if "query_text" not in st.session_state:
        st.session_state.query_text = examples[0]

    for idx, ex in enumerate(examples):
        if ex_cols[idx].button(f"Example {idx + 1}", help=ex, use_container_width=True):
            st.session_state.query_text = ex

    with st.form("query_form"):
        query = st.text_area(
            "Ask a natural language financial question:",
            value=st.session_state.query_text,
            height=80,
        )
        submitted = st.form_submit_button("Run Multi-Agent Analysis", type="primary", use_container_width=True)

    if submitted and query.strip():
        st.session_state.query_text = query
        explicit_tickers = [t.strip().upper() for t in explicit_tickers_raw.split(",") if t.strip()]

        with st.status("Running FINVERSE AI LangGraph Pipeline...", expanded=True) as status:
            def on_progress(step: str, detail: str):
                status.write(f"**{step}:** {detail}")

            result = run_finverse_pipeline(
                query=query.strip(),
                explicit_tickers=explicit_tickers,
                horizon_days=horizon_days,
                api_key=groq_key,
                model_name=groq_model,
                progress_cb=on_progress,
            )
            status.update(label="Analysis Complete", state="complete", expanded=False)

        st.session_state.last_result = result
        st.session_state.history_mgr.add_turn(
            query=query.strip(),
            summary=result.get("report_markdown", ""),
            tickers=result.get("tickers", []),
        )

    result = st.session_state.last_result
    if not result:
        st.info("Enter a financial question above (or click an Example) and run the pipeline.")
        return

    # Pipeline Metadata Bar
    mode_badge = "Groq LLM Active" if result.get("used_llm") else "Quantitative Data-Only Mode (add Groq Key for AI narrative)"
    st.markdown(
        f"**Detected Intent:** `{result.get('intent')}` &nbsp;|&nbsp; "
        f"**Tickers:** `{', '.join(result.get('tickers', [])) or 'None'}` &nbsp;|&nbsp; "
        f"**Engine:** `{mode_badge}`"
    )
    agents_html = "".join(f"<span class='agent-pill'>{a.title()} Agent</span>" for a in result.get("selected_agents", []))
    st.markdown(f"**Activated Agents:** {agents_html}", unsafe_allow_html=True)

    tabs = st.tabs([
        "📄 Explainable Report",
        "📈 Predictions & SHAP",
        "🛡️ Risk & Portfolio",
        "🕸️ Knowledge Graph & RAG",
        "🔍 Guardrails & Citations",
    ])

    agent_outputs = result.get("agent_outputs", {})
    market_data = result.get("market_data", {})
    tickers = result.get("tickers", [])

    # TAB 1: Report
    with tabs[0]:
        st.markdown(result.get("report_markdown", ""))
        st.download_button(
            "Download Report (.md)",
            data=result.get("report_markdown", ""),
            file_name="finverse_report.md",
            mime="text/markdown",
        )
        st.divider()
        st.subheader("Individual Agent Outputs")
        for key, label in [
            ("research", "Research Agent"),
            ("financial", "Financial Analysis Agent"),
            ("risk", "Risk Analysis Agent"),
            ("prediction", "Prediction Agent"),
            ("portfolio", "Portfolio Analysis Agent"),
        ]:
            if key in agent_outputs:
                with st.expander(label, expanded=False):
                    st.markdown(agent_outputs[key].get("summary", ""))

    # TAB 2: Predictions & SHAP
    with tabs[1]:
        preds = agent_outputs.get("prediction", {}).get("predictions", {})
        if not preds:
            st.info("No ML price forecasts generated for this query.")
        else:
            for t, pdata in preds.items():
                st.subheader(f"{t} — Predictive Analytics")
                pfc = pdata.get("price_forecast", {})
                vfc = pdata.get("volatility_forecast", {})
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current Price", f"${pfc.get('current_price', 0)}")
                c2.metric(
                    f"{pfc.get('horizon_days', 20)}D Target",
                    f"${pfc.get('predicted_target_price', 0)}",
                    f"{pfc.get('predicted_horizon_return_pct', 0):+.2f}%",
                )
                c3.metric("EWMA Volatility", f"{vfc.get('ewma_forecast_vol_pct', 'N/A')}%", vfc.get("regime", ""))
                c4.metric("Model Dir. Accuracy", f"{pfc.get('directional_accuracy_pct', 0)}%")

                hist = market_data.get(t, {}).get("history")
                if hist is not None and not hist.empty:
                    st.plotly_chart(plot_price_and_forecast(t, hist, pdata), use_container_width=True)

                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Scenario Analysis**")
                    if pdata.get("scenarios"):
                        st.dataframe(pd.DataFrame(pdata["scenarios"]), use_container_width=True, hide_index=True)

                with col_b:
                    shap_info = pdata.get("shap", {})
                    st.markdown(f"**Feature Explanations ({shap_info.get('method', 'SHAP')})**")
                    feats = shap_info.get("features", [])
                    if feats:
                        df_shap = pd.DataFrame(feats)
                        fig_shap = px.bar(
                            df_shap,
                            x="impact",
                            y="feature",
                            orientation="h",
                            color="impact",
                            color_continuous_scale="RdYlGn",
                            template="plotly_dark",
                            height=280,
                        )
                        fig_shap.update_layout(margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
                        st.plotly_chart(fig_shap, use_container_width=True)

    # TAB 3: Risk & Portfolio
    with tabs[2]:
        risk_profiles = agent_outputs.get("risk", {}).get("risk_profiles", {})
        if risk_profiles:
            st.subheader("Risk Assessment")
            r_rows = []
            for t, rp in risk_profiles.items():
                r_rows.append({
                    "Ticker": t,
                    "Risk Score (/100)": rp.get("risk_score"),
                    "Level": rp.get("risk_level"),
                    "EWMA Vol (%)": rp.get("ewma_forecast_vol_pct"),
                    "Max Drawdown (%)": rp.get("max_drawdown_pct"),
                    "Daily 95% VaR (%)": rp.get("daily_var_95_pct"),
                    "Beta": rp.get("beta"),
                    "Default Proxy": rp.get("default_risk_proxy"),
                })
            st.dataframe(pd.DataFrame(r_rows), use_container_width=True, hide_index=True)

        port = agent_outputs.get("portfolio", {})
        if port.get("allocations"):
            st.subheader("Portfolio Allocation & Diversification")
            pstats = port.get("portfolio_stats", {})
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Expected Portfolio Return", f"{pstats.get('expected_return_pct', 0)}%")
            pc2.metric("Portfolio Volatility", f"{pstats.get('portfolio_vol_pct', 0)}%")
            pc3.metric("Portfolio Sharpe Ratio", f"{pstats.get('sharpe_ratio', 0)}")

            alloc_df = pd.DataFrame(port["allocations"])
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                fig_alloc = px.pie(
                    alloc_df,
                    values="risk_parity_weight_pct",
                    names="ticker",
                    title="Recommended Risk-Parity Weights",
                    template="plotly_dark",
                    hole=0.4,
                )
                st.plotly_chart(fig_alloc, use_container_width=True)
            with col_p2:
                corr = port.get("correlation", {})
                if corr:
                    corr_df = pd.DataFrame(corr)
                    fig_corr = px.imshow(
                        corr_df,
                        text_auto=True,
                        color_continuous_scale="RdBu_r",
                        title="Asset Return Correlation Matrix",
                        template="plotly_dark",
                    )
                    st.plotly_chart(fig_corr, use_container_width=True)

    # TAB 4: Knowledge Graph & RAG
    with tabs[3]:
        rag_res = result.get("rag_result", {})
        stats = rag_res.get("stats", {})
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Vector Hits", stats.get("vector_hits", 0))
        sc2.metric("BM25 Hits", stats.get("bm25_hits", 0))
        sc3.metric("Reranked Docs", stats.get("reranked_count", 0))
        sc4.metric("KG Subgraph Nodes", stats.get("kg_nodes", 0))

        kg_fig = plot_knowledge_graph(rag_res.get("kg_subgraph", {}))
        if kg_fig:
            st.plotly_chart(kg_fig, use_container_width=True)

        if rag_res.get("documents"):
            st.subheader("Top Reranked RAG Evidence")
            for idx, d in enumerate(rag_res["documents"], 1):
                src = d.get("metadata", {}).get("source", "Document")
                st.markdown(f"**[{idx}] {src}** (score: `{d.get('rerank_score', d.get('score', 0))}`)")
                st.caption(d.get("content", "")[:500])

    # TAB 5: Guardrails & Citations
    with tabs[4]:
        guard = result.get("guardrails", {})
        st.subheader("Explainability & Compliance Guardrails")
        if guard.get("checks"):
            st.dataframe(pd.DataFrame(guard["checks"]), use_container_width=True, hide_index=True)
        if guard.get("disclaimer"):
            st.warning(guard["disclaimer"])

        st.subheader("Reasoning Trace")
        trace = result.get("reasoning_trace", [])
        if trace:
            st.dataframe(pd.DataFrame(trace), use_container_width=True, hide_index=True)

        st.subheader("Citations & Source Links")
        citations = result.get("citations", [])
        if citations:
            for c in citations:
                link_part = f" — [Open Source]({c['url']})" if c.get("url") else ""
                st.markdown(f"- **`{c['id']}`** [{c['type']}] {c['title']} ({c['source']}){link_part}")
        else:
            st.info("No external citations collected.")


if __name__ == "__main__":
    main()
