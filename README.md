# FINVERSE AI

Multi-Agent Financial Intelligence with Hybrid RAG, Knowledge Graph & Predictive Analytics (Streamlit + LangGraph + Groq).

## Architecture Overview

1. **User Interface (`backend/app.py`)**: Streamlit dashboard with natural language query, live LangGraph pipeline progress, interactive Plotly charts, document upload, and URL scraping.
2. **Orchestration Layer (`backend/orchestration/`)**: LangGraph `StateGraph` with Query Understanding, Planner/Router, State Manager, and Response Synthesizer.
3. **Specialized Financial Agents (`backend/agents/`)**:
   - Research Agent (RSS financial news, SEC EDGAR filings, sentiment)
   - Financial Analysis Agent (fundamentals, valuation ratios, profitability)
   - Risk Analysis Agent (EWMA volatility, 95% VaR/CVaR, max drawdown, risk score)
   - Portfolio Analysis Agent (risk-parity vs equal-weight allocation, correlation matrix)
   - Prediction Agent (XGBoost return/price forecasting, revenue trend, Bull/Base/Bear scenarios)
   - Report & Reasoning Agent (structured explainable report with citations)
4. **Hybrid RAG & Knowledge Layer (`backend/rag/`)**: ChromaDB vector store + BM25 keyword search + Reranker + NetworkX Financial Knowledge Graph + Context Builder.
5. **Data Sources (`backend/data/`)**: `yfinance`, RSS news feeds, SEC EDGAR public API, BeautifulSoup web scraper, and PDF/TXT/CSV/DOCX document ingestion.
6. **ML & Analytics (`backend/ml/`)**: XGBoost return forecasting, EWMA volatility, Ridge revenue projection, risk scoring, and scenario modeling.
7. **Explainability & Guardrails (`backend/explainability/`)**: SHAP feature attribution, citation linker, reasoning trace, consistency checks, and compliance rules.

## Setup & Run (Python 3.10)

```powershell
cd "d:\BE Project\backend"
C:\Users\91832\AppData\Local\Programs\Python\Python310\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Add your GROQ_API_KEY in .env (or enter it in the Streamlit sidebar)
streamlit run app.py
```

## Running Tests

```powershell
cd "d:\BE Project\backend"
.\.venv\Scripts\pytest.exe tests/
```
