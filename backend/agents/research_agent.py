"""
FINVERSE AI – Research Agent
Gathers news, SEC filings, sentiment, and RAG context for target tickers/topics.
"""
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseFinancialAgent
from data.news_data import news_service
from data.sec_data import sec_service
from data.alternative_data import alternative_service
from rag.context_builder import get_context_builder


class ResearchAgent(BaseFinancialAgent):
    name = "Research Agent"
    role = "Searches financial news, SEC filings, sentiment, and knowledge base"

    def run(
        self,
        query: str,
        tickers: List[str],
        rag_context: str = "",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        news_articles: List[Dict[str, Any]] = []
        sec_filings: List[Dict[str, Any]] = []
        cb = get_context_builder()

        for t in tickers[:3]:
            t_news = news_service.get_stock_news(t, limit=5)
            news_articles.extend(t_news)
            filings = sec_service.get_recent_filings(t, limit=3)
            sec_filings.extend(filings)

        if not news_articles:
            news_articles = news_service.search_financial_news(query, limit=6)

        # Ingest fresh headlines into Hybrid RAG for downstream retrieval
        docs_to_index = [
            {
                "content": f"{a.get('title', '')}. {a.get('summary', '')}".strip(),
                "metadata": {"source": a.get("source", "News"), "ticker": a.get("ticker") or ""},
            }
            for a in news_articles
            if a.get("title")
        ]
        if docs_to_index:
            cb.add_documents(docs_to_index)

        sentiment = alternative_service.analyze_news_sentiment(news_articles)

        headlines_text = "\n".join(
            f"- [{a.get('source', 'News')}] {a.get('title', '')}" for a in news_articles[:8]
        ) or "No recent headlines retrieved."

        filings_text = "\n".join(
            f"- {f.get('company', '')} {f.get('form_type', '')} filed {f.get('filed_at', '')}"
            for f in sec_filings[:6]
        ) or "No SEC filings retrieved."

        fallback = (
            f"**News Sentiment:** {sentiment['label']} (Score: {sentiment['score']}, "
            f"{sentiment['positive']} positive / {sentiment['negative']} negative across {sentiment.get('article_count', 0)} articles)\n\n"
            f"**Top Headlines:**\n{headlines_text}\n\n"
            f"**Recent SEC Filings:**\n{filings_text}"
        )

        llm_res = self.llm_summarize(
            system_prompt=(
                "You are the Research Agent in FINVERSE AI. Summarize key catalysts, news themes, "
                "SEC filing signals, and sentiment concisely with bullet points. Only state facts present in the provided data."
            ),
            user_prompt=f"Query: {query}\nTickers: {tickers}\n\n{fallback}\n\nRAG Context:\n{rag_context[:1500]}",
            fallback_text=fallback,
            api_key=api_key,
            model_name=model_name,
        )

        return {
            "agent": self.name,
            "summary": llm_res["summary"],
            "used_llm": llm_res["used_llm"],
            "news": news_articles,
            "sec_filings": sec_filings,
            "sentiment": sentiment,
        }


research_agent = ResearchAgent()
