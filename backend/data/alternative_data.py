"""
FINVERSE AI – Alternative & Macro Data Module
Computes lightweight news sentiment and fetches macro indicators via yfinance.
"""
from typing import List, Dict, Any
import yfinance as yf
from loguru import logger


POSITIVE_WORDS = {
    "beat", "beats", "surge", "surges", "growth", "profit", "record", "upgrade",
    "bullish", "strong", "gain", "gains", "outperform", "rally", "expansion",
    "innovation", "dividend", "buyback", "opportunity", "positive", "exceed",
}
NEGATIVE_WORDS = {
    "miss", "misses", "drop", "drops", "fall", "falls", "loss", "losses", "downgrade",
    "bearish", "weak", "decline", "risk", "lawsuit", "investigation", "debt",
    "recession", "inflation", "layoff", "layoffs", "cut", "warning", "crash",
}


class AlternativeDataService:
    """Provides sentiment signals and macro economic indicators."""

    MACRO_TICKERS = {
        "10Y Treasury Yield (%)": "^TNX",
        "VIX Volatility Index": "^VIX",
        "US Dollar Index": "DX-Y.NYB",
        "Gold": "GC=F",
    }

    def analyze_news_sentiment(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute lexicon-based financial sentiment across news articles."""
        if not articles:
            return {"score": 0.0, "label": "Neutral", "positive": 0, "negative": 0, "neutral": 0}

        pos_count = 0
        neg_count = 0
        neu_count = 0
        scores = []

        for art in articles:
            text = f"{art.get('title', '')} {art.get('summary', '')}".lower()
            words = set(text.split())
            p = len(words & POSITIVE_WORDS)
            n = len(words & NEGATIVE_WORDS)
            if p > n:
                pos_count += 1
                scores.append(min(1.0, (p - n) * 0.25))
            elif n > p:
                neg_count += 1
                scores.append(max(-1.0, (p - n) * 0.25))
            else:
                neu_count += 1
                scores.append(0.0)

        avg_score = round(sum(scores) / len(scores), 3) if scores else 0.0
        label = "Bullish" if avg_score > 0.1 else "Bearish" if avg_score < -0.1 else "Neutral"
        return {
            "score": avg_score,
            "label": label,
            "positive": pos_count,
            "negative": neg_count,
            "neutral": neu_count,
            "article_count": len(articles),
        }

    def get_macro_indicators(self) -> Dict[str, Any]:
        """Fetch key macroeconomic market indicators."""
        indicators = {}
        for label, ticker in self.MACRO_TICKERS.items():
            try:
                hist = yf.Ticker(ticker).history(period="5d")
                if not hist.empty:
                    latest = float(hist["Close"].iloc[-1])
                    prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else latest
                    change_pct = ((latest - prev) / prev * 100) if prev else 0.0
                    indicators[label] = {
                        "value": round(latest, 2),
                        "change_pct": round(change_pct, 2),
                        "ticker": ticker,
                    }
            except Exception as e:
                logger.warning(f"Macro fetch failed for {label}: {e}")
        return indicators


alternative_service = AlternativeDataService()
