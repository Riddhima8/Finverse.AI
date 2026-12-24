"""
FINVERSE AI – News & Research Data Module
Fetches financial news via web scraping and free RSS feeds.
"""
import feedparser
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from loguru import logger
import re
import time


class NewsDataService:
    """Fetches financial news from multiple free sources."""

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    RSS_FEEDS = {
        "Yahoo Finance": "https://finance.yahoo.com/news/rssindex",
        "Reuters Business": "https://feeds.reuters.com/reuters/businessNews",
        "MarketWatch": "https://feeds.marketwatch.com/marketwatch/marketpulse/",
        "Seeking Alpha": "https://seekingalpha.com/feed.xml",
        "CNBC Finance": "https://www.cnbc.com/id/10001147/device/rss/rss.html",
        "Investing.com": "https://www.investing.com/rss/news.rss",
    }

    def get_general_news(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Fetch general financial news from RSS feeds."""
        articles = []
        for source, url in self.RSS_FEEDS.items():
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:5]:
                    articles.append({
                        "title": entry.get("title", ""),
                        "summary": self._clean_html(entry.get("summary", entry.get("description", ""))),
                        "url": entry.get("link", ""),
                        "source": source,
                        "published": entry.get("published", str(datetime.now())),
                        "ticker": None,
                    })
            except Exception as e:
                logger.warning(f"Could not fetch from {source}: {e}")
            if len(articles) >= limit:
                break
        return articles[:limit]

    def get_stock_news(self, ticker: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Fetch news specific to a stock ticker."""
        articles = []
        # Yahoo Finance RSS for specific ticker
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:limit]:
                articles.append({
                    "title": entry.get("title", ""),
                    "summary": self._clean_html(entry.get("summary", "")),
                    "url": entry.get("link", ""),
                    "source": "Yahoo Finance",
                    "published": entry.get("published", str(datetime.now())),
                    "ticker": ticker.upper(),
                })
        except Exception as e:
            logger.warning(f"Yahoo Finance RSS failed for {ticker}: {e}")

        # Fallback: scrape Yahoo Finance news page
        if not articles:
            articles = self._scrape_yahoo_finance_news(ticker, limit)

        return articles[:limit]

    def _scrape_yahoo_finance_news(self, ticker: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Scrape Yahoo Finance news page for a ticker."""
        articles = []
        try:
            url = f"https://finance.yahoo.com/quote/{ticker}/news"
            resp = requests.get(url, headers=self.HEADERS, timeout=10)
            soup = BeautifulSoup(resp.content, 'html.parser')
            news_items = soup.find_all('h3', class_=re.compile('Mb\(5px\)'))
            for item in news_items[:limit]:
                link = item.find('a')
                if link:
                    articles.append({
                        "title": link.text.strip(),
                        "summary": "",
                        "url": "https://finance.yahoo.com" + link.get('href', ''),
                        "source": "Yahoo Finance",
                        "published": str(datetime.now()),
                        "ticker": ticker.upper(),
                    })
        except Exception as e:
            logger.warning(f"Yahoo scraping failed for {ticker}: {e}")
        return articles

    def search_financial_news(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search for news articles related to a query."""
        articles = []
        try:
            # Use Google News RSS
            q = query.replace(' ', '+')
            url = f"https://news.google.com/rss/search?q={q}+finance&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(url)
            for entry in feed.entries[:limit]:
                articles.append({
                    "title": entry.get("title", ""),
                    "summary": self._clean_html(entry.get("summary", "")),
                    "url": entry.get("link", ""),
                    "source": "Google News",
                    "published": entry.get("published", str(datetime.now())),
                    "ticker": None,
                    "query": query,
                })
        except Exception as e:
            logger.warning(f"Google News search failed for '{query}': {e}")
        return articles

    def _clean_html(self, text: str) -> str:
        """Remove HTML tags from text."""
        if not text:
            return ""
        soup = BeautifulSoup(text, 'html.parser')
        clean = soup.get_text(separator=' ')
        return re.sub(r'\s+', ' ', clean).strip()


news_service = NewsDataService()
