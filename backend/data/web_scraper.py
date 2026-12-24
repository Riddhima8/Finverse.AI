"""
FINVERSE AI – Web Scraper Module
Lightweight web scraper for public financial articles and pages.
"""
import re
import requests
from bs4 import BeautifulSoup
from typing import Dict, Any
from loguru import logger


class WebScraperService:
    """Scrapes readable text content from public URLs."""

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

    def scrape_url(self, url: str, max_chars: int = 4000) -> Dict[str, Any]:
        """Fetch and extract clean text from a web page."""
        try:
            resp = requests.get(url, headers=self.HEADERS, timeout=12)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            title = soup.title.get_text(strip=True) if soup.title else url

            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()

            text = soup.get_text(separator=" ", strip=True)
            text = re.sub(r"\s+", " ", text).strip()
            return {
                "url": url,
                "title": title,
                "content": text[:max_chars],
                "length": len(text),
                "source": "Web Scrape",
            }
        except Exception as e:
            logger.warning(f"Web scraping failed for {url}: {e}")
            return {"url": url, "title": url, "content": "", "error": str(e)}


web_scraper = WebScraperService()
