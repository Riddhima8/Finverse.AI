"""
FINVERSE AI – SEC EDGAR Data Module
Fetches SEC filings (10-K, 10-Q, 8-K) using EDGAR public APIs.
"""
import requests
from typing import List, Dict, Any, Optional
from loguru import logger


class SECDataService:
    """Fetches SEC filings metadata from EDGAR (free public API)."""

    EFTS_URL = "https://efts.sec.gov/LATEST/search-index"
    TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    HEADERS = {"User-Agent": "FinverseAI research@finverseai.local"}

    def get_cik_for_ticker(self, ticker: str) -> Optional[str]:
        """Resolve ticker symbol to 10-digit SEC CIK."""
        try:
            resp = requests.get(self.TICKERS_URL, headers=self.HEADERS, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            ticker_upper = ticker.upper()
            for item in data.values():
                if item.get("ticker", "").upper() == ticker_upper:
                    return str(item["cik_str"]).zfill(10)
        except Exception as e:
            logger.warning(f"Could not resolve CIK for {ticker}: {e}")
        return None

    def get_recent_filings(
        self, ticker: str, form_types: Optional[List[str]] = None, limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Fetch recent 10-K, 10-Q, 8-K filings for a ticker."""
        form_types = form_types or ["10-K", "10-Q", "8-K"]
        cik = self.get_cik_for_ticker(ticker)
        if not cik:
            return []

        try:
            resp = requests.get(
                self.SUBMISSIONS_URL.format(cik=cik), headers=self.HEADERS, timeout=12
            )
            resp.raise_for_status()
            data = resp.json()
            recent = data.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            accessions = recent.get("accessionNumber", [])
            docs = recent.get("primaryDocument", [])
            descriptions = recent.get("primaryDocDescription", [])

            results = []
            cik_num = str(int(cik))
            for i, form in enumerate(forms):
                if form in form_types:
                    acc_no_dash = accessions[i].replace("-", "")
                    doc_name = docs[i] if i < len(docs) else ""
                    results.append({
                        "ticker": ticker.upper(),
                        "company": data.get("name", ticker.upper()),
                        "form_type": form,
                        "filed_at": dates[i] if i < len(dates) else "",
                        "description": descriptions[i] if i < len(descriptions) else form,
                        "url": f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_no_dash}/{doc_name}",
                        "source": "SEC EDGAR",
                    })
                if len(results) >= limit:
                    break
            return results
        except Exception as e:
            logger.error(f"SEC filings fetch failed for {ticker}: {e}")
            return []


sec_service = SECDataService()
