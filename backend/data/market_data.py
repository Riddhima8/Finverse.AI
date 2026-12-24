"""
FINVERSE AI – Market & Financial Data Module
Fetches stock prices, financials, fundamentals via yfinance.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from loguru import logger


class MarketDataService:
    """Fetches real-time and historical market data using yfinance."""

    def get_stock_info(self, ticker: str) -> Dict[str, Any]:
        """Get comprehensive stock information."""
        try:
            stock = yf.Ticker(ticker.upper())
            info = stock.info
            return {
                "ticker": ticker.upper(),
                "name": info.get("longName", ticker),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap", 0),
                "pe_ratio": info.get("trailingPE", None),
                "forward_pe": info.get("forwardPE", None),
                "price": info.get("currentPrice", info.get("regularMarketPrice", 0)),
                "52w_high": info.get("fiftyTwoWeekHigh", 0),
                "52w_low": info.get("fiftyTwoWeekLow", 0),
                "volume": info.get("volume", 0),
                "avg_volume": info.get("averageVolume", 0),
                "dividend_yield": info.get("dividendYield", 0),
                "beta": info.get("beta", 1.0),
                "eps": info.get("trailingEps", None),
                "revenue": info.get("totalRevenue", None),
                "profit_margin": info.get("profitMargins", None),
                "debt_to_equity": info.get("debtToEquity", None),
                "return_on_equity": info.get("returnOnEquity", None),
                "free_cash_flow": info.get("freeCashflow", None),
                "description": info.get("longBusinessSummary", ""),
                "website": info.get("website", ""),
                "employees": info.get("fullTimeEmployees", None),
                "country": info.get("country", "US"),
                "exchange": info.get("exchange", ""),
            }
        except Exception as e:
            logger.error(f"Error fetching stock info for {ticker}: {e}")
            return {"ticker": ticker, "error": str(e)}

    def get_historical_prices(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Get historical price data."""
        try:
            stock = yf.Ticker(ticker.upper())
            df = stock.history(period=period, interval=interval)
            df.index = pd.to_datetime(df.index)
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            df['Returns'] = df['Close'].pct_change()
            df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['MA_20'] = df['Close'].rolling(window=20).mean()
            df['MA_50'] = df['Close'].rolling(window=50).mean()
            df['Volatility_20'] = df['Returns'].rolling(window=20).std() * np.sqrt(252)
            return df.dropna()
        except Exception as e:
            logger.error(f"Error fetching historical prices for {ticker}: {e}")
            return pd.DataFrame()

    def get_financials(self, ticker: str) -> Dict[str, Any]:
        """Get income statement, balance sheet, cash flows."""
        try:
            stock = yf.Ticker(ticker.upper())
            income_stmt = stock.financials
            balance_sheet = stock.balance_sheet
            cash_flow = stock.cashflow

            def df_to_dict(df: pd.DataFrame) -> Dict:
                if df.empty:
                    return {}
                df.columns = df.columns.astype(str)
                return df.to_dict()

            return {
                "income_statement": df_to_dict(income_stmt),
                "balance_sheet": df_to_dict(balance_sheet),
                "cash_flow": df_to_dict(cash_flow),
            }
        except Exception as e:
            logger.error(f"Error fetching financials for {ticker}: {e}")
            return {}

    def get_multiple_stocks(self, tickers: List[str], period: str = "1y") -> Dict[str, pd.DataFrame]:
        """Fetch multiple stock histories."""
        result = {}
        for ticker in tickers:
            df = self.get_historical_prices(ticker, period=period)
            if not df.empty:
                result[ticker] = df
        return result

    def get_market_summary(self) -> Dict[str, Any]:
        """Get major market indices summary."""
        indices = {"S&P 500": "^GSPC", "NASDAQ": "^IXIC", "Dow Jones": "^DJI", "VIX": "^VIX"}
        summary = {}
        for name, ticker in indices.items():
            try:
                t = yf.Ticker(ticker)
                hist = t.history(period="5d")
                if not hist.empty:
                    latest = hist['Close'].iloc[-1]
                    prev = hist['Close'].iloc[-2] if len(hist) > 1 else latest
                    change = ((latest - prev) / prev) * 100
                    summary[name] = {
                        "price": round(latest, 2),
                        "change_pct": round(change, 2),
                        "ticker": ticker,
                    }
            except Exception as e:
                logger.warning(f"Could not fetch index {name}: {e}")
        return summary

    def calculate_financial_ratios(self, ticker: str) -> Dict[str, Any]:
        """Calculate key financial ratios."""
        try:
            info = self.get_stock_info(ticker)
            hist = self.get_historical_prices(ticker, period="1y")

            ratios = {
                "pe_ratio": info.get("pe_ratio"),
                "forward_pe": info.get("forward_pe"),
                "beta": info.get("beta"),
                "dividend_yield": info.get("dividend_yield"),
                "profit_margin": info.get("profit_margin"),
                "debt_to_equity": info.get("debt_to_equity"),
                "return_on_equity": info.get("return_on_equity"),
                "price_to_book": None,
                "sharpe_ratio": None,
                "max_drawdown": None,
                "annual_return": None,
                "volatility_annual": None,
            }

            if not hist.empty:
                returns = hist['Returns'].dropna()
                ratios['annual_return'] = round(float(returns.mean() * 252 * 100), 2)
                ratios['volatility_annual'] = round(float(returns.std() * np.sqrt(252) * 100), 2)
                risk_free_rate = 0.05 / 252
                excess_returns = returns - risk_free_rate
                ratios['sharpe_ratio'] = round(
                    float(excess_returns.mean() / excess_returns.std() * np.sqrt(252)), 2
                ) if excess_returns.std() > 0 else 0
                cumulative = (1 + returns).cumprod()
                rolling_max = cumulative.cummax()
                drawdown = (cumulative - rolling_max) / rolling_max
                ratios['max_drawdown'] = round(float(drawdown.min() * 100), 2)

            return ratios
        except Exception as e:
            logger.error(f"Error calculating ratios for {ticker}: {e}")
            return {}


market_service = MarketDataService()
