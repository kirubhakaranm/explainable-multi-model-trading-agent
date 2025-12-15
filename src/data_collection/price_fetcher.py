"""
Price Fetcher - Minimal version for deployment
Fetches stock price data using yfinance with rate limiting
"""

import pandas as pd
import yfinance as yf
from pathlib import Path
import logging
import time

logger = logging.getLogger(__name__)


class PriceFetcher:
    """Fetch and cache stock price data with rate limiting"""

    def __init__(self, save_dir: Path = None):
        """Initialize price fetcher"""
        self.save_dir = save_dir
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 2.0  # 2 seconds between requests
        self.max_retries = 3
        self.retry_delay = 5.0  # 5 seconds before retry

    def _rate_limit(self):
        """Enforce rate limiting between requests"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def fetch_stock_data(
        self, ticker: str, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """
        Fetch stock data from yfinance with rate limiting and retries

        Args:
            ticker: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume
        """
        try:
            # Check cache first
            cache_file = None
            if self.save_dir:
                cache_file = self.save_dir / f"{ticker}_{start_date}_{end_date}.csv"
                if cache_file.exists():
                    logger.info(f"Loading cached data for {ticker}")
                    return pd.read_csv(cache_file)

            # Retry logic for rate limiting
            for attempt in range(self.max_retries):
                try:
                    # Rate limit before fetching
                    self._rate_limit()

                    # Fetch from yfinance
                    logger.info(
                        f"Fetching {ticker} from {start_date} to {end_date} (attempt {attempt + 1})"
                    )
                    stock = yf.Ticker(ticker)
                    df = stock.history(start=start_date, end=end_date)

                    if df.empty:
                        logger.warning(f"No data returned for {ticker}")
                        return pd.DataFrame()

                    # Reset index and rename columns
                    df = df.reset_index()
                    df = df.rename(columns={"index": "Date"})

                    # Save to cache
                    if cache_file:
                        df.to_csv(cache_file, index=False)
                        logger.info(f"Cached data for {ticker}")

                    return df

                except Exception as e:
                    error_msg = str(e).lower()

                    # Check if it's a rate limit error
                    if "rate limit" in error_msg or "too many requests" in error_msg:
                        if attempt < self.max_retries - 1:
                            wait_time = self.retry_delay * (attempt + 1)
                            logger.warning(
                                f"Rate limited for {ticker}, waiting {wait_time}s before retry..."
                            )
                            time.sleep(wait_time)
                            continue
                        else:
                            logger.error(
                                f"Rate limit exceeded for {ticker} after {self.max_retries} attempts"
                            )
                            return pd.DataFrame()
                    else:
                        # Non-rate-limit error, don't retry
                        raise

        except Exception as e:
            logger.error(f"Error fetching {ticker}: {str(e)}")
            return pd.DataFrame()

    def get_current_price(self, ticker: str) -> float:
        """
        Get current price for a ticker with rate limiting

        Args:
            ticker: Stock ticker symbol

        Returns:
            Current price or None if unavailable
        """
        try:
            self._rate_limit()

            stock = yf.Ticker(ticker)
            data = stock.history(period="1d")

            if not data.empty:
                return float(data["Close"].iloc[-1])
            return None

        except Exception as e:
            logger.error(f"Error getting current price for {ticker}: {str(e)}")
            return None
