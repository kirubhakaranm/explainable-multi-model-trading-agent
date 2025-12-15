"""
Technical Agent
Computes technical indicators for stocks
"""

import logging
from typing import Dict, Optional
from pathlib import Path
import sys
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings
from src.agents.state import TradingState, update_state_with_error
from src.data_collection.price_fetcher import PriceFetcher
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class TechnicalAgent:
    """Agent for computing technical indicators"""

    def __init__(self):
        """Initialize Technical Agent"""
        self.price_fetcher = PriceFetcher(save_dir=settings.RAW_DATA_DIR / "prices")

    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> Optional[float]:
        """Calculate RSI"""
        if len(prices) < period + 1:
            return None

        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else None

    def calculate_macd(
        self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> tuple:
        """Calculate MACD"""
        if len(prices) < slow + signal:
            return None, None, None

        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()

        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return (
            float(macd_line.iloc[-1]) if not pd.isna(macd_line.iloc[-1]) else None,
            float(signal_line.iloc[-1]) if not pd.isna(signal_line.iloc[-1]) else None,
            float(histogram.iloc[-1]) if not pd.isna(histogram.iloc[-1]) else None,
        )

    def calculate_sma(self, prices: pd.Series, period: int) -> Optional[float]:
        """Calculate Simple Moving Average"""
        if len(prices) < period:
            return None

        sma = prices.rolling(window=period).mean()
        return float(sma.iloc[-1]) if not pd.isna(sma.iloc[-1]) else None

    def get_technical_indicators(
        self, ticker: str, target_date: datetime
    ) -> Dict[str, float]:
        """
        Get technical indicators for a stock on a given date

        Args:
            ticker: Stock ticker symbol
            target_date: Target date

        Returns:
            Dictionary of technical indicators
        """
        try:
            # Fetch historical data (need 60 days for indicators)
            start_date = target_date - timedelta(days=60)
            end_date = target_date + timedelta(days=1)

            logger.info(f"Fetching price data for {ticker}")
            df = self.price_fetcher.fetch_stock_data(
                ticker=ticker,
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=end_date.strftime("%Y-%m-%d"),
            )

            if df.empty:
                logger.warning(f"No price data found for {ticker}")
                return {}

            # Get data up to target date
            df["Date"] = pd.to_datetime(df["Date"])
            df["Date"] = df["Date"].dt.tz_localize(None)
            df = df[df["Date"] <= target_date]

            if df.empty:
                logger.warning(f"No data for {ticker} on or before {target_date}")
                return {}

            # Get current price
            current_price = float(df.iloc[-1]["Close"])
            current_volume = int(df.iloc[-1]["Volume"])

            # Calculate indicators
            prices = df["Close"]
            rsi = self.calculate_rsi(prices)
            macd, macd_signal, macd_hist = self.calculate_macd(prices)
            sma_20 = self.calculate_sma(prices, 20)
            sma_50 = self.calculate_sma(prices, 50)

            indicators = {
                "price": current_price,
                "volume": current_volume,
                "rsi": rsi,
                "macd": macd,
                "macd_signal": macd_signal,
                "macd_hist": macd_hist,
                "sma_20": sma_20,
                "sma_50": sma_50,
            }

            # Remove None values
            indicators = {k: v for k, v in indicators.items() if v is not None}

            return indicators

        except Exception as e:
            logger.error(f"Error calculating technical indicators: {str(e)}")
            return {}

    def analyze(self, ticker: str, target_date: datetime) -> Dict[str, float]:
        """
        Wrapper method for TradeManager compatibility

        This is the method called by TradeManager

        Args:
            ticker: Stock ticker symbol
            target_date: Target date

        Returns:
            Dictionary of technical indicators
        """
        return self.get_technical_indicators(ticker, target_date)

    def __call__(self, state: TradingState) -> TradingState:
        """
        Process state and compute technical indicators

        Args:
            state: Current trading state

        Returns:
            Updated state with technical indicators
        """
        logger.info(f"Technical Agent processing: {state['ticker']}")

        try:
            ticker = state["ticker"]
            date = state["date"]

            # Get technical indicators
            indicators = self.get_technical_indicators(ticker, date)

            if not indicators:
                logger.warning("No technical indicators computed")
                state["technical_indicators"] = {}
            else:
                state["technical_indicators"] = indicators
                logger.info(f"Technical indicators computed: {list(indicators.keys())}")

            # Update agent path
            state["agent_path"].append("technical_agent")
            state["next_agent"] = "strategy_agent"

            return state

        except Exception as e:
            logger.error(f"Technical Agent error: {str(e)}")
            return update_state_with_error(state, str(e), "technical_agent")


def main():
    """Test Technical Agent"""
    from src.agents.state import create_initial_trading_state

    print("=" * 60)
    print("TESTING TECHNICAL AGENT")
    print("=" * 60)

    # Create initial state
    state = create_initial_trading_state(
        ticker="AAPL", date=datetime(2024, 1, 12), news_text="Sample news"
    )

    # Initialize agent
    agent = TechnicalAgent()

    print(f"\nTicker: {state['ticker']}")
    print(f"Date: {state['date']}")
    print("\nProcessing with Technical Agent...")

    # Process state
    state = agent(state)

    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    if state["technical_indicators"]:
        print("\nTechnical Indicators:")
        for indicator, value in state["technical_indicators"].items():
            if isinstance(value, float):
                print(f"  {indicator:15s}: {value:.2f}")
            else:
                print(f"  {indicator:15s}: {value}")
    else:
        print("\n⚠️  No technical indicators computed")

    print(f"\nAgent Path: {' -> '.join(state['agent_path'])}")
    print(f"Next Agent: {state['next_agent']}")
    print(f"Errors: {state['errors'] if state['errors'] else 'None'}")

    # Test the analyze() method directly
    print("\n" + "=" * 60)
    print("TESTING analyze() METHOD (TradeManager compatibility)")
    print("=" * 60)

    indicators = agent.analyze("AAPL", datetime(2024, 1, 12))

    if indicators:
        print("\n✅ analyze() method works!")
        print("\nTechnical Indicators:")
        for indicator, value in indicators.items():
            if isinstance(value, float):
                print(f"  {indicator:15s}: {value:.2f}")
            else:
                print(f"  {indicator:15s}: {value}")
    else:
        print("\n⚠️  No indicators returned")


if __name__ == "__main__":
    main()
