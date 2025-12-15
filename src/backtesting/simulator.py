"""
Backtesting Simulator
Event-driven backtesting engine for trading strategies
"""

import logging
from typing import List, Dict
from datetime import datetime, timedelta
from pathlib import Path
import sys
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings
from src.backtesting.portfolio import Portfolio
from src.backtesting.metrics import PerformanceMetrics
from src.agents.trade_manager import TradeManager
from src.data_collection.price_fetcher import PriceFetcher

logger = logging.getLogger(__name__)


class BacktestSimulator:
    """Event-driven backtesting simulator"""

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.001,
        max_position_pct: float = 0.2,
        absa_mode: str = "tfidf_logreg",
    ):
        """
        Initialize backtesting simulator

        Args:
            initial_capital: Starting capital
            commission_rate: Commission per trade
            max_position_pct: Maximum position size as fraction of portfolio
            absa_mode: ABSA model to use for sentiment analysis
        """
        self.portfolio = Portfolio(initial_capital, commission_rate)
        self.trade_manager = TradeManager(absa_mode=absa_mode)
        self.price_fetcher = PriceFetcher(save_dir=settings.RAW_DATA_DIR / "prices")
        self.max_position_pct = max_position_pct

        # Cache for price data
        self.price_data = {}

        logger.info("Backtest simulator initialized")

    def load_price_data(self, tickers: List[str], start_date: str, end_date: str):
        """
        Load historical price data for backtesting

        Args:
            tickers: List of stock tickers
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        """
        logger.info(f"Loading price data for {len(tickers)} tickers")

        for ticker in tickers:
            df = self.price_fetcher.fetch_stock_data(ticker, start_date, end_date)
            if not df.empty:
                df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
                df = df.set_index("Date")
                self.price_data[ticker] = df
                logger.info(f"Loaded {len(df)} days of data for {ticker}")

    def get_price(self, ticker: str, date: datetime) -> float:
        """
        Get stock price on a given date

        Args:
            ticker: Stock ticker
            date: Target date

        Returns:
            Closing price or None if not available
        """
        if ticker not in self.price_data:
            return None

        df = self.price_data[ticker]

        # Find closest date (handle weekends/holidays)
        closest_date = df.index[df.index <= date]
        if len(closest_date) == 0:
            return None

        return float(df.loc[closest_date[-1]]["Close"])

    def execute_signal(
        self, ticker: str, signal: str, price: float, date: datetime, rationale: str
    ):
        """
        Execute a trade signal

        Args:
            ticker: Stock ticker
            signal: Trade signal (BUY/SELL/HOLD)
            price: Current price
            date: Trading date
            rationale: Trade rationale
        """
        if signal == "BUY":
            # Check if we already have a position
            current_position = self.portfolio.get_position(ticker)

            if current_position == 0:
                # Calculate position size
                shares = self.portfolio.calculate_position_size(
                    price, self.max_position_pct
                )

                if shares > 0:
                    self.portfolio.buy(ticker, shares, price, date, rationale)

        elif signal == "SELL":
            # Sell entire position if we have one
            current_position = self.portfolio.get_position(ticker)

            if current_position > 0:
                self.portfolio.sell(ticker, current_position, price, date, rationale)

        # HOLD: do nothing

    def run_backtest(
        self, news_data: pd.DataFrame, start_date: str = None, end_date: str = None
    ) -> Dict:
        """
        Run backtest on historical data

        Args:
            news_data: DataFrame with columns: date, ticker, text
            start_date: Optional start date filter
            end_date: Optional end date filter

        Returns:
            Dictionary with results
        """
        logger.info("Starting backtest...")

        # Filter news data by date if specified
        if start_date:
            news_data = news_data[news_data["date"] >= start_date]
        if end_date:
            news_data = news_data[news_data["date"] <= end_date]

        # Sort by date
        news_data = news_data.sort_values("date")

        # Get unique tickers
        tickers = news_data["ticker"].unique()

        # Load price data
        min_date = news_data["date"].min()
        max_date = news_data["date"].max()

        self.load_price_data(
            tickers,
            (min_date - timedelta(days=60)).strftime("%Y-%m-%d"),
            max_date.strftime("%Y-%m-%d"),
        )

        # Process each news event
        for idx, row in news_data.iterrows():
            try:
                ticker = row["ticker"]
                date = pd.to_datetime(row["date"])
                news_text = row["text"]

                logger.info(f"Processing {ticker} on {date.date()}")

                # Get current price
                price = self.get_price(ticker, date)
                if price is None:
                    logger.warning(f"No price data for {ticker} on {date.date()}")
                    continue

                # Process through trading system
                state = self.trade_manager.process_trade(ticker, date, news_text)

                # Execute signal
                signal = state["trade_signal"]
                rationale = state.get("rationale", "")

                self.execute_signal(ticker, signal, price, date, rationale)

                # Record portfolio state
                current_prices = {t: self.get_price(t, date) for t in tickers}
                current_prices = {
                    k: v for k, v in current_prices.items() if v is not None
                }

                self.portfolio.record_state(date, current_prices)

            except Exception as e:
                logger.error(f"Error processing {ticker} on {date}: {str(e)}")
                continue

        logger.info("Backtest complete!")

        # Calculate metrics
        portfolio_df = self.portfolio.get_history_df()
        trades_df = self.portfolio.get_trades_df()

        metrics = PerformanceMetrics.calculate_metrics_summary(
            portfolio_df, trades_df, self.portfolio.initial_cash
        )

        return {
            "metrics": metrics,
            "portfolio_history": portfolio_df,
            "trades": trades_df,
            "portfolio": self.portfolio,
        }

    def print_results(self, results: Dict):
        """
        Print backtest results

        Args:
            results: Results dictionary from run_backtest
        """
        metrics = results["metrics"]

        print("\n" + "=" * 70)
        print("BACKTEST RESULTS")
        print("=" * 70)

        print("\n💰 Performance:")
        print(f"   Initial Capital: ${metrics['initial_capital']:,.2f}")
        print(f"   Final Value: ${metrics['final_value']:,.2f}")
        print(f"   Total Return: ${metrics['total_return']:,.2f}")
        print(f"   Return %: {metrics['total_return_pct']:.2f}%")

        print("\n📊 Risk-Adjusted Returns:")
        print(f"   Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
        print(f"   Sortino Ratio: {metrics['sortino_ratio']:.3f}")
        print(f"   Max Drawdown: {metrics['max_drawdown']:.2f}%")
        print(f"   Annual Volatility: {metrics['annual_volatility']:.2f}%")

        print("\n📈 Trading Activity:")
        print(f"   Total Trades: {metrics['num_trades']}")
        print(f"   Win Rate: {metrics['win_rate']:.1f}%")
        print(f"   Profit Factor: {metrics['profit_factor']:.2f}")

        print("\n⏱️  Time Period:")
        print(f"   Trading Days: {metrics['num_days']}")

        # Show sample trades
        trades_df = results["trades"]
        if not trades_df.empty:
            print("\n📋 Sample Trades:")
            print(trades_df.head(10)[["date", "ticker", "action", "shares", "price"]])

        print("\n" + "=" * 70)


def main():
    """Test backtesting simulator"""
    print("=" * 70)
    print("TESTING BACKTEST SIMULATOR")
    print("=" * 70)

    # Create sample news data
    news_data = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2024-01-02"),
                "ticker": "AAPL",
                "text": "Apple reports strong iPhone sales with record revenue growth.",
            },
            {
                "date": pd.Timestamp("2024-01-05"),
                "ticker": "AAPL",
                "text": "Apple faces regulatory scrutiny in Europe over app store policies.",
            },
            {
                "date": pd.Timestamp("2024-01-10"),
                "ticker": "AAPL",
                "text": "Apple announces new AI features and positive guidance for Q2.",
            },
        ]
    )

    # Initialize simulator
    simulator = BacktestSimulator(initial_capital=100000.0)

    # Run backtest
    print("\n🔄 Running backtest...")
    results = simulator.run_backtest(
        news_data, start_date="2024-01-01", end_date="2024-01-15"
    )

    # Print results
    simulator.print_results(results)


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    main()
