"""
Performance Metrics
Calculates trading performance metrics (Sharpe ratio, drawdown, etc.)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class PerformanceMetrics:
    """Calculate trading performance metrics"""

    @staticmethod
    def calculate_returns(portfolio_values: pd.Series) -> pd.Series:
        """
        Calculate daily returns

        Args:
            portfolio_values: Series of portfolio values

        Returns:
            Series of daily returns
        """
        return portfolio_values.pct_change().fillna(0)

    @staticmethod
    def calculate_cumulative_returns(returns: pd.Series) -> pd.Series:
        """
        Calculate cumulative returns

        Args:
            returns: Series of daily returns

        Returns:
            Series of cumulative returns
        """
        return (1 + returns).cumprod() - 1

    @staticmethod
    def calculate_sharpe_ratio(
        returns: pd.Series, risk_free_rate: float = 0.02, periods_per_year: int = 252
    ) -> float:
        """
        Calculate annualized Sharpe ratio

        Args:
            returns: Series of daily returns
            risk_free_rate: Annual risk-free rate
            periods_per_year: Trading periods per year (252 for daily)

        Returns:
            Sharpe ratio
        """
        if len(returns) == 0 or returns.std() == 0:
            return 0.0

        # Convert annual risk-free rate to daily
        daily_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1

        # Calculate excess returns
        excess_returns = returns - daily_rf

        # Annualize
        sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(
            periods_per_year
        )

        return float(sharpe)

    @staticmethod
    def calculate_max_drawdown(
        portfolio_values: pd.Series,
    ) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
        """
        Calculate maximum drawdown

        Args:
            portfolio_values: Series of portfolio values

        Returns:
            Tuple of (max_drawdown, peak_date, trough_date)
        """
        if len(portfolio_values) == 0:
            return 0.0, None, None

        # Calculate running maximum
        running_max = portfolio_values.expanding().max()

        # Calculate drawdown
        drawdown = (portfolio_values - running_max) / running_max

        # Find maximum drawdown
        max_dd = drawdown.min()

        # Find dates
        trough_date = drawdown.idxmin()

        # Check
        if pd.isna(trough_date) or len(portfolio_values[:trough_date]) == 0:
            return float(max_dd), None, None

        peak_date = portfolio_values[:trough_date].idxmax()

        return float(max_dd), peak_date, trough_date

    @staticmethod
    def calculate_sortino_ratio(
        returns: pd.Series, risk_free_rate: float = 0.02, periods_per_year: int = 252
    ) -> float:
        """
        Calculate Sortino ratio (like Sharpe but uses downside deviation)

        Args:
            returns: Series of daily returns
            risk_free_rate: Annual risk-free rate
            periods_per_year: Trading periods per year

        Returns:
            Sortino ratio
        """
        if len(returns) == 0:
            return 0.0

        # Convert annual risk-free rate to daily
        daily_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1

        # Calculate excess returns
        excess_returns = returns - daily_rf

        # Calculate downside deviation (only negative returns)
        downside_returns = excess_returns[excess_returns < 0]

        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0

        # Annualize
        sortino = (excess_returns.mean() / downside_returns.std()) * np.sqrt(
            periods_per_year
        )

        return float(sortino)

    @staticmethod
    def calculate_win_rate(trades_df: pd.DataFrame) -> float:
        """
        Calculate win rate (percentage of profitable trades)

        Args:
            trades_df: DataFrame of trades with buy/sell pairs

        Returns:
            Win rate as percentage
        """
        if trades_df.empty:
            return 0.0

        # Group trades by ticker to match buys and sells
        # This is simplified - assumes FIFO
        profitable_trades = 0
        total_trades = 0

        for ticker in trades_df["ticker"].unique():
            ticker_trades = trades_df[trades_df["ticker"] == ticker].sort_values("date")

            buys = ticker_trades[ticker_trades["action"] == "BUY"]
            sells = ticker_trades[ticker_trades["action"] == "SELL"]

            for _, sell in sells.iterrows():
                # Find corresponding buy
                prior_buys = buys[buys["date"] < sell["date"]]
                if not prior_buys.empty:
                    buy = prior_buys.iloc[-1]

                    # Calculate profit
                    profit = (sell["price"] - buy["price"]) * sell["shares"]

                    if profit > 0:
                        profitable_trades += 1
                    total_trades += 1

        if total_trades == 0:
            return 0.0

        return (profitable_trades / total_trades) * 100

    @staticmethod
    def calculate_profit_factor(trades_df: pd.DataFrame) -> float:
        """
        Calculate profit factor (gross profit / gross loss)

        Args:
            trades_df: DataFrame of trades

        Returns:
            Profit factor
        """
        if trades_df.empty:
            return 0.0

        gross_profit = 0.0
        gross_loss = 0.0

        for ticker in trades_df["ticker"].unique():
            ticker_trades = trades_df[trades_df["ticker"] == ticker].sort_values("date")

            buys = ticker_trades[ticker_trades["action"] == "BUY"]
            sells = ticker_trades[ticker_trades["action"] == "SELL"]

            for _, sell in sells.iterrows():
                prior_buys = buys[buys["date"] < sell["date"]]
                if not prior_buys.empty:
                    buy = prior_buys.iloc[-1]
                    profit = (sell["price"] - buy["price"]) * sell["shares"]

                    if profit > 0:
                        gross_profit += profit
                    else:
                        gross_loss += abs(profit)

        if gross_loss == 0:
            return float("inf") if gross_profit > 0 else 0.0

        return gross_profit / gross_loss

    @staticmethod
    def calculate_metrics_summary(
        portfolio_df: pd.DataFrame,
        trades_df: pd.DataFrame,
        initial_capital: float,
        risk_free_rate: float = 0.02,
    ) -> Dict:
        """
        Calculate comprehensive performance metrics

        Args:
            portfolio_df: DataFrame with portfolio history
            trades_df: DataFrame with trade history
            initial_capital: Initial portfolio value
            risk_free_rate: Annual risk-free rate

        Returns:
            Dictionary of performance metrics
        """
        if portfolio_df.empty:
            return {}

        # Get portfolio values
        portfolio_values = portfolio_df["portfolio_value"]

        # Calculate returns
        returns = PerformanceMetrics.calculate_returns(portfolio_values)
        cum_returns = PerformanceMetrics.calculate_cumulative_returns(returns)

        # Final values
        final_value = portfolio_values.iloc[-1]
        total_return = final_value - initial_capital
        total_return_pct = (final_value / initial_capital - 1) * 100

        # Risk metrics
        sharpe = PerformanceMetrics.calculate_sharpe_ratio(returns, risk_free_rate)
        sortino = PerformanceMetrics.calculate_sortino_ratio(returns, risk_free_rate)
        max_dd, peak_date, trough_date = PerformanceMetrics.calculate_max_drawdown(
            portfolio_values
        )

        # Volatility
        annual_volatility = returns.std() * np.sqrt(252) * 100

        # Trade metrics
        num_trades = len(trades_df)
        win_rate = (
            PerformanceMetrics.calculate_win_rate(trades_df)
            if not trades_df.empty
            else 0.0
        )
        profit_factor = (
            PerformanceMetrics.calculate_profit_factor(trades_df)
            if not trades_df.empty
            else 0.0
        )

        # Time metrics
        num_days = len(portfolio_df)

        metrics = {
            "initial_capital": initial_capital,
            "final_value": final_value,
            "total_return": total_return,
            "total_return_pct": total_return_pct,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd * 100,  # Convert to percentage
            "max_drawdown_peak": peak_date,
            "max_drawdown_trough": trough_date,
            "annual_volatility": annual_volatility,
            "num_trades": num_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "num_days": num_days,
        }

        return metrics


def main():
    """Test performance metrics"""
    print("=" * 60)
    print("TESTING PERFORMANCE METRICS")
    print("=" * 60)

    # Create sample portfolio history
    dates = pd.date_range("2024-01-01", periods=100, freq="D")

    # Simulate portfolio growth with some volatility
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 100)  # Mean 0.1% daily return
    portfolio_values = 100000 * (1 + returns).cumprod()

    portfolio_df = pd.DataFrame({"date": dates, "portfolio_value": portfolio_values})

    # Create sample trades
    trades_data = [
        {
            "date": dates[10],
            "ticker": "AAPL",
            "action": "BUY",
            "shares": 100,
            "price": 180.0,
        },
        {
            "date": dates[30],
            "ticker": "AAPL",
            "action": "SELL",
            "shares": 100,
            "price": 185.0,
        },
        {
            "date": dates[40],
            "ticker": "MSFT",
            "action": "BUY",
            "shares": 50,
            "price": 350.0,
        },
        {
            "date": dates[60],
            "ticker": "MSFT",
            "action": "SELL",
            "shares": 50,
            "price": 345.0,
        },
    ]
    trades_df = pd.DataFrame(trades_data)

    # Calculate metrics
    metrics = PerformanceMetrics.calculate_metrics_summary(
        portfolio_df, trades_df, initial_capital=100000.0
    )

    # Display results
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)

    print(f"\n💰 Returns:")
    print(f"   Initial Capital: ${metrics['initial_capital']:,.2f}")
    print(f"   Final Value: ${metrics['final_value']:,.2f}")
    print(
        f"   Total Return: ${metrics['total_return']:,.2f} ({metrics['total_return_pct']:.2f}%)"
    )

    print(f"\n📊 Risk Metrics:")
    print(f"   Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    print(f"   Sortino Ratio: {metrics['sortino_ratio']:.3f}")
    print(f"   Max Drawdown: {metrics['max_drawdown']:.2f}%")
    print(f"   Annual Volatility: {metrics['annual_volatility']:.2f}%")

    print(f"\n📈 Trading Metrics:")
    print(f"   Number of Trades: {metrics['num_trades']}")
    print(f"   Win Rate: {metrics['win_rate']:.1f}%")
    print(f"   Profit Factor: {metrics['profit_factor']:.2f}")

    print(f"\n⏱️  Time Period:")
    print(f"   Trading Days: {metrics['num_days']}")


if __name__ == "__main__":
    main()
