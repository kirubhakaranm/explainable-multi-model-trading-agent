"""
Portfolio Manager
Manages portfolio state, positions, and cash during backtesting
"""

import logging
from typing import Dict, Optional
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)


class Portfolio:
    """Portfolio manager for backtesting"""

    def __init__(
        self,
        initial_cash: float = 100000.0,
        commission_rate: float = 0.001,  # 0.1% commission
    ):
        """
        Initialize Portfolio

        Args:
            initial_cash: Starting capital
            commission_rate: Commission per trade as decimal
        """
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_rate = commission_rate

        # Positions: {ticker: shares}
        self.positions = {}

        # Trade history
        self.trades = []

        # Portfolio value history
        self.history = []

        logger.info(f"Portfolio initialized with ${initial_cash:,.2f}")

    def get_position(self, ticker: str) -> int:
        """
        Get current position size

        Args:
            ticker: Stock ticker

        Returns:
            Number of shares held
        """
        return self.positions.get(ticker, 0)

    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """
        Calculate total portfolio value

        Args:
            prices: Dictionary of {ticker: current_price}

        Returns:
            Total portfolio value
        """
        positions_value = sum(
            self.positions.get(ticker, 0) * prices.get(ticker, 0)
            for ticker in self.positions
        )
        return self.cash + positions_value

    def calculate_position_size(
        self, price: float, max_position_pct: float = 0.2
    ) -> int:
        """
        Calculate number of shares to buy

        Args:
            price: Stock price
            max_position_pct: Maximum position size as fraction of portfolio

        Returns:
            Number of shares to buy
        """
        portfolio_value = self.cash
        max_position_value = portfolio_value * max_position_pct

        # Account for commission
        shares = int(max_position_value / (price * (1 + self.commission_rate)))

        return max(0, shares)

    def can_buy(self, ticker: str, shares: int, price: float) -> bool:
        """
        Check if we have enough cash to buy

        Args:
            ticker: Stock ticker
            shares: Number of shares
            price: Stock price

        Returns:
            True if we can afford the purchase
        """
        cost = shares * price * (1 + self.commission_rate)
        return cost <= self.cash

    def can_sell(self, ticker: str, shares: int) -> bool:
        """
        Check if we have enough shares to sell

        Args:
            ticker: Stock ticker
            shares: Number of shares

        Returns:
            True if we have enough shares
        """
        return self.get_position(ticker) >= shares

    def buy(
        self, ticker: str, shares: int, price: float, date: datetime, reason: str = ""
    ) -> bool:
        """
        Execute buy order

        Args:
            ticker: Stock ticker
            shares: Number of shares to buy
            price: Execution price
            date: Trade date
            reason: Trade rationale

        Returns:
            True if trade executed successfully
        """
        if shares <= 0:
            logger.warning(f"Invalid buy order: {shares} shares")
            return False

        if not self.can_buy(ticker, shares, price):
            logger.warning(f"Insufficient cash to buy {shares} shares of {ticker}")
            return False

        # Calculate costs
        cost = shares * price
        commission = cost * self.commission_rate
        total_cost = cost + commission

        # Update portfolio
        self.cash -= total_cost
        self.positions[ticker] = self.positions.get(ticker, 0) + shares

        # Record trade
        trade = {
            "date": date,
            "ticker": ticker,
            "action": "BUY",
            "shares": shares,
            "price": price,
            "cost": cost,
            "commission": commission,
            "total": total_cost,
            "cash_after": self.cash,
            "reason": reason,
        }
        self.trades.append(trade)

        logger.info(
            f"BUY {shares} {ticker} @ ${price:.2f} "
            f"(Total: ${total_cost:.2f}, Cash: ${self.cash:.2f})"
        )

        return True

    def sell(
        self, ticker: str, shares: int, price: float, date: datetime, reason: str = ""
    ) -> bool:
        """
        Execute sell order

        Args:
            ticker: Stock ticker
            shares: Number of shares to sell
            price: Execution price
            date: Trade date
            reason: Trade rationale

        Returns:
            True if trade executed successfully
        """
        if shares <= 0:
            logger.warning(f"Invalid sell order: {shares} shares")
            return False

        if not self.can_sell(ticker, shares):
            logger.warning(f"Insufficient shares to sell {shares} of {ticker}")
            return False

        # Calculate proceeds
        proceeds = shares * price
        commission = proceeds * self.commission_rate
        net_proceeds = proceeds - commission

        # Update portfolio
        self.cash += net_proceeds
        self.positions[ticker] -= shares

        # Remove position if fully closed
        if self.positions[ticker] == 0:
            del self.positions[ticker]

        # Record trade
        trade = {
            "date": date,
            "ticker": ticker,
            "action": "SELL",
            "shares": shares,
            "price": price,
            "proceeds": proceeds,
            "commission": commission,
            "total": net_proceeds,
            "cash_after": self.cash,
            "reason": reason,
        }
        self.trades.append(trade)

        logger.info(
            f"SELL {shares} {ticker} @ ${price:.2f} "
            f"(Net: ${net_proceeds:.2f}, Cash: ${self.cash:.2f})"
        )

        return True

    def record_state(self, date: datetime, prices: Dict[str, float]):
        """
        Record portfolio state for tracking

        Args:
            date: Current date
            prices: Current prices for all tickers
        """
        portfolio_value = self.get_portfolio_value(prices)

        state = {
            "date": date,
            "cash": self.cash,
            "positions_value": portfolio_value - self.cash,
            "portfolio_value": portfolio_value,
            "positions": dict(self.positions),
        }

        self.history.append(state)

    def get_trades_df(self) -> pd.DataFrame:
        """
        Get trade history as DataFrame

        Returns:
            DataFrame of all trades
        """
        if not self.trades:
            return pd.DataFrame()

        return pd.DataFrame(self.trades)

    def get_history_df(self) -> pd.DataFrame:
        """
        Get portfolio value history as DataFrame

        Returns:
            DataFrame of portfolio states
        """
        if not self.history:
            return pd.DataFrame()

        return pd.DataFrame(self.history)

    def get_summary(self) -> Dict:
        """
        Get portfolio summary statistics

        Returns:
            Dictionary of summary metrics
        """
        if not self.history:
            return {}

        df = self.get_history_df()
        final_value = df.iloc[-1]["portfolio_value"]

        return {
            "initial_cash": self.initial_cash,
            "final_value": final_value,
            "total_return": final_value - self.initial_cash,
            "return_pct": (final_value / self.initial_cash - 1) * 100,
            "num_trades": len(self.trades),
            "current_cash": self.cash,
            "num_positions": len(self.positions),
        }


def main():
    """Test Portfolio class"""
    print("=" * 60)
    print("TESTING PORTFOLIO MANAGER")
    print("=" * 60)

    # Initialize portfolio
    portfolio = Portfolio(initial_cash=100000.0)

    print(f"\nInitial cash: ${portfolio.cash:,.2f}")

    # Test buying
    print("\n" + "-" * 60)
    print("Test 1: Buying stocks")
    print("-" * 60)

    date = datetime(2024, 1, 15)

    # Calculate position size
    price_aapl = 185.50
    shares = portfolio.calculate_position_size(price_aapl, max_position_pct=0.2)
    print(f"\nCalculated position size: {shares} shares")

    # Execute buy
    success = portfolio.buy(
        ticker="AAPL",
        shares=shares,
        price=price_aapl,
        date=date,
        reason="Strong earnings",
    )

    print(f"Trade executed: {success}")
    print(f"Cash remaining: ${portfolio.cash:,.2f}")
    print(f"AAPL position: {portfolio.get_position('AAPL')} shares")

    # Test selling
    print("\n" + "-" * 60)
    print("Test 2: Selling stocks")
    print("-" * 60)

    date = datetime(2024, 1, 20)
    price_aapl = 190.00

    sell_shares = portfolio.get_position("AAPL") // 2  # Sell half

    success = portfolio.sell(
        ticker="AAPL",
        shares=sell_shares,
        price=price_aapl,
        date=date,
        reason="Take profits",
    )

    print(f"Trade executed: {success}")
    print(f"Cash after sell: ${portfolio.cash:,.2f}")
    print(f"AAPL position: {portfolio.get_position('AAPL')} shares")

    # Test portfolio value
    print("\n" + "-" * 60)
    print("Test 3: Portfolio valuation")
    print("-" * 60)

    prices = {"AAPL": 195.00}
    portfolio_value = portfolio.get_portfolio_value(prices)

    print(f"\nCurrent prices: AAPL = ${prices['AAPL']:.2f}")
    print(f"Portfolio value: ${portfolio_value:,.2f}")

    # Record state
    portfolio.record_state(date, prices)

    # Get summary
    print("\n" + "-" * 60)
    print("Test 4: Portfolio summary")
    print("-" * 60)

    summary = portfolio.get_summary()
    print(f"\nInitial: ${summary['initial_cash']:,.2f}")
    print(f"Final: ${summary['final_value']:,.2f}")
    print(f"Return: ${summary['total_return']:,.2f} ({summary['return_pct']:.2f}%)")
    print(f"Trades: {summary['num_trades']}")

    # Get trade history
    print("\n" + "-" * 60)
    print("Trade History:")
    print("-" * 60)

    trades_df = portfolio.get_trades_df()
    print(trades_df[["date", "ticker", "action", "shares", "price", "total"]])


if __name__ == "__main__":
    main()
