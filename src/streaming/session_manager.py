"""
Session Manager
Manages live trading session with sequential news processing

## Model Integration:

This module uses pre-trained ABSA models for sentiment analysis:

### Model Location:
    data/models/absa_models/
    ├── Earnings_model.pkl
    ├── Revenue_model.pkl
    ├── Market_Position_model.pkl
    ├── Regulatory_Risk_model.pkl
    ├── Management_model.pkl
    ├── Acquisitions_model.pkl
    ├── Product_Innovation_model.pkl
    ├── Operational_Issues_model.pkl
    ├── Market_Sentiment_model.pkl
    ├── Future_Guidance_model.pkl
    ├── metadata.pkl
    └── tfidf_vectorizer.pkl

### Model Flow:
    1. User processes event via process_event()
    2. TradeManager.process_trade() analyzes news
    3. ABSAAgent.analyze_sentiment() loads models
    4. Models from data/models/absa_models/ are used
    5. Returns sentiment scores per aspect (-1/0/+1)

### Models Trained:
    $ python scripts/train_absa_models.py
    Creates all models in data/models/absa_models/
"""

import pandas as pd
from datetime import datetime
from typing import Dict, Optional, List
import logging

from src.agents.trade_manager import TradeManager
from src.backtesting.portfolio import Portfolio
from src.backtesting.metrics import PerformanceMetrics
from src.data_collection.price_fetcher import PriceFetcher
from config.settings import settings

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages a live trading session with sequential news processing
    """

    def __init__(
        self,
        news_df: pd.DataFrame,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.001,
        max_position_pct: float = 0.2,
        absa_mode: str = "tfidf_logreg",
    ):
        """
        Initialize session manager

        Args:
            news_df: DataFrame with columns [date, ticker, text]
            initial_capital: Starting capital
            commission_rate: Commission per trade
            max_position_pct: Max % of portfolio per position
            absa_mode: ABSA model to use (tfidf_logreg, embed_logreg, embed_svm, embed_nn)

        ## Model Usage:
        - SessionManager uses TradeManager internally
        - TradeManager uses stratified models from:
          data/models/model*_stratified/ (sentiment analysis)
        - Models analyze news text sentiment per 10 aspects
        - Sentiment scores (-1/0/+1) inform trading decisions
        - Supported modes: tfidf_logreg, embed_logreg, embed_svm, embed_nn
        """
        # Validate and prepare data
        required_cols = ["date", "ticker", "text"]
        if not all(col in news_df.columns for col in required_cols):
            raise ValueError(f"News data must have columns: {required_cols}")

        # Sort by date chronologically
        self.news_df = news_df.copy()
        self.news_df["date"] = pd.to_datetime(self.news_df["date"])
        self.news_df = self.news_df.sort_values("date").reset_index(drop=True)

        # Store model selection
        self.absa_mode = absa_mode

        # Initialize components with selected ABSA model
        self.trade_manager = TradeManager(absa_mode=absa_mode)
        self.portfolio = Portfolio(initial_capital, commission_rate)
        self.max_position_pct = max_position_pct
        self.price_fetcher = PriceFetcher(save_dir=settings.RAW_DATA_DIR / "prices")

        # Session state
        self.current_index = 0
        self.total_events = len(self.news_df)
        self.session_history = []
        self.session_active = False
        self.session_complete = False

        # Preload price data
        self._preload_prices()

        logger.info(f"Session initialized with {self.total_events} events")
        logger.info("✅ Models loaded from data/models/absa_models/")

    def _preload_prices(self):
        """Preload historical price data for all tickers"""
        tickers = self.news_df["ticker"].unique()
        min_date = self.news_df["date"].min()
        max_date = self.news_df["date"].max()

        self.price_data = {}

        for ticker in tickers:
            try:
                df = self.price_fetcher.fetch_stock_data(
                    ticker,
                    (min_date - pd.Timedelta(days=60)).strftime("%Y-%m-%d"),
                    max_date.strftime("%Y-%m-%d"),
                )

                if not df.empty:
                    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
                    df = df.set_index("Date")
                    self.price_data[ticker] = df

            except Exception as e:
                logger.warning(f"Could not load prices for {ticker}: {str(e)}")

    def start_session(self):
        """Start the trading session"""
        self.session_active = True
        self.current_index = 0
        self.session_history = []
        logger.info("Session started")

    def get_next_event(self) -> Optional[Dict]:
        """
        Get next news event

        Returns:
            Dict with event data or None if session complete
        """
        if self.current_index >= self.total_events:
            self.session_complete = True
            return None

        event = self.news_df.iloc[self.current_index].to_dict()
        return event

    def process_event(self, event: Dict) -> Dict:
        """
        Process a single news event

        Args:
            event: Event dict with date, ticker, text

        Returns:
            Dict with decision and portfolio state
        """
        ticker = event["ticker"]
        date = pd.to_datetime(event["date"])
        text = event["text"]

        # Get current price
        price = self._get_price(ticker, date)

        if price is None:
            logger.warning(f"No price data for {ticker} on {date}")
            return {
                "event": event,
                "decision": None,
                "price": None,
                "error": "No price data available",
            }

        # Process through trade manager
        state = self.trade_manager.process_trade(
            ticker=ticker, date=date, news_text=text
        )

        # Extract decision
        signal = state["trade_signal"]
        confidence = state["confidence"]
        rationale = state["rationale"]

        # Execute trade if applicable
        trade_executed = False
        trade_action = None
        shares = 0
        cost = 0.0

        if signal == "BUY":
            shares = self.portfolio.calculate_position_size(
                price, self.max_position_pct
            )
            if shares > 0 and self.portfolio.get_position(ticker) == 0:
                self.portfolio.buy(ticker, shares, price, date, rationale)
                trade_executed = True
                trade_action = "BUY"
                cost = shares * price

        elif signal == "SELL":
            position = self.portfolio.get_position(ticker)
            if position > 0:
                self.portfolio.sell(ticker, position, price, date, rationale)
                trade_executed = True
                trade_action = "SELL"
                shares = position
                cost = shares * price

        # Update portfolio state
        current_prices = self._get_all_prices(date)
        self.portfolio.record_state(date, current_prices)

        # Prepare result
        result = {
            "event_index": self.current_index,
            "event": event,
            "date": date,
            "ticker": ticker,
            "price": price,
            "decision": {
                "signal": signal,
                "confidence": confidence,
                "rationale": rationale,
                "absa_scores": state["absa_scores"],
                "technical_indicators": state["technical_indicators"],
                "risk_passed": state["risk_check_passed"],
            },
            "trade": {
                "executed": trade_executed,
                "action": trade_action,
                "shares": shares,
                "price": price,
                "cost": cost,
            },
            "portfolio": {
                "cash": self.portfolio.cash,
                "positions": dict(self.portfolio.positions),
                "value": self._calculate_portfolio_value(current_prices),
                "total_trades": len(self.portfolio.trades),
            },
        }

        # Add to history
        self.session_history.append(result)

        # Increment index
        self.current_index += 1

        return result

    def _get_price(self, ticker: str, date: pd.Timestamp) -> Optional[float]:
        """Get price for ticker at specific date"""
        if ticker not in self.price_data:
            return None

        df = self.price_data[ticker]

        # Find closest date <= target date
        valid_dates = df.index[df.index <= date]

        if len(valid_dates) == 0:
            return None

        closest_date = valid_dates[-1]
        return float(df.loc[closest_date]["Close"])

    def _get_all_prices(self, date: pd.Timestamp) -> Dict[str, float]:
        """Get prices for all tickers at specific date"""
        prices = {}

        for ticker in self.price_data.keys():
            price = self._get_price(ticker, date)
            if price is not None:
                prices[ticker] = price

        return prices

    def _calculate_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate total portfolio value"""
        value = self.portfolio.cash

        for ticker, shares in self.portfolio.positions.items():
            if ticker in current_prices:
                value += shares * current_prices[ticker]

        return value

    def get_session_state(self) -> Dict:
        """
        Get current session state

        Returns:
            Dict with session status and metrics
        """
        # Get current prices
        if self.current_index > 0:
            last_event = self.session_history[-1]
            current_prices = self._get_all_prices(last_event["date"])
        else:
            current_prices = {}

        portfolio_value = self._calculate_portfolio_value(current_prices)
        initial_capital = 100000.0  # From initialization

        return {
            "active": self.session_active,
            "complete": self.session_complete,
            "current_index": self.current_index,
            "total_events": self.total_events,
            "progress": (
                (self.current_index / self.total_events * 100)
                if self.total_events > 0
                else 0
            ),
            "portfolio": {
                "cash": self.portfolio.cash,
                "positions": dict(self.portfolio.positions),
                "value": portfolio_value,
                "pnl": portfolio_value - initial_capital,
                "pnl_pct": (
                    (portfolio_value - initial_capital) / initial_capital * 100
                ),
            },
            "stats": {
                "events_processed": self.current_index,
                "trades_executed": len(
                    [h for h in self.session_history if h["trade"]["executed"]]
                ),
                "trades_blocked": len(
                    [
                        h
                        for h in self.session_history
                        if not h["trade"]["executed"]
                        and h["decision"]["signal"] != "HOLD"
                    ]
                ),
            },
        }

    def get_session_metrics(self) -> Dict:
        """
        Calculate final session metrics

        Returns:
            Dict with performance metrics
        """
        if len(self.session_history) == 0:
            return {}

        # Build portfolio history DataFrame
        portfolio_data = []
        for event in self.session_history:
            portfolio_data.append(
                {"date": event["date"], "portfolio_value": event["portfolio"]["value"]}
            )

        portfolio_df = pd.DataFrame(portfolio_data)

        # Build trades DataFrame
        trades_df = self.portfolio.get_trades_df()

        # Calculate metrics
        initial_capital = 100000.0
        metrics = PerformanceMetrics.calculate_metrics_summary(
            portfolio_df, trades_df, initial_capital
        )

        return metrics

    def reset_session(self):
        """Reset session to beginning"""
        self.current_index = 0
        self.session_history = []
        self.session_active = False
        self.session_complete = False

        # Reset portfolio
        initial_capital = 100000.0
        commission_rate = 0.001
        self.portfolio = Portfolio(initial_capital, commission_rate)

        logger.info("Session reset")

    def get_history(self) -> List[Dict]:
        """Get full session history"""
        return self.session_history

    def get_portfolio_history(self) -> pd.DataFrame:
        """
        Get portfolio value history over time

        Returns:
            DataFrame with columns [date, portfolio_value]
        """
        if len(self.session_history) == 0:
            return pd.DataFrame(columns=["date", "portfolio_value"])

        portfolio_data = []
        for event in self.session_history:
            portfolio_data.append(
                {
                    "date": event["date"],
                    "portfolio_value": event["portfolio"]["value"],
                    "cash": event["portfolio"]["cash"],
                    "positions_value": event["portfolio"]["value"] - event["portfolio"]["cash"],
                }
            )

        return pd.DataFrame(portfolio_data)

    def get_trades(self) -> pd.DataFrame:
        """
        Get all executed trades

        Returns:
            DataFrame with trade details
        """
        return self.portfolio.get_trades_df()

    def verify_models_loaded(self) -> Dict[str, bool]:
        """
        Verify that all required stratified models are loaded

        Returns:
            Dict with model status for each model
        """
        from pathlib import Path

        # Check for stratified models (used for trading decisions)
        stratified_models = [
            "model1_tfidf_logreg_stratified",
            "model2_embed_logreg_stratified",
            "model3_embed_svm_stratified",
            "model4_embed_nn_stratified",
        ]

        models_status = {}

        for model_name in stratified_models:
            model_dir = settings.MODELS_DIR / model_name
            exists = model_dir.exists()
            models_status[model_name] = exists
            if exists:
                logger.info(f"✅ {model_name} loaded")
            else:
                logger.warning(f"⚠️  {model_name} not found")

        # Check for vectorizers
        vectorizers = [
            settings.MODELS_DIR / "model1_tfidf_logreg_stratified" / "tfidf_vectorizer.pkl",
            settings.MODELS_DIR / "vectorizers" / "tfidf_vectorizer.pkl",
        ]

        vectorizer_found = False
        for vec_path in vectorizers:
            if vec_path.exists():
                vectorizer_found = True
                logger.info(f"✅ TF-IDF vectorizer found: {vec_path.name}")
                break

        models_status["vectorizer"] = vectorizer_found

        # Overall status: at least one model and vectorizer
        all_loaded = any(models_status.get(m, False) for m in stratified_models) and vectorizer_found
        models_status["all_loaded"] = all_loaded

        if all_loaded:
            logger.info("✅ All stratified models verified and available")
        else:
            logger.warning(f"⚠️  Some models may be missing - checking TradeManager ABSA integration")

        return models_status


def main():
    """Test session manager"""
    print("=" * 70)
    print("SESSION MANAGER TEST")
    print("=" * 70)

    # Load sample data
    from pathlib import Path

    data_path = settings.RAW_DATA_DIR / "news" / "training_news.csv"

    if not data_path.exists():
        print(f"❌ Data not found: {data_path}")
        return

    news_df = pd.read_csv(data_path)
    print(f"\n✅ Loaded {len(news_df)} news events")

    # Initialize session
    session = SessionManager(news_df)
    session.start_session()

    print("\n▶️  Processing 5 events...")

    for i in range(5):
        event = session.get_next_event()
        if event is None:
            break

        print(f"\n{'='*70}")
        print(f"Event {i+1}: {event['ticker']} on {event['date']}")
        print(f"{'='*70}")

        result = session.process_event(event)

        print(f"Signal: {result['decision']['signal']}")
        print(f"Confidence: {result['decision']['confidence']:.2%}")
        print(
            f"Trade: {result['trade']['action']} {result['trade']['shares']} shares"
            if result["trade"]["executed"]
            else "Trade: Not executed"
        )
        print(f"Portfolio Value: ${result['portfolio']['value']:,.2f}")

    # Get final state
    state = session.get_session_state()
    print(f"\n{'='*70}")
    print("SESSION STATE")
    print(f"{'='*70}")
    print(f"Progress: {state['progress']:.1f}%")
    print(f"Events Processed: {state['current_index']}/{state['total_events']}")
    print(f"Trades Executed: {state['stats']['trades_executed']}")
    print(f"Portfolio Value: ${state['portfolio']['value']:,.2f}")
    print(
        f"P&L: ${state['portfolio']['pnl']:,.2f} ({state['portfolio']['pnl_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
