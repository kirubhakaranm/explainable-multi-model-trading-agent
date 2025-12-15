"""
LangGraph State Definitions
Defines the state schema for the multi-agent trading system
"""

from typing import Dict, List, Optional, TypedDict, Annotated
from datetime import datetime
import operator


class TradingState(TypedDict):
    """
    Shared state for the trading agent workflow

    This state is passed between agents and updated throughout the workflow
    """

    # Input data
    ticker: str
    date: datetime
    news_text: str

    # ABSA outputs
    absa_scores: Optional[Dict[str, float]]  # {aspect: sentiment_score}
    absa_raw_output: Optional[str]  # Raw LLM/model output for debugging

    # Technical analysis outputs
    price_data: Optional[Dict[str, float]]  # Current price, volume, etc.
    technical_indicators: Optional[Dict[str, float]]  # RSI, MACD, etc.

    # Strategy outputs
    trade_score: Optional[float]  # Weighted score from strategy agent
    trade_signal: Optional[str]  # "BUY", "SELL", "HOLD"
    confidence: Optional[float]  # Confidence level (0-1)
    rationale: Optional[str]  # Human-readable explanation

    # Risk management
    risk_check_passed: Optional[bool]
    risk_warnings: Annotated[List[str], operator.add]  # Accumulate warnings

    # Metadata
    timestamp: datetime
    errors: Annotated[List[str], operator.add]  # Accumulate errors
    agent_path: Annotated[List[str], operator.add]  # Track which agents ran

    # Control flow
    next_agent: Optional[str]  # Which agent to run next
    should_continue: bool  # Whether to continue workflow


class BacktestState(TypedDict):
    """
    Extended state for backtesting
    Includes portfolio and historical tracking
    """

    # Inherit from TradingState
    ticker: str
    date: datetime
    news_text: str
    absa_scores: Optional[Dict[str, float]]
    technical_indicators: Optional[Dict[str, float]]
    trade_signal: Optional[str]
    rationale: Optional[str]

    # Portfolio state
    cash: float
    positions: Dict[str, int]  # {ticker: shares}
    portfolio_value: float

    # Trade execution
    executed: bool
    execution_price: Optional[float]
    shares_traded: Optional[int]
    commission: float

    # Performance tracking
    returns: Annotated[List[float], operator.add]
    trade_history: Annotated[List[Dict], operator.add]


# Helper functions for state initialization


def create_initial_trading_state(
    ticker: str, date: datetime, news_text: str
) -> TradingState:
    """
    Create initial trading state

    Args:
        ticker: Stock ticker symbol
        date: Trading date
        news_text: News article text

    Returns:
        Initialized TradingState
    """
    return TradingState(
        ticker=ticker,
        date=date,
        news_text=news_text,
        absa_scores=None,
        absa_raw_output=None,
        price_data=None,
        technical_indicators=None,
        trade_score=None,
        trade_signal=None,
        confidence=None,
        rationale=None,
        risk_check_passed=None,
        risk_warnings=[],
        timestamp=datetime.now(),
        errors=[],
        agent_path=[],
        next_agent="absa_agent",
        should_continue=True,
    )


def create_initial_backtest_state(
    ticker: str, date: datetime, news_text: str, initial_cash: float = 100000.0
) -> BacktestState:
    """
    Create initial backtest state

    Args:
        ticker: Stock ticker symbol
        date: Trading date
        news_text: News article text
        initial_cash: Starting capital

    Returns:
        Initialized BacktestState
    """
    return BacktestState(
        ticker=ticker,
        date=date,
        news_text=news_text,
        absa_scores=None,
        technical_indicators=None,
        trade_signal=None,
        rationale=None,
        cash=initial_cash,
        positions={},
        portfolio_value=initial_cash,
        executed=False,
        execution_price=None,
        shares_traded=None,
        commission=0.0,
        returns=[],
        trade_history=[],
    )


def update_state_with_error(
    state: TradingState, error: str, agent_name: str
) -> TradingState:
    """
    Update state with error information

    Args:
        state: Current state
        error: Error message
        agent_name: Name of agent that encountered error

    Returns:
        Updated state
    """
    state["errors"].append(f"{agent_name}: {error}")
    state["should_continue"] = False
    return state


def main():
    """Example usage of state objects"""
    from datetime import datetime

    print("=" * 60)
    print("TRADING STATE EXAMPLE")
    print("=" * 60)

    # Create initial state
    state = create_initial_trading_state(
        ticker="AAPL",
        date=datetime(2024, 1, 15),
        news_text="Apple reports strong quarterly earnings...",
    )

    print("\nInitial State:")
    for key, value in state.items():
        if value is not None and value != [] and value != True:
            print(f"  {key}: {value}")

    # Simulate ABSA agent update
    state["absa_scores"] = {"Earnings": 1, "Revenue": 1, "Market_Position": 0}
    state["agent_path"].append("absa_agent")
    state["next_agent"] = "technical_agent"

    print("\nAfter ABSA Agent:")
    print(f"  ABSA Scores: {state['absa_scores']}")
    print(f"  Agent Path: {state['agent_path']}")
    print(f"  Next Agent: {state['next_agent']}")

    # Simulate technical agent update
    state["technical_indicators"] = {"RSI": 65.5, "MACD": 0.5}
    state["agent_path"].append("technical_agent")
    state["next_agent"] = "strategy_agent"

    print("\nAfter Technical Agent:")
    print(f"  Technical Indicators: {state['technical_indicators']}")
    print(f"  Agent Path: {state['agent_path']}")

    # Simulate strategy agent update
    state["trade_score"] = 0.75
    state["trade_signal"] = "BUY"
    state["confidence"] = 0.8
    state["rationale"] = "Strong earnings and positive technical indicators"
    state["agent_path"].append("strategy_agent")
    state["next_agent"] = "risk_agent"

    print("\nAfter Strategy Agent:")
    print(f"  Trade Signal: {state['trade_signal']}")
    print(f"  Confidence: {state['confidence']}")
    print(f"  Rationale: {state['rationale']}")

    # Simulate risk agent update
    state["risk_check_passed"] = True
    state["agent_path"].append("risk_agent")
    state["should_continue"] = False

    print("\nFinal State:")
    print(f"  Risk Check: {state['risk_check_passed']}")
    print(f"  Agent Path: {' -> '.join(state['agent_path'])}")
    print(f"  Should Continue: {state['should_continue']}")

    print("\n" + "=" * 60)
    print("BACKTEST STATE EXAMPLE")
    print("=" * 60)

    backtest_state = create_initial_backtest_state(
        ticker="AAPL",
        date=datetime(2024, 1, 15),
        news_text="Apple reports strong quarterly earnings...",
        initial_cash=100000.0,
    )

    print("\nInitial Portfolio:")
    print(f"  Cash: ${backtest_state['cash']:,.2f}")
    print(f"  Positions: {backtest_state['positions']}")
    print(f"  Portfolio Value: ${backtest_state['portfolio_value']:,.2f}")

    # Simulate trade execution
    backtest_state["executed"] = True
    backtest_state["execution_price"] = 185.50
    backtest_state["shares_traded"] = 100
    backtest_state["cash"] -= 185.50 * 100
    backtest_state["positions"]["AAPL"] = 100

    print("\nAfter Trade Execution:")
    print(f"  Cash: ${backtest_state['cash']:,.2f}")
    print(f"  Positions: {backtest_state['positions']}")
    print(f"  Execution Price: ${backtest_state['execution_price']}")


if __name__ == "__main__":
    main()
