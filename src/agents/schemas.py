"""
Schemas for trading system
Type definitions for state and data structures
"""

from typing import TypedDict, Dict, Any, List
from datetime import datetime


class TradingState(TypedDict, total=False):
    """
    State for trading workflow

    Attributes:
        ticker: Stock ticker symbol
        date: Trading date
        news_text: News article text
        absa_scores: ABSA sentiment scores per aspect
        technical_indicators: Technical analysis indicators
        trade_signal: Trading signal (BUY/SELL/HOLD)
        confidence: Confidence score (0-1)
        trade_score: Combined trade score
        rationale: Human-readable explanation
        risk_check_passed: Whether risk validation passed
        risk_warnings: List of risk warnings
    """

    ticker: str
    date: datetime
    news_text: str
    absa_scores: Dict[str, int]
    technical_indicators: Dict[str, float]
    trade_signal: str
    confidence: float
    trade_score: float
    rationale: str
    risk_check_passed: bool
    risk_warnings: List[str]
