"""
Pydantic Schemas for FastAPI Services
Defines request and response models for ABSA and Technical services
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from datetime import datetime


# ============================================================================
# ABSA Service Schemas
# ============================================================================


class ABSARequest(BaseModel):
    """Request model for ABSA prediction"""

    text: str = Field(..., description="News article text to analyze")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Apple reported strong quarterly earnings with revenue up 15% year-over-year."
            }
        }


class ABSAResponse(BaseModel):
    """Response model for ABSA prediction"""

    aspects: Dict[str, int] = Field(
        ..., description="Sentiment scores for each aspect (-1, 0, 1)"
    )
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "aspects": {
                    "Earnings": 1,
                    "Revenue": 1,
                    "Market_Position": 0,
                    "Regulatory_Risk": 0,
                    "Management": 0,
                    "Acquisitions": 0,
                    "Product_Innovation": 0,
                    "Operational_Issues": 0,
                    "Market_Sentiment": 1,
                    "Future_Guidance": 1,
                },
                "timestamp": "2024-01-15T10:30:00",
            }
        }


class ABSABatchRequest(BaseModel):
    """Request model for batch ABSA prediction"""

    texts: List[str] = Field(..., description="List of news articles to analyze")

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "Apple reported strong earnings...",
                    "Microsoft faces regulatory scrutiny...",
                ]
            }
        }


class ABSABatchResponse(BaseModel):
    """Response model for batch ABSA prediction"""

    predictions: List[Dict[str, int]] = Field(
        ..., description="List of aspect sentiments"
    )
    count: int = Field(..., description="Number of predictions")
    timestamp: datetime = Field(default_factory=datetime.now)


# ============================================================================
# Technical Analysis Service Schemas
# ============================================================================


class TechnicalRequest(BaseModel):
    """Request model for technical indicators"""

    ticker: str = Field(..., description="Stock ticker symbol")
    date: str = Field(..., description="Date in YYYY-MM-DD format")

    class Config:
        json_schema_extra = {"example": {"ticker": "AAPL", "date": "2024-01-15"}}


class TechnicalResponse(BaseModel):
    """Response model for technical indicators"""

    ticker: str
    date: str
    price: Optional[float] = Field(None, description="Closing price")
    volume: Optional[int] = Field(None, description="Trading volume")
    rsi: Optional[float] = Field(None, description="Relative Strength Index")
    macd: Optional[float] = Field(None, description="MACD indicator")
    macd_signal: Optional[float] = Field(None, description="MACD signal line")
    macd_hist: Optional[float] = Field(None, description="MACD histogram")
    sma_20: Optional[float] = Field(None, description="20-day Simple Moving Average")
    sma_50: Optional[float] = Field(None, description="50-day Simple Moving Average")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "ticker": "AAPL",
                "date": "2024-01-15",
                "price": 185.50,
                "volume": 82488700,
                "rsi": 65.5,
                "macd": 0.5,
                "macd_signal": 0.3,
                "macd_hist": 0.2,
                "sma_20": 183.2,
                "sma_50": 180.5,
                "timestamp": "2024-01-15T10:30:00",
            }
        }


class TechnicalBatchRequest(BaseModel):
    """Request model for batch technical analysis"""

    requests: List[TechnicalRequest] = Field(
        ..., description="List of ticker/date pairs"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "requests": [
                    {"ticker": "AAPL", "date": "2024-01-15"},
                    {"ticker": "MSFT", "date": "2024-01-15"},
                ]
            }
        }


class TechnicalBatchResponse(BaseModel):
    """Response model for batch technical analysis"""

    indicators: List[TechnicalResponse] = Field(
        ..., description="List of technical indicators"
    )
    count: int = Field(..., description="Number of results")
    timestamp: datetime = Field(default_factory=datetime.now)


# ============================================================================
# Strategy Service Schemas
# ============================================================================


class StrategyRequest(BaseModel):
    """Request model for trade decision"""

    ticker: str = Field(..., description="Stock ticker symbol")
    absa_scores: Dict[str, int] = Field(..., description="ABSA sentiment scores")
    technical_indicators: Dict[str, float] = Field(
        ..., description="Technical indicators"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "ticker": "AAPL",
                "absa_scores": {"Earnings": 1, "Revenue": 1, "Market_Position": 0},
                "technical_indicators": {"rsi": 65.5, "macd": 0.5},
            }
        }


class StrategyResponse(BaseModel):
    """Response model for trade decision"""

    ticker: str
    trade_signal: str = Field(..., description="BUY, SELL, or HOLD")
    trade_score: float = Field(..., description="Weighted decision score")
    confidence: float = Field(..., description="Confidence level (0-1)")
    rationale: str = Field(..., description="Human-readable explanation")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "ticker": "AAPL",
                "trade_signal": "BUY",
                "trade_score": 0.75,
                "confidence": 0.85,
                "rationale": "Strong positive sentiment in Earnings (+1) and Revenue (+1), combined with favorable RSI (65.5) and MACD (0.5) indicators.",
                "timestamp": "2024-01-15T10:30:00",
            }
        }


# ============================================================================
# Error Response Schema
# ============================================================================


class ErrorResponse(BaseModel):
    """Standard error response"""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "error": "Model not loaded",
                "detail": "ABSA classifier must be trained before making predictions",
                "timestamp": "2024-01-15T10:30:00",
            }
        }


# ============================================================================
# Health Check Schema
# ============================================================================


class HealthResponse(BaseModel):
    """Health check response"""

    status: str = Field(..., description="Service status")
    service: str = Field(..., description="Service name")
    version: str = Field(default="1.0.0", description="Service version")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "service": "absa-service",
                "version": "1.0.0",
                "timestamp": "2024-01-15T10:30:00",
            }
        }
