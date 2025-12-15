"""
Technical Analysis Microservice
FastAPI service for computing technical indicators
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import sys
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings
from src.data_collection.price_fetcher import PriceFetcher
from src.services.schemas import (
    TechnicalRequest,
    TechnicalResponse,
    TechnicalBatchRequest,
    TechnicalBatchResponse,
    HealthResponse,
    ErrorResponse,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="EMMTA Technical Analysis Service",
    description="Technical indicators microservice for stock analysis",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global price fetcher
price_fetcher: PriceFetcher = None
price_cache: pd.DataFrame = None


def calculate_rsi(prices: pd.Series, period: int = 14) -> float:
    """
    Calculate Relative Strength Index

    Args:
        prices: Series of closing prices
        period: RSI period (default 14)

    Returns:
        RSI value (0-100)
    """
    if len(prices) < period + 1:
        return None

    # Calculate price changes
    delta = prices.diff()

    # Separate gains and losses
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    # Calculate RS and RSI
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))

    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else None


def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """
    Calculate MACD (Moving Average Convergence Divergence)

    Args:
        prices: Series of closing prices
        fast: Fast EMA period
        slow: Slow EMA period
        signal: Signal line period

    Returns:
        Tuple of (macd, signal_line, histogram)
    """
    if len(prices) < slow + signal:
        return None, None, None

    # Calculate EMAs
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()

    # Calculate MACD line
    macd_line = ema_fast - ema_slow

    # Calculate signal line
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    # Calculate histogram
    histogram = macd_line - signal_line

    return (
        float(macd_line.iloc[-1]) if not pd.isna(macd_line.iloc[-1]) else None,
        float(signal_line.iloc[-1]) if not pd.isna(signal_line.iloc[-1]) else None,
        float(histogram.iloc[-1]) if not pd.isna(histogram.iloc[-1]) else None,
    )


def calculate_sma(prices: pd.Series, period: int) -> float:
    """
    Calculate Simple Moving Average

    Args:
        prices: Series of closing prices
        period: SMA period

    Returns:
        SMA value
    """
    if len(prices) < period:
        return None

    sma = prices.rolling(window=period).mean()
    return float(sma.iloc[-1]) if not pd.isna(sma.iloc[-1]) else None


@app.on_event("startup")
async def startup_event():
    """Initialize price fetcher on startup"""
    global price_fetcher, price_cache

    logger.info("Starting Technical Analysis service...")

    try:
        price_fetcher = PriceFetcher(save_dir=settings.RAW_DATA_DIR / "prices")

        # Try to load cached price data
        cache_file = settings.RAW_DATA_DIR / "prices" / "stock_prices.csv"
        if cache_file.exists():
            logger.info("Loading cached price data...")
            price_cache = price_fetcher.load_data("stock_prices.csv")
            logger.info(f"✅ Loaded {len(price_cache)} price records")
        else:
            logger.info("No cached price data found")
            price_cache = pd.DataFrame()

    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return HealthResponse(status="healthy", service="technical-service")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(status="healthy", service="technical-service")


@app.post("/indicators", response_model=TechnicalResponse)
async def get_indicators(request: TechnicalRequest):
    """
    Calculate technical indicators for a stock on a given date

    Args:
        request: TechnicalRequest with ticker and date

    Returns:
        TechnicalResponse with indicators
    """
    try:
        ticker = request.ticker.upper()
        target_date = datetime.strptime(request.date, "%Y-%m-%d")

        # Calculate date range
        start_date = target_date - timedelta(
            days=60
        )  # 60 days should be enough for most indicators
        end_date = target_date + timedelta(days=1)  # yfinance end_date is exclusive

        # Fetch price data
        logger.info(f"Fetching data for {ticker} up to {request.date}")
        df = price_fetcher.fetch_stock_data(
            ticker=ticker,
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
        )

        if df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No price data found for {ticker} on {request.date}",
            )

        # Get price data for target date
        df["Date"] = pd.to_datetime(df["Date"])
        logger.info(f"Available dates: {df['Date'].dt.date.tolist()}")
        logger.info(f"Looking for: {target_date.date()}")

        df["date_only"] = df["Date"].dt.date
        target_row = df[df["date_only"] == target_date.date()]

        if target_row.empty:
            raise HTTPException(
                status_code=404, detail=f"No data for {ticker} on {request.date}"
            )

        # Extract basic info
        price = float(target_row.iloc[0]["Close"])
        volume = int(target_row.iloc[0]["Volume"])

        # Calculate technical indicators
        prices = df["Close"]

        rsi = calculate_rsi(prices)
        macd, macd_signal, macd_hist = calculate_macd(prices)
        sma_20 = calculate_sma(prices, 20)
        sma_50 = calculate_sma(prices, 50)

        return TechnicalResponse(
            ticker=ticker,
            date=request.date,
            price=price,
            volume=volume,
            rsi=rsi,
            macd=macd,
            macd_signal=macd_signal,
            macd_hist=macd_hist,
            sma_20=sma_20,
            sma_50=sma_50,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calculating indicators: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/indicators/batch", response_model=TechnicalBatchResponse)
async def get_indicators_batch(request: TechnicalBatchRequest):
    """
    Calculate technical indicators for multiple stocks

    Args:
        request: TechnicalBatchRequest with list of ticker/date pairs

    Returns:
        TechnicalBatchResponse with list of indicators
    """
    results = []

    for req in request.requests:
        try:
            response = await get_indicators(req)
            results.append(response)
        except HTTPException as e:
            logger.warning(f"Failed to get indicators for {req.ticker}: {e.detail}")
            continue

    return TechnicalBatchResponse(indicators=results, count=len(results))


@app.get("/supported_indicators")
async def get_supported_indicators():
    """Get list of supported technical indicators"""
    return {
        "indicators": [
            "price",
            "volume",
            "rsi",
            "macd",
            "macd_signal",
            "macd_hist",
            "sma_20",
            "sma_50",
        ],
        "descriptions": {
            "rsi": "Relative Strength Index (14-period)",
            "macd": "Moving Average Convergence Divergence",
            "sma_20": "20-day Simple Moving Average",
            "sma_50": "50-day Simple Moving Average",
        },
    }


if __name__ == "__main__":
    import uvicorn

    port = (
        int(settings.TECHNICAL_SERVICE_PORT)
        if hasattr(settings, "TECHNICAL_SERVICE_PORT")
        else 8002
    )

    logger.info(f"Starting Technical Analysis service on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
