"""
ABSA Microservice
FastAPI service for aspect-based sentiment analysis
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings
from src.models.absa_classifier import ABSAClassifier
from src.services.schemas import (
    ABSARequest,
    ABSAResponse,
    ABSABatchRequest,
    ABSABatchResponse,
    HealthResponse,
    ErrorResponse,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="EMMTA ABSA Service",
    description="Aspect-Based Sentiment Analysis microservice for financial news",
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

# Global classifier instance
classifier: ABSAClassifier = None


@app.on_event("startup")
async def startup_event():
    """Load ABSA models on startup"""
    global classifier

    logger.info("Starting ABSA service...")

    try:
        # Initialize classifier
        classifier = ABSAClassifier(aspects=settings.ABSA_ASPECTS)

        # Try to load pre-trained models
        model_dir = settings.MODELS_DIR / "absa_models"
        vectorizer_dir = settings.MODELS_DIR / "vectorizers"

        if (model_dir / "metadata.pkl").exists():
            logger.info("Loading pre-trained models...")
            classifier.load(model_dir, vectorizer_dir)
            logger.info("✅ Models loaded successfully")
        else:
            logger.warning(
                "⚠️  No pre-trained models found. Service will require training."
            )

    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        classifier = None


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return HealthResponse(status="healthy", service="absa-service")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    if classifier and classifier.models:
        status = "healthy"
    else:
        status = "degraded - models not loaded"

    return HealthResponse(status=status, service="absa-service")


@app.post("/predict", response_model=ABSAResponse)
async def predict_sentiment(request: ABSARequest):
    """
    Predict aspect-based sentiment for a single text

    Args:
        request: ABSARequest with text field

    Returns:
        ABSAResponse with sentiment scores
    """
    if not classifier or not classifier.models:
        raise HTTPException(
            status_code=503,
            detail="ABSA models not loaded. Please train the model first.",
        )

    try:
        # Predict sentiment
        predictions = classifier.predict_single(request.text)

        # Convert to integer scores
        predictions = {k: int(v) for k, v in predictions.items()}

        return ABSAResponse(aspects=predictions)

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=ABSABatchResponse)
async def predict_batch(request: ABSABatchRequest):
    """
    Predict aspect-based sentiment for multiple texts

    Args:
        request: ABSABatchRequest with list of texts

    Returns:
        ABSABatchResponse with list of predictions
    """
    if not classifier or not classifier.models:
        raise HTTPException(
            status_code=503,
            detail="ABSA models not loaded. Please train the model first.",
        )

    try:
        # Predict sentiments
        df_predictions = classifier.predict(request.texts)

        # Convert to list of dictionaries
        predictions = []
        for _, row in df_predictions.iterrows():
            predictions.append({k: int(v) for k, v in row.to_dict().items()})

        return ABSABatchResponse(predictions=predictions, count=len(predictions))

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/aspects")
async def get_aspects():
    """Get list of supported aspects"""
    return {"aspects": settings.ABSA_ASPECTS, "count": len(settings.ABSA_ASPECTS)}


@app.get("/model/info")
async def get_model_info():
    """Get information about loaded models"""
    if not classifier:
        return {"loaded": False, "message": "No models loaded"}

    return {
        "loaded": len(classifier.models) > 0,
        "model_type": classifier.model_type,
        "aspects": list(classifier.models.keys()),
        "num_models": len(classifier.models),
    }


if __name__ == "__main__":
    import uvicorn

    port = (
        int(settings.ABSA_SERVICE_PORT)
        if hasattr(settings, "ABSA_SERVICE_PORT")
        else 8001
    )

    logger.info(f"Starting ABSA service on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
