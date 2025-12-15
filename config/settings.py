"""
Central configuration for EMMTA project
Supports Gemini APIs
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings:
    """Central configuration class"""

    # Project paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = DATA_DIR / "models"
    CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
    # MODELS_DIR = Path(r"D:\Data\ML Project\finbert\models")
    # CHECKPOINTS_DIR = Path(r"D:\Data\ML Project\finbert\checkpoints")
    # Create directories if they don't exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR = BASE_DIR / "results"
    LOGS_DIR = BASE_DIR / "logs"

    # API Configuration
    # LLM Provider: 'gemini'
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

    # API Keys
    # OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    # ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

    # Model names
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview")
    ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-sonnet-20240229")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-pro")

    # ABSA Configuration
    ABSA_ASPECTS = [
        "Earnings",
        "Revenue",
        "Market_Position",
        "Regulatory_Risk",
        "Management",
        "Acquisitions",
        "Product_Innovation",
        "Operational_Issues",
        "Market_Sentiment",
        "Future_Guidance",
    ]

    # Stock tickers for initial testing
    TARGET_STOCKS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

    # Data collection
    NEWS_SAMPLE_SIZE = 500  # Start small
    START_DATE = "2023-01-01"
    END_DATE = "2024-01-01"

    # Model training
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    MAX_FEATURES = 5000  # For TF-IDF

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = LOGS_DIR / "emmta.log"

    @classmethod
    def get_llm_config(cls):
        """Get LLM configuration based on provider"""
        if cls.LLM_PROVIDER == "openai":
            return {
                "provider": "openai",
                "api_key": cls.OPENAI_API_KEY,
                "model": cls.OPENAI_MODEL,
            }
        elif cls.LLM_PROVIDER == "anthropic":
            return {
                "provider": "anthropic",
                "api_key": cls.ANTHROPIC_API_KEY,
                "model": cls.ANTHROPIC_MODEL,
            }
        elif cls.LLM_PROVIDER == "gemini":
            return {
                "provider": "gemini",
                "api_key": cls.GEMINI_API_KEY,
                "model": cls.GEMINI_MODEL,
            }
        else:
            raise ValueError(f"Unsupported LLM provider: {cls.LLM_PROVIDER}")

    @classmethod
    def create_directories(cls):
        """Create all necessary directories"""
        directories = [
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.RAW_DATA_DIR / "news",
            cls.RAW_DATA_DIR / "prices",
            cls.PROCESSED_DATA_DIR,
            cls.PROCESSED_DATA_DIR / "features",
            cls.PROCESSED_DATA_DIR / "technical",
            cls.MODELS_DIR,
            cls.MODELS_DIR / "absa_models",
            cls.MODELS_DIR / "vectorizers",
            cls.RESULTS_DIR,
            cls.LOGS_DIR,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

        print("✅ All directories created successfully!")


# Create singleton instance
settings = Settings()

if __name__ == "__main__":
    # Test configuration
    settings.create_directories()
    print(f"\n📁 Base Directory: {settings.BASE_DIR}")
    print(f"🤖 LLM Provider: {settings.LLM_PROVIDER}")
    print(f"📊 Target Stocks: {settings.TARGET_STOCKS}")
    print(f"🎯 ABSA Aspects: {len(settings.ABSA_ASPECTS)}")
