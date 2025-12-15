"""
ABSA Agent with FinBERT Support
Supports 3 modes: LogReg, FinBERT (sentence), FinBERT (fine-tuned)
"""

import logging
from typing import Dict
from pathlib import Path

logger = logging.getLogger(__name__)


class ABSAAgentFinBERT:
    """
    ABSA Agent with multiple model backends

    Modes:
    - 'logreg': Original LogReg + TF-IDF (fast, requires training)
    - 'finbert': FinBERT with sentence extraction (slow, no training)
    - 'finbert_finetuned': Fine-tuned FinBERT (best accuracy, requires GPU training)
    """

    def __init__(self, mode: str = "logreg"):
        """
        Initialize ABSA agent

        Args:
            mode: 'logreg', 'finbert', or 'finbert_finetuned'
        """
        self.mode = mode
        self.classifier = None

        logger.info(f"Initializing ABSA Agent in {mode} mode")

        if mode == "logreg":
            self._init_logreg()
        elif mode == "finbert":
            self._init_finbert()
        elif mode == "finbert_finetuned":
            self._init_finbert_finetuned()
        else:
            raise ValueError(
                f"Unknown mode: {mode}. Use 'logreg', 'finbert', or 'finbert_finetuned'"
            )

    def _init_logreg(self):
        """Initialize LogReg classifier"""
        from src.models.absa_classifier import ABSAClassifier
        from config.settings import settings

        # Initialize with aspects list
        aspects = (
            settings.ABSA_ASPECTS
            if hasattr(settings, "ABSA_ASPECTS")
            else [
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
        )

        self.classifier = ABSAClassifier(aspects=aspects)

        # Load trained models
        try:
            self.classifier.load_models()
            logger.info("✅ LogReg models loaded")
        except Exception as e:
            logger.warning(f"⚠️  LogReg models not loaded: {str(e)}")
            logger.warning("   Run: python scripts/train_absa_models.py")

    def _init_finbert(self):
        """Initialize FinBERT with sentence extraction"""
        from src.models.finbert_absa_classifier import FinBERTABSAClassifier

        try:
            self.classifier = FinBERTABSAClassifier(confidence_threshold=0.6)
            logger.info("✅ FinBERT (sentence) loaded")
        except Exception as e:
            logger.error(f"❌ Failed to load FinBERT: {str(e)}")
            logger.error("   Install: pip install transformers torch")
            raise

    def _init_finbert_finetuned(self):
        """Initialize fine-tuned FinBERT"""
        from src.models.finbert_absa_finetuned import FinBERTABSAFineTuned

        try:
            self.classifier = FinBERTABSAFineTuned()
            self.classifier.load_models()
            logger.info("✅ Fine-tuned FinBERT loaded")
        except Exception as e:
            logger.error(f"❌ Failed to load fine-tuned FinBERT: {str(e)}")
            logger.error("   Train models: python scripts/train_finbert_absa.py")
            raise

    def analyze_sentiment(self, text: str) -> Dict[str, int]:
        """
        Analyze sentiment across aspects

        Args:
            text: News article text

        Returns:
            Dict mapping aspect names to sentiment scores (-1, 0, 1)
        """
        if self.classifier is None:
            logger.error("Classifier not initialized")
            return self._default_scores()

        try:
            scores = self.classifier.predict_single(text)

            # Log detected aspects
            detected = [(k, v) for k, v in scores.items() if v != 0]
            if detected:
                logger.info(f"Detected {len(detected)} aspects via {self.mode}")

            return scores

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {str(e)}")
            return self._default_scores()

    def _default_scores(self) -> Dict[str, int]:
        """Return neutral scores for all aspects"""
        aspects = [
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
        return {aspect: 0 for aspect in aspects}

    def get_mode_info(self) -> Dict:
        """Get information about current mode"""
        info = {
            "mode": self.mode,
            "description": self._get_mode_description(),
            "speed": self._get_mode_speed(),
            "accuracy": self._get_mode_accuracy(),
            "requires_training": self._requires_training(),
        }
        return info

    def _get_mode_description(self) -> str:
        """Get mode description"""
        descriptions = {
            "logreg": "Logistic Regression with TF-IDF (original)",
            "finbert": "FinBERT with sentence extraction (no training)",
            "finbert_finetuned": "Fine-tuned FinBERT (best accuracy)",
        }
        return descriptions.get(self.mode, "Unknown")

    def _get_mode_speed(self) -> str:
        """Get mode speed"""
        speeds = {
            "logreg": "Fast (0.1s)",
            "finbert": "Slow (1-2s)",
            "finbert_finetuned": "Medium (0.5s with GPU)",
        }
        return speeds.get(self.mode, "Unknown")

    def _get_mode_accuracy(self) -> str:
        """Get mode accuracy"""
        accuracies = {
            "logreg": "Fair (F1 ~0.55)",
            "finbert": "Good (F1 ~0.70)",
            "finbert_finetuned": "Best (F1 ~0.80)",
        }
        return accuracies.get(self.mode, "Unknown")

    def _requires_training(self) -> bool:
        """Check if mode requires training"""
        return self.mode in ["logreg", "finbert_finetuned"]


def main():
    """Test ABSA agent with different modes"""

    print("\n" + "=" * 70)
    print("TESTING ABSA AGENT WITH FINBERT")
    print("=" * 70)

    test_text = "Apple reports strong quarterly earnings with 15% revenue growth, but faces regulatory investigation over app store policies."

    print(f"\nTest text: {test_text}\n")

    modes = ["logreg", "finbert", "finbert_finetuned"]

    for mode in modes:
        print("=" * 70)
        print(f"MODE: {mode.upper()}")
        print("=" * 70)

        try:
            # Initialize
            agent = ABSAAgentFinBERT(mode=mode)

            # Get info
            info = agent.get_mode_info()
            print(f"\n📋 Info:")
            print(f"   Description: {info['description']}")
            print(f"   Speed: {info['speed']}")
            print(f"   Accuracy: {info['accuracy']}")
            print(f"   Requires Training: {info['requires_training']}")

            # Analyze
            print(f"\n🔍 Analyzing...")
            import time

            start = time.time()

            scores = agent.analyze_sentiment(test_text)

            elapsed = time.time() - start

            print(f"\n📊 Results (took {elapsed:.2f}s):")

            detected = [(k, v) for k, v in scores.items() if v != 0]

            if detected:
                for aspect, score in detected:
                    emoji = "📈" if score > 0 else "📉"
                    sentiment = "Positive" if score > 0 else "Negative"
                    print(f"  {emoji} {aspect}: {sentiment} ({score:+d})")
            else:
                print("  ⚪ No aspects detected")

        except Exception as e:
            print(f"\n❌ Failed: {str(e)}")

        print()

    print("=" * 70)
    print("✅ TESTING COMPLETE")
    print("=" * 70)
    print("\n💡 Tip: Set mode in TradeManager initialization:")
    print("   manager = TradeManager(absa_mode='finbert')")
    print()


if __name__ == "__main__":
    main()
