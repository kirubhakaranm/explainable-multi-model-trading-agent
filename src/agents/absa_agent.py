"""
Unified ABSA Agent
Supports all 5 ABSA models with a single interface
"""

import sys
from pathlib import Path

# Add project root to path
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

from typing import Dict, List
import logging

from config.settings import settings

logger = logging.getLogger(__name__)


class ABSAAgent:
    """
    Unified ABSA Agent supporting multiple model architectures

    Supported models:
    - tfidf_logreg: TF-IDF + Logistic Regression (0.967 F1, 0.0ms)
    - embed_logreg: GloVe Embeddings + Logistic Regression (0.902 F1, 0.3ms)
    - embed_svm: GloVe Embeddings + SVM (0.909 F1, 1.1ms)
    - embed_nn: GloVe Embeddings + Neural Network (0.960 F1, 2.6ms)
    - finbert_finetuned: Fine-tuned FinBERT (0.968 F1, 413ms)
    """

    def __init__(self, model_type: str = "tfidf_logreg"):
        """
        Initialize ABSA Agent

        Args:
            model_type: Model architecture to use
        """
        self.model_type = model_type
        self.aspects = settings.ABSA_ASPECTS
        self.model = None

        logger.info(f"Initializing ABSAAgent with model: {model_type}")

        # Load the specified model
        self._load_model()

    def _load_model(self):
        """Load the specified model"""
        try:
            if self.model_type == "tfidf_logreg":
                self._load_tfidf_logreg()

            elif self.model_type == "embed_logreg":
                self._load_embed_logreg()

            elif self.model_type == "embed_svm":
                self._load_embed_svm()

            elif self.model_type == "embed_nn":
                self._load_embed_nn()

            elif self.model_type == "finbert_finetuned":
                self._load_finbert_finetuned()

            else:
                raise ValueError(f"Unknown model_type: {self.model_type}")

            logger.info(f"Model {self.model_type} loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load model {self.model_type}: {e}")
            raise

    def _load_tfidf_logreg(self):
        """Load TF-IDF + Logistic Regression model (Stratified - F1: 0.967)"""
        from src.models.absa_classifier import ABSAClassifier

        self.model = ABSAClassifier(aspects=self.aspects)
        model_dir = settings.MODELS_DIR / "model1_tfidf_logreg_stratified"

        if not model_dir.exists():
            raise FileNotFoundError(f"Model not found: {model_dir}")

        self.model.load(model_dir, model_dir)

    def _load_embed_logreg(self):
        """Load Embeddings + Logistic Regression model (Stratified - F1: 0.902)"""
        from src.models.embedding_logreg import EmbeddingLogRegClassifier

        self.model = EmbeddingLogRegClassifier(aspects=self.aspects)
        model_dir = settings.MODELS_DIR / "model2_embed_logreg_stratified"

        if not model_dir.exists():
            raise FileNotFoundError(f"Model not found: {model_dir}")

        self.model.load(model_dir)

    def _load_embed_svm(self):
        """Load Embeddings + SVM model (Stratified - F1: 0.909)"""
        from src.models.embedding_svm import EmbeddingSVMClassifier

        self.model = EmbeddingSVMClassifier(aspects=self.aspects)
        model_dir = settings.MODELS_DIR / "model3_embed_svm_stratified"

        if not model_dir.exists():
            raise FileNotFoundError(f"Model not found: {model_dir}")

        self.model.load(model_dir)

    def _load_embed_nn(self):
        """Load Embeddings + Neural Network model (Stratified - F1: 0.960)"""
        from src.models.embedding_nn_pytorch import EmbeddingNNClassifierPyTorch

        self.model = EmbeddingNNClassifierPyTorch(aspects=self.aspects)
        model_dir = settings.MODELS_DIR / "model4_embed_nn_stratified"

        if not model_dir.exists():
            raise FileNotFoundError(f"Model not found: {model_dir}")

        self.model.load(model_dir)

    def _load_finbert_finetuned(self):
        """Load Fine-tuned FinBERT model"""
        from src.models.finbert_absa_finetuned import FinBERTABSAFineTuned

        self.model = FinBERTABSAFineTuned()

        finbert_dir = settings.MODELS_DIR / "finbert_absa"

        if not finbert_dir.exists():
            raise FileNotFoundError(f"Model not found: {finbert_dir}")

        self.model.load_models()

    def analyze_sentiment(self, text: str) -> Dict[str, int]:
        """
        Analyze sentiment for all aspects

        Args:
            text: News article text

        Returns:
            Dictionary mapping aspect -> sentiment (-1, 0, 1)
        """
        if self.model is None:
            logger.error("Model not loaded")
            return {aspect: 0 for aspect in self.aspects}

        try:
            # Get predictions
            predictions = self.model.predict([text])

            # Convert to aspect -> sentiment mapping
            sentiment_scores = {}
            for aspect in self.aspects:
                sentiment_scores[aspect] = int(predictions[aspect][0])

            return sentiment_scores

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return {aspect: 0 for aspect in self.aspects}

    def batch_analyze(self, texts: List[str]) -> List[Dict[str, int]]:
        """
        Analyze sentiment for multiple texts

        Args:
            texts: List of news article texts

        Returns:
            List of dictionaries mapping aspect -> sentiment
        """
        if self.model is None:
            logger.error("Model not loaded")
            return [{aspect: 0 for aspect in self.aspects} for _ in texts]

        try:
            # Get batch predictions
            predictions = self.model.predict(texts)

            # Convert to list of aspect -> sentiment mappings
            results = []
            for i in range(len(texts)):
                sentiment_scores = {}
                for aspect in self.aspects:
                    sentiment_scores[aspect] = int(predictions[aspect][i])
                results.append(sentiment_scores)

            return results

        except Exception as e:
            logger.error(f"Batch sentiment analysis failed: {e}")
            return [{aspect: 0 for aspect in self.aspects} for _ in texts]


def main():
    """Test unified ABSA agent with all models"""
    print("=" * 70)
    print("TESTING UNIFIED ABSA AGENT")
    print("=" * 70)

    # Test text
    text = "Apple reports strong quarterly earnings with revenue up 15%, but faces regulatory scrutiny over app store policies."

    # Test all 5 models
    models = [
        ("tfidf_logreg", "TF-IDF + LogReg"),
        ("embed_logreg", "Embeddings + LogReg"),
        ("embed_svm", "Embeddings + SVM"),
        ("embed_nn", "Embeddings + NN"),
        ("finbert_finetuned", "FinBERT Fine-tuned"),
    ]

    for model_type, model_name in models:
        print(f"\n{'='*70}")
        print(f"MODEL: {model_name}")
        print(f"{'='*70}")

        try:
            import time

            # Initialize agent
            agent = ABSAAgent(model_type=model_type)

            # Time the analysis
            start = time.time()
            scores = agent.analyze_sentiment(text)
            elapsed = time.time() - start

            # Display results
            print(f"\n⏱️  Time: {elapsed:.3f}s ({elapsed*1000:.1f}ms)")

            detected = [(k, v) for k, v in scores.items() if v != 0]
            print(f"📊 Detected: {len(detected)} aspects")

            if detected:
                print(f"\n   Aspects:")
                for aspect, score in detected:
                    emoji = "📈" if score > 0 else "📉"
                    sentiment = "Positive" if score > 0 else "Negative"
                    print(f"      {emoji} {aspect}: {sentiment} ({score:+d})")

            print("\n✅ Success")

        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback

            traceback.print_exc()

    print(f"\n{'='*70}")
    print("✅ TESTING COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
